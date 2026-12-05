"""RTMAG runner。

RTMAG: Physics-Informed Neural Operator (UNO)，单次前向推理 (<1s)（../rtmag）。

本 runner 自包含：直接用 neuralop 构建 UNO + 加载预训练权重 + 内联推理，
不经由 rtmag.process.paper.load（其链式 import 依赖服务器缺失的 numba）。
推理逻辑等价于 MyModel.get_pred_from_numpy。

环境要求：neuraloperator<1.0（新版 SoftGating 强制 in==out，无法构建该预训练 UNO）。
服务器上 neuralop 0.3.0 装在 _rtmag_env/，运行时用 PYTHONPATH=_rtmag_env 优先加载。

数据流：
  底面 boundary [nx, ny, 3] -> 模型输入 [1, 1, ny, nx, 3]（原始值，内部 /b_norm）
  -> 模型输出 -> [nx, ny, nz, 3]（逐高度层乘以 b_norm/层号 反归一化）
模型输出高度层数固定为权重 out_channels（lowlou 预训练为 64）。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from benchmark.field import MagneticField
from benchmark.runners.base import ExtrapolationRunner


def _default_model_path() -> str:
    """默认权重路径。

    优先用环境变量 RTMAG_MODEL_PATH（服务器/各机器路径不同），
    否则回退到 rtmag 仓库内的 lowlou 预训练权重。
    """
    env = os.environ.get("RTMAG_MODEL_PATH")
    if env:
        return env
    import rtmag
    return str(Path(rtmag.__file__).resolve().parents[1] / "examples/pretrained/lowlou/best_model.pt")


class RTMagRunner(ExtrapolationRunner):
    name = "rtmag"

    def __init__(self, model_path: str | None = None, b_norm: float | None = None,
                 device: str | None = None):
        self.model_path = model_path or _default_model_path()
        self.b_norm = b_norm  # None -> 用权重 args 里的 b_norm（lowlou=200）
        self.device = device
        self._model = None
        self._args = None

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from neuralop.models import UNO

        mp = Path(self.model_path)
        if not mp.exists():
            raise FileNotFoundError(f"RTMAG 预训练权重不存在: {mp}")
        args = np.load(mp.parent / "args.npy", allow_pickle=True).item()
        self._args = args
        m = args["model"]

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = dict(
            hidden_channels=m["hidden_channels"], in_channels=m["in_channels"],
            out_channels=m["out_channels"], lifting_channels=m["lifting_channels"],
            projection_channels=m["projection_channels"], n_layers=m["n_layers"],
            uno_n_modes=m["uno_n_modes"], uno_out_channels=m["uno_out_channels"],
            uno_scalings=m["uno_scalings"],
        )
        if m.get("factorization") is not None:
            kwargs.update(factorization=m["factorization"],
                          implementation=m["implementation"], rank=m["rank"])
        model = UNO(**kwargs).to(device)

        ckpt = torch.load(mp, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self._model = model
        self._device = device
        return model

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        import torch

        model = self._load()
        b_norm = self.b_norm if self.b_norm is not None else self._args["data"]["b_norm"]

        # UNO/Fourier 算子需偶数尺寸（训练时去周期点裁成偶数）；奇数会严重退化
        nx, ny = boundary.shape[:2]
        boundary = boundary[: nx - nx % 2, : ny - ny % 2]

        # [nx, ny, 3] -> [1, 1, ny, nx, 3]
        model_input = np.transpose(boundary, (1, 0, 2))[None, None].astype(np.float32)
        x = torch.from_numpy(model_input / b_norm).to(self._device)
        with torch.no_grad():
            out = model(x)
        # [b, oc, ny, nx, 3] -> [nx, ny, oc(=z), 3]
        b = out.detach().cpu().numpy().transpose(0, 3, 2, 1, 4)[0]
        divi = (b_norm / np.arange(1, b.shape[2] + 1)).reshape(1, 1, -1, 1)
        b = (b * divi).astype(np.float32)
        return MagneticField(b=b, meta={"method": self.name, "b_norm": float(b_norm)})
