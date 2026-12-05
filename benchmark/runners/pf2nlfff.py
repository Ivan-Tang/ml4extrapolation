"""PF2nlfff runner —— PRO-GAN（Physics-Reinforced GAN）外推。

薄封装 ../PF2nlfff 的 PROGAN：势场初始化 -> 快速物理松弛 -> （可选）神经网络物理精修。
仓库自带预训练生成器 netG.pth。

variant:
  'nn'   —— 完整 PRO-GAN（势场→fast→netG 精修，需逐样本 retraining，较慢）
  'fast' —— 仅快速物理松弛（无 NN，快）
  'pf'   —— 仅势场（PRO-GAN 内部的势场解）

PROGAN 数据流：boundary (3, nx, ny) -> res.{PF,fast,nn} 形状 (3, nx, ny, nz)。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from benchmark.field import MagneticField
from benchmark.runners.base import ExtrapolationRunner


def _ensure_pf2nlfff_importable():
    """让 PF2nlfff 可导入。

    PF2nlfff 的 setup.py 损坏（extras_require 格式错误）无法 pip 安装，故用
    PF2NLFFF_ROOT 环境变量指定仓库根加入 sys.path。其 needs.py 顶层依赖 torchvision，
    若环境缺失则挂载 benchmark/_compat 下的最小 shim 兜底（仅 PF2nlfff 未用到的
    center_crop）。
    """
    root = os.environ.get("PF2NLFFF_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        import torchvision  # noqa: F401
    except ImportError:
        compat = str(Path(__file__).resolve().parent.parent / "_compat")
        if compat not in sys.path:
            sys.path.insert(0, compat)


class PF2nlfffRunner(ExtrapolationRunner):
    name = "pf2nlfff"

    def __init__(self, variant: str = "nn", nn_epoch: int = 20000,
                 device: str | None = None, pf_max_memory: float = 4.0,
                 patience: int = 30, min_delta: float = 1e-3):
        # nn_epoch 设为大上限，由 es_patience（PICNN.train loss plateau 早停）决定实际收敛步数
        self.variant = variant
        self.nn_epoch = nn_epoch
        self.patience = patience
        self.min_delta = min_delta
        self.device = device
        # 势场 Green 核的显存上限(GB)：默认 48 会在 64³ 一次性分配 ~24GB 而 OOM，
        # 调小以分块计算（4GB 约 0.65GB/块，适配被占用的 24GB GPU）
        self.pf_max_memory = pf_max_memory

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        import torch
        _ensure_pf2nlfff_importable()
        from PF2nlfff import PROGAN

        variant = cfg.get("variant", self.variant)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")

        # [nx, ny, 3] -> (3, nx, ny)
        bt = torch.from_numpy(np.transpose(boundary, (2, 0, 1))).float()
        progan = PROGAN(bt, device=device)

        nn_config = (dict(epoch=cfg.get("nn_epoch", self.nn_epoch), print_epoch=500,
                          es_patience=self.patience, es_min_delta=self.min_delta)
                     if variant == "nn" else dict())
        # max_memory 必须为 int（PF_module 用整除算 batch_size，浮点会致切片索引报错）
        pf_config = dict(max_memory=int(cfg.get("pf_max_memory", self.pf_max_memory)))
        res = progan(nz=nz, PF_config=pf_config, nn_config=nn_config)

        cube = {"nn": res.nn, "fast": res.fast, "pf": res.PF}[variant]
        if cube is None:  # nn 未触发时回退
            cube = res.fast
        # (3, nx, ny, nz) -> [nx, ny, nz, 3]
        b = np.transpose(np.asarray(cube), (1, 2, 3, 0)).astype(np.float32)
        return MagneticField(b=b, meta={"method": self.name, "variant": variant})
