"""NF2 runner —— 神经隐式场 + 物理约束（逐样本训练）。

薄封装 ../NF2 的 nf2.extrapolate.run：
  把底面边界存为 numpy → run() 用 NumpyDataModule 训练隐式场（边界+无力+无散度损失）
  → load_cube 从 .nf2 checkpoint 采样出整个立方体。

与其他 runner 不同：NF2 需逐样本训练（GPU，数分钟~数十分钟），无预训练权重。
wandb 强制离线。训练量由 epochs/iterations 控制。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from benchmark.field import MagneticField
from benchmark.runners.base import ExtrapolationRunner


class NF2Runner(ExtrapolationRunner):
    name = "nf2"

    def __init__(self, epochs: int = 1, iterations: int = 200000, dim: int = 256,
                 b_norm: float | None = None, strides: int = 2,
                 validation_interval: int = 2000, work_root: str | None = None,
                 patience: int = 8, min_delta: float = 0.0, mhs: bool = False):
        # iterations 设为大上限，由 EarlyStopping（monitor train/loss，patience 次不创新低即停）
        # 决定实际收敛步数 -> 运行时收敛早停，公平对比各方法各自最优状态
        # mhs=True: 磁流体静力学外推（vector_potential 模型 + implicit_magnetostatic 损失
        #   |∇×(J×B)|²/|B|²，洛伦兹力无旋=可被压力梯度平衡），对非 force-free 真值更对。
        self.epochs = epochs
        self.iterations = iterations
        self.dim = dim
        self.b_norm = b_norm
        self.strides = strides
        self.validation_interval = validation_interval
        self.work_root = work_root
        self.patience = patience
        self.min_delta = min_delta
        self.mhs = mhs

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        os.environ.setdefault("WANDB_MODE", "offline")
        from nf2.evaluation.output import CartesianOutput
        from nf2.extrapolate import run

        b_norm = self.b_norm if self.b_norm is not None else float(np.abs(boundary).max())
        nx, ny = boundary.shape[:2]

        base_dir = self.work_root or tempfile.mkdtemp(prefix="nf2_bench_")
        base_path = os.path.join(base_dir, "run")
        os.makedirs(base_path, exist_ok=True)
        # 边界存为 [nx, ny, 1, 3]，NumpyDataModule 读取
        data_path = os.path.join(base_dir, "boundary.npy")
        np.save(data_path, boundary[:, :, None, :].astype(np.float32))

        data = {
            "type": "numpy",
            "data_path": data_path,
            "height": int(nz),
            "spatial_norm": float(nz),
            "b_norm": b_norm,
            "boundary": {"type": "potential", "strides": cfg.get("strides", self.strides)},
            "iterations": cfg.get("iterations", self.iterations),
            # MHS 的 implicit_magnetostatic 是二阶 autograd(jacobian of J×B)，显存远大于
            # force-free 一阶，random/boundary 点数需大幅下调以免 OOM
            "batch_size": {"boundary": 2000 if self.mhs else 10000,
                           "random": 2000 if self.mhs else 20000},
            "num_workers": 4,
            "plot_overview": False,
        }
        if self.mhs:
            # MHS：b 模型(jac 一阶) + implicit_magnetostatic(洛伦兹力无旋 |∇×(J×B)|², 二阶) + divergence(保无散)。
            # 不用 vector_potential，因 B=∇×A 叠 jac-of-JxB 是三阶 autograd → 显存爆。
            model = {"type": "b", "dim": self.dim}
            loss_config = [
                {"type": "boundary", "name": "boundary",
                 "lambda": {"start": 1.0e3, "end": 1.0, "iterations": 5.0e4},
                 "ds_id": ["boundary_01", "potential"]},
                {"type": "implicit_magnetostatic", "lambda": 1.0e-3,
                 "divergence_regularization": False},
                {"type": "divergence", "lambda": 1.0e-1},
            ]
        else:
            model = {"type": "b", "dim": self.dim}
            loss_config = [
                {"type": "boundary", "name": "boundary",
                 "lambda": {"start": 1.0e3, "end": 1.0, "iterations": 5.0e4},
                 "ds_id": ["boundary_01", "potential"]},
                {"type": "force_free", "lambda": 1.0e-1},
                {"type": "divergence", "lambda": 1.0e-1},
            ]
        training = {
            "epochs": cfg.get("epochs", self.epochs),
            "validation_interval": self.validation_interval,
            "loss_config": loss_config,
        }
        logging = {"offline": True, "project": "nlfff_benchmark", "name": "nf2"}

        # 自定义收敛早停：train_batch_end 直接读 train/loss 判相对 plateau。
        # （EarlyStopping 在 validation 时取不到 train metric，故自己实现。）
        from pytorch_lightning.callbacks import Callback

        class _PlateauStop(Callback):
            def __init__(s, patience, min_delta, interval):
                s.patience, s.min_delta, s.interval = patience, min_delta, interval
                s.best, s.bad, s.n = float("inf"), 0, 0

            def on_train_batch_end(s, trainer, pl_module, *a, **k):
                s.n += 1
                if s.n % s.interval:
                    return
                m = trainer.callback_metrics
                loss = m.get("train/loss")
                if loss is None:
                    loss = next((m[k_] for k_ in m if "loss" in k_.lower()), None)
                    if s.n == s.interval:
                        print(f"  [nf2 es] metrics: {list(m.keys())}", flush=True)
                if loss is None:
                    return
                loss = float(loss)
                if loss < s.best * (1.0 - s.min_delta):
                    s.best, s.bad = loss, 0
                else:
                    s.bad += 1
                    if s.bad >= s.patience:
                        print(f"  [nf2 early-stop] converged at step {s.n}", flush=True)
                        trainer.should_stop = True

        callbacks = ([_PlateauStop(self.patience, max(self.min_delta, 1e-4),
                                   self.validation_interval)]
                     if self.patience > 0 else [])
        run(base_path=base_path, data=data, work_directory=os.path.join(base_dir, "work"),
            model=model, training=training, logging=logging, lightning_callbacks=callbacks)

        # 新版 save 格式用 CartesianOutput 读取（unpack.load_cube 是旧格式，已不兼容）
        out = CartesianOutput(os.path.join(base_path, "extrapolation_result.nf2"))
        result = out.load_cube(progress=False, compute_jacobian=False)
        b = result["b"]
        b = b.to_value("G") if hasattr(b, "to_value") else np.asarray(b)
        b = b[:, :, :nz, :].astype(np.float32)
        return MagneticField(b=b, meta={"method": self.name})
