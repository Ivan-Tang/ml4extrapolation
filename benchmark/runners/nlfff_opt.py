"""NLFFF 优化法 runner —— Wheatland et al. (2000)。

薄封装 benchmark.methods.nlfff_opt（移植自 ../NLFFF_opti/nonlinearfff.py）。

流程：以「势场内部 + 观测底边界」为初值（potlin=0 的 Green 函数解，z=0 层为观测矢量场），
再做梯度流优化。优化只更新内点，底面观测边界保持不变，由其横向分量驱动电流进入体内。
"""

from __future__ import annotations

import numpy as np

from benchmark.field import MagneticField
from benchmark.methods.nlfff_opt import nlfff_extrapolate
from benchmark.runners.base import ExtrapolationRunner


class NLFFFOptRunner(ExtrapolationRunner):
    name = "nlfff_opt"

    def __init__(self, iterations: int = 200, dt: float = 1.0e-5, potlin: int = 0,
                 backend: str = "cpu"):
        self.iterations = iterations
        self.dt = dt
        self.potlin = potlin  # 0=势场初值（标准 Wheatland），1=LFFF 初值
        self.backend = backend  # "cpu"(numpy) / "gpu"(cupy)，GPU 数值等价仅加速

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        bx0, by0, bz0 = boundary[:, :, 0], boundary[:, :, 1], boundary[:, :, 2]
        b = nlfff_extrapolate(
            bx0, by0, bz0, nz,
            iterations=cfg.get("iterations", self.iterations),
            dt=cfg.get("dt", self.dt),
            potlin=cfg.get("potlin", self.potlin),
            backend=cfg.get("backend", self.backend),
        )
        return MagneticField(b=b, meta={"method": self.name})
