"""势场（Potential Field, PF）基准方法。

无需训练，作为所有 NLFFF 方法的下界基准。薄封装 NF2 的 get_potential_field。
"""

from __future__ import annotations

import numpy as np

from benchmark.field import MagneticField
from benchmark.runners.base import ExtrapolationRunner


class PotentialFieldRunner(ExtrapolationRunner):
    """势场外推：仅用底面法向场 Bz 求解 Laplace 方程。"""

    name = "potential"

    def __init__(self, strides: int = 1, batch_size: int = 2048):
        self.strides = strides
        self.batch_size = batch_size

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        from nf2.potential.potential_field import get_potential_field

        b_n = boundary[:, :, 2]  # 底面 Bz [nx, ny]
        b = get_potential_field(
            b_n, nz,
            batch_size=cfg.get("batch_size", self.batch_size),
            strides=cfg.get("strides", self.strides),
            progress=cfg.get("progress", False),
        )
        return MagneticField(b=b.astype(np.float32), meta={"method": self.name})
