"""线性无力场（LFFF）runner —— Chiu & Hilton (1977) Green 函数法。

薄封装 benchmark.methods.lfff（移植自 ../NLFFF_opti/linearfff.py）。
比势场多一个由边界估计的常数 alpha，是介于势场与完整 NLFFF 之间的传统基线。
"""

from __future__ import annotations

import numpy as np

from benchmark.field import MagneticField
from benchmark.methods.lfff import linear_force_free
from benchmark.runners.base import ExtrapolationRunner


class LFFFRunner(ExtrapolationRunner):
    name = "lfff"

    def __init__(self, potlin: int = 1):
        self.potlin = potlin  # 1=线性无力场，0=势场（Green 函数形式）

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        bx0, by0, bz0 = boundary[:, :, 0], boundary[:, :, 1], boundary[:, :, 2]
        b = linear_force_free(bx0, by0, bz0, nz, potlin=cfg.get("potlin", self.potlin))
        return MagneticField(b=b, meta={"method": self.name})
