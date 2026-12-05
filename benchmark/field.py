"""统一磁场容器。

全项目约定坐标序为 [x, y, z, component]，与 rtmag/NF2 的指标实现一致，
所有数据接口与 runner 的输入/输出都使用 MagneticField，消除维序与路径歧义。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MagneticField:
    """三维矢量磁场容器。

    Attributes:
        b: np.ndarray，形状 [nx, ny, nz, 3]，分量顺序 (Bx, By, Bz)。
        dx, dy, dz: 物理网格间距（cm），用于磁能积分。解析场默认单位间距。
        meta: 任意元数据（样本名、来源、单位说明等）。
    """

    b: np.ndarray
    dx: float = 1.0
    dy: float = 1.0
    dz: float = 1.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.b.ndim != 4 or self.b.shape[-1] != 3:
            raise ValueError(
                f"b 形状应为 [nx, ny, nz, 3]，实际为 {self.b.shape}"
            )
        self.b = np.asarray(self.b, dtype=np.float32)

    @property
    def shape(self) -> tuple:
        """空间形状 (nx, ny, nz)。"""
        return self.b.shape[:3]

    @property
    def nz(self) -> int:
        return self.b.shape[2]

    @property
    def bottom_boundary(self) -> np.ndarray:
        """底面 z=0 的矢量场，形状 [nx, ny, 3]。"""
        return self.b[:, :, 0, :]

    @property
    def bz_bottom(self) -> np.ndarray:
        """底面 z=0 的法向（Bz）分量，形状 [nx, ny]，势场外推的输入。"""
        return self.b[:, :, 0, 2]

    @property
    def dV(self) -> float:
        """体元体积（cm^3），用于磁能积分。"""
        return self.dx * self.dy * self.dz
