"""外推方法的统一抽象接口。

子类只实现纯外推逻辑 `_extrapolate`，计时由基类的 `run` 统一处理。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from benchmark.field import MagneticField


class ExtrapolationRunner(ABC):
    """所有外推方法的基类。

    约定：输入为底面边界（z=0 的矢量场 [nx, ny, 3]）与外推高度 nz，
    输出为完整 MagneticField（[nx, ny, nz, 3]）。
    """

    name: str = "base"

    @abstractmethod
    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        """纯外推逻辑，由子类实现。boundary: [nx, ny, 3]。"""
        raise NotImplementedError

    def run(self, boundary: np.ndarray, nz: int, **cfg) -> tuple[MagneticField, float]:
        """执行外推并计时，返回 (磁场, 耗时秒)。"""
        t0 = time.perf_counter()
        result = self._extrapolate(boundary, nz, **cfg)
        elapsed = time.perf_counter() - t0
        result.meta.setdefault("method", self.name)
        return result, elapsed
