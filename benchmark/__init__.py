"""NLFFF 外推 benchmark 框架。

统一「数据加载 -> 方法 runner -> 指标计算 -> 结果表格」全链路，
用于公平比较传统方法与机器学习方法。
"""

from benchmark.field import MagneticField

__all__ = ["MagneticField"]
