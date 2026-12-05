"""极简 torchvision 兜底 shim。

PF2nlfff 在 needs.py 顶层 `import torchvision.transforms.functional`，但其 3D 外推路径
（PROGAN/UNet3D）实际只在未使用的 2D 模型里调用 center_crop。许多环境（含离线服务器）
未装 torchvision，故提供此功能正确的最小替代，仅在真 torchvision 缺失时经 PYTHONPATH 兜底。
"""

__version__ = "0.0-shim"
