"""边界编码器：把底边界矢量场编码成全分辨率局部特征图。

小型 UNet（下采样→上采样+跳连），在保留 [nx, ny] 分辨率的同时获得足够大的感受野
（势场/无力场对边界是全局依赖）。输出 [B, feat_dim, nx, ny]，供条件坐标场双线性采样。
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.SiLU(),
    )


class BoundaryEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, feat_dim: int = 64, base: int = 32):
        super().__init__()
        self.enc1 = _block(in_ch, base)          # nx,ny
        self.enc2 = _block(base, base * 2)       # /2
        self.enc3 = _block(base * 2, base * 4)   # /4
        self.bott = _block(base * 4, base * 4)   # /8（最粗，全局上下文）
        self.up3 = _block(base * 4 + base * 4, base * 2)
        self.up2 = _block(base * 2 + base * 2, base)
        self.up1 = _block(base + base, base)
        self.head = nn.Conv2d(base, feat_dim, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, b0: torch.Tensor) -> torch.Tensor:
        # b0: [B, 3, nx, ny]
        e1 = self.enc1(b0)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bott(self.pool(e3))

        def up(x, skip, block):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return block(torch.cat([x, skip], dim=1))

        d3 = up(b, e3, self.up3)
        d2 = up(d3, e2, self.up2)
        d1 = up(d2, e1, self.up1)
        return self.head(d1)  # [B, feat_dim, nx, ny]
