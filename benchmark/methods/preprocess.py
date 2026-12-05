"""真实 SHARP 边界预处理（Wiegelmann, Inhester & Sakurai 2006）。

光球矢量场不是无力场（高 β），直接作为 NLFFF 下边界不自洽。预处理把边界朝
**净力平衡 + 净力矩平衡 + 平滑** 方向微调，同时保持接近观测：

    L = μ1·L1(force) + μ2·L2(torque) + μ3·L3(smooth) + μ4·L4(fidelity)

用 torch autograd 对 B[nx,ny,3] 直接梯度下降（不手推梯度）。返回预处理后的边界。
"""

from __future__ import annotations

import numpy as np


def _laplacian(B):
    import torch
    # B: [nx,ny,3]；5 点拉普拉斯，边界用复制
    Bp = torch.nn.functional.pad(B.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")
    lap = (Bp[..., :-2, 1:-1] + Bp[..., 2:, 1:-1] +
           Bp[..., 1:-1, :-2] + Bp[..., 1:-1, 2:] - 4 * Bp[..., 1:-1, 1:-1])
    return lap[0].permute(1, 2, 0)


def preprocess_boundary(b_obs, mu3=5e-3, mu4=0.05, steps=8000, lr=5e-3,
                        device=None, verbose=False):
    """Wiegelmann 预处理。b_obs:[nx,ny,3] (Bx,By,Bz)。返回预处理后 [nx,ny,3]。"""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Bobs = torch.tensor(b_obs, dtype=torch.float32, device=dev)
    B = Bobs.clone().requires_grad_(True)
    nx, ny = b_obs.shape[:2]
    xs = torch.arange(nx, device=dev, dtype=torch.float32) - nx / 2
    ys = torch.arange(ny, device=dev, dtype=torch.float32) - ny / 2
    X = xs[:, None].expand(nx, ny)
    Y = ys[None, :].expand(nx, ny)
    L = float(max(nx, ny))
    opt = torch.optim.Adam([B], lr=lr)
    eps = 1e-8

    for it in range(steps):
        Bx, By, Bz = B[..., 0], B[..., 1], B[..., 2]
        B2 = (B ** 2).sum() + eps
        s = Bx ** 2 + By ** 2 - Bz ** 2
        # 净力（3 分量）
        Fx, Fy, Fz = (Bx * Bz).sum(), (By * Bz).sum(), s.sum()
        L1 = (Fx ** 2 + Fy ** 2 + Fz ** 2) / B2 ** 2
        # 净力矩（3 分量）
        Tx = (X * s).sum(); Ty = (Y * s).sum(); Tz = (Y * Bx * Bz - X * By * Bz).sum()
        L2 = (Tx ** 2 + Ty ** 2 + Tz ** 2) / (B2 ** 2 * L ** 2)
        # 平滑 + 保真
        L3 = (_laplacian(B) ** 2).sum() / B2
        L4 = ((B - Bobs) ** 2).sum() / B2
        loss = L1 + L2 + mu3 * L3 + mu4 * L4
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and it % 1000 == 0:
            print(f"  [prep] {it} L1={L1.item():.3e} L2={L2.item():.3e} "
                  f"L3={L3.item():.3e} L4={L4.item():.4f}", flush=True)
    return B.detach().cpu().numpy().astype(np.float32)
