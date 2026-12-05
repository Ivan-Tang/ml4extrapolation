"""线性无力场（LFFF）外推 —— Chiu & Hilton (1977) Green 函数法。

忠实移植自 ../NLFFF_opti/linearfff.py（原为读写 FITS 的脚本），改写为纯函数。
- potlin=1：用边界估计的常数 alpha 做线性无力场
- potlin=0：alpha=0，退化为势场（Green 函数形式）

约定坐标序 [nx, ny, nz, 3]，与 benchmark 其余部分一致。
"""

from __future__ import annotations

import numpy as np


def _estimate_alpha(bx0, by0, bz0, x, y):
    """由底面估计常数无力因子 alpha（电流加权平均）。"""
    bydx = np.gradient(by0, x, axis=0)
    bxdy = np.gradient(bx0, y, axis=1)
    tmp_bz = bz0.copy()
    tmp_bz[tmp_bz == 0] = 1.0e20
    loc_alph = (bydx - bxdy) / tmp_bz
    loc_alph[bz0 == 0] = 0.0
    w = np.abs(bz0)
    s = w.sum()
    return float((loc_alph * w).sum() / s) if s != 0 else 0.0


def linear_force_free(bx0, by0, bz0, height, potlin=1):
    """计算 LFFF（或势场）立方体。

    Args:
        bx0, by0, bz0: 底面矢量场分量，二维 [nx, ny]。
        height: 外推高度层数 nz。
        potlin: 1=线性无力场（alpha 由边界估计），0=势场（alpha=0）。

    Returns:
        b: np.ndarray [nx, ny, nz, 3]，z=0 层为观测边界，z>0 为外推结果。
    """
    bx0 = np.asarray(bx0, dtype=np.float64)
    by0 = np.asarray(by0, dtype=np.float64)
    bz0 = np.asarray(bz0, dtype=np.float64)
    rsize, tsize = bz0.shape
    vsize = int(height)

    max_rst = max(rsize, tsize, vsize)
    default_dx = 2.0 / (max_rst - 1)
    x = default_dx * np.arange(rsize) - default_dx * (rsize / 2.0)
    y = default_dx * np.arange(tsize) - default_dx * (tsize / 2.0)
    z = default_dx * np.arange(vsize)

    # 归一化（Green 函数对边界线性，最后乘回 bzmax 还原物理量纲）
    bzmax = np.max(bz0)
    scale = bzmax if bzmax > 0 else 1.0
    bz0n = bz0 / scale

    alpha = _estimate_alpha(bx0 / scale, by0 / scale, bz0n, x, y) if potlin == 1 else 0.0

    # 梯形积分权重
    coeffx = 0.5 * np.concatenate([[default_dx], np.full(rsize - 2, 2 * default_dx), [default_dx]])
    coeffy = 0.5 * np.concatenate([[default_dx], np.full(tsize - 2, 2 * default_dx), [default_dx]])
    # 注：原脚本权重用 dx[i]+dx[i+1]，等距网格下即 2*default_dx，端点 default_dx
    w_area = coeffx[:, None, None] * coeffy[None, :, None]  # [nx, ny, 1] 源点面积权重

    # 源/场网格：xp[a,b,c]=x[a], yp=y[b], zp=z[c]
    xp, yp, zp = np.meshgrid(x, y, z, indexing="ij")
    cos_az = np.cos(alpha * zp)
    sin_az = np.sin(alpha * zp)
    bzp = np.broadcast_to(bz0n[:, :, None], (rsize, tsize, vsize))

    pbx = np.zeros((rsize, tsize, vsize))
    pby = np.zeros((rsize, tsize, vsize))
    pbz = np.zeros((rsize, tsize, vsize))

    for i in range(rsize):
        xi = x[i]
        for j in range(tsize):
            yj = y[j]
            bigR = np.sqrt((xi - xp) ** 2 + (yj - yp) ** 2)
            r = np.sqrt(bigR ** 2 + zp ** 2)
            cos_ar = np.cos(alpha * r)
            sin_ar = np.sin(alpha * r)
            # 避免自奇点除零（源==场的水平列），随后整列置零
            bigR_s = np.where(bigR == 0, 1.0e20, bigR)
            r_s = np.where(r == 0, 1.0e20, r)

            gamma = zp * cos_ar / (bigR_s * r_s) - cos_az / bigR_s
            dgammadz = (cos_ar * (1.0 / (bigR_s * r_s) - zp ** 2 / (bigR_s * r_s ** 3))
                        - alpha * zp ** 2 * sin_ar / (bigR_s * r_s ** 2)
                        + alpha * sin_az / bigR_s)
            gx = bzp * ((xi - xp) * dgammadz / bigR_s + alpha * gamma * (yj - yp) / bigR_s)
            gy = bzp * ((yj - yp) * dgammadz / bigR_s - alpha * gamma * (xi - xp) / bigR_s)
            gz = bzp * (zp * cos_ar / r_s ** 3 + alpha * zp * sin_ar / r_s ** 2)
            gx[i, j, :] = 0.0
            gy[i, j, :] = 0.0
            gz[i, j, :] = 0.0

            pbx[i, j, :] = (w_area * gx).sum(axis=(0, 1)) / (2.0 * np.pi)
            pby[i, j, :] = (w_area * gy).sum(axis=(0, 1)) / (2.0 * np.pi)
            pbz[i, j, :] = (w_area * gz).sum(axis=(0, 1)) / (2.0 * np.pi)

    # 还原量纲；z=0 层保留观测边界
    b = np.stack([pbx, pby, pbz], axis=-1) * scale
    b[:, :, 0, 0] = bx0
    b[:, :, 0, 1] = by0
    b[:, :, 0, 2] = bz0
    return b.astype(np.float32)
