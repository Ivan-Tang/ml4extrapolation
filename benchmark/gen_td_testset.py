#!/usr/bin/env python3
"""生成 Titov & Démoulin (1999) 解析磁通量绳测试集。

与 gen_testset.py(Low & Lou,严格 force-free)互补：TD99 是一个**准 MHD 平衡**的弯曲
磁通量绳(flux rope),整体并不严格无力(存在非零 Lorentz 力的区域)。因此它专门考验各
NLFFF 方法在「真值本身不满足 force-free 假设」时的鲁棒性——这是 ISEE/pynlfff 这类
Wiegelmann-NLFFF 伪真值无法提供的、带解析 ground truth 的无偏对照。

TD99 由三个解析、单独无散度的场叠加而成(故总场 ∇·B≡0，离散仅差网格误差，可作正确性自检)：
  1. 环电流(ring current)：半径 R 的圆形电流 I，圆心埋深 (0,0,-d)，对称轴沿 y。
     拱形绳的两足点落在光球 z=0 上 x=±sqrt(R^2-d^2)。off-axis 场用完全椭圆积分 K,E。
  2. 轴向线电流(line current) I0：沿对称轴(y 方向，过 x=0,z=-d)，产生缠绕绳的方位/扭曲场。
  3. 一对磁荷(magnetic charges) ±q：沿 x 轴 (±L,0,-d)，提供约束绳的背景(strapping)势场。

各源公式参见 Titov & Démoulin 1999, A&A 351, 707。这里用 Gauss 单位的几何形式
(各耦合常数吸收进 I/I0/q 的标度)，因绝对量级最终会被 |B|max 归一化掉。

输出与 gen_testset/prep_isee 同格式：.npz 含 'b'(归一化 (nx,ny,nz,3)) 与 'scale'(乘回原单位)，
可零改动喂入 benchmark.final_benchmark。

用法：
    python -m benchmark.gen_td_testset --out /data1/yiwen/td_test/ --res 64
    # 扫描扭曲程度(I0/I 比值)生成多个样本：
    python -m benchmark.gen_td_testset --out /data1/yiwen/td_test/ --res 64 --sweep
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ellipe, ellipk


def _ring_field(x, y, z, R, d, I):
    """半径 R、电流 I、圆心 (0,0,-d)、对称轴沿 y 的圆形电流环磁场。

    在「环坐标系」里：沿对称轴坐标 u=y，到轴距离 s=sqrt(x^2+(z+d)^2)。
    标准电流环 off-axis 场(Gauss 几何形式，系数吸收进 I)：
        k^2 = 4 R s / ((R+s)^2 + u^2)
        B_u = I /sqrt((R+s)^2+u^2) * [ K + (R^2 - s^2 - u^2)/((R-s)^2+u^2) * E ]
        B_s = I*(u/s)/sqrt((R+s)^2+u^2) * [ -K + (R^2 + s^2 + u^2)/((R-s)^2+u^2) * E ]
    再把 B_u→By，B_s 沿 (x, z+d)/s 分解回 Bx,Bz。
    """
    zp = z + d
    s = np.sqrt(x * x + zp * zp)
    s_safe = np.where(s < 1e-9, 1e-9, s)          # 轴上 s→0，置极小避免除零(轴上 B_s=0)
    u = y

    denom = (R + s) ** 2 + u * u
    m = 4.0 * R * s / denom                        # scipy 的 ellipk/ellipe 以 m=k^2 为参数
    m = np.clip(m, 0.0, 1.0 - 1e-12)
    K = ellipk(m)
    E = ellipe(m)
    sqrt_denom = np.sqrt(denom)

    d2 = (R - s) ** 2 + u * u
    d2 = np.where(d2 < 1e-12, 1e-12, d2)

    B_u = I / sqrt_denom * (K + (R * R - s * s - u * u) / d2 * E)
    B_s = I * (u / s_safe) / sqrt_denom * (-K + (R * R + s * s + u * u) / d2 * E)
    B_s = np.where(s < 1e-9, 0.0, B_s)

    Bx = B_s * x / s_safe
    By = B_u
    Bz = B_s * zp / s_safe
    return Bx, By, Bz


def _line_field(x, y, z, d, I0):
    """沿 y 方向(过 x=0, z=-d)的无限长线电流 I0 的方位场。

    距轴 s=sqrt(x^2+(z+d)^2)，B = I0/s * (绕 +y 右手方位单位向量) = I0/s^2 * (z+d, 0, -x)。
    """
    zp = z + d
    s2 = x * x + zp * zp
    s2 = np.where(s2 < 1e-12, 1e-12, s2)
    Bx = I0 * zp / s2
    By = np.zeros_like(x)
    Bz = -I0 * x / s2
    return Bx, By, Bz


def _charge_field(x, y, z, L, d, q):
    """一对磁荷 +q@(L,0,-d)、-q@(-L,0,-d) 的库仑型背景(strapping)场。"""
    Bx = By = Bz = 0.0
    for sgn in (+1.0, -1.0):
        dx = x - sgn * L
        dy = y
        dz = z + d
        r3 = (dx * dx + dy * dy + dz * dz) ** 1.5
        r3 = np.where(r3 < 1e-12, 1e-12, r3)
        Bx = Bx + sgn * q * dx / r3
        By = By + sgn * q * dy / r3
        Bz = Bz + sgn * q * dz / r3
    return Bx, By, Bz


def td_b_field(res=64, R=1.0, d=0.5, L=1.5, I=1.0, I0=0.7, q=1.0,
               half_width=1.5, height=2.0):
    """在 z∈[0,height]、x,y∈[-half_width,half_width] 的网格上构造 TD99 总场。

    返回 (nx,ny,nz,3) 原始单位场。光球面取 z=0 层。
    """
    xs = np.linspace(-half_width, half_width, res)
    ys = np.linspace(-half_width, half_width, res)
    zs = np.linspace(0.0, height, res)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    rx, ry, rz = _ring_field(X, Y, Z, R, d, I)
    lx, ly, lz = _line_field(X, Y, Z, d, I0)
    cx, cy, cz = _charge_field(X, Y, Z, L, d, q)

    b = np.stack([rx + lx + cx, ry + ly + cy, rz + lz + cz], axis=-1)
    return b.astype(np.float32), (xs, ys, zs)


def _div_b_rel(b, grid):
    """相对散度 mean(|∇·B|·dx) / mean(|B|)，正确实现应 ≪1(仅离散误差)。"""
    xs, ys, zs = grid
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    dz = zs[1] - zs[0]
    dBx = np.gradient(b[..., 0], dx, axis=0)
    dBy = np.gradient(b[..., 1], dy, axis=1)
    dBz = np.gradient(b[..., 2], dz, axis=2)
    div = np.abs(dBx + dBy + dBz)
    bmag = np.linalg.norm(b, axis=-1)
    scale_len = min(dx, dy, dz)
    return float(np.mean(div) * scale_len / (np.mean(bmag) + 1e-12))


def _save(out_dir, name, b, grid, verbose=True):
    scale = float(np.abs(b).max())
    b_norm = (b / scale).astype(np.float32)
    fpath = Path(out_dir) / f"{name}.npz"
    np.savez(fpath, b=b_norm, scale=scale)
    if verbose:
        bottom = b[:, :, 0, :]
        print(f"  {fpath.name}  shape={b.shape}  scale={scale:.3g}  "
              f"|Bz_bot|max={np.abs(bottom[..., 2]).max():.3g}  "
              f"div_rel={_div_b_rel(b, grid):.2e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--res", type=int, default=64, help="每维网格点数")
    p.add_argument("--sweep", action="store_true",
                   help="扫描扭曲程度 I0/I∈{0.3,0.7,1.2,1.8} 生成多个样本")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.sweep:
        print(f"[TD sweep] res={args.res} -> {out}", flush=True)
        for i0 in (0.3, 0.7, 1.2, 1.8):
            b, grid = td_b_field(res=args.res, I0=i0)
            _save(out, f"td_twist_{i0:.1f}", b, grid)
    else:
        print(f"[TD default] res={args.res} -> {out}", flush=True)
        b, grid = td_b_field(res=args.res)
        _save(out, "td_default", b, grid)
    print("完成。", flush=True)


if __name__ == "__main__":
    main()
