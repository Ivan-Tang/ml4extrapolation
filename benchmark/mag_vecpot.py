#!/usr/bin/env python3
"""磁场物理工具:散度/旋度、矢势 A↔B、Helmholtz 去散度投影(谱方法)。

用于 diffusion 生成 3D 磁场的两个无散方案:
  方案 A: diffusion 生成矢势 A → B=∇×A 天然无散(b_from_vecpot)。训练数据 B→A 用 b_to_vecpot。
  方案 B: diffusion 生成 B → solenoidal_project 投影去散度分量。
谱方法假设周期边界(太阳盒子非严格周期,有边界误差,Phase1 可行性验证够用)。
"""

from __future__ import annotations

import numpy as np


def _kgrid(shape):
    """波数网格 (kx,ky,kz)[nx,ny,nz] 与 k²(k=0 处置 1 防除零)。"""
    nx, ny, nz = shape
    kx = np.fft.fftfreq(nx)[:, None, None] * 2 * np.pi
    ky = np.fft.fftfreq(ny)[None, :, None] * 2 * np.pi
    kz = np.fft.fftfreq(nz)[None, None, :] * 2 * np.pi
    kx, ky, kz = np.broadcast_arrays(kx, ky, kz)
    k2 = kx**2 + ky**2 + kz**2
    k2 = k2.copy(); k2[0, 0, 0] = 1.0
    return kx, ky, kz, k2


def divergence(b, d=1.0):
    """∇·B,中心差分。b:[nx,ny,nz,3] → [nx,ny,nz]。"""
    return (np.gradient(b[..., 0], d, axis=0)
            + np.gradient(b[..., 1], d, axis=1)
            + np.gradient(b[..., 2], d, axis=2))


def curl(a, d=1.0):
    """∇×A,中心差分。a:[nx,ny,nz,3] → [nx,ny,nz,3]。"""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    cx = np.gradient(az, d, axis=1) - np.gradient(ay, d, axis=2)
    cy = np.gradient(ax, d, axis=2) - np.gradient(az, d, axis=0)
    cz = np.gradient(ay, d, axis=0) - np.gradient(ax, d, axis=1)
    return np.stack([cx, cy, cz], -1)


def solenoidal_project(b):
    """方案 B: Helmholtz 投影去散度分量。B_sol(k)=B(k)−k(k·B)/|k|² → ∇·B_sol=0。"""
    kx, ky, kz, k2 = _kgrid(b.shape[:3])
    bf = np.fft.fftn(b, axes=(0, 1, 2))
    kdb = kx * bf[..., 0] + ky * bf[..., 1] + kz * bf[..., 2]
    bf[..., 0] -= kx * kdb / k2
    bf[..., 1] -= ky * kdb / k2
    bf[..., 2] -= kz * kdb / k2
    return np.real(np.fft.ifftn(bf, axes=(0, 1, 2)))


def b_to_vecpot(b):
    """方案 A 训练预处理: Coulomb gauge 下 B→A。∇²A=−∇×B → A(k)=i k×B(k)/|k|²。
    注:仅对 B 的无散部分可逆(curl(A) 恢复 B 的 solenoidal 分量)。"""
    kx, ky, kz, k2 = _kgrid(b.shape[:3])
    bf = np.fft.fftn(b, axes=(0, 1, 2))
    # i k × B / k²
    ax = 1j * (ky * bf[..., 2] - kz * bf[..., 1]) / k2
    ay = 1j * (kz * bf[..., 0] - kx * bf[..., 2]) / k2
    az = 1j * (kx * bf[..., 1] - ky * bf[..., 0]) / k2
    a = np.stack([ax, ay, az], -1)
    return np.real(np.fft.ifftn(a, axes=(0, 1, 2)))


def b_from_vecpot(a, d=1.0):
    """方案 A 采样后处理: A→B=∇×A(中心差分,天然无散)。"""
    return curl(a, d)


def rel_div(b, d=1.0):
    """相对散度度量: <|∇·B|·dx> / <|B|>(无量纲,衡量无散程度)。"""
    div = divergence(b, d)
    bmag = np.sqrt((b**2).sum(-1)) + 1e-8
    return float(np.mean(np.abs(div) * d) / np.mean(bmag))


if __name__ == "__main__":
    # 自检:随机场往返 + 真实 cube
    import sys
    rng = np.random.default_rng(0)
    b = rng.standard_normal((32, 32, 32, 3)).astype(np.float32)
    print(f"[随机场] 原始 rel_div={rel_div(b):.4f}")
    bsol = solenoidal_project(b)
    print(f"  方案B(投影后) rel_div={rel_div(bsol):.4f}  (应≈0)")
    a = b_to_vecpot(b)
    brec = b_from_vecpot(a)
    print(f"  方案A(B→A→B) rel_div={rel_div(brec):.4f}  恢复 vs 无散部分相对误差="
          f"{np.linalg.norm(brec-bsol)/np.linalg.norm(bsol):.4f}")
    if len(sys.argv) > 1:
        d = np.load(sys.argv[1]); b = d["b"].astype(np.float32)
        print(f"[{sys.argv[1].split('/')[-1]}] 原始 rel_div={rel_div(b):.4f}")
        print(f"  投影后 rel_div={rel_div(solenoidal_project(b)):.4f}")
        print(f"  B→A→B rel_div={rel_div(b_from_vecpot(b_to_vecpot(b))):.4f}")
