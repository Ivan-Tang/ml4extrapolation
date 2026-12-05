#!/usr/bin/env python3
"""为 diffusion Phase0 批量生成合成 flux-rope 数据集(固定 64³, b 归一化[-1,1]+scale)。

随机采样物理参数 → 多样性。TD(非 force-free)为主 + LL(force-free)。固定尺寸便于 batch。
diffusion 直接用归一化 b∈[-1,1]。

用法:
    python -m benchmark.gen_diffusion_data --type td --n 600 --out /data1/yiwen/diff_data --res 64 --seed 0
    PYTHONPATH=_rtmag_env:. python -m benchmark.gen_diffusion_data --type ll --n 80 --out /data1/yiwen/diff_data --res 64 --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _save(b, out):
    scale = float(np.abs(b).max())
    if scale < 1e-6:
        return False
    np.savez(out, b=(b / scale).astype(np.float32), scale=scale)
    return True


def gen_td(outdir, n, res, seed):
    from benchmark.gen_td_testset import td_b_field
    rng = np.random.default_rng(seed)
    k = 0
    for i in range(n):
        twist = float(rng.uniform(0.1, 2.0))
        d = float(rng.uniform(0.35, 0.65))
        R = float(rng.uniform(0.8, 1.2))
        L = float(rng.uniform(1.2, 1.9))
        hw = float(rng.uniform(1.3, 1.8))
        I = float(rng.uniform(0.8, 1.3))
        q = float(rng.uniform(0.7, 1.3))
        b, _ = td_b_field(res=res, R=R, d=d, L=L, I=I, I0=twist, q=q, half_width=hw)
        if _save(b, outdir / f"td_{seed}_{i:04d}.npz"):
            k += 1
        if (i + 1) % 100 == 0:
            print(f"  TD {i+1}/{n}", flush=True)
    return k


def gen_ll(outdir, n, res, seed):
    from rtmag.process.paper.analytical_field import get_analytic_b_field
    rng = np.random.default_rng(seed + 999)
    k = 0
    for i in range(n):
        l = float(rng.uniform(0.2, 0.6))
        psi = float(rng.uniform(0.2, 1.2))
        try:
            b = get_analytic_b_field(n=1, m=1, l=l, psi=psi).astype(np.float32)
        except Exception:
            continue
        if b.shape[:3] != (res, res, res):
            # 统一裁/采样到 res(LL 默认可能非 64)
            continue
        if _save(b, outdir / f"ll_{seed}_{i:04d}.npz"):
            k += 1
        if (i + 1) % 20 == 0:
            print(f"  LL {i+1}/{n}", flush=True)
    return k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", required=True, choices=["td", "ll"])
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = gen_td(out, a.n, a.res, a.seed) if a.type == "td" else gen_ll(out, a.n, a.res, a.seed)
    print(f"[{a.type}] 生成 {k} 个 -> {out}", flush=True)


if __name__ == "__main__":
    main()
