#!/usr/bin/env python3
"""批量生成合成 flux-rope 训练集(TD + LL 多参数)，用于实验③数据增广。

输出 .npz(b 归一化[-1,1] + scale)，与 isee_cubes 格式一致 → 可直接混进 CNF² 训练目录。
TD(非 force-free)扫 twist×埋深×半径；LL(force-free)扫 l×ψ。两者一起给模型"见过 flux rope"的先验。

用法(TD 用任意 env；LL 需 rtmag env)：
    python -m benchmark.gen_synth_trainset --type td --out /data1/yiwen/synth_fluxrope --res 64
    PYTHONPATH=_rtmag_env:. python -m benchmark.gen_synth_trainset --type ll --out /data1/yiwen/synth_fluxrope --res 64
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _save(b, out):
    scale = float(np.abs(b).max())
    np.savez(out, b=(b / scale).astype(np.float32), scale=scale)


def gen_td(outdir, res):
    from benchmark.gen_td_testset import td_b_field
    n = 0
    for twist in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8):
        for d in (0.4, 0.5, 0.6):
            for R in (0.9, 1.1):
                b, _ = td_b_field(res=res, I0=twist, d=d, R=R)
                _save(b, outdir / f"td_t{twist}_d{d}_R{R}.npz")
                n += 1
    return n


def gen_ll(outdir, res):
    from rtmag.process.paper.analytical_field import get_analytic_b_field
    n = 0
    for l in (0.2, 0.3, 0.4, 0.5):
        for psi in (0.3, 0.5, 0.7, 0.9, 1.1):
            b = get_analytic_b_field(n=1, m=1, l=float(l), psi=float(psi)).astype(np.float32)
            _save(b, outdir / f"ll_l{l}_p{psi}.npz")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True, choices=["td", "ll"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = gen_td(out, a.res) if a.type == "td" else gen_ll(out, a.res)
    print(f"[{a.type}] 生成 {n} 个合成 flux-rope cube -> {out}", flush=True)


if __name__ == "__main__":
    main()
