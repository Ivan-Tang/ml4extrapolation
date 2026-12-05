#!/usr/bin/env python3
"""生成 Low & Lou (1990) 解析力无场测试集——TD99 的 force-free 对称对照。

与 gen_td_testset.py(TD99,非 force-free)配对：LL 是**严格非线性 force-free**(NLFFF)解析解。
用作 §5.7 的对称对照——验证「真值物理性质决定方法优劣」：
  - 在 TD(非 force-free)上 force-free 方法被锁死、pointwise 预训练反占优；
  - 预期在 LL(force-free)上 force-free 优化法(nlfff_opt/nf2)回到占优，排序与 TD 颠倒、与 ISEE 一致。

输出与 gen_td_testset/prep_isee 同格式：.npz 含 'b'(归一化 (nx,ny,nz,3)) 与 'scale'，
可零改动喂入 benchmark.final_benchmark。需在 rtmag 环境运行(get_analytic_b_field)。

用法(服务器, 231503031 环境)：
    PYTHONPATH=_rtmag_env:. python -m benchmark.gen_ll_testset --out /data1/yiwen/ll_test/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# 固定 n=1,m=1,l=0.3，变 psi(非线性度)->对齐 TD 的 4 个扭曲度。
# 注：m=2 的数值解在部分参数下不收敛(CW_sin~0.95 非 force-free)，故统一用 m=1 保证纯净 force-free 真值。
CASES = [
    dict(n=1, m=1, l=0.3, psi=0.3),
    dict(n=1, m=1, l=0.3, psi=0.5),
    dict(n=1, m=1, l=0.3, psi=0.7),
    dict(n=1, m=1, l=0.3, psi=1.0),
]


def _div_b_rel(b):
    dBx = np.gradient(b[..., 0], axis=0)
    dBy = np.gradient(b[..., 1], axis=1)
    dBz = np.gradient(b[..., 2], axis=2)
    div = np.abs(dBx + dBy + dBz)
    bmag = np.linalg.norm(b, axis=-1)
    return float(np.mean(div) / (np.mean(bmag) + 1e-12))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--probe", action="store_true", help="只生成第一个 case 探测形状/散度")
    args = p.parse_args()

    from rtmag.process.paper.analytical_field import get_analytic_b_field

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = CASES[:1] if args.probe else CASES
    for c in cases:
        b = get_analytic_b_field(**c).astype(np.float32)
        scale = float(np.abs(b).max())
        b_norm = (b / scale).astype(np.float32)
        name = f"ll_m{c['m']}_psi{c['psi']:.1f}"
        np.savez(out / f"{name}.npz", b=b_norm, scale=scale)
        print(f"  {name}.npz  shape={b.shape}  scale={scale:.3g}  div_rel={_div_b_rel(b):.2e}",
              flush=True)
    print("完成。", flush=True)


if __name__ == "__main__":
    main()
