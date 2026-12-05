#!/usr/bin/env python3
"""生成 Low & Lou 留出测试集（参数间隙区的网格）。

训练集刻意挖空了 l∈(0.25,0.35)、psi∈(0.2π,0.3π) 这片区域；在其严格内部取 5×5 网格，
用 rtmag 的解析场生成器产出 ground truth cube，存为 b_{l}_{psi}.npz（key='b'，与 case1 同格式）。

用法（服务器，rtmag 环境）：
    python -m benchmark.gen_testset --out /data1/yiwen/rtmag/test_lowlou_grid/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--n", type=int, default=5, help="每维网格点数（默认 5 -> 25 个）")
    args = parser.parse_args()

    from rtmag.process.paper.analytical_field import get_analytic_b_field

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 留出间隙区严格内部（避开训练边界 0.25/0.35、0.2π/0.3π）
    ls = np.linspace(0.26, 0.34, args.n)
    psis = np.linspace(0.21, 0.29, args.n) * np.pi

    count = 0
    for l in ls:
        for psi in psis:
            b = get_analytic_b_field(l=float(l), psi=float(psi)).astype(np.float32)
            fname = out / f"b_{l:.3f}_{psi/np.pi:.3f}.npz"
            np.savez(fname, b=b)
            count += 1
            print(f"[{count}] {fname.name}  shape={b.shape}")
    print(f"完成：生成 {count} 个测试样本于 {out}")


if __name__ == "__main__":
    main()
