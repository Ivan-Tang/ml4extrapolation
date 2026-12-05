#!/usr/bin/env python3
"""把 pynlfff 数据集的 hdf 3D cube 转成 benchmark 用的 .npz（伪真值测试样本）。

pynlfff hdf：dataset 'Bxyz' 形状 (3,Nx,Ny,Nz) -> 存为 .npz（key='b'，[Nx,Ny,Nz,3]），
与 LowLou/合成测试集同格式，可直接用 run_sweep 评估（作为伪真值）。

用法：
    python -m benchmark.convert_pynlfff --in <hdf_dir> --out <npz_dir> [--bin 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmark.data import load_pynlfff_hdf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="indir", required=True, help="hdf 目录（*.h5/*.hdf）")
    p.add_argument("--out", required=True, help="输出 .npz 目录")
    p.add_argument("--bin", type=int, default=1, help="水平+垂直块平均降采样因子")
    args = p.parse_args()

    indir, outdir = Path(args.indir), Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted([f for ext in ("*.h5", "*.hdf", "*.hdf5") for f in indir.glob(ext)])
    print(f"找到 {len(files)} 个 hdf")

    for i, f in enumerate(files, 1):
        b = load_pynlfff_hdf(f).b  # [Nx,Ny,Nz,3]
        if args.bin > 1:
            from astropy.nddata import block_reduce
            b = block_reduce(b, (args.bin, args.bin, args.bin, 1), np.mean).astype(np.float32)
        out = outdir / f"{f.stem}.npz"
        np.savez(out, b=b)
        print(f"[{i}] {f.name} {b.shape} -> {out.name}")
    print(f"完成 -> {outdir}")


if __name__ == "__main__":
    main()
