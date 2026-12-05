#!/usr/bin/env python3
"""把 ISEE NLFFF .nc 预处理成训练用 .npz cube（供 CNF² 真实数据训练）。

对每个 .nc：load_isee_nc(bin) 降采样 -> 按自身尺度（|B|max）归一化到 ~[-1,1]
-> 存 {ar}.npz（key 'b' 形状 [nx,ny,nz,3]，外加 scale/dx）。

归一化的意义：不同 AR 物理量级差异大（~1000–3000G），逐 cube 归一统一尺度，
监督 MSE 不被强场 AR 主导，且契合 CNF "可泛化边界->场" 卖点。训练时 b_norm=1。
各 AR 尺寸不一 -> 训练须 batch=1（坐标已 [0,1] 归一，模型本身分辨率无关）。

用法（服务器）：
    PYTHONPATH=. python -u -m benchmark.prep_isee \
        --src /data1/yiwen/isee --out /data1/yiwen/isee_cubes --bin 4
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np

from benchmark.data import load_isee_nc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="/data1/yiwen/isee")
    p.add_argument("--out", default="/data1/yiwen/isee_cubes")
    p.add_argument("--bin", type=int, default=4)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ncs = sorted(glob.glob(os.path.join(args.src, "*", "*.nc")))
    print(f"found {len(ncs)} .nc", flush=True)
    ok = 0
    for i, nc in enumerate(ncs, 1):
        ar = Path(nc).parent.name
        dst = out / f"{ar}.npz"
        if dst.exists():
            print(f"[{i}/{len(ncs)}] {ar} 已存在，跳过", flush=True)
            ok += 1
            continue
        try:
            mf = load_isee_nc(nc, bin=args.bin)
            b = mf.b.astype(np.float32)  # [nx,ny,nz,3]
            scale = float(np.abs(b).max()) + 1e-6
            bn = (b / scale).astype(np.float32)
            np.savez(dst, b=bn, scale=scale, dx=float(mf.dx), shape=np.array(b.shape))
            print(f"[{i}/{len(ncs)}] {ar} {b.shape} scale {scale:.1f}G -> {dst.name}", flush=True)
            ok += 1
        except Exception as e:
            print(f"[{i}/{len(ncs)}] {ar} 失败: {e}", flush=True)
    print(f"\n完成：{ok}/{len(ncs)} 个 cube -> {out}", flush=True)


if __name__ == "__main__":
    main()
