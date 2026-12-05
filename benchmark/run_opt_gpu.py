#!/usr/bin/env python3
"""独立跑 nlfff_opt（支持 GPU/cupy backend），绕过 final_benchmark。

nlfff_opt 是 element-wise 有限差分梯度流，numpy 不走 BLAS 多线程→CPU 单核瓶颈、
force-free 真值上 afd 不早停跑满数万 iter 极慢。GPU(cupy) 数值等价、数十倍加速。

用法（服务器，需 _rtmag_env 取 compute_metrics）：
    PYTHONPATH=_rtmag_env:. python -m benchmark.run_opt_gpu --test_dir /data1/yiwen/ll_test \
        --backend gpu --opt_iter 30000 --out fb_ll_optgpu.csv
    # 数值校验(同 case 跑 cpu/gpu 小 iter 对比)：加 --verify
"""

from __future__ import annotations

import argparse
import csv
import glob
import time

import numpy as np

from benchmark.field import MagneticField
from benchmark.metrics import compute_metrics
from benchmark.runners.nlfff_opt import NLFFFOptRunner


def _load(f):
    d = np.load(f)
    return MagneticField(b=(d["b"] * float(d["scale"])).astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir", required=True)
    p.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    p.add_argument("--opt_iter", type=int, default=30000)
    p.add_argument("--ars", default="")
    p.add_argument("--out", default="fb_optgpu.csv")
    p.add_argument("--verify", action="store_true",
                   help="先用小 iter 跑 cpu/gpu 同 case 对比数值一致性")
    a = p.parse_args()

    files = sorted(glob.glob(a.test_dir + "/*.npz"))
    if a.ars:
        keep = set(a.ars.split(","))
        files = [f for f in files if f.split("/")[-1][:-4] in keep]

    if a.verify:
        gt = _load(files[0])
        nz = gt.b.shape[2]
        bnd = gt.b[:, :, 0, :]
        rc = NLFFFOptRunner(iterations=500, backend="cpu").run(bnd, nz)[0]
        rg = NLFFFOptRunner(iterations=500, backend="gpu").run(bnd, nz)[0]
        diff = float(np.abs(rc.b - rg.b).max())
        rel = diff / (float(np.abs(rc.b).max()) + 1e-12)
        print(f"[verify] cpu/gpu 500iter 最大绝对差={diff:.3e} 相对={rel:.3e} "
              f"(应≪1e-3，确认 cupy 移植数值等价)", flush=True)

    runner = NLFFFOptRunner(iterations=a.opt_iter, backend=a.backend)
    rows = []
    for f in files:
        name = f.split("/")[-1][:-4]
        gt = _load(f)
        nz = gt.b.shape[2]
        t = time.time()
        pred = runner.run(gt.b[:, :, 0, :], nz)[0]
        dt = time.time() - t
        m = compute_metrics(pred, gt)
        print(f"{name:16s} C_vec {m.get('C_vec', float('nan')):.3f} "
              f"C_cs {m.get('C_cs', float('nan')):.3f} CW_sin {m['CW_sin']:.3f} "
              f"l2 {m.get('l2_err', float('nan')):.3f} ({dt:.0f}s)", flush=True)
        m["ar"] = name
        m["time_s"] = dt
        rows.append(m)

    if rows:
        keys = list(rows[0].keys())
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"-> {a.out} ({len(rows)} AR)", flush=True)


if __name__ == "__main__":
    main()
