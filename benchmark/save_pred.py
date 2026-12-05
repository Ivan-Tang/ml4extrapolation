#!/usr/bin/env python3
"""跑单个方法在一个 cube 上、保存预测场(供逐高度/空间相关诊断)。

存 .npz: pred=[nx,ny,nz,3](高斯), gt=[nx,ny,nz,3](高斯)。
各方法环境不同：potential/nlfff_opt/cnf 用默认 env；rtmag 用 _rtmag_env。

用法：
    PYTHONPATH=. python -m benchmark.save_pred --cube /data1/yiwen/td_test/td_twist_0.7.npz \
        --method nlfff_opt --backend gpu --opt_iter 10000 --out pred_td_nlfff_opt.npz
"""

from __future__ import annotations

import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cube", required=True, help="gt npz(含 b 归一化 + scale)")
    p.add_argument("--method", required=True,
                   choices=["potential", "nlfff_opt", "cnf", "rtmag", "nf2"])
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", help="cnf ckpt")
    p.add_argument("--rtmag_model", help="rtmag 权重")
    p.add_argument("--backend", default="cpu", help="nlfff_opt: cpu/gpu")
    p.add_argument("--opt_iter", type=int, default=10000)
    p.add_argument("--nf2_iter", type=int, default=100000)
    p.add_argument("--refine_steps", type=int, default=0, help="cnf test-time 精修步数")
    p.add_argument("--refine_mode", default="ff", choices=["ff", "mhs"])
    p.add_argument("--refine_lr", type=float, default=1e-4)
    p.add_argument("--w_ff", type=float, default=0.1)
    p.add_argument("--w_mhs", type=float, default=0.1)
    p.add_argument("--eval", action="store_true", help="跑完打印 compute_metrics")
    p.add_argument("--mhs", action="store_true", help="nf2: 用 magnetostatic 模式")
    a = p.parse_args()

    d = np.load(a.cube)
    gt = (d["b"] * float(d["scale"])).astype(np.float32)
    bnd = gt[:, :, 0, :]
    nz = gt.shape[2]

    if a.method == "potential":
        from benchmark.runners.potential import PotentialFieldRunner
        r = PotentialFieldRunner()
    elif a.method == "nlfff_opt":
        from benchmark.runners.nlfff_opt import NLFFFOptRunner
        r = NLFFFOptRunner(iterations=a.opt_iter, backend=a.backend)
    elif a.method == "cnf":
        from benchmark.runners.cnf import CNFRunner
        r = CNFRunner(ckpt_path=a.ckpt, refine_steps=a.refine_steps,
                      refine_mode=a.refine_mode, refine_lr=a.refine_lr,
                      w_ff=a.w_ff, w_mhs=a.w_mhs)
    elif a.method == "rtmag":
        from benchmark.runners.rtmag import RTMagRunner
        r = RTMagRunner(model_path=a.rtmag_model)
    elif a.method == "nf2":
        from benchmark.runners.nf2 import NF2Runner
        r = NF2Runner(epochs=1, iterations=a.nf2_iter, mhs=a.mhs)

    pred = r.run(bnd, nz)[0]
    pb = pred.b.astype(np.float32)
    # 高度对齐(如 rtmag 256 -> 64)
    if pb.shape[2] != nz and pb.shape[2] % nz == 0:
        from astropy.nddata import block_reduce
        f = pb.shape[2] // nz
        pb = block_reduce(pb[:, :, :nz * f, :], (1, 1, f, 1), np.mean)
    pb = pb[:, :, :nz]
    np.savez(a.out, pred=pb.astype(np.float32), gt=gt)
    print(f"saved {a.out}  pred{pb.shape} gt{gt.shape}", flush=True)

    if a.eval:
        from benchmark.field import MagneticField
        from benchmark.metrics import compute_metrics
        m = compute_metrics(MagneticField(b=pb.astype(np.float32)), MagneticField(b=gt))
        print("metrics: C_vec %.3f C_cs %.3f CW_sin %.3f l2 %.3f"
              % (m.get("C_vec", float("nan")), m.get("C_cs", float("nan")),
                 m["CW_sin"], m.get("l2_err", float("nan"))), flush=True)


if __name__ == "__main__":
    main()
