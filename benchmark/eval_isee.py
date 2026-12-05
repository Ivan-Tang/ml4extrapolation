#!/usr/bin/env python3
"""留出 ISEE AR 上评估 CNF²：真实数据训练 vs 合成 OOD vs 基线。

核心命题：用真实 AR（ISEE）训练的 CNF² 应显著优于在合成（LowLou）上训练、
直接迁移到真实数据的版本（分布外 OOD）。各方法均与 ISEE NLFFF 伪真值比对。

尺度处理：ISEE cube 已逐 AR 归一化（.npz 含 'b'∈~[-1,1] 与 'scale'）。
- cnf_isee（b_norm=1，训练于归一化场）：喂归一化边界，与归一化 gt 比。
- 其余（potential / cnf_synth / rtmag，按原始 G 尺度）：喂 gt*scale 的原始边界，与原始 gt 比。
指标 C_vec/C_cs/CW_sin/l2 均尺度无关 -> 可横比。

用法（服务器，GPU）：
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python -u -m benchmark.eval_isee \
        --heldout /data1/yiwen/isee_heldout --cnf_isee cnf_isee.pt \
        --cnf_synth cnf_full.pt --out eval_isee.csv
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.field import MagneticField
from benchmark.metrics import compute_metrics
from benchmark.runners.cnf import CNFRunner
from benchmark.runners.potential import PotentialFieldRunner


def _eval_one(npz_path, cnf_isee, cnf_synth, rtmag_model, refine_steps):
    d = np.load(npz_path)
    gt_norm = d["b"].astype(np.float32)        # 归一化 [nx,ny,nz,3]
    scale = float(d["scale"])
    gt_raw = gt_norm * scale
    nz = gt_norm.shape[2]
    gt_n = MagneticField(b=gt_norm)
    gt_r = MagneticField(b=gt_raw)
    bnd_norm = gt_norm[:, :, 0, :]
    bnd_raw = gt_raw[:, :, 0, :]
    ar = Path(npz_path).stem
    rows = []

    def add(method, runner, boundary, gt):
        try:
            pred, t = runner.run(boundary, nz)
            pb = pred.b
            # 模型原生高度层数多于伪真值（如 RTMAG-ISEE 256 层 vs bin4 64 层）-> z 向降采样对齐
            if pb.shape[2] > gt.b.shape[2] and pb.shape[2] % gt.b.shape[2] == 0:
                from astropy.nddata import block_reduce
                f = pb.shape[2] // gt.b.shape[2]
                pb = block_reduce(pb[:, :, :gt.b.shape[2] * f, :], (1, 1, f, 1), np.mean)
            nzc = min(pb.shape[2], gt.b.shape[2])
            m = compute_metrics(MagneticField(b=pb[:, :, :nzc]),
                                MagneticField(b=gt.b[:, :, :nzc]), free_energy=False)
            m.update(method=method, time_s=round(t, 2), AR=ar)
            rows.append(m)
            print(f"  {ar} {method:18s} C_vec {m.get('C_vec', float('nan')):.3f} "
                  f"CW_sin {m['CW_sin']:.3f} l2 {m.get('l2_err', float('nan')):.3f} ({t:.1f}s)", flush=True)
        except Exception as e:
            print(f"  {ar} {method:18s} 失败: {e}", flush=True)

    add("potential", PotentialFieldRunner(), bnd_raw, gt_r)
    if cnf_synth and Path(cnf_synth).exists():
        add("cnf_synth_ood", CNFRunner(ckpt_path=cnf_synth, b_norm=200.0), bnd_raw, gt_r)
    add("cnf_isee", CNFRunner(ckpt_path=cnf_isee), bnd_norm, gt_n)
    add("cnf_isee_refine", CNFRunner(ckpt_path=cnf_isee, refine_steps=refine_steps), bnd_norm, gt_n)
    if rtmag_model and Path(rtmag_model).exists():
        from benchmark.runners.rtmag import RTMagRunner
        add("rtmag_isee", RTMagRunner(model_path=rtmag_model), bnd_raw, gt_r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heldout", default="/data1/yiwen/isee_heldout")
    p.add_argument("--cnf_isee", required=True)
    p.add_argument("--cnf_synth", default="")
    p.add_argument("--rtmag_model", default="")
    p.add_argument("--refine_steps", type=int, default=2000)
    p.add_argument("--out", default="eval_isee.csv")
    args = p.parse_args()

    files = sorted(glob.glob(str(Path(args.heldout) / "*.npz")))
    if not files:
        raise FileNotFoundError(f"留出目录无 .npz: {args.heldout}")
    print(f"留出 AR: {[Path(f).stem for f in files]}", flush=True)

    all_rows = []
    for f in files:
        all_rows += _eval_one(f, args.cnf_isee, args.cnf_synth, args.rtmag_model, args.refine_steps)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)
    cols = [c for c in ["method", "C_vec", "C_cs", "CW_sin", "l2_err"] if c in df.columns]
    print("\n=== 留出 AR 均值（按方法）===", flush=True)
    print(df.groupby("method")[[c for c in cols if c != "method"]].mean().to_string(), flush=True)
    print(f"\n-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
