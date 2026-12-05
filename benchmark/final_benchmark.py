#!/usr/bin/env python3
"""最终 benchmark：ISEE exc_noaa 留出集上，所有方法的 apple-to-apple 横向对比。

实验 1 设计：沿用官方 RTMAG 的 exc_noaa 划分（151 非 exc_noaa 训练 / 60 exc_noaa 测试）。
在 exc_noaa 测试 AR 上比较三类训练范式 × 各自模型：
  - pretrained（需训练集，对齐 151）：cnf（我们）、rtmag（官方）
  - per-AR（无训练集，逐 AR 现场优化）：nf2、pf2nlfff、nlfff_opt
  - training-free：potential、lfff
所有方法在相同测试 AR 上比最终场质量；逐 AR/免训练类不涉及训练集划分。

尺度：ISEE cube 逐 AR 归一化（.npz 的 'b'∈~[-1,1] 与 'scale'）。
  - 归一化模型（cnf，b_norm=1）：喂归一化边界，与归一化 gt 比；
  - 其余（原始 G 尺度）：喂 gt*scale 的原始边界，与原始 gt 比。
  指标 C_vec/C_cs/CW_sin/l2 尺度无关 -> 可横比。RTMAG 原生 256 层自动 z 向降采样对齐。

用法（服务器，GPU；逐 AR 类很慢，按需 --methods 选）：
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=_rtmag_env:. python -u -m benchmark.final_benchmark \
        --test_dir /data1/yiwen/isee_heldout --methods potential,cnf,rtmag \
        --cnf_ckpt cnf_isee_final_best.pt \
        --rtmag_model /home/.../rtmag/examples/pretrained/isee/best_model.pt \
        --out final_benchmark.csv
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.field import MagneticField
from benchmark.metrics import compute_metrics


# 方法谱：paradigm(范式) / scale(喂哪种尺度边界) / make(runner 工厂)
def _method_specs(args):
    from benchmark.runners.cnf import CNFRunner
    from benchmark.runners.potential import PotentialFieldRunner
    specs = {
        "potential": dict(paradigm="training-free", scale="raw",
                          make=lambda: PotentialFieldRunner()),
        "cnf": dict(paradigm="pretrained", scale="norm",
                    make=lambda: CNFRunner(ckpt_path=args.cnf_ckpt)),
    }
    if args.rtmag_model:
        from benchmark.runners.rtmag import RTMagRunner
        specs["rtmag"] = dict(paradigm="pretrained", scale="raw",
                              make=lambda: RTMagRunner(model_path=args.rtmag_model))
    # 逐 AR 类（很慢，无训练集）
    from benchmark.runners.nf2 import NF2Runner
    from benchmark.runners.nlfff_opt import NLFFFOptRunner
    from benchmark.runners.pf2nlfff import PF2nlfffRunner
    specs["nf2"] = dict(paradigm="per-AR", scale="raw",
                        make=lambda: NF2Runner(epochs=1, iterations=args.nf2_iter))
    specs["pf2nlfff"] = dict(paradigm="per-AR", scale="raw",
                             make=lambda: PF2nlfffRunner(variant="nn", nn_epoch=args.pf_epoch))
    specs["nlfff_opt"] = dict(paradigm="per-AR", scale="raw",
                              make=lambda: NLFFFOptRunner(iterations=args.opt_iter,
                                                          backend=args.opt_backend))
    from benchmark.runners.lfff import LFFFRunner
    specs["lfff"] = dict(paradigm="training-free", scale="raw", make=lambda: LFFFRunner())
    return specs


def _z_align(pb, nz_gt):
    """模型原生层数多于伪真值（如 RTMAG 256 vs bin4 64）-> z 向降采样对齐。"""
    if pb.shape[2] > nz_gt and pb.shape[2] % nz_gt == 0:
        from astropy.nddata import block_reduce
        f = pb.shape[2] // nz_gt
        pb = block_reduce(pb[:, :, :nz_gt * f, :], (1, 1, f, 1), np.mean)
    return pb[:, :, :nz_gt]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir", default="/data1/yiwen/isee_heldout", help="exc_noaa 测试 cube 目录")
    p.add_argument("--methods", default="potential,cnf,rtmag", help="逗号分隔；逐 AR 类很慢")
    p.add_argument("--cnf_ckpt", default="cnf_isee_final_best.pt")
    p.add_argument("--rtmag_model", default="")
    p.add_argument("--nf2_iter", type=int, default=10000)
    p.add_argument("--pf_epoch", type=int, default=2000)
    p.add_argument("--opt_iter", type=int, default=10000)
    p.add_argument("--opt_backend", choices=["cpu", "gpu"], default="cpu",
                   help="nlfff_opt 后端：cpu(numpy)/gpu(cupy，element-wise 数十倍加速)")
    p.add_argument("--free_energy", action="store_true", help="算自由磁能误差（慢）")
    p.add_argument("--ars", default="", help="只评估这些 AR（逗号分隔 stem）；空=全部（慢方法多卡并行用）")
    p.add_argument("--out", default="final_benchmark.csv")
    args = p.parse_args()

    specs = _method_specs(args)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in specs:
            raise ValueError(f"未知方法 {m}；可选 {list(specs)}")

    files = sorted(glob.glob(str(Path(args.test_dir) / "*.npz")))
    if args.ars:
        keep = set(args.ars.split(","))
        files = [f for f in files if Path(f).stem in keep]
    if not files:
        raise FileNotFoundError(f"测试目录无 .npz: {args.test_dir}")
    print(f"测试 AR（exc_noaa）: {[Path(f).stem for f in files]}", flush=True)
    print(f"方法: {methods}", flush=True)

    rows = []
    for f in files:
        ar = Path(f).stem
        d = np.load(f)
        gt_norm = d["b"].astype(np.float32)
        scale = float(d["scale"])
        gt_raw = gt_norm * scale
        nz = gt_norm.shape[2]
        for m in methods:
            spec = specs[m]
            gt = MagneticField(b=(gt_norm if spec["scale"] == "norm" else gt_raw))
            boundary = gt.b[:, :, 0, :]
            try:
                runner = spec["make"]()
                pred, t = runner.run(boundary, nz)
                pb = _z_align(pred.b, nz)
                mm = compute_metrics(MagneticField(b=pb),
                                     MagneticField(b=gt.b[:, :, :pb.shape[2]]),
                                     free_energy=args.free_energy)
                mm.update(method=m, paradigm=spec["paradigm"], AR=ar, time_s=round(t, 2))
                rows.append(mm)
                print(f"  {ar} {m:10s}[{spec['paradigm']:13s}] "
                      f"C_vec {mm.get('C_vec', float('nan')):.3f} C_cs {mm.get('C_cs', float('nan')):.3f} "
                      f"CW_sin {mm['CW_sin']:.3f} l2 {mm.get('l2_err', float('nan')):.3f} ({t:.0f}s)", flush=True)
            except Exception as e:
                print(f"  {ar} {m:10s} 失败: {repr(e)[:120]}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    # 汇总：按方法 mean±std（跨 test AR）
    metric_cols = [c for c in ["C_vec", "C_cs", "CW_sin", "l2_err", "free_energy_rel_err", "time_s"]
                   if c in df.columns]
    print("\n=== 最终 benchmark（exc_noaa 留出，mean±std 跨 AR）===", flush=True)
    g = df.groupby(["paradigm", "method"])
    summary = g[metric_cols].agg(["mean", "std"])
    for (para, meth), sub in df.groupby(["paradigm", "method"]):
        line = f"{para:13s} {meth:10s}"
        for c in metric_cols:
            line += f"  {c} {sub[c].mean():.3f}±{sub[c].std():.3f}"
        print(line, flush=True)
    print(f"\n-> {args.out}  (n_AR={df['AR'].nunique()})", flush=True)


if __name__ == "__main__":
    main()
