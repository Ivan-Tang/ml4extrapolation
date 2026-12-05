#!/usr/bin/env python3
"""速度-精度 Pareto + 干净计时（apple-to-apple）。

在独占 GPU 上：对可调方法（nf2/nlfff_opt/cnf_refine）扫迭代数，记录 (wall_time, 指标)；
对其余方法干净单测（纯推理方法 warmup + 多次取中位）。同一样本、同一硬件、统一协议。

输出 pareto.csv（method,setting,time_s,C_vec,CW_sin,l2_err,free_energy_rel_err）+ pareto.png。

用法（服务器，独占 GPU；需各方法环境变量，同 run_sweep）：
    CUDA_VISIBLE_DEVICES=3 CNF_CKPT=cnf_full.pt RTMAG_MODEL_PATH=... PF2NLFFF_ROOT=... \
    PYTHONPATH=_rtmag_env:. WANDB_MODE=offline python -u -m benchmark.pareto \
        --sample /data1/yiwen/rtmag/test_lowlou/case1.npz --out pareto.csv
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from benchmark.data import load_lowlou_npz
from benchmark.metrics import compute_metrics
from benchmark.runners import (CNFRunner, LFFFRunner, NF2Runner, NLFFFOptRunner,
                               PF2nlfffRunner, PotentialFieldRunner, RTMagRunner)


def _make(method, setting):
    if method == "potential": return PotentialFieldRunner()
    if method == "lfff": return LFFFRunner()
    if method == "rtmag": return RTMagRunner()
    if method == "pf2nlfff": return PF2nlfffRunner(variant="nn", nn_epoch=1000, pf_max_memory=4)
    if method == "cnf": return CNFRunner(refine_steps=0)
    if method == "nlfff_opt": return NLFFFOptRunner(iterations=setting)
    if method == "cnf_refine": return CNFRunner(refine_steps=setting)
    if method == "nf2": return NF2Runner(epochs=1, iterations=setting, validation_interval=setting)
    raise ValueError(method)


# (method, settings, 是否纯推理需 warmup+多测)
SPEC = [
    ("potential", [None], False),
    ("lfff", [None], False),
    ("rtmag", [None], True),
    ("cnf", [None], True),
    ("nlfff_opt", [50, 100, 200, 400, 800], False),
    ("cnf_refine", [100, 300, 500, 1000, 2000, 3000, 5000], False),
    ("nf2", [2000, 5000, 10000, 20000], False),
    ("pf2nlfff", [None], False),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", required=True)
    p.add_argument("--out", default="pareto.csv")
    p.add_argument("--methods", default=None, help="逗号分隔，默认全部")
    p.add_argument("--repeat_fast", type=int, default=5, help="纯推理方法重复次数取中位")
    args = p.parse_args()

    gt = load_lowlou_npz(args.sample)
    sel = args.methods.split(",") if args.methods else None
    rows = []
    for method, settings, is_inf in SPEC:
        if sel and method not in sel:
            continue
        runner = None
        for s in settings:
            try:
                r = _make(method, s)
                if is_inf:
                    r.run(gt.bottom_boundary, gt.nz)  # warmup（丢弃）
                    ts, pred = [], None
                    for _ in range(args.repeat_fast):
                        pred, t = r.run(gt.bottom_boundary, gt.nz)
                        ts.append(t)
                    t = statistics.median(ts)
                else:
                    pred, t = r.run(gt.bottom_boundary, gt.nz)
                m = compute_metrics(pred, gt)
                row = {"method": method, "setting": s, "time_s": t,
                       "C_vec": m["C_vec"], "CW_sin": m["CW_sin"],
                       "l2_err": m["l2_err"], "free_energy_rel_err": m["free_energy_rel_err"]}
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.out, index=False)  # 增量
                print(f"{method:10s} set={str(s):6s} t={t:7.1f}s C_vec={m['C_vec']:.4f} "
                      f"CW_sin={m['CW_sin']:.4f}", flush=True)
            except Exception as e:
                print(f"{method} set={s} 失败: {e}", flush=True)

    _plot(args.out)


def _plot(csv):
    df = pd.read_csv(csv)
    tunable = ["nlfff_opt", "cnf_refine", "nf2"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (metric, better) in zip(axs, [("C_vec", "higher"), ("CW_sin", "lower")]):
        # 可调方法画曲线
        for m in tunable:
            d = df[df.method == m].sort_values("time_s")
            if len(d):
                ax.plot(d.time_s, d[metric], "o-", label=m, markersize=5)
        # 固定方法画散点
        for m in df.method.unique():
            if m in tunable:
                continue
            d = df[df.method == m]
            ax.scatter(d.time_s, d[metric], marker="*", s=120, label=m, zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("per-sample wall time [s] (log)")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} ({better} better) vs time")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Speed-accuracy Pareto (held-out sample, dedicated GPU)")
    fig.tight_layout()
    out = Path(csv).with_suffix(".png")
    fig.savefig(out, dpi=130)
    print(f"已保存图: {out}", flush=True)


if __name__ == "__main__":
    main()
