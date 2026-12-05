#!/usr/bin/env python3
"""汇总 run_sweep 的结果：按方法统计 mean±std，输出 markdown 表 + 关键指标柱状图。

可在扫描进行中随时运行（吃部分结果）。

用法：
    python -m benchmark.summarize --csv sweep_results.csv --outdir figs/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 方法展示顺序（仅展示 CSV 中出现的）
METHOD_ORDER = ["potential", "lfff", "nlfff_opt", "nf2", "rtmag", "pf2nlfff", "cnf", "cnf_refine"]
# 关键指标及方向（True=越大越好）
KEY_METRICS = [
    ("C_vec", True), ("C_cs", True), ("E_n'", True),
    ("l2_err", False), ("CW_sin", False), ("free_energy_rel_err", False),
    ("time_s", False),
]
# 作图用的 4 个核心指标
PLOT_METRICS = [("C_vec", True), ("l2_err", False),
                ("CW_sin", False), ("free_energy_rel_err", False)]


def _ordered_methods(df):
    present = list(df["method"].unique())
    ordered = [m for m in METHOD_ORDER if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="sweep_results.csv")
    parser.add_argument("--outdir", default="figs")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    methods = _ordered_methods(df)
    n_samples = df["sample"].nunique()
    print(f"读入 {len(df)} 条，方法 {methods}，样本 {n_samples} 个")

    # 1. mean±std 汇总
    metric_cols = [m for m, _ in KEY_METRICS if m in df.columns]
    g = df.groupby("method")
    mean, std, cnt = g[metric_cols].mean(), g[metric_cols].std(), g["sample"].count()

    summary = pd.DataFrame(index=methods)
    summary["n"] = [cnt.get(m, 0) for m in methods]
    for col in metric_cols:
        summary[col] = [f"{mean.loc[m, col]:.4f}±{std.loc[m, col]:.4f}"
                        if m in mean.index else "-" for m in methods]
    summary.to_csv(outdir / "summary_table.csv")

    # markdown 表
    lines = ["# 扫描结果汇总（mean±std）", "",
             f"样本数: {n_samples}（留出测试集网格）", ""]
    arrow = {True: "↑", False: "↓"}
    header = "| 方法 | n | " + " | ".join(
        f"{m}{arrow[d]}" for m, d in KEY_METRICS if m in metric_cols) + " |"
    lines += [header, "|" + "---|" * (len(metric_cols) + 2)]
    for m in methods:
        cells = [m, str(summary.loc[m, "n"])] + [summary.loc[m, c] for c in metric_cols]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    (outdir / "summary_table.md").write_text(md)
    print(md)

    # 2. 关键指标柱状图（均值 + std 误差棒）
    plot_metrics = [(m, d) for m, d in PLOT_METRICS if m in df.columns]
    fig, axs = plt.subplots(1, len(plot_metrics), figsize=(4.2 * len(plot_metrics), 4.2))
    if len(plot_metrics) == 1:
        axs = [axs]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(methods)))
    for ax, (col, higher_better) in zip(axs, plot_metrics):
        means = [mean.loc[m, col] if m in mean.index else np.nan for m in methods]
        stds = [np.nan_to_num(std.loc[m, col]) if m in std.index else 0 for m in methods]
        ax.bar(range(len(methods)), means, yerr=stds, capsize=4, color=colors)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{col} ({'higher better' if higher_better else 'lower better'})", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"NLFFF benchmark - held-out test set (n={n_samples})", fontsize=12)
    fig.tight_layout()
    fig.savefig(outdir / "sweep_summary.png", dpi=130)
    print(f"已保存: {outdir/'summary_table.md'}, {outdir/'sweep_summary.png'}")


if __name__ == "__main__":
    main()
