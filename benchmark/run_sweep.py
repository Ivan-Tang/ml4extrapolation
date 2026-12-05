#!/usr/bin/env python3
"""测试集大扫描：对一组样本跑多个方法，增量写 CSV、可断点续跑。

为长任务设计（NF2 逐样本训练 ~20min）：每完成一个 (sample, method) 立即写盘，
重跑时自动跳过 CSV 里已有的组合。

用法（服务器）：
    RTMAG_MODEL_PATH=.../best_model.pt PF2NLFFF_ROOT=.../PF2nlfff \
    PYTHONPATH=_rtmag_env:. python -u -m benchmark.run_sweep \
        --data /data1/yiwen/rtmag/test_lowlou_grid/ --out sweep_results.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from benchmark.data import load_lowlou_npz
from benchmark.metrics import compute_metrics
from benchmark.runners import (CNFRunner, LFFFRunner, NF2Runner, NLFFFOptRunner,
                               PF2nlfffRunner, PotentialFieldRunner, RTMagRunner)

# 各方法在扫描中使用的参数（NF2/PF2nlfff 用已验证的训练量）
ALL_METHODS = ["potential", "lfff", "nlfff_opt", "rtmag", "pf2nlfff", "cnf", "cnf_refine", "nf2"]


def build_runner(name):
    if name == "potential":
        return PotentialFieldRunner()
    if name == "lfff":
        return LFFFRunner(potlin=1)
    if name == "nlfff_opt":
        return NLFFFOptRunner(iterations=200)
    if name == "rtmag":
        return RTMagRunner()
    if name == "pf2nlfff":
        return PF2nlfffRunner(variant="nn", nn_epoch=1000, pf_max_memory=4)
    if name == "cnf":
        return CNFRunner()  # 权重经 CNF_CKPT 环境变量指定（无精修）
    if name == "cnf_refine":
        return CNFRunner(refine_steps=3000)  # 算子初值 + 测试时物理精修
    if name == "nf2":
        return NF2Runner(epochs=1, iterations=20000, validation_interval=10000)
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description="测试集大扫描（增量、可续跑）")
    parser.add_argument("--data", required=True, help="测试样本目录（含 .npz）")
    parser.add_argument("--out", default="sweep_results.csv")
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    args = parser.parse_args()

    files = sorted(Path(args.data).glob("*.npz"))
    methods = args.methods.split(",")
    print(f"样本 {len(files)} 个，方法 {methods}")

    # 断点续跑：读已有 CSV，跳过已完成的 (sample, method)
    done = set()
    rows = []
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        rows = prev.to_dict("records")
        done = {(r["sample"], r["method"]) for r in rows}
        print(f"已有 {len(done)} 条结果，将跳过")

    def flush():
        df = pd.DataFrame(rows)
        cols = ["sample", "method"] + [c for c in df.columns if c not in ("sample", "method")]
        df[cols].to_csv(args.out, index=False)

    # 方法优先遍历：先把快方法跑完全部样本（NF2 最慢放最后），部分结果更早可用
    for name in methods:
        runner = None
        for f in files:
            gt = load_lowlou_npz(f)
            sample = gt.meta.get("name", f.stem)
            if (sample, name) in done:
                print(f"[skip] {name} / {sample}")
                continue
            print(f"[run ] {name} / {sample} ...", flush=True)
            try:
                if runner is None:
                    runner = build_runner(name)
                pred, t = runner.run(gt.bottom_boundary, gt.nz)
                pred.dx, pred.dy, pred.dz = gt.dx, gt.dy, gt.dz
                m = compute_metrics(pred, gt)
                m["time_s"] = t
            except Exception as e:
                print(f"  !! 失败: {e}", flush=True)
                continue
            m.update({"sample": sample, "method": name})
            rows.append(m)
            flush()  # 每条立即写盘
            print(f"  ok C_vec={m.get('C_vec', float('nan')):.4f} "
                  f"l2_err={m.get('l2_err', float('nan')):.4f} t={t:.0f}s", flush=True)

    print(f"\n完成，结果见 {args.out}")
    flush()


if __name__ == "__main__":
    main()
