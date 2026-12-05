#!/usr/bin/env python3
"""Benchmark driver：数据 -> 各方法 runner -> 指标 -> 结果表格。

用法：
    # 本地用即时生成的解析场验证骨架（无需服务器数据）
    python -m benchmark.run_benchmark --analytic

    # 真实 Low & Lou 测试集
    python -m benchmark.run_benchmark --data /data1/yiwen/rtmag/test_lowlou/

    # 仅跑指定方法（逗号分隔，默认全部已注册方法）
    python -m benchmark.run_benchmark --analytic --methods potential
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benchmark.data import (load_lowlou_npz, load_lowlou_testset,
                            make_analytic_field)
from benchmark.metrics import compute_metrics
from benchmark.runners import REGISTRY


def evaluate_one(field, runner) -> dict:
    """对单个 ground truth 样本跑一个方法并计算指标。"""
    nz = field.nz
    pred, elapsed = runner.run(field.bottom_boundary, nz)
    # runner 输出与 gt 网格一致，沿用 gt 的物理间距用于磁能积分
    pred.dx, pred.dy, pred.dz = field.dx, field.dy, field.dz
    metrics = compute_metrics(pred, gt=field)
    metrics["time_s"] = elapsed
    return metrics


def main():
    parser = argparse.ArgumentParser(description="NLFFF 外推 benchmark")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--analytic", action="store_true", help="即时生成解析场验证")
    src.add_argument("--data", type=str, help="Low & Lou 数据目录或单个 .npz 文件")
    parser.add_argument("--methods", type=str, default=None,
                        help="逗号分隔的方法名，默认全部已注册方法")
    parser.add_argument("--out", type=str, default="benchmark_results.csv",
                        help="结果 csv 输出路径")
    parser.add_argument("--limit", type=int, default=None, help="最多评估的样本数")
    args = parser.parse_args()

    # 1. 加载数据
    if args.analytic:
        fields = [make_analytic_field()]
    else:
        p = Path(args.data)
        fields = [load_lowlou_npz(p)] if p.is_file() else load_lowlou_testset(p)
    if args.limit:
        fields = fields[: args.limit]
    print(f"加载 {len(fields)} 个样本")

    # 2. 选择方法
    names = args.methods.split(",") if args.methods else list(REGISTRY)
    runners = {n: REGISTRY[n]() for n in names}
    print(f"评估方法: {list(runners)}")

    # 3. 逐样本逐方法评估（单个方法失败不影响其余方法）
    rows = []
    for field in fields:
        sample = field.meta.get("name", "sample")
        for name, runner in runners.items():
            print(f"[{sample}] {name} ...")
            try:
                metrics = evaluate_one(field, runner)
            except Exception as e:
                print(f"  !! {name} 失败，跳过: {e}")
                continue
            metrics.update({"sample": sample, "method": name})
            rows.append(metrics)

    if not rows:
        print("没有成功的评估结果。")
        return

    # 4. 汇总
    df = pd.DataFrame(rows)
    cols = ["sample", "method"] + [c for c in df.columns if c not in ("sample", "method")]
    df = df[cols]
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\n=== 结果 ===")
    print(df.to_string(index=False))
    df.to_csv(args.out, index=False)
    print(f"\n已保存: {args.out}")


if __name__ == "__main__":
    main()
