#!/usr/bin/env python3
"""在真实 SHARP 数据上跑各方法（无 3D ground truth -> 仅自洽指标 CW_sin / L_f / L_d）。

SHARP 为 HMI CEA 观测的底边界，外推方法据此重建三维场。因无真值，只能评估
自洽性（无力度、散度），不能算 C_vec/自由磁能误差。

用法（服务器）：
    PYTHONPATH=. python -u -m benchmark.run_sharp \
        --data /data1/yiwen/NF2/202104190000-202104200000-12816/ \
        --time 20210419_000000 --bin 4 --nz 64 --methods potential,nlfff_opt
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from benchmark.data import find_sharp_files, list_sharp_times, load_sharp_boundary
from benchmark.metrics import compute_metrics
from benchmark.runners import REGISTRY


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="SHARP FITS 目录")
    p.add_argument("--time", default=None, help="单个时刻串，如 20210419_000000")
    p.add_argument("--n_times", type=int, default=1, help="从序列等间隔取 N 个时刻（--time 未指定时）")
    p.add_argument("--bin", type=int, default=4, help="块平均降采样因子")
    p.add_argument("--nz", type=int, default=64, help="外推高度层数")
    p.add_argument("--target", type=int, default=0, help=">0 时把边界缩放到 target×target（供 ML 算子）")
    p.add_argument("--methods", default="potential,nlfff_opt")
    p.add_argument("--out", default="sharp_results.csv")
    args = p.parse_args()

    if args.time:
        times = [args.time]
    else:
        all_times = list_sharp_times(args.data)
        idx = np.linspace(0, len(all_times) - 1, args.n_times).round().astype(int)
        times = [all_times[i] for i in sorted(set(idx))]
    target = (args.target, args.target) if args.target > 0 else None
    print(f"SHARP 时刻 {len(times)} 个: {times}", flush=True)

    rows = []
    for time_str in times:
        boundary = load_sharp_boundary(find_sharp_files(args.data, time_str), bin=args.bin, target=target)
        nx, ny = boundary.shape[:2]
        print(f"[{time_str}] 边界 {nx}×{ny} |B|max={abs(boundary).max():.0f}G nz={args.nz}", flush=True)
        for name in args.methods.split(","):
            try:
                pred, t = REGISTRY[name]().run(boundary, args.nz)
                m = compute_metrics(pred, gt=None)  # gt=None -> 仅自洽指标
                m["time_s"] = t
            except Exception as e:
                print(f"  !! {name} 失败: {e}", flush=True)
                continue
            m.update({"sample": time_str, "method": name})
            rows.append(m)
            pd.DataFrame(rows).to_csv(args.out, index=False)  # 增量写
            print(f"  {name}: CW_sin={m.get('CW_sin', float('nan')):.4f} "
                  f"L_d={m.get('L_d', float('nan')):.4e} t={t:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    cols = ["sample", "method"] + [c for c in df.columns if c not in ("sample", "method")]
    print("\n=== SHARP 自洽指标 ===")
    print(df[cols].to_string(index=False))
    print(f"已保存: {args.out}")


if __name__ == "__main__":
    main()
