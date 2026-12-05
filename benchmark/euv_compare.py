#!/usr/bin/env python3
"""L3 真实数据验证：外推磁力线 vs AIA EUV 冕环（逐方法物理置信度对比）。

流程：SHARP 边界 -> 各方法外推 3D 场 -> 追踪磁力线 -> 投影到 (lon,lat) 平面
-> 叠加在重投影到 SHARP CEA 网格的 AIA EUV 图上。磁力线若贴合 EUV 亮环，说明物理可信。

用法（服务器，数据本地；ML 方法需相应环境变量）：
    PYTHONPATH=. python -u -m benchmark.euv_compare \
        --sharp_dir /data1/.../HARP377_2011.02.15 --time 20110215_010000 \
        --methods potential,nlfff_opt --bin 4 --nz 80 --out euv_cmp.png
"""

from __future__ import annotations

import argparse
import glob
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import ImageNormalize, AsinhStretch
from sunpy.map import Map

from benchmark.data import find_sharp_files, load_sharp_boundary
from benchmark.visualize import trace_field_lines


def _build_runner(name, b_norm):
    """真实数据用：ML 算子按真实量级 b_norm 归一化；cnf_refine 带自监督物理精修。"""
    from benchmark.runners import (CNFRunner, LFFFRunner, NLFFFOptRunner,
                                   PotentialFieldRunner, RTMagRunner)
    if name == "potential": return PotentialFieldRunner()
    if name == "lfff": return LFFFRunner()
    if name == "nlfff_opt": return NLFFFOptRunner(iterations=300)
    if name == "rtmag": return RTMagRunner(b_norm=b_norm)
    if name == "cnf": return CNFRunner(b_norm=b_norm, refine_steps=0)
    if name == "cnf_refine": return CNFRunner(b_norm=b_norm, refine_steps=3000)
    raise ValueError(name)


def loop_alignment(lines, euv, bin_factor, sigma=4.0):
    """磁力线 vs EUV 冕环的加权平均错位角(度)。越小越贴合。

    用结构张量估 EUV 局部冕环方向(梯度方向+90°)，与磁力线投影切向比;
    按 EUV 亮度×相干度加权(只在有亮环、结构清晰处计分)。
    """
    from scipy.ndimage import gaussian_filter, sobel
    I = np.nan_to_num(euv.astype(float))
    Is = gaussian_filter(I, 1.0)
    Iy, Ix = sobel(Is, axis=0), sobel(Is, axis=1)
    Jxx = gaussian_filter(Ix * Ix, sigma)
    Jxy = gaussian_filter(Ix * Iy, sigma)
    Jyy = gaussian_filter(Iy * Iy, sigma)
    tmp = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2)
    lam1, lam2 = 0.5 * (Jxx + Jyy + tmp), 0.5 * (Jxx + Jyy - tmp)
    coh = (lam1 - lam2) / (lam1 + lam2 + 1e-8)
    theta_loop = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2  # 冕环走向
    H, W = I.shape
    Inorm = I / (np.percentile(I, 99) + 1e-8)

    num, den = 0.0, 0.0
    for ln in lines:
        col, row = ln[:, 1] * bin_factor, ln[:, 0] * bin_factor
        for k in range(len(ln) - 1):
            dc, dr = col[k + 1] - col[k], row[k + 1] - row[k]
            if dc == 0 and dr == 0:
                continue
            ci, ri = int(round(col[k])), int(round(row[k]))
            if not (0 <= ri < H and 0 <= ci < W):
                continue
            d = np.arctan2(dr, dc) - theta_loop[ri, ci]
            mis = abs(np.arctan2(np.sin(d), np.cos(d)))
            mis = min(mis, np.pi - mis)  # 无向 -> [0, 90°]
            w = Inorm[ri, ci] * coh[ri, ci]
            num += np.degrees(mis) * w
            den += w
    return num / (den + 1e-8)


def _seeds(bz2d, n_side=10, frac=0.12):
    """在强 |Bz| 附近撒种子（沿极性反转线两侧）。bz2d:[nx,ny]。"""
    nx, ny = bz2d.shape
    thr = np.percentile(np.abs(bz2d), 100 * (1 - frac))
    ys, xs = np.where(np.abs(bz2d) >= thr)
    if len(xs) == 0:
        return []
    idx = np.linspace(0, len(xs) - 1, min(n_side * n_side, len(xs))).astype(int)
    return [[float(ys[i]), float(xs[i]), 0.5] for i in idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sharp_dir", required=True)
    p.add_argument("--time", required=True, help="文件名时刻串，如 20110215_010000")
    p.add_argument("--aia", default=None, help="AIA fits；默认取 sharp_dir/aia/*.fits")
    p.add_argument("--methods", default="potential,nlfff_opt")
    p.add_argument("--bin", type=int, default=4)
    p.add_argument("--nz", type=int, default=80)
    p.add_argument("--out", default="euv_compare.png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--ncols", type=int, default=2)
    p.add_argument("--score_csv", default=None, help="错位角累积 CSV（多 AR 汇总）")
    p.add_argument("--preprocess", action="store_true", help="Wiegelmann 边界预处理(L2)")
    args = p.parse_args()

    sdir = Path(args.sharp_dir)
    mag = Map(sorted(glob.glob(str(sdir / "*Br.fits")))[0])
    aia_path = args.aia or sorted(glob.glob(str(sdir / "aia" / "*.fits")))[0]
    euv = Map(aia_path).reproject_to(mag.wcs).data  # [H,W] 对齐 CEA 网格

    boundary = load_sharp_boundary(find_sharp_files(str(sdir), args.time), bin=args.bin)
    if args.preprocess:
        from benchmark.methods.preprocess import preprocess_boundary
        print("Wiegelmann 预处理边界 ...", flush=True)
        boundary = preprocess_boundary(boundary, verbose=True)
    nx, ny = boundary.shape[:2]
    b_norm = float(np.abs(boundary).max())  # 真实量级，供 ML 算子归一化
    print(f"边界 {nx}×{ny}（bin={args.bin}），EUV {euv.shape}，nz={args.nz}，b_norm={b_norm:.0f}G", flush=True)
    seeds = _seeds(boundary[:, :, 2])
    norm = ImageNormalize(vmin=0, stretch=AsinhStretch(0.01))

    methods = args.methods.split(",")
    panels = ["EUV"] + methods
    ncols = args.ncols
    nrows = int(np.ceil(len(panels) / ncols))
    aspect = euv.shape[0] / euv.shape[1]
    fig, axs = plt.subplots(nrows, ncols, figsize=(7 * ncols, 7 * aspect * nrows))
    axs = np.atleast_1d(axs).ravel()

    def show_euv(ax):
        ax.imshow(euv, origin="lower", cmap="sdoaia171", norm=norm)
        ax.contour(mag.data, origin="lower", colors=["cyan", "red"],
                   levels=[-800, 800], linewidths=0.6, alpha=0.8)

    show_euv(axs[0]); axs[0].set_title("AIA 171 + Bz contours", fontsize=13)
    scores = {}
    for ax, name in zip(axs[1:], methods):
        show_euv(ax)
        try:
            pred, t = _build_runner(name, b_norm).run(boundary, args.nz)
            lines = trace_field_lines(pred.b, seeds, step=0.5, max_steps=1500)
            for ln in lines:
                ax.plot(ln[:, 1] * args.bin, ln[:, 0] * args.bin,
                        color="#7CFC00", lw=0.45, alpha=0.6)
            align = loop_alignment(lines, euv, args.bin)
            scores[name] = align
            ax.set_title(f"{name}  ({t:.0f}s)  align={align:.1f}°", fontsize=13)
            print(f"  {name}: {len(lines)} 线 ({t:.0f}s) 错位角={align:.2f}°", flush=True)
        except Exception as e:
            ax.set_title(f"{name} failed", fontsize=12)
            print(f"  {name} 失败: {e}", flush=True)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axs[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Field lines vs AIA 171 EUV loops — {sdir.name}", fontsize=15)
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi)
    print(f"已保存: {args.out}", flush=True)

    if args.score_csv and scores:
        import pandas as pd
        rows = [{"AR": sdir.name, "method": m, "align_deg": v} for m, v in scores.items()]
        prev = pd.read_csv(args.score_csv).to_dict("records") if Path(args.score_csv).exists() else []
        # 去重（同 AR+method 覆盖）
        keep = [r for r in prev if (r["AR"], r["method"]) not in {(sdir.name, m) for m in scores}]
        pd.DataFrame(keep + rows).to_csv(args.score_csv, index=False)
        print(f"错位角已写入 {args.score_csv}", flush=True)


if __name__ == "__main__":
    main()
