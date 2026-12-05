#!/usr/bin/env python3
"""三维磁场可视化：B 分量切面 + 磁力线，ground truth 与各方法并排对比。

对单个样本，运行指定方法得到 cube，产出两张图：
  1. slices: 水平 |B| 切片（中高度）+ 垂直 |B| 切面（x-z 平面），逐方法对比
  2. fieldlines: 从底边界种子点用 RK4 追踪的三维磁力线，逐方法对比

用法：
    # 快方法本地即可（rtmag/nf2/pf2nlfff 需相应环境，见 README）
    python -m benchmark.visualize --sample /data1/yiwen/rtmag/test_lowlou/case1.npz \
        --methods potential,lfff,nlfff_opt --outdir figs/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

from benchmark.data import load_lowlou_npz
from benchmark.field import MagneticField
from benchmark.runners import REGISTRY


def _bmag(b):
    return np.linalg.norm(b, axis=-1)


def trace_field_lines(b, seeds, step=0.5, max_steps=2000):
    """RK4 追踪磁力线（双向）。b:[nx,ny,nz,3]（索引坐标）；seeds:[N,3]。返回线段列表。"""
    nx, ny, nz = b.shape[:3]
    comps = [np.ascontiguousarray(b[..., i]) for i in range(3)]

    def Bhat(p):  # 单位 B 向量（trilinear 插值）
        coord = np.array([[p[0]], [p[1]], [p[2]]])
        v = np.array([map_coordinates(c, coord, order=1, mode="nearest")[0] for c in comps])
        n = np.linalg.norm(v)
        return v / n if n > 1e-8 else None

    lines = []
    for s in seeds:
        for direction in (1.0, -1.0):
            p = np.array(s, dtype=float)
            pts = [p.copy()]
            for _ in range(max_steps):
                k1 = Bhat(p)
                if k1 is None:
                    break
                k1 *= direction
                k2 = Bhat(p + 0.5 * step * k1)
                if k2 is None:
                    break
                k2 *= direction
                k3 = Bhat(p + 0.5 * step * k2)
                if k3 is None:
                    break
                k3 *= direction
                k4 = Bhat(p + step * k3)
                if k4 is None:
                    break
                k4 *= direction
                p = p + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
                if not (0 <= p[0] < nx - 1 and 0 <= p[1] < ny - 1 and 0 <= p[2] < nz - 1):
                    break
                pts.append(p.copy())
            if len(pts) > 2:
                lines.append(np.array(pts))
    return lines


def _seeds_from_boundary(b, n=12):
    """在底面强 |Bz| 处取种子点。"""
    bz = np.abs(b[:, :, 0, 2])
    nx, ny = bz.shape
    xs = np.linspace(nx * 0.2, nx * 0.8, int(np.sqrt(n))).astype(int)
    ys = np.linspace(ny * 0.2, ny * 0.8, int(np.sqrt(n))).astype(int)
    seeds = [[x, y, 0.5] for x in xs for y in ys]
    return seeds


def plot_slices(fields: dict, outpath):
    names = list(fields)
    nz = fields[names[0]].nz
    z_h = nz // 4  # 中低高度，方法差异明显
    y_mid = fields[names[0]].shape[1] // 2

    gt_b = fields[names[0]].b
    vmax_h = np.percentile(_bmag(gt_b[:, :, z_h]), 99)
    vmax_v = np.percentile(_bmag(gt_b[:, y_mid, :]), 99)

    fig, axs = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6))
    if len(names) == 1:
        axs = axs.reshape(2, 1)
    for j, name in enumerate(names):
        b = fields[name].b
        axs[0, j].imshow(_bmag(b[:, :, z_h]).T, origin="lower", cmap="magma",
                         vmin=0, vmax=vmax_h)
        axs[0, j].set_title(name, fontsize=10)
        axs[1, j].imshow(_bmag(b[:, y_mid, :]).T, origin="lower", cmap="magma",
                         vmin=0, vmax=vmax_v, aspect="auto")
        for ax in (axs[0, j], axs[1, j]):
            ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_ylabel(f"|B| @ z={z_h}", fontsize=9)
    axs[1, 0].set_ylabel("|B| x-z slice", fontsize=9)
    fig.suptitle("B magnitude slices (leftmost = ground truth)", fontsize=12)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    print(f"已保存: {outpath}")


def plot_field_lines(fields: dict, outpath):
    names = list(fields)
    seeds = _seeds_from_boundary(fields[names[0]].b, n=16)
    fig = plt.figure(figsize=(4.0 * len(names), 4.2))
    for j, name in enumerate(names):
        ax = fig.add_subplot(1, len(names), j + 1, projection="3d")
        b = fields[name].b
        lines = trace_field_lines(b, seeds)
        for ln in lines:
            ax.plot(ln[:, 0], ln[:, 1], ln[:, 2], lw=0.6, color="tab:blue", alpha=0.7)
        bz = b[:, :, 0, 2]
        nx, ny = bz.shape
        xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        ax.contourf(xx, yy, bz, zdir="z", offset=0, cmap="gray",
                    levels=10, alpha=0.5)
        ax.set_title(name, fontsize=10)
        ax.set_zlim(0, b.shape[2])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("Magnetic field lines (leftmost = ground truth)", fontsize=12)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    print(f"已保存: {outpath}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True, help="测试样本 .npz")
    parser.add_argument("--methods", default="potential,lfff,nlfff_opt")
    parser.add_argument("--outdir", default="figs")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    gt = load_lowlou_npz(args.sample)
    print(f"样本 {gt.meta.get('name')} shape={gt.shape}")

    fields = {"ground_truth": gt}
    for name in args.methods.split(","):
        print(f"运行 {name} ...", flush=True)
        runner = REGISTRY[name]() if args.device is None else REGISTRY[name](device=args.device)
        pred, t = runner.run(gt.bottom_boundary, gt.nz)
        fields[name] = pred
        print(f"  {name} 完成 ({t:.0f}s)")

    plot_slices(fields, outdir / "slices_compare.png")
    plot_field_lines(fields, outdir / "fieldlines_compare.png")


if __name__ == "__main__":
    main()
