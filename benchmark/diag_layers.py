#!/usr/bin/env python3
"""TD 诊断:逐高度误差曲线 + 误差 vs 局部非 force-free 度的空间相关。

读 save_pred.py 存的 pred_*.npz(各含 pred+gt)。回答:
  - 误差是否锁在中低层强电流绳体?(逐高度 C_vec(z)/l2(z))
  - 误差大的体素是否就是 J×B 大(非 force-free)的体素?(Pearson 相关)
若 force-free 方法的 err 与 CW_sin 强正相关 → 坐实 force-free 假设是瓶颈。

用法:
    python -m benchmark.diag_layers --preds pred_td_*.npz --out diag_td
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np


def _curl(b):
    Bx, By, Bz = b[..., 0], b[..., 1], b[..., 2]
    Jx = np.gradient(Bz, axis=1) - np.gradient(By, axis=2)
    Jy = np.gradient(Bx, axis=2) - np.gradient(Bz, axis=0)
    Jz = np.gradient(By, axis=0) - np.gradient(Bx, axis=1)
    return np.stack([Jx, Jy, Jz], -1)


def _layer_cvec(p, g):
    nz = p.shape[2]
    out = np.empty(nz)
    for z in range(nz):
        a, b = p[:, :, z, :], g[:, :, z, :]
        out[z] = (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12)
    return out


def _layer_l2(p, g):
    nz = p.shape[2]
    out = np.empty(nz)
    for z in range(nz):
        dd = p[:, :, z, :] - g[:, :, z, :]
        out[z] = np.sqrt((dd * dd).sum()) / (np.sqrt((g[:, :, z, :] ** 2).sum()) + 1e-12)
    return out


def _name(f):
    return os.path.basename(f).replace("pred_", "").replace(".npz", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--out", default="diag_td")
    a = ap.parse_args()

    gt = np.load(a.preds[0])["gt"].astype(np.float64)
    J = _curl(gt)
    Jmag = np.linalg.norm(J, axis=-1)
    Bmag = np.linalg.norm(gt, axis=-1)
    sin = np.linalg.norm(np.cross(J, gt), axis=-1) / (Jmag * Bmag + 1e-9)

    names = [_name(f) for f in a.preds]
    cvec = {}
    l2 = {}
    for f, nm in zip(a.preds, names):
        p = np.load(f)["pred"].astype(np.float64)
        cvec[nm] = _layer_cvec(p, gt)
        l2[nm] = _layer_l2(p, gt)

    nz = gt.shape[2]
    print("=== 逐高度 C_vec(z) (越高越好) ===")
    print("z   " + "".join(n[:9].rjust(10) for n in names))
    for z in range(0, nz, 6):
        print("%-4d" % z + "".join("%10.3f" % cvec[n][z] for n in names))

    print("\n=== 误差(|pred-gt|)与局部量的空间相关(Pearson, 全体素) ===")
    print("(corr(err,CW_sin)>0 表示误差锁在非 force-free 区 → force-free 假设是瓶颈)")
    for f, nm in zip(a.preds, names):
        p = np.load(f)["pred"].astype(np.float64)
        err = np.linalg.norm(p - gt, axis=-1).ravel()
        c_cw = np.corrcoef(err, sin.ravel())[0, 1]
        c_j = np.corrcoef(err, Jmag.ravel())[0, 1]
        # 电流加权的层平均误差重心(误差主要在哪层)
        we = np.linalg.norm(p - gt, axis=-1)
        zc = (np.arange(nz) * we.sum((0, 1))).sum() / (we.sum() + 1e-9)
        print("%-12s corr(err,CW_sin)=%+.3f  corr(err,|J|)=%+.3f  误差重心层 z=%.1f"
              % (nm, c_cw, c_j, zc))

    with open(a.out + "_layers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["z"] + [f"cvec_{n}" for n in names] + [f"l2_{n}" for n in names]
                   + ["gt_CWsin", "gt_Jmag", "gt_Bmag"])
        for z in range(nz):
            w.writerow([z] + ["%.4f" % cvec[n][z] for n in names]
                       + ["%.4f" % l2[n][z] for n in names]
                       + ["%.4f" % (Jmag[:, :, z] * sin[:, :, z]).sum()
                          .__truediv__(Jmag[:, :, z].sum() + 1e-9),
                          "%.4f" % Jmag[:, :, z].mean(),
                          "%.4f" % Bmag[:, :, z].mean()])
    print(f"\n-> {a.out}_layers.csv", flush=True)


if __name__ == "__main__":
    main()
