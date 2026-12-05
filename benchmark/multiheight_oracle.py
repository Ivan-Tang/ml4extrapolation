#!/usr/bin/env python3
"""多高度 oracle 实验：验证"补垂直观测信息能否突破 z=0 边界欠定的 C_vec 天花板"。

从头训练一个纯坐标神经场(SIREN，不用预训练，避免分布先验污染 oracle 结论)，给定若干
"监督高度层"(真值的 z 切片) + MHS 物理(|∇×(J×B)|²) + 无散约束，拟合整个 cube。
扫描监督层配置 → 看整 cube C_vec 随"加入的垂直信息"如何变化。

若加绳体层(电流峰)后 C_vec 大幅突破 ~0.4 → 钉死"欠定=缺垂直信息"，并定量"加哪层最有效"。
对接 Jarolim et al. 2024 multi-height，但在可控 ground-truth 上做。

用法：
    python -m benchmark.multiheight_oracle --cube /data1/yiwen/td_test/td_twist_0.7.npz \
        --sup 0 --iters 6000 --out oracle_S0.json
    # 监督层用逗号分隔的 z 索引；--rand_frac 0.05 改为随机体素监督(信息论上界对照)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn


class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, w0=30.0, is_first=False):
        super().__init__()
        self.w0 = w0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            b = 1.0 / in_f if is_first else (6.0 / in_f) ** 0.5 / w0
            self.linear.weight.uniform_(-b, b)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class SIREN(nn.Module):
    """坐标 -> B 的 SIREN（3 -> hidden*L -> 3）。w0 越低越平滑（抑制无监督区发散）。"""

    def __init__(self, dim=256, n_layers=5, w0=30.0):
        super().__init__()
        layers = [SineLayer(3, dim, w0=w0, is_first=True)]
        for _ in range(n_layers - 1):
            layers.append(SineLayer(dim, dim, w0=w0))
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(dim, 3)

    def forward(self, x):
        return self.head(self.body(x))


def _curl(b, coords):
    """∇×B，b:[N,3], coords:[N,3]（需 requires_grad）。返回 [N,3]。"""
    def grad(comp):
        return torch.autograd.grad(b[:, comp].sum(), coords, create_graph=True)[0]
    db0, db1, db2 = grad(0), grad(1), grad(2)
    cx = db2[:, 1] - db1[:, 2]
    cy = db0[:, 2] - db2[:, 0]
    cz = db1[:, 0] - db0[:, 1]
    return torch.stack([cx, cy, cz], -1), (db0, db1, db2)


def c_vec(P, G):
    num = (P * G).sum()
    den = torch.sqrt((P * P).sum() * (G * G).sum()) + 1e-12
    return float(num / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--sup", default="0", help="监督 z 索引，逗号分隔，如 0,8,16")
    ap.add_argument("--rand_frac", type=float, default=0.0,
                    help=">0 则改为随机体素监督(信息论上界对照)，值=体素比例")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=5)
    ap.add_argument("--w0", type=float, default=30.0, help="SIREN 频率；低=平滑抑制发散")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w_mhs", type=float, default=1e-3)
    ap.add_argument("--w_div", type=float, default=1e-1)
    ap.add_argument("--n_phys", type=int, default=4000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.cube)
    gt = (d["b"] * float(d["scale"])).astype(np.float32)
    nx, ny, nz, _ = gt.shape
    bn = float(np.abs(gt).max())
    gt_n = gt / bn  # 归一化

    # 监督点集：默认若干完整高度层；rand_frac>0 改为随机体素
    gx, gy, gz = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny),
                             np.linspace(0, 1, nz), indexing="ij")
    coords_all = np.stack([gx, gy, gz], -1).astype(np.float32)

    if a.rand_frac > 0:
        rng = np.random.default_rng(0)
        mask = rng.random((nx, ny, nz)) < a.rand_frac
        # 始终含 z=0 整层
        mask[:, :, 0] = True
        sup_coords = coords_all[mask]
        sup_vals = gt_n[mask]
        sup_desc = f"rand{a.rand_frac}+z0"
    else:
        zs = [int(z) for z in a.sup.split(",")]
        sup_coords = np.concatenate([coords_all[:, :, z].reshape(-1, 3) for z in zs])
        sup_vals = np.concatenate([gt_n[:, :, z].reshape(-1, 3) for z in zs])
        sup_desc = "z=" + ",".join(map(str, zs))

    sc = torch.from_numpy(sup_coords).to(dev)
    sv = torch.from_numpy(sup_vals).to(dev)

    torch.manual_seed(0)
    net = SIREN(a.dim, a.n_layers, w0=a.w0).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    net.train()
    for it in range(a.iters):
        # 数据项：监督层/体素
        idx = torch.randint(0, sc.shape[0], (min(8000, sc.shape[0]),), device=dev)
        pb = net(sc[idx])
        data = ((pb - sv[idx]) ** 2).mean()
        # 物理项：随机内点 MHS + div
        pc = torch.rand(a.n_phys, 3, device=dev, requires_grad=True)
        b = net(pc)
        j, (db0, db1, db2) = _curl(b, pc)
        div = (db0[:, 0] + db1[:, 1] + db2[:, 2])
        jxb = torch.cross(j, b, dim=-1)
        # MHS: |∇×(J×B)|²/|B|²
        cjxb, _ = _curl(jxb, pc)
        mhs = ((cjxb ** 2).sum(-1) / ((b ** 2).sum(-1) + 1e-6)).mean()
        loss = data + a.w_mhs * mhs + a.w_div * (div ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0:
            print(f"  it{it} loss={loss.item():.4e} data={data.item():.4e}", flush=True)

    # 评估整 cube
    net.eval()
    ca = torch.from_numpy(coords_all.reshape(-1, 3)).to(dev)
    with torch.no_grad():
        pred = torch.cat([net(ca[i:i + 65536]) for i in range(0, ca.shape[0], 65536)])
    pred = pred.reshape(nx, ny, nz, 3) * bn
    G = torch.from_numpy(gt)
    P = pred.cpu()
    cv = c_vec(P, G)
    # 逐高度 C_vec
    cvz = [c_vec(P[:, :, z], G[:, :, z]) for z in range(nz)]
    l2 = float(torch.sqrt(((P - G) ** 2).sum()) / (torch.sqrt((G ** 2).sum()) + 1e-12))
    res = {"cube": a.cube, "sup": sup_desc, "iters": a.iters,
           "C_vec": cv, "l2": l2, "C_vec_z": cvz}
    print(f"[{sup_desc}] C_vec={cv:.3f} l2={l2:.3f}", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
