#!/usr/bin/env python3
"""Diffusion v2: 针对"体内塌空"的三个对症改动。

诊断(§5.7.7 诊断):生成场体内塌成 ~0(gen-std 0.08 vs gt 1.32),边界靠 replacement 白送。
改动:
  (a) v-prediction —— epsilon-prediction 在弱信号体内塌均值;v-pred 各噪声级均衡。
  (b) 位置感知条件 —— cond 加高度坐标 channel(z/nz),让模型知道距边界多远、外推方向。
  (c) 去 replacement —— 采样不固定 z0,强制模型学 z0→体内映射(不靠白送)。
复用 UNet3D/slog/c_vec(in_ch=7: noisy3 + 边界tile3 + zcoord1)。

训练: python -m benchmark.diffusion3d_v2 --mode train --data <dir> --steps 20000 --out diff_v2.pt
评估: python -m benchmark.diffusion3d_v2 --mode eval --ckpt diff_v2.pt --eval_cubes <td>,<ll>
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.training_utils import EMAModel

from benchmark.diffusion3d import UNet3D, c_vec, slog


def _zcoord(nx, ny, nz):
    """高度坐标 channel [1,nx,ny,nz]，值 = z/nz ∈ [0,1)。"""
    z = np.arange(nz, dtype=np.float32) / nz
    return np.broadcast_to(z[None, None, None, :], (1, nx, ny, nz)).copy()


class CubeDSPos(Dataset):
    """cond = 边界z0 tile[3] + 高度坐标[1] = [4ch]。"""

    def __init__(self, data_dir):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        b = slog(np.load(self.files[i])["b"].astype(np.float32))  # [nx,ny,nz,3]
        b = np.transpose(b, (3, 0, 1, 2))  # [3,nx,ny,nz]
        nx, ny, nz = b.shape[1:]
        tile = np.repeat(b[:, :, :, :1], nz, axis=3)  # 边界tile [3,nx,ny,nz]
        cond = np.concatenate([tile, _zcoord(nx, ny, nz)], axis=0)  # [4,nx,ny,nz]
        return torch.from_numpy(b), torch.from_numpy(cond)


def train(args):
    dev = "cuda"
    ds = CubeDSPos(args.data)
    print(f"训练样本: {len(ds)}  bs={args.bs}  v-pred+位置感知+去replace", flush=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=0, drop_last=True)
    model = UNet3D(in_ch=7).to(dev)  # 3 noisy + 4 cond(tile3+zcoord1)
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                          prediction_type="v_prediction")
    ema = EMAModel(model.parameters(), decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step = 0
    while step < args.steps:
        for b, cond in dl:
            b, cond = b.to(dev), cond.to(dev)
            noise = torch.randn_like(b)
            t = torch.randint(0, 1000, (b.shape[0],), device=dev)
            noisy = sched.add_noise(b, noise, t)
            target = sched.get_velocity(b, noise, t)  # v-prediction 目标
            keep = (torch.rand(b.shape[0], device=dev) >= args.p_uncond).float().view(-1, 1, 1, 1, 1)
            pred = model(torch.cat([noisy, cond * keep], 1), t)
            loss = F.mse_loss(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            ema.step(model.parameters())
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{args.steps} loss {loss.item():.4e}", flush=True)
            if step % 5000 == 0:
                ema.store(model.parameters()); ema.copy_to(model.parameters())
                torch.save({"model": model.state_dict()}, args.out); ema.restore(model.parameters())
            if step >= args.steps:
                break
    ema.store(model.parameters()); ema.copy_to(model.parameters())
    torch.save({"model": model.state_dict()}, args.out)
    print(f"saved {args.out} (EMA)", flush=True)


@torch.no_grad()
def evaluate(args):
    dev = "cuda"
    model = UNet3D(in_ch=7).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"])
    model.eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                          prediction_type="v_prediction")
    sched.set_timesteps(args.ddim_steps)
    for cube in args.eval_cubes.split(","):
        d = np.load(cube)
        b = slog(d["b"].astype(np.float32))
        nx, ny, nz, _ = b.shape
        gt = np.transpose(b, (3, 0, 1, 2))
        tile = torch.from_numpy(np.repeat(np.transpose(b, (3, 0, 1, 2))[:, :, :, :1], nz, axis=3)).to(dev)[None]
        bnd = torch.from_numpy(gt[:, :, :, 0]).to(dev)[None]  # z0 真值边界(replacement用)
        zc = torch.from_numpy(_zcoord(nx, ny, nz)).to(dev)[None]
        cond = torch.cat([tile, zc], 1)  # [1,4,...]
        zero_cond = torch.cat([torch.zeros_like(tile), zc], 1)  # 无条件分支仍保留坐标
        samples = []
        for _ in range(args.n_samples):
            x = torch.randn(1, 3, nx, ny, nz, device=dev)
            for t in sched.timesteps:
                tb = t.repeat(1).to(dev)
                pc = model(torch.cat([x, cond], 1), tb)
                pu = model(torch.cat([x, zero_cond], 1), tb)
                pred = pu + args.guidance * (pc - pu)
                x = sched.step(pred, t, x).prev_sample
                if args.replace:
                    x[:, :, :, :, 0] = bnd  # z0 锚定(隔离去-replace的影响)
            samples.append(x[0].cpu().numpy())
        S = np.stack(samples); mean = S.mean(0)
        cv = c_vec(mean, gt); cvs = [c_vec(s, gt) for s in S]
        name = cube.split("/")[-1].replace(".npz", "")
        print(f"[{name}] C_vec(mean)={cv:.3f}  C_vec(samp)={np.mean(cvs):.3f}±{np.std(cvs):.3f}  "
              f"生成std={float(S[0].std()):.3f}(gt={float(gt.std()):.3f})", flush=True)
        zs = [0, nz // 4, nz // 2, 3 * nz // 4, nz - 1]
        print("   逐层 gen/gt/cv: " + " | ".join(
            f"z{z}:{S[0,:,:,:,z].std():.2f}/{gt[:,:,:,z].std():.2f}/{c_vec(mean[:,:,:,z],gt[:,:,:,z]):.2f}"
            for z in zs), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "eval"])
    p.add_argument("--data", default="")
    p.add_argument("--out", default="diff_v2.pt")
    p.add_argument("--ckpt", default="diff_v2.pt")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--p_uncond", type=float, default=0.1)
    p.add_argument("--eval_cubes", default="")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--ddim_steps", type=int, default=250)
    p.add_argument("--replace", action="store_true", help="采样期 z0 边界 replacement 锚定")
    a = p.parse_args()
    train(a) if a.mode == "train" else evaluate(a)


if __name__ == "__main__":
    main()
