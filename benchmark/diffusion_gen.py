#!/usr/bin/env python3
"""无条件 3D diffusion 生成日冕磁场数据(数据增广用,非外推)。

目标与 §5.7.8 不同:不是 B₀→3D 外推(拟合单一真值),而是学 p(B_3D) 采样**多样**样本扩充训练集。
后验多样性从缺点变优点。两个无散方案(--target):
  target=b: 生成 B,采样后 Helmholtz 投影去散度(mag_vecpot.solenoidal_project)。
  target=a: 训练数据 B→A(b_to_vecpot),生成 A,采样后 B=∇×A 天然严格无散。
数据: ISEE(真实,下采样到 res³) + 合成 flux-rope(TD/LL)混合。复用 UNet3D + diffusers v-pred + EMA。

训练: python -m benchmark.diffusion_gen --mode train --target a --isee <dir> --synth <dir> --out gen.pt
采样: python -m benchmark.diffusion_gen --mode sample --ckpt gen.pt --n 64 --out_dir <dir>
体检: python -m benchmark.diffusion_gen --mode check --gen_dir <dir> --real_isee <dir>
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.training_utils import EMAModel

from benchmark.diffusion3d import UNet3D, slog, islog
from benchmark.mag_vecpot import (b_from_vecpot, b_to_vecpot, rel_div,
                                  solenoidal_project)


def _load_b(path, res):
    """读 B 并(若需要)下采样到 res³。返回 [res,res,res,3]。"""
    b = np.load(path)["b"].astype(np.float32)
    nx = b.shape[0]
    if nx != res:
        f = nx // res
        b = b.reshape(res, f, b.shape[1], b.shape[2], 3).mean(1)  # x 方向均值池化
    if b.shape[1] != res:  # y/z 一般已是 res
        pass
    return b


class MagDS(Dataset):
    """ISEE + 合成混合,统一 res³。target='a' 时存矢势 A。
    归一化: per-target 全局标准化(x/norm 使 std~1,DDPM 要求);norm 存 ckpt 供采样还原。"""

    def __init__(self, isee_dir, synth_dir, target, res=64, norm=None):
        self.files = []
        if isee_dir:
            self.files += sorted(glob.glob(os.path.join(isee_dir, "*.npz")))
        if synth_dir:
            self.files += sorted(glob.glob(os.path.join(synth_dir, "*.npz")))
        self.target, self.res = target, res
        if norm is None:                              # 预扫描估计全局 std
            sub = self.files[:: max(1, len(self.files) // 40)]
            vals = [float((b_to_vecpot(_load_b(f, res)) if target == "a" else _load_b(f, res)).std())
                    for f in sub]
            norm = float(np.mean(vals)) + 1e-8
        self.norm = norm

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        b = _load_b(self.files[i], self.res)
        x = b_to_vecpot(b) if self.target == "a" else b
        x = (x / self.norm).astype(np.float32)        # 标准化到 std~1
        return torch.from_numpy(np.transpose(x, (3, 0, 1, 2)))


def train(args):
    dev = "cuda"
    ds = MagDS(args.isee, args.synth, args.target, args.res)
    print(f"训练样本: {len(ds)}  target={args.target}(无散方案{'A:生成A' if args.target=='a' else 'B:生成B+投影'})  res={args.res}  norm={ds.norm:.4f}", flush=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=0, drop_last=True)
    model = UNet3D(in_ch=3).to(dev)                  # 无条件:输入只有 noisy
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="v_prediction")
    ema = EMAModel(model.parameters(), decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step = 0
    while step < args.steps:
        for x in dl:
            x = x.to(dev)
            noise = torch.randn_like(x)
            t = torch.randint(0, 1000, (x.shape[0],), device=dev)
            noisy = sched.add_noise(x, noise, t)
            target = sched.get_velocity(x, noise, t)
            pred = model(noisy, t)
            loss = F.mse_loss(pred, target)
            opt.zero_grad(); loss.backward(); opt.step(); ema.step(model.parameters())
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{args.steps} loss {loss.item():.4e}", flush=True)
            if step >= args.steps:
                break
    ema.copy_to(model.parameters())
    torch.save({"model": model.state_dict(), "target": args.target, "res": args.res, "norm": ds.norm}, args.out)
    print(f"saved {args.out} (EMA)", flush=True)


@torch.no_grad()
def sample(args):
    dev = "cuda"
    ck = torch.load(args.ckpt, map_location=dev)
    target, res, norm = ck["target"], ck["res"], ck.get("norm", 1.0)
    model = UNet3D(in_ch=3).to(dev); model.load_state_dict(ck["model"]); model.eval()
    # 抗平滑: DDIM(η=0 确定性,易向均值收缩) vs DDIM(η>0) vs DDPM(ancestral,最多随机)
    if args.sampler == "ddpm":
        sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="v_prediction")
    else:
        sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="v_prediction")
    sched.set_timesteps(args.ddim_steps)
    os.makedirs(args.out_dir, exist_ok=True)
    for n in range(args.n):
        x = torch.randn(1, 3, res, res, res, device=dev)
        for t in sched.timesteps:
            pred = model(x, t.repeat(1).to(dev))
            kw = {"eta": args.eta} if args.sampler == "ddim" else {}
            x = sched.step(pred, t, x, **kw).prev_sample
        gen = np.transpose(x[0].cpu().numpy(), (1, 2, 3, 0)) * norm  # 反标准化 [res,res,res,3]
        if target == "a":
            b = b_from_vecpot(gen)                   # 方案A: B=∇×A 严格无散
        else:
            b = solenoidal_project(gen)              # 方案B: 投影去散度
        np.savez(os.path.join(args.out_dir, f"gen_{n:04d}.npz"), b=b.astype(np.float32), scale=1.0)
        if (n + 1) % 16 == 0:
            print(f"sampled {n+1}/{args.n}  rel_div={rel_div(b):.4f} std={b.std():.3f}", flush=True)
    print(f"saved {args.n} samples -> {args.out_dir}", flush=True)


def _energy_spectrum(b):
    """各向同性能量谱(对比生成 vs 真实的尺度分布)。"""
    bf = np.fft.fftn(b, axes=(0, 1, 2))
    e = (np.abs(bf) ** 2).sum(-1)
    nx = b.shape[0]
    kx, ky, kz = np.meshgrid(*[np.fft.fftfreq(nx) * nx] * 3, indexing="ij")
    kr = np.sqrt(kx**2 + ky**2 + kz**2).astype(int)
    spec = np.bincount(kr.ravel(), e.ravel()) / (np.bincount(kr.ravel()) + 1e-9)
    return spec[:nx // 2]


@torch.no_grad()
def check(args):
    from rtmag.utils.eval import metrics_j

    def stats(files, tag):
        rds, cws, stds, specs = [], [], [], []
        for f in files:
            b = np.load(f)["b"].astype(np.float32)
            if b.shape[0] != 64:
                b = _load_b(f, 64)
            rds.append(rel_div(b)); stds.append(float(b.std()))
            try:
                cw, _, _ = metrics_j(b); cws.append(float(cw))
            except Exception:
                pass
            specs.append(_energy_spectrum(b))
        spec = np.mean(specs, 0)
        print(f"[{tag}] n={len(files)}  rel_div={np.mean(rds):.4f}  CW_sin={np.mean(cws):.3f}  "
              f"std={np.mean(stds):.3f}  能谱(低/中/高频)={spec[1]:.1e}/{spec[len(spec)//4]:.1e}/{spec[len(spec)//2]:.1e}", flush=True)

    gen = sorted(glob.glob(os.path.join(args.gen_dir, "*.npz")))
    stats(gen, "生成")
    if args.real_isee:
        real = sorted(glob.glob(os.path.join(args.real_isee, "*.npz")))[:len(gen) or 50]
        stats(real, "真实ISEE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "sample", "check"])
    p.add_argument("--target", default="a", choices=["a", "b"])
    p.add_argument("--isee", default=""); p.add_argument("--synth", default="")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--steps", type=int, default=15000); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", default="gen.pt"); p.add_argument("--ckpt", default="gen.pt")
    p.add_argument("--n", type=int, default=64); p.add_argument("--ddim_steps", type=int, default=100)
    p.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--eta", type=float, default=0.0, help="DDIM 随机性(0=确定/1=DDPM级)")
    p.add_argument("--out_dir", default="gen_samples"); p.add_argument("--gen_dir", default="")
    p.add_argument("--real_isee", default="")
    a = p.parse_args()
    {"train": train, "sample": sample, "check": check}[a.mode](a)


if __name__ == "__main__":
    main()
