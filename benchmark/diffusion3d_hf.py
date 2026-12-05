#!/usr/bin/env python3
"""3D 条件 diffusion —— 用 diffusers 成熟 scheduler + EMA(替代手写采样器)。

手写 DDPM 三次采样不收敛(生成噪声级)。改用 diffusers 验证过的 DDPMScheduler(训练)+
DDIMScheduler(50步确定性采样)+ EMAModel,配复用的 UNet3D。保留 signed-log 归一化(SNR)+
边界 tile 条件 + CFG + 边界 replacement。

训练(4卡): torchrun --nproc_per_node=4 benchmark/diffusion3d_hf.py --mode train \
    --data /data1/yiwen/diff_data --steps 20000 --bs 8 --out diff_hf.pt
评估: python benchmark/diffusion3d_hf.py --mode eval --ckpt diff_hf.pt \
    --eval_cubes <td>,<ll> --n_samples 8 --guidance 3 --ddim_steps 50
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.training_utils import EMAModel

from benchmark.diffusion3d import CubeDS, UNet3D, c_vec, slog  # 复用组件


def train(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    ds = CubeDS(args.data)
    if rank == 0:
        print(f"训练样本: {len(ds)}  world={world}  bs/gpu={args.bs}", flush=True)
    samp = DistributedSampler(ds) if ddp else None
    dl = DataLoader(ds, batch_size=args.bs, shuffle=(samp is None), sampler=samp,
                    num_workers=0, drop_last=True)  # 0=不spawn worker(避免持ssh channel卡detach)
    model = UNet3D().to(dev)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    core = model.module if ddp else model
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    ema = EMAModel(core.parameters(), decay=0.999) if rank == 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    step = 0
    while step < args.steps:
        if samp:
            samp.set_epoch(step)
        for b, cond in dl:
            b, cond = b.to(dev), cond.to(dev)
            noise = torch.randn_like(b)
            t = torch.randint(0, 1000, (b.shape[0],), device=dev)
            noisy = sched.add_noise(b, noise, t)
            # CFG: 随机置零条件
            keep = (torch.rand(b.shape[0], device=dev) >= args.p_uncond).float().view(-1, 1, 1, 1, 1)
            pred = model(torch.cat([noisy, cond * keep], 1), t)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(); loss.backward(); opt.step()
            if rank == 0:
                ema.step(core.parameters())
            step += 1
            if rank == 0 and step % 200 == 0:
                print(f"step {step}/{args.steps} loss {loss.item():.4e}", flush=True)
            if rank == 0 and step % 5000 == 0:
                _save(ema, core, args.out)
            if step >= args.steps:
                break
    if rank == 0:
        _save(ema, core, args.out)
        print(f"saved {args.out} (EMA)", flush=True)
    if ddp:
        dist.destroy_process_group()


def _save(ema, core, path):
    ema.store(core.parameters())
    ema.copy_to(core.parameters())
    torch.save({"model": core.state_dict()}, path)
    ema.restore(core.parameters())


@torch.no_grad()
def evaluate(args):
    dev = "cuda"
    model = UNet3D().to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"])
    model.eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    sched.set_timesteps(args.ddim_steps)
    for cube in args.eval_cubes.split(","):
        d = np.load(cube)
        b = slog(d["b"].astype(np.float32))
        nx, ny, nz, _ = b.shape
        gt = np.transpose(b, (3, 0, 1, 2))
        bnd = torch.from_numpy(gt[:, :, :, 0]).to(dev)[None]
        cond = bnd[:, :, :, :, None].repeat(1, 1, 1, 1, nz)
        zero_cond = torch.zeros_like(cond)
        samples = []
        for _ in range(args.n_samples):
            x = torch.randn(1, 3, nx, ny, nz, device=dev)
            for t in sched.timesteps:
                tb = t.repeat(1).to(dev)
                pc = model(torch.cat([x, cond], 1), tb)
                pu = model(torch.cat([x, zero_cond], 1), tb)
                pred = pu + args.guidance * (pc - pu)
                x = sched.step(pred, t, x).prev_sample
                x[:, :, :, :, 0] = bnd  # 边界 replacement
            samples.append(x[0].cpu().numpy())
        S = np.stack(samples)
        mean = S.mean(0)
        cv = c_vec(mean, gt)
        cvs = [c_vec(s, gt) for s in S]
        name = cube.split("/")[-1].replace(".npz", "")
        print(f"[{name}] C_vec(mean)={cv:.3f}  C_vec(samp)={np.mean(cvs):.3f}±{np.std(cvs):.3f}  "
              f"生成std={float(S[0].std()):.3f}(gt={float(gt.std()):.3f})  样本间std={float(S.std(0).mean()):.3f}",
              flush=True)
        # 逐层诊断:定位生成在哪层 std/结构最弱(gt是[3,nx,ny,nz])
        nz = gt.shape[3]
        zs = [0, nz // 4, nz // 2, 3 * nz // 4, nz - 1]
        lays = " | ".join(f"z{z}:gen{S[0,:,:,:,z].std():.2f}/gt{gt[:,:,:,z].std():.2f}/cv{c_vec(mean[:,:,:,z],gt[:,:,:,z]):.2f}"
                          for z in zs)
        print(f"   逐层 gen-std/gt-std/C_vec: {lays}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "eval"])
    p.add_argument("--data", default="")
    p.add_argument("--out", default="diff_hf.pt")
    p.add_argument("--ckpt", default="diff_hf.pt")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--p_uncond", type=float, default=0.1)
    p.add_argument("--eval_cubes", default="")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--ddim_steps", type=int, default=50)
    a = p.parse_args()
    train(a) if a.mode == "train" else evaluate(a)


if __name__ == "__main__":
    main()
