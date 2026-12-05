#!/usr/bin/env python3
"""3D 条件 DDPM：学 p(B_3D | B_boundary) 后验，生成 NLFFF 磁场体积。Phase0 可行性。

- 场表示：直接生成 B(3ch, 64³)，∇·B 作评估指标(不强制)。
- 条件：底边界 z=0 层 tile 成体积，concat 进 U-Net(6ch 输入)。
- 扩散：标准 DDPM(linear β, T=1000, 预测噪声)。
- 训练：torchrun 多卡 DDP。采样：ancestral + 每步 z=0 replacement 保证边界一致。
- 评估：held-out cube 边界 → 采样 N 个 → C_vec vs 真值 + 样本间方差(不确定性/欠定图)。

训练(4卡):
    torchrun --nproc_per_node=4 -m benchmark.diffusion3d --mode train \
        --data /data1/yiwen/diff_data --steps 40000 --bs 8 --out diff_ckpt.pt
评估:
    python -m benchmark.diffusion3d --mode eval --ckpt diff_ckpt.pt \
        --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz --n_samples 16
"""

from __future__ import annotations

import argparse
import glob
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler

# ---------------- signed-log 归一化(修复 SNR) ----------------
# b/|B|max 归一化使 99% 体素 <0.1、std~0.024，DDPM 的 std=1 噪声把信号淹没。
# signed-log 压缩动态范围：弱场 0.024->~0.33、强场 1->1，std~0.4，SNR ×16。
_B0 = 0.005
_SL = float(np.log1p(1.0 / _B0))
_STD = 0.186  # slog 后数据典型 std；除掉使 standardize 到 std~1(DDPM 要求,否则弱信号被噪声淹没→模型坍缩到预测0)


def slog(b):
    return np.sign(b) * np.log1p(np.abs(b) / _B0) / _SL / _STD


def islog(s):
    return np.sign(s) * _B0 * np.expm1(np.abs(s) * _SL * _STD)


# ---------------- 模型 ----------------
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.temb(t)[:, :, None, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet3D(nn.Module):
    def __init__(self, in_ch=6, out_ch=3, base=64, mults=(1, 2, 4)):
        super().__init__()
        temb = base * 4
        self.temb = nn.Sequential(nn.Linear(base, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.base = base
        self.in_conv = nn.Conv3d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        # down
        self.downs = nn.ModuleList()
        self.down_samp = nn.ModuleList()
        cin = base
        self.skip_ch = []
        for c in chs:
            self.downs.append(ResBlock3D(cin, c, temb))
            self.skip_ch.append(c)
            self.down_samp.append(nn.Conv3d(c, c, 4, 2, 1))
            cin = c
        self.mid = ResBlock3D(cin, cin, temb)
        # up
        self.ups = nn.ModuleList()
        self.up_samp = nn.ModuleList()
        for c in reversed(chs):
            self.up_samp.append(nn.ConvTranspose3d(cin, c, 4, 2, 1))
            self.ups.append(ResBlock3D(c + c, c, temb))
            cin = c
        self.out = nn.Sequential(nn.GroupNorm(8, cin), nn.SiLU(),
                                 nn.Conv3d(cin, out_ch, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        skips = []
        for blk, ds in zip(self.downs, self.down_samp):
            h = blk(h, te)
            skips.append(h)
            h = ds(h)
        h = self.mid(h, te)
        for us, blk, sk in zip(self.up_samp, self.ups, reversed(skips)):
            h = us(h)
            h = blk(torch.cat([h, sk], 1), te)
        return self.out(h)


# ---------------- 扩散 ----------------
class Diffusion:
    def __init__(self, T=1000, device="cuda"):
        self.T = T
        b = torch.linspace(1e-4, 0.02, T, device=device)
        self.beta = b
        a = 1 - b
        self.ac = torch.cumprod(a, 0)
        self.device = device

    def q_sample(self, x0, t, noise):
        ac = self.ac[t][:, None, None, None, None]
        return ac.sqrt() * x0 + (1 - ac).sqrt() * noise

    def p_losses(self, model, x0, cond, p_uncond=0.1):
        n = x0.shape[0]
        t = torch.randint(0, self.T, (n,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        # classifier-free guidance：以概率 p_uncond 置零条件 → 模型同时学条件/无条件分支，
        # 防止"忽略条件"的坍缩(Phase0 的失败模式)。
        if p_uncond > 0:
            keep = (torch.rand(n, device=x0.device) >= p_uncond).float().view(-1, 1, 1, 1, 1)
            cond = cond * keep
        pred = model(torch.cat([xt, cond], 1), t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, model, cond, shape, bnd, guidance=3.0):
        """ancestral sampling + CFG(放大条件作用) + 每步 z=0 replacement(bnd:[B,3,nx,ny])。"""
        x = torch.randn(shape, device=self.device)
        zero_cond = torch.zeros_like(cond)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            if guidance != 1.0:
                pc = model(torch.cat([x, cond], 1), t)
                pu = model(torch.cat([x, zero_cond], 1), t)
                pred = pu + guidance * (pc - pu)
            else:
                pred = model(torch.cat([x, cond], 1), t)
            ac = self.ac[i]
            ac_prev = self.ac[i - 1] if i > 0 else torch.tensor(1.0, device=self.device)
            x0 = (x - (1 - ac).sqrt() * pred) / ac.sqrt()
            x0 = x0.clamp(-1.5, 1.5)
            if i > 0:
                beta = self.beta[i]
                mean = (ac_prev.sqrt() * beta / (1 - ac)) * x0 + \
                       ((1 - beta).sqrt() * (1 - ac_prev) / (1 - ac)) * x
                x = mean + (beta * (1 - ac_prev) / (1 - ac)).sqrt() * torch.randn_like(x)
            else:
                x = x0
            # 边界 replacement：z=0 层钉成观测
            x[:, :, :, :, 0] = bnd
        return x


# ---------------- 数据 ----------------
class CubeDS(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        b = np.load(self.files[i])["b"].astype(np.float32)  # [nx,ny,nz,3] in [-1,1]
        b = slog(b)  # signed-log 空间(修复 SNR)
        b = np.transpose(b, (3, 0, 1, 2))  # [3,nx,ny,nz]
        cond = np.repeat(b[:, :, :, :1], b.shape[3], axis=3)  # z=0 tile -> [3,nx,ny,nz]
        return torch.from_numpy(b), torch.from_numpy(cond)


def c_vec(P, G):
    return float((P * G).sum() / (np.sqrt((P * P).sum() * (G * G).sum()) + 1e-12))


# ---------------- 训练/评估 ----------------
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
                    num_workers=4, drop_last=True)
    model = UNet3D().to(dev)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    diff = Diffusion(device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    core = model.module if ddp else model
    # EMA：采样用平滑权重(diffusion 采样质量的标准必备)
    ema = {k: v.detach().clone() for k, v in core.named_parameters()} if rank == 0 else None
    ema_decay = 0.999
    step = 0
    while step < args.steps:
        if samp:
            samp.set_epoch(step)
        for b, cond in dl:
            b, cond = b.to(dev), cond.to(dev)
            loss = diff.p_losses(model, b, cond, p_uncond=args.p_uncond)
            opt.zero_grad(); loss.backward(); opt.step()
            if rank == 0:
                with torch.no_grad():
                    for k, v in core.named_parameters():
                        ema[k].mul_(ema_decay).add_(v.detach(), alpha=1 - ema_decay)
            step += 1
            if rank == 0 and step % 200 == 0:
                print(f"step {step}/{args.steps} loss {loss.item():.4e}", flush=True)
            if rank == 0 and step % 5000 == 0:
                torch.save({"model": ema}, args.out)
            if step >= args.steps:
                break
    if rank == 0:
        torch.save({"model": ema}, args.out)
        print(f"saved {args.out} (EMA)", flush=True)
    if ddp:
        dist.destroy_process_group()


@torch.no_grad()
def evaluate(args):
    dev = "cuda"
    model = UNet3D().to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"])
    model.eval()
    diff = Diffusion(device=dev)
    for cube in args.eval_cubes.split(","):
        d = np.load(cube)
        b = slog(d["b"].astype(np.float32))  # signed-log 空间(与训练一致)
        nx, ny, nz, _ = b.shape
        gt = np.transpose(b, (3, 0, 1, 2))  # [3,...]
        bnd = torch.from_numpy(gt[:, :, :, 0]).to(dev)[None]  # [1,3,nx,ny]
        cond = bnd[:, :, :, :, None].repeat(1, 1, 1, 1, nz)
        samples = []
        for _ in range(args.n_samples):
            x = diff.sample(model, cond, (1, 3, nx, ny, nz), bnd, guidance=args.guidance)
            samples.append(x[0].cpu().numpy())
        S = np.stack(samples)  # [N,3,nx,ny,nz]
        mean = S.mean(0)
        cv_mean = c_vec(mean, gt)
        cvs = [c_vec(s, gt) for s in S]
        spread = float(S.std(0).mean())  # 样本间方差(不确定性)
        gen_std = float(S[0].std())      # 单样本场 std：接近 gt_std=收敛，~1=仍噪声
        gt_std = float(gt.std())
        name = cube.split("/")[-1].replace(".npz", "")
        print(f"[{name}] C_vec(mean)={cv_mean:.3f}  C_vec(samples)={np.mean(cvs):.3f}±{np.std(cvs):.3f}  "
              f"生成std={gen_std:.3f}(gt={gt_std:.3f},接近=收敛)  样本间std={spread:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "eval"])
    p.add_argument("--data", default="")
    p.add_argument("--out", default="diff_ckpt.pt")
    p.add_argument("--ckpt", default="diff_ckpt.pt")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval_cubes", default="")
    p.add_argument("--n_samples", type=int, default=16)
    p.add_argument("--p_uncond", type=float, default=0.1, help="CFG 训练时条件 dropout 概率")
    p.add_argument("--guidance", type=float, default=3.0, help="CFG 采样引导强度(>1 放大条件)")
    a = p.parse_args()
    if a.mode == "train":
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
