#!/usr/bin/env python3
"""方向4: 3D FNO(Fourier Neural Operator)直接回归外推器。

动机:NLFFF 外推=边界 z0 信息传播到体内深层。FNO 在频域做乘法=全局卷积,感受野覆盖
整个立方体——天然适合长程外推;对比 UNet 局部卷积(信息逐层传,深层弱)、CNF² 逐 AR MLP。
这是 amortized 算子(一个网络吃所有样本,学 边界→3D 的条件均值),与 diffusion v2 同训练分布,
形成"架构 ablation":FNO(全局算子) vs UNet(diffusion denoiser) vs MLP(CNF² 逐AR)。

输入 cond=[z0 tile(3) + 高度坐标 zcoord(1)]=4ch(复用 v2 的 CubeDSPos),输出 3D B(3ch)。
监督=signed-log 后 MSE(回归条件均值,非采样)。z 方向非周期→可选 domain padding 缓解 FFT 周期假设。

训练: python -m benchmark.fno3d --mode train --data <dir> --steps 10000 --out fno.pt
评估: python -m benchmark.fno3d --mode eval --ckpt fno.pt --eval_cubes <td>,<ll> [--replace]
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from benchmark.diffusion3d import c_vec, slog
from benchmark.diffusion3d_v2 import _zcoord

# 多高度 oracle: 作为输入条件的真值高度层(z 索引)。[0]=单边界(等价原 U-FNO),
# [0,16,32]=给体内 z16/z32 真值层(上界实验,测多高度信息能突破边界欠定多少)。
_HEIGHTS = [0]


def _make_cond(b):
    """b:[3,nx,ny,nz] → cond:[3*len(_HEIGHTS)+1,...]: 各高度层 tile(广播到全volume) + zcoord。"""
    nx, ny, nz = b.shape[1:]
    conds = [np.repeat(b[:, :, :, min(h, nz - 1):min(h, nz - 1) + 1], nz, axis=3) for h in _HEIGHTS]
    conds.append(_zcoord(nx, ny, nz))
    return np.concatenate(conds, axis=0).astype(np.float32)


class FNODS(Dataset):
    """边界→3D 回归数据集。cond=各高度层 tile(3×len(_HEIGHTS))+zcoord(1)(默认单 z0=4ch)。
    exclude=要排除的 basename 集合(防 val/test/heldout leakage,合成数据传空)。"""

    def __init__(self, data_dir, exclude=None):
        exclude = exclude or set()
        self.files = [f for f in sorted(glob.glob(os.path.join(data_dir, "*.npz")))
                      if os.path.basename(f) not in exclude]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        b = slog(np.load(self.files[i])["b"].astype(np.float32))  # [nx,ny,nz,3]
        b = np.transpose(b, (3, 0, 1, 2))  # [3,nx,ny,nz]
        return torch.from_numpy(b), torch.from_numpy(_make_cond(b))


def _exclude_set(exclude_dirs):
    """收集要排除的 basename(来自 val/test/heldout 目录)。"""
    ex = set()
    for d in exclude_dirs:
        if d:
            ex.update(os.path.basename(f) for f in glob.glob(os.path.join(d, "*.npz")))
    return ex


class SpectralConv3d(nn.Module):
    """3D 谱卷积:rfftn → 保留低频 modes 复数权重乘 → irfftn。"""

    def __init__(self, in_ch, out_ch, m1, m2, m3):
        super().__init__()
        self.out_ch = out_ch
        self.m1, self.m2, self.m3 = m1, m2, m3
        scale = 1.0 / (in_ch * out_ch)
        # 3D rfft 需 4 个角块(±x,±y,+z),每块复数权重 [in,out,m1,m2,m3,2]
        self.w = nn.ParameterList([
            nn.Parameter(scale * torch.rand(in_ch, out_ch, m1, m2, m3, 2))
            for _ in range(4)
        ])

    @staticmethod
    def _mul(x, w):
        return torch.einsum("bixyz,ioxyz->boxyz", x, w)

    def forward(self, x):
        b, _, nx, ny, nz = x.shape
        m1, m2, m3 = self.m1, self.m2, self.m3
        x_ft = torch.fft.rfftn(x, dim=[2, 3, 4])
        out_ft = torch.zeros(b, self.out_ch, nx, ny, nz // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        w = [torch.view_as_complex(p.contiguous()) for p in self.w]
        out_ft[:, :, :m1, :m2, :m3] = self._mul(x_ft[:, :, :m1, :m2, :m3], w[0])
        out_ft[:, :, -m1:, :m2, :m3] = self._mul(x_ft[:, :, -m1:, :m2, :m3], w[1])
        out_ft[:, :, :m1, -m2:, :m3] = self._mul(x_ft[:, :, :m1, -m2:, :m3], w[2])
        out_ft[:, :, -m1:, -m2:, :m3] = self._mul(x_ft[:, :, -m1:, -m2:, :m3], w[3])
        return torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=[2, 3, 4])


class FNO3d(nn.Module):
    def __init__(self, in_ch=4, out_ch=3, width=36, modes=(16, 16, 16),
                 n_layers=4, z_pad=0):
        super().__init__()
        self.z_pad = z_pad  # z 方向 domain padding(缓解非周期 FFT artifact)
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.specs = nn.ModuleList([SpectralConv3d(width, width, *modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, 128, 1), nn.GELU(), nn.Conv3d(128, out_ch, 1))

    def forward(self, x):
        if self.z_pad:
            x = F.pad(x, (0, self.z_pad))  # 末维(z)右侧补 0
        x = self.lift(x)
        for spec, w in zip(self.specs, self.ws):
            x = x + F.gelu(spec(x) + w(x))
        x = self.proj(x)
        if self.z_pad:
            x = x[..., : x.shape[-1] - self.z_pad]
        return x


class UNetPath3d(nn.Module):
    """U-FNO 的局部高频分支:1 次下采样-上采样捕多尺度局部结构(补 spectral 截断的高频)。"""

    def __init__(self, ch):
        super().__init__()
        self.down = nn.Conv3d(ch, ch, 3, stride=2, padding=1)
        self.mid = nn.Conv3d(ch, ch, 3, padding=1)
        self.up = nn.Conv3d(ch, ch, 3, padding=1)
        self.out = nn.Conv3d(ch, ch, 1)

    def forward(self, x):
        s = x.shape[2:]
        h = F.gelu(self.down(x))
        h = F.gelu(self.mid(h))
        h = F.interpolate(h, size=s, mode="trilinear", align_corners=False)
        h = F.gelu(self.up(h))
        return self.out(h)


class UFNO3d(nn.Module):
    """U-FNO: 每层 spectral(全局低频)+W(1x1)+(后 n_ufourier 层额外)UNet(局部高频)。"""

    def __init__(self, in_ch=4, out_ch=3, width=36, modes=(16, 16, 16),
                 n_layers=4, n_ufourier=2, z_pad=0):
        super().__init__()
        self.z_pad = z_pad
        self.n_uf = n_ufourier
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.specs = nn.ModuleList([SpectralConv3d(width, width, *modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        # 仅后 n_ufourier 层带 UNet path(U-Fourier 层)
        self.unets = nn.ModuleList([UNetPath3d(width) if i >= n_layers - n_ufourier else None
                                    for i in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, 128, 1), nn.GELU(), nn.Conv3d(128, out_ch, 1))

    def forward(self, x):
        if self.z_pad:
            x = F.pad(x, (0, self.z_pad))
        x = self.lift(x)
        for spec, w, unet in zip(self.specs, self.ws, self.unets):
            h = spec(x) + w(x)
            if unet is not None:
                h = h + unet(x)
            x = x + F.gelu(h)
        x = self.proj(x)
        if self.z_pad:
            x = x[..., : x.shape[-1] - self.z_pad]
        return x


def _build_model(arch, width, modes, layers, z_pad, n_ufourier):
    in_ch = 3 * len(_HEIGHTS) + 1  # 多高度: 各层 tile(3×) + zcoord(1)
    if arch == "ufno":
        return UFNO3d(in_ch=in_ch, width=width, modes=(modes,) * 3,
                      n_layers=layers, n_ufourier=n_ufourier, z_pad=z_pad)
    return FNO3d(in_ch=in_ch, width=width, modes=(modes,) * 3, n_layers=layers, z_pad=z_pad)


def train(args):
    global _HEIGHTS
    _HEIGHTS = [int(h) for h in args.oracle_heights.split(",")]
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        torch.cuda.set_device(rank)  # 必须在 init_process_group 前,否则 NCCL 都建在 GPU0
        dist.init_process_group("nccl")
    dev = f"cuda:{rank}"
    def _mkloader(path):
        ex = _exclude_set(args.exclude.split(",")) if args.exclude else set()
        d = FNODS(path, exclude=ex)
        s = DistributedSampler(d) if ddp else None
        l = DataLoader(d, batch_size=args.bs, shuffle=(s is None), sampler=s,
                       num_workers=0, drop_last=True)  # 0=不spawn worker(避免持ssh channel)
        return d, s, l

    def _cycle(loader, sampler):
        ep = 0
        while True:
            if sampler:
                sampler.set_epoch(ep)
            for x in loader:
                yield x
            ep += 1

    ds, samp, dl = _mkloader(args.data)
    it1 = _cycle(dl, samp)
    it2 = None
    if args.data2:
        ds2, samp2, dl2 = _mkloader(args.data2)
        it2 = _cycle(dl2, samp2)
    if rank == 0:
        n2 = f" + data2 {len(ds2)}(混合1/{args.mix_every})" if it2 else ""
        print(f"训练样本: {len(ds)}{n2}  world={world} bs/gpu={args.bs}  "
              f"arch={args.arch} modes={args.modes} width={args.width}", flush=True)
    model = _build_model(args.arch, args.width, args.modes, args.layers,
                         args.z_pad, args.n_ufourier).to(dev)
    if rank == 0:
        print(f"n_ufourier={args.n_ufourier} 参数量: "
              f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    core = model.module if ddp else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(1, args.steps + 1):
        # 确定性交替(所有 rank 同 step 同选择,batch 尺寸一致): 每 mix_every 步 1 步取合成
        use2 = it2 is not None and (step % args.mix_every == 0)
        b, cond = next(it2 if use2 else it1)
        b, cond = b.to(dev), cond.to(dev)
        pred = model(cond)
        loss = F.mse_loss(pred, b)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if rank == 0 and step % 200 == 0:
            print(f"step {step}/{args.steps} loss {loss.item():.4e}", flush=True)
    if rank == 0:
        torch.save({"model": core.state_dict(),
                    "cfg": dict(arch=args.arch, width=args.width, modes=args.modes,
                                layers=args.layers, z_pad=args.z_pad, n_ufourier=args.n_ufourier,
                                heights=_HEIGHTS)},
                   args.out)
        print(f"saved {args.out}", flush=True)
    if ddp:
        dist.destroy_process_group()


@torch.no_grad()
def evaluate(args):
    dev = "cuda"
    global _HEIGHTS
    ck = torch.load(args.ckpt, map_location=dev)
    cfg = ck.get("cfg", dict(width=36, modes=16, layers=4, z_pad=0))
    _HEIGHTS = cfg.get("heights", [0])  # 与训练一致(oracle 多高度)
    model = _build_model(cfg.get("arch", "fno"), cfg["width"], cfg["modes"],
                         cfg["layers"], cfg["z_pad"], cfg.get("n_ufourier", 2)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    for cube in args.eval_cubes.split(","):
        d = np.load(cube)
        b = slog(d["b"].astype(np.float32))
        nx, ny, nz, _ = b.shape
        gt = np.transpose(b, (3, 0, 1, 2))
        cond = _make_cond(gt)  # 多高度: 用测试真值的 z0/z16/z32... 层(oracle)
        pred = model(torch.from_numpy(cond).to(dev)[None])[0].cpu().numpy()
        if args.replace:
            pred[:, :, :, 0] = gt[:, :, :, 0]
        cv = c_vec(pred, gt)
        name = cube.split("/")[-1].replace(".npz", "")
        phys = ""
        if args.phys:
            from benchmark.diffusion3d import islog
            from rtmag.utils.eval import metrics_j
            bp = islog(np.transpose(pred, (1, 2, 3, 0)))
            bg = islog(np.transpose(gt, (1, 2, 3, 0)))
            cw_p, _, _ = metrics_j(bp); cw_g, _, _ = metrics_j(bg)
            phys = f"  CW_sin={cw_p:.3f}(gt{cw_g:.3f})"
        print(f"[{name}] C_vec={cv:.3f}  生成std={float(pred.std()):.3f}(gt={float(gt.std()):.3f}){phys}", flush=True)
        zs = [0, nz // 4, nz // 2, 3 * nz // 4, nz - 1]
        print("   逐层 gen/gt/cv: " + " | ".join(
            f"z{z}:{pred[:,:,:,z].std():.2f}/{gt[:,:,:,z].std():.2f}/{c_vec(pred[:,:,:,z],gt[:,:,:,z]):.2f}"
            for z in zs), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "eval"])
    p.add_argument("--data", default="")
    p.add_argument("--out", default="fno.pt")
    p.add_argument("--ckpt", default="fno.pt")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--arch", default="fno", choices=["fno", "ufno"])
    p.add_argument("--width", type=int, default=36)
    p.add_argument("--modes", type=int, default=16)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--n_ufourier", type=int, default=2, help="ufno: 末尾几层带UNet path")
    p.add_argument("--z_pad", type=int, default=0)
    p.add_argument("--exclude", default="", help="逗号分隔的目录,排除其中 basename(防leakage)")
    p.add_argument("--data2", default="", help="第二数据源(合成),与data交替(分辨率可不同)")
    p.add_argument("--mix_every", type=int, default=3, help="每N步取1步data2(默认1/3合成)")
    p.add_argument("--oracle_heights", default="0", help="多高度oracle输入层(逗号分隔z索引,如0,16,32)")
    p.add_argument("--eval_cubes", default="")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--phys", action="store_true", help="额外算 CW_sin 物理自洽性")
    a = p.parse_args()
    train(a) if a.mode == "train" else evaluate(a)


if __name__ == "__main__":
    main()
