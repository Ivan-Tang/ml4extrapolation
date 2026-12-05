#!/usr/bin/env python3
"""CNF² 跨 AR 训练：在 LowLou 训练集上训练条件神经场（b 形式 + 物理损失）。

每步取若干 AR，编码边界 -> 条件场在随机坐标处预测 B：
  - 监督 MSE：随机网格点处 ||B - B_gt||²（含 z=0 边界点 -> 边界约束）
  - force-free：|J×B|²/(|B|²)（J=∇×B，自动微分）
  - divergence：(∇·B)²
参数跨 AR 共享 -> 学到通用"边界->三维场"映射。

用法（服务器，GPU）：
    PYTHONPATH=. python -u -m benchmark.train_cnf \
        --data /data1/yiwen/rtmag/train_lowlou/ --out cnf_ckpt.pt \
        --steps 30000 --batch 2 --limit 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from benchmark.models.cond_field import ConditionalNeuralField, _curl_from_jac


class LowLouCubeDataset(Dataset):
    def __init__(self, data_dir, b_norm, limit=0, files=None):
        if files is not None:  # k-fold 显式传入训练文件列表
            self.files = [Path(f) for f in files]
        else:
            self.files = sorted(Path(data_dir).glob("*.npz"))
            if limit:
                # 随机子集（文件名按 l 排序，取前 N 会只覆盖某一 l 值 -> 不具代表性）
                rng = np.random.default_rng(0)
                self.files = [self.files[i] for i in
                              rng.choice(len(self.files), size=min(limit, len(self.files)), replace=False)]
        self.b_norm = b_norm

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        b = np.load(self.files[idx])["b"].astype(np.float32) / self.b_norm  # [nx,ny,nz,3]
        boundary = np.transpose(b[:, :, 0, :], (2, 0, 1))  # [3,nx,ny]
        return torch.from_numpy(boundary), torch.from_numpy(b)


def _physics_losses(b, jac):
    """force-free 与 divergence（b:[N,3], jac:[N,3,3]）。"""
    j = _curl_from_jac(jac)
    jxb = torch.cross(j, b, dim=-1)
    b2 = (b ** 2).sum(-1) + 1e-6
    ff = ((jxb ** 2).sum(-1) / b2).mean()
    div = (jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]) ** 2
    return ff, div.mean()


class EMA:
    """权重指数移动平均：平滑优化漂移。val/保存时切到 EMA 权重，训练仍用原权重。"""
    def __init__(self, net, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in net.named_parameters()}
        self.backup = {}

    def update(self, net):
        for k, p in net.named_parameters():
            self.shadow[k].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def apply_to(self, net):
        self.backup = {k: p.detach().clone() for k, p in net.named_parameters()}
        for k, p in net.named_parameters():
            p.data.copy_(self.shadow[k])

    def restore(self, net):
        for k, p in net.named_parameters():
            p.data.copy_(self.backup[k])
        self.backup = {}


def quick_eval(net, cube_paths, device, b_norm, n_phys=4000):
    """多个留出 cube 上算 C_vec/C_cs/高层C_cs + **同源** ff/div（在同一留出场上算物理残差，
    与 C_cs 同源，可干净检验"物理项 vs pointwise 监督"是否打架）。返回各项跨 AR 均值。"""
    from rtmag.utils.eval import C_cs, C_vec
    cvs, ccs, chis, ffs, divs = [], [], [], [], []
    net.eval()
    for cp in cube_paths:
        gt = np.load(cp)["b"].astype(np.float32)
        nx, ny, nz = gt.shape[:3]
        bnd = torch.from_numpy(np.transpose(gt[:, :, 0, :], (2, 0, 1))[None] / b_norm).to(device)
        with torch.no_grad():
            feat = net.encode(bnd)
            gx, gy, gz = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny),
                                     np.linspace(0, 1, nz), indexing="ij")
            coords = torch.from_numpy(np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32)).to(device)
            out = [net.decode(coords[i:i + 65536], feat, compute_jacobian=False)["b"].cpu()
                   for i in range(0, coords.shape[0], 65536)]
            pb = torch.cat(out).numpy().reshape(nx, ny, nz, 3) * b_norm
        hi = nz // 4
        cvs.append(C_vec(pb, gt)); ccs.append(C_cs(pb, gt)); chis.append(C_cs(pb[:, :, hi:], gt[:, :, hi:]))
        # 同源 ff/div：在这个留出场上随机配点算物理残差（需梯度，故在 no_grad 外；feat 固定）
        pc = torch.rand(n_phys, 3, device=device)
        o = net.decode(pc, feat, compute_jacobian=True)
        ff, div = _physics_losses(o["b"], o["jac_matrix"])
        ffs.append(float(ff.detach())); divs.append(float(div.detach()))
    net.train()
    m = lambda x: float(np.mean(x))
    return m(cvs), m(ccs), m(chis), m(ffs), m(divs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="cnf_ckpt.pt")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=2, help="每步 AR 数")
    p.add_argument("--n_sup", type=int, default=3000, help="每 AR 监督坐标数")
    p.add_argument("--n_phys", type=int, default=2000, help="每 AR 物理配点数")
    p.add_argument("--b_norm", type=float, default=200.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--w_ff", type=float, default=1e-2)
    p.add_argument("--w_div", type=float, default=1e-2)
    p.add_argument("--w_bc", type=float, default=10.0)
    p.add_argument("--phys_warmup", type=int, default=5000, help="物理损失线性预热步数")
    p.add_argument("--limit", type=int, default=0, help="只用前 N 个 AR（小规模验证）")
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--feat_dim", type=int, default=64)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=6)
    # 相对损失：监督误差按每点 |B|²+eps0² 归一，让弱场高层不被强场底面淹没（修欠拟合）
    p.add_argument("--rel_loss", type=int, default=1, help="1=相对加权监督损失（默认），0=绝对 mse")
    p.add_argument("--eps0", type=float, default=0.03, help="相对损失分母底（归一化场尺度）")
    p.add_argument("--val_cube", default="", help="留出 cube .npz 或目录；每 save_every 算指标")
    # 训练稳定化（对照实验：治 C_cs 后期横跳，已诊断为优化层面）
    p.add_argument("--seed", type=int, default=0, help="固定随机性（对照实验必须，保证数据序一致）")
    p.add_argument("--ema", type=float, default=0.0, help="权重 EMA decay（0=关；典型 0.999）")
    p.add_argument("--lr_decay", default="none", help="none / cosine（后期 lr 退火）")
    # k-fold CV：从训练池(--data)内部分 train/val，排除 val 选取 bias
    p.add_argument("--fold", type=int, default=-1, help="当前折 0..nfolds-1；-1=不用 fold（用 --val_cube）")
    p.add_argument("--nfolds", type=int, default=5, help="k-fold 折数")
    args = p.parse_args()

    # val_cube 可为单文件或目录（目录则取其下所有 .npz 作多 AR 留出，指标跨 AR 平均）
    val_cubes = []
    if args.val_cube:
        vp = Path(args.val_cube)
        val_cubes = [str(f) for f in sorted(vp.glob("*.npz"))] if vp.is_dir() else [args.val_cube]

    import os, random
    # DDP：torchrun 设置 LOCAL_RANK 时启用；各 rank 处理不同 AR 子集，手动 all-reduce 梯度
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        import torch.distributed as dist
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(local_rank)
        dev = f"cuda:{local_rank}"; is_main = (rank == 0)
    else:
        rank, world, is_main = 0, 1, True
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    if args.fold >= 0:
        # k-fold：固定划分(seed 12345，各折一致)；val=训练池的第 fold 个 1/nfolds 子集，train=其余
        import glob as _glob
        allf = sorted(_glob.glob(str(Path(args.data) / "*.npz")))
        perm = np.random.default_rng(12345).permutation(len(allf))
        val_pos = set(perm[args.fold::args.nfolds].tolist())
        val_files = [allf[i] for i in range(len(allf)) if i in val_pos]
        train_files = [allf[i] for i in range(len(allf)) if i not in val_pos]
        ds = LowLouCubeDataset(None, args.b_norm, files=train_files)
        val_cubes = val_files
    else:
        ds = LowLouCubeDataset(args.data, args.b_norm, limit=args.limit)
    if is_main:
        extra = f"  fold {args.fold}/{args.nfolds} val={len(val_cubes)}" if args.fold >= 0 else ""
        print(f"训练 AR 数: {len(ds)}  device: {dev}  ddp={ddp} world={world}{extra}", flush=True)
    sampler = (torch.utils.data.distributed.DistributedSampler(
                   ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
               if ddp else None)
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler,
                        shuffle=(sampler is None), num_workers=4,
                        drop_last=True, persistent_workers=True)

    net = ConditionalNeuralField(feat_dim=args.feat_dim, dim=args.dim,
                                 n_layers=args.n_layers, formulation="b").to(dev)
    if ddp:  # 各 rank 初始权重广播一致（之后梯度 all-reduce 保持同步）
        for pp in net.parameters():
            dist.broadcast(pp.data, src=0)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ema = EMA(net, args.ema) if args.ema > 0 else None
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
             if args.lr_decay == "cosine" else None)
    if is_main:
        print(f"seed={args.seed} ema={args.ema} lr_decay={args.lr_decay}", flush=True)

    step, t0 = 0, time.time()
    best_score = -1e9  # best-val checkpoint：抓住横跳中的峰值，而非随机的最终步
    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    data_iter = iter(loader)
    while step < args.steps:
        try:
            boundaries, cubes = next(data_iter)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            data_iter = iter(loader)
            boundaries, cubes = next(data_iter)
        boundaries, cubes = boundaries.to(dev), cubes.to(dev)
        nx, ny, nz = cubes.shape[1:4]
        phys_w = min(1.0, step / max(1, args.phys_warmup))

        opt.zero_grad()
        logs = {"mse": 0.0, "bc": 0.0, "ff": 0.0, "div": 0.0}
        for k in range(boundaries.shape[0]):
            feat = net.encode(boundaries[k:k + 1])  # [1,C,nx,ny]
            gt = cubes[k]  # [nx,ny,nz,3]

            # 监督坐标：随机网格点（一部分强制 z=0 作边界约束）
            ii = torch.randint(0, nx, (args.n_sup,), device=dev)
            jj = torch.randint(0, ny, (args.n_sup,), device=dev)
            kk = torch.randint(0, nz, (args.n_sup,), device=dev)
            kk[: args.n_sup // 4] = 0  # 1/4 点在底边界
            coords = torch.stack([ii / (nx - 1), jj / (ny - 1), kk / (nz - 1)], -1).float()
            target = gt[ii, jj, kk]
            b_pred = net.decode(coords, feat, compute_jacobian=False)["b"]
            bc_mask = kk == 0
            if args.rel_loss:
                # 相对加权：每点 ||Δ||²/(||B||²+eps0²)，弱场高层与强场底面等权 -> 修高层欠拟合
                err2 = ((b_pred - target) ** 2).sum(-1)
                scale2 = (target ** 2).sum(-1) + args.eps0 ** 2
                rel = err2 / scale2
                mse = rel.mean()
                bc = rel[bc_mask].mean()
            else:
                mse = ((b_pred - target) ** 2).mean()
                bc = ((b_pred[bc_mask] - target[bc_mask]) ** 2).mean()

            # 物理配点：连续随机内点
            pc = torch.rand(args.n_phys, 3, device=dev)
            out = net.decode(pc, feat, compute_jacobian=True)
            ff, div = _physics_losses(out["b"], out["jac_matrix"])

            loss = mse + args.w_bc * bc + phys_w * (args.w_ff * ff + args.w_div * div)
            loss = loss / boundaries.shape[0]
            loss.backward()
            logs["mse"] += mse.item(); logs["bc"] += bc.item()
            logs["ff"] += ff.item(); logs["div"] += div.item()
        if ddp:  # 手动梯度 all-reduce（模型用 encode/decode 非 forward，不便用 DDP wrap）
            for pp in net.parameters():
                if pp.grad is not None:
                    dist.all_reduce(pp.grad); pp.grad /= world
        opt.step()
        if ema is not None:
            ema.update(net)
        if sched is not None:
            sched.step()

        if step % 200 == 0 and is_main:
            n = boundaries.shape[0]
            print(f"step {step:6d} mse {logs['mse']/n:.5f} bc {logs['bc']/n:.5f} "
                  f"ff {logs['ff']/n:.4f} div {logs['div']/n:.4f} "
                  f"phys_w {phys_w:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if step % args.save_every == 0 and step > 0 and is_main:
            if ema is not None:
                ema.apply_to(net)  # 切到 EMA 权重做评估与保存
            torch.save({"model_state_dict": net.state_dict(), "args": vars(args), "step": step},
                       args.out)
            if val_cubes:
                cv, cc, cc_hi, ff_v, div_v = quick_eval(net, val_cubes, dev, args.b_norm)
                score = cv + cc  # 综合（C_vec 稳、C_cs 波动）；横跳中存最优权重
                tag = ""
                if score > best_score:
                    best_score = score
                    best_path = args.out.replace(".pt", "_best.pt")
                    torch.save({"model_state_dict": net.state_dict(), "args": vars(args),
                                "step": step, "val": {"C_vec": cv, "C_cs": cc, "C_cs_hi": cc_hi}},
                               best_path)
                    tag = " [best↑]"
                # ff/div 与 C_cs 同源（同一留出场），可干净检验"物理 vs 监督"是否打架
                print(f"  [val] step {step} C_vec {cv:.3f} C_cs {cc:.3f} 高层C_cs {cc_hi:.3f} "
                      f"ff {ff_v:.4f} div {div_v:.4f} (n={len(val_cubes)}){tag}", flush=True)
            if ema is not None:
                ema.restore(net)  # 切回训练权重继续训练
        step += 1

    if is_main:
        if ema is not None:
            ema.apply_to(net)
        torch.save({"model_state_dict": net.state_dict(), "args": vars(args), "step": step}, args.out)
        print(f"完成，checkpoint -> {args.out}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
