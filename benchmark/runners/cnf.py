"""CNF² runner —— 条件神经场（可泛化的 NF2）推理。

加载训练好的 ConditionalNeuralField：编码边界一次 -> 在整 cube 网格查询 B。
推理瞬时、分辨率无关（可在任意网格上查询）。权重路径经 CNF_CKPT 环境变量或构造参数。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from benchmark.field import MagneticField
from benchmark.runners.base import ExtrapolationRunner


class CNFRunner(ExtrapolationRunner):
    name = "cnf"

    def __init__(self, ckpt_path: str | None = None, b_norm: float | None = None,
                 device: str | None = None, chunk: int = 65536,
                 refine_steps: int = 0, refine_lr: float = 1e-4,
                 w_bc: float = 10.0, w_ff: float = 0.1, w_div: float = 0.1,
                 n_bc: int = 4000, n_phys: int = 4000,
                 refine_mode: str = "ff", w_mhs: float = 0.1):
        self.ckpt_path = ckpt_path or os.environ.get("CNF_CKPT", "cnf_ckpt.pt")
        self.b_norm = b_norm
        self.device = device
        self.chunk = chunk
        # 测试时物理精修：refine_steps>0 时，以 CNF 输出为初值，固定编码器、
        # 对解码器跑 边界 + 物理 + divergence 损失迭代（算子初值 + 物理精修混合）。
        # refine_mode="ff"  : force-free 精修，物理项 |J×B|²/|B|²（强制 J∥B）。
        # refine_mode="mhs" : 磁流体静力学精修，引入压力场 p(x)，物理项 |J×B−∇p|²/|B|²
        #   （洛伦兹力只需可被压力梯度平衡，允许非 force-free → 对 TD 这类含 Lorentz 力的真值更对）。
        self.refine_steps = refine_steps
        self.refine_lr = refine_lr
        self.w_bc, self.w_ff, self.w_div = w_bc, w_ff, w_div
        self.n_bc, self.n_phys = n_bc, n_phys
        self.refine_mode = refine_mode
        self.w_mhs = w_mhs
        self._net = None

    def _load(self):
        if self._net is not None:
            return self._net
        import torch
        from benchmark.models.cond_field import ConditionalNeuralField
        if not Path(self.ckpt_path).exists():
            raise FileNotFoundError(f"CNF checkpoint 不存在: {self.ckpt_path}")
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        a = ckpt.get("args", {})
        self._b_norm = self.b_norm if self.b_norm is not None else a.get("b_norm", 200.0)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = ConditionalNeuralField(
            feat_dim=a.get("feat_dim", 64), dim=a.get("dim", 256),
            n_layers=a.get("n_layers", 6), formulation="b").to(dev)
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        self._net, self._device = net, dev
        import copy
        self._init_state = copy.deepcopy(ckpt["model_state_dict"])  # 精修前重置用
        return net

    def _refine(self, net, b0, boundary):
        """测试时物理精修：固定编码器，对解码器优化 边界BC + force-free + divergence。"""
        import torch
        from benchmark.models.cond_field import _curl_from_jac

        dev = self._device
        net.train()
        for p in net.encoder.parameters():
            p.requires_grad_(False)
        dec_params = [p for n, p in net.named_parameters() if not n.startswith("encoder.")]

        # MHS 模式：引入轻量压力场 p(x)，与解码器联合优化
        p_net = None
        if self.refine_mode == "mhs":
            import torch.nn as nn
            p_net = nn.Sequential(
                nn.Linear(3, 128), nn.Tanh(),
                nn.Linear(128, 128), nn.Tanh(),
                nn.Linear(128, 1)).to(dev)
            opt = torch.optim.Adam(dec_params + list(p_net.parameters()), lr=self.refine_lr)
        else:
            opt = torch.optim.Adam(dec_params, lr=self.refine_lr)

        with torch.no_grad():
            feat = net.encode(b0)  # 编码器固定 -> feat 固定
        nx, ny = boundary.shape[:2]
        bnd = torch.from_numpy(boundary.astype("float32") / self._b_norm).to(dev)  # [nx,ny,3]

        for _ in range(self.refine_steps):
            # 边界 BC：随机 z=0 点
            bi = torch.randint(0, nx, (self.n_bc,), device=dev)
            bj = torch.randint(0, ny, (self.n_bc,), device=dev)
            z0 = torch.zeros_like(bi, dtype=torch.float32)
            c_bc = torch.stack([bi / (nx - 1), bj / (ny - 1), z0], -1).float()
            pred_bc = net.decode(c_bc, feat, compute_jacobian=False)["b"]
            bc = ((pred_bc - bnd[bi, bj]) ** 2).mean()
            # 物理：随机内点
            pc = torch.rand(self.n_phys, 3, device=dev, requires_grad=(p_net is not None))
            out = net.decode(pc, feat, compute_jacobian=True)
            b, jac = out["b"], out["jac_matrix"]
            j = _curl_from_jac(jac)
            lorentz = torch.cross(j, b, dim=-1)
            if p_net is not None:
                # MHS：洛伦兹力可被压力梯度平衡 -> 最小化 |J×B − ∇p|²/|B|²
                p_val = p_net(pc)
                grad_p = torch.autograd.grad(p_val.sum(), pc, create_graph=True)[0]
                phys = (((lorentz - grad_p) ** 2).sum(-1) / ((b ** 2).sum(-1) + 1e-6)).mean()
                w_phys = self.w_mhs
            else:
                # force-free：J∥B -> 最小化 |J×B|²/|B|²
                phys = ((lorentz ** 2).sum(-1) / ((b ** 2).sum(-1) + 1e-6)).mean()
                w_phys = self.w_ff
            div = ((jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]) ** 2).mean()
            loss = self.w_bc * bc + w_phys * phys + self.w_div * div
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()

    def _extrapolate(self, boundary: np.ndarray, nz: int, **cfg) -> MagneticField:
        import torch
        net = self._load()
        nx, ny = boundary.shape[:2]
        b0 = torch.from_numpy(
            np.transpose(boundary, (2, 0, 1))[None].astype(np.float32) / self._b_norm).to(self._device)

        if self.refine_steps > 0:
            net.load_state_dict(self._init_state)  # 重置到预训练权重，再逐样本精修
            self._refine(net, b0, boundary)

        with torch.no_grad():
            feat = net.encode(b0)

        gx, gy, gz = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny),
                                 np.linspace(0, 1, nz), indexing="ij")
        coords = torch.from_numpy(np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32))

        preds = []
        for i in range(0, coords.shape[0], self.chunk):
            c = coords[i:i + self.chunk].to(self._device)
            # b 形式无需梯度
            with torch.no_grad():
                preds.append(net.decode(c, feat, compute_jacobian=False)["b"].cpu())
        b = torch.cat(preds).numpy().reshape(nx, ny, nz, 3) * self._b_norm
        return MagneticField(b=b.astype(np.float32), meta={"method": self.name})
