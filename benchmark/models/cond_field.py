"""条件神经场：边界特征 + 坐标 -> B(x,y,z)。

decode 流程（坐标 r 归一化到 [0,1]^3）：
    f_r   = bilinear_sample(feat, (r_x, r_y))           # 局部条件
    inp   = [PositionalEncoding(r), f_r]
    A     = MLP(inp)                                     # 矢势（potential 形式）
    B     = ∇×A                                          # 解析保证 ∇·B=0
'b' 形式则直接 B = MLP(inp)。
力无关/散度损失所需的 ∇×B、∇·B 由 jacobian(B, r) 自动微分给出（grid_sample 对 r 可微）。
"""

from __future__ import annotations

import torch
from torch import nn

from nf2.train.model import PositionalEncoding, Sine, jacobian
from benchmark.models.encoder import BoundaryEncoder


def _curl_from_jac(jac):
    # jac[:, i, j] = dF_i / dr_j
    rot_x = jac[:, 2, 1] - jac[:, 1, 2]
    rot_y = jac[:, 0, 2] - jac[:, 2, 0]
    rot_z = jac[:, 1, 0] - jac[:, 0, 1]
    return torch.stack([rot_x, rot_y, rot_z], dim=-1)


class ConditionalNeuralField(nn.Module):
    def __init__(self, feat_dim: int = 64, dim: int = 256, n_layers: int = 6,
                 num_freqs: int = 8, formulation: str = "potential", base: int = 32):
        super().__init__()
        assert formulation in ("potential", "b")
        self.formulation = formulation
        self.encoder = BoundaryEncoder(3, feat_dim, base=base)
        self.pe = PositionalEncoding(num_freqs, 3)
        in_dim = self.pe.d_output + feat_dim
        self.d_in = nn.Linear(in_dim, dim)
        self.in_act = Sine()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.acts = nn.ModuleList([Sine() for _ in range(n_layers)])
        self.d_out = nn.Linear(dim, 3)

    def encode(self, b0: torch.Tensor) -> torch.Tensor:
        """b0: [B, 3, nx, ny] -> feat [B, feat_dim, nx, ny]。"""
        return self.encoder(b0)

    def _sample(self, feat: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """手写双线性插值（feat[1,C,nx,ny] 在 (r_x,r_y) 处取值）。

        不用 F.grid_sample——其反向 grid_sampler_2d_backward 不支持二阶反传，
        而物理损失（旋度/散度）需对坐标二阶求导。手写双线性仅含索引+线性权重，可二阶反传。
        """
        _, C, nx, ny = feat.shape
        fmap = feat[0].permute(1, 2, 0)  # [nx, ny, C]
        fx = coords[:, 0].clamp(0, 1) * (nx - 1)
        fy = coords[:, 1].clamp(0, 1) * (ny - 1)
        x0 = fx.floor().clamp(0, nx - 2).long(); x1 = x0 + 1
        y0 = fy.floor().clamp(0, ny - 2).long(); y1 = y0 + 1
        wx = fx - x0.to(fx.dtype)  # 对 coords 可微；x0(long->float) 不带梯度
        wy = fy - y0.to(fy.dtype)
        v00, v01 = fmap[x0, y0], fmap[x0, y1]
        v10, v11 = fmap[x1, y0], fmap[x1, y1]
        wx = wx[:, None]; wy = wy[:, None]
        return (v00 * (1 - wx) * (1 - wy) + v01 * (1 - wx) * wy
                + v10 * wx * (1 - wy) + v11 * wx * wy)  # [N, C]

    def _mlp(self, x):
        x = self.in_act(self.d_in(x))
        for l, a in zip(self.layers, self.acts):
            x = a(l(x))
        return self.d_out(x)

    def decode(self, coords: torch.Tensor, feat: torch.Tensor,
               compute_jacobian: bool = False) -> dict:
        """coords: [N,3] in [0,1]（单个 AR 对应 feat[1,C,nx,ny]）。返回 {'b', ['a','jac_matrix']}。"""
        coords = coords.clone().requires_grad_(True)
        f_r = self._sample(feat, coords)
        inp = torch.cat([self.pe(coords), f_r], dim=-1)
        out = self._mlp(inp)

        result = {}
        if self.formulation == "potential":
            jac_a = jacobian(out, coords)
            b = _curl_from_jac(jac_a)
            result["a"] = out
        else:
            b = out
        result["b"] = b
        if compute_jacobian:
            result["jac_matrix"] = jacobian(b, coords)
        return result

    def forward(self, b0, coords, compute_jacobian=False):
        return self.decode(coords, self.encode(b0), compute_jacobian=compute_jacobian)
