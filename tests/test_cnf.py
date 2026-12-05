"""CNF² 模型单测：前向 shape + 物理损失所需的二阶反传可用。"""

import torch

from benchmark.models.cond_field import ConditionalNeuralField, _curl_from_jac


def _net(formulation):
    return ConditionalNeuralField(feat_dim=8, dim=32, n_layers=2, num_freqs=4,
                                  formulation=formulation, base=8)


def test_forward_shapes_b():
    net = _net("b")
    b0 = torch.randn(1, 3, 8, 8)
    feat = net.encode(b0)
    assert feat.shape[0] == 1 and feat.shape[1] == 8  # [1, feat_dim, 8, 8]
    coords = torch.rand(50, 3)
    out = net.decode(coords, feat, compute_jacobian=False)
    assert out["b"].shape == (50, 3)


def test_forward_potential_curl():
    net = _net("potential")
    feat = net.encode(torch.randn(1, 3, 8, 8))
    out = net.decode(torch.rand(20, 3), feat, compute_jacobian=False)
    assert out["b"].shape == (20, 3) and "a" in out


def test_double_backward_physics():
    """force-free/divergence 需对坐标二阶导；手写双线性应支持二阶反传（grid_sample 不行）。"""
    net = _net("b")
    feat = net.encode(torch.randn(1, 3, 8, 8))
    out = net.decode(torch.rand(30, 3), feat, compute_jacobian=True)
    b, jac = out["b"], out["jac_matrix"]
    assert jac.shape == (30, 3, 3)
    j = _curl_from_jac(jac)
    div = (jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]) ** 2
    loss = (torch.cross(j, b, dim=-1) ** 2).mean() + div.mean()
    loss.backward()  # 二阶反传：不应报错
    assert any(p.grad is not None for p in net.parameters())
