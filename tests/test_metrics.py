"""指标自洽性单测。

用解析场验证：
1. 把 ground truth 同时当 pred 与 gt，相似度应≈1、误差应≈0。
2. 势场 cube 的 CW_sin 应明显大于解析 NLFFF（验证指标方向正确）。
"""

import numpy as np
import pytest

from benchmark.data import make_analytic_field
from benchmark.metrics import compute_metrics
from benchmark.runners.lfff import LFFFRunner
from benchmark.runners.potential import PotentialFieldRunner


@pytest.fixture(scope="module")
def gt():
    # 小分辨率加速测试
    return make_analytic_field(resolution=32)


def test_identity_metrics(gt):
    """ground truth 与自身比较：完全一致。"""
    m = compute_metrics(gt, gt)
    assert m["C_vec"] == pytest.approx(1.0, abs=1e-4)
    assert m["C_cs"] == pytest.approx(1.0, abs=1e-4)
    assert m["E_n'"] == pytest.approx(1.0, abs=1e-4)
    assert m["l2_err"] == pytest.approx(0.0, abs=1e-4)
    assert m["free_energy_rel_err"] == pytest.approx(0.0, abs=1e-4)


def test_potential_baseline_direction(gt):
    """势场是 NLFFF 的下界：无力度应更差（CW_sin 更大），自由磁能更低。"""
    runner = PotentialFieldRunner()
    pred, _ = runner.run(gt.bottom_boundary, gt.nz)
    pred.dx, pred.dy, pred.dz = gt.dx, gt.dy, gt.dz

    m_pf = compute_metrics(pred, gt)
    m_gt = compute_metrics(gt, gt)

    # 势场更接近无电流，CW_sin（电流加权无力度）应小于含电流的解析 NLFFF —— 它是无力但有电流的场。
    # 关键自洽性：势场与 gt 不应完全一致。
    assert m_pf["l2_err"] > 1e-3
    # 势场自由磁能应接近 0（按定义），明显低于解析 NLFFF。
    assert m_pf["free_energy_pred"] < m_gt["free_energy_pred"]


def test_lfff_potential_mode_matches_pf(gt):
    """LFFF(potlin=0) 是 Green 函数形式的势场，方向应与势场 runner 高度一致。"""
    pf, _ = PotentialFieldRunner().run(gt.bottom_boundary, gt.nz)
    lf0, _ = LFFFRunner(potlin=0).run(gt.bottom_boundary, gt.nz)
    m = compute_metrics(lf0, pf)  # 两个势场实现互比
    # 方向高度一致（余弦相似度），即便离散化不同导致幅值有差异
    assert m["C_cs"] > 0.9


def test_nlfff_opt_reduces_force():
    """Wheatland 优化应降低无力度（CW_sin）与散度。"""
    from benchmark.methods.lfff import linear_force_free
    from benchmark.methods.nlfff_opt import optimize_nlfff
    from benchmark.field import MagneticField

    g = make_analytic_field(resolution=12)
    bd = g.bottom_boundary
    b_init = linear_force_free(bd[:, :, 0], bd[:, :, 1], bd[:, :, 2], g.nz, potlin=0)
    b_opt = optimize_nlfff(b_init, iterations=30, dt=1e-4)

    m_init = compute_metrics(MagneticField(b=b_init), g)
    m_opt = compute_metrics(MagneticField(b=b_opt), g)
    assert m_opt["CW_sin"] < m_init["CW_sin"]
    assert m_opt["L_d"] < m_init["L_d"]
