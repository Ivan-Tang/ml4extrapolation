"""评估指标。

核心指标直接复用 rtmag.utils.eval 的实现（与文献 Schrijver et al. 2006 标准一致），
额外补充自由磁能误差与计算耗时。

指标含义：
- C_vec / C_cs : 矢量 / 余弦相似度（越接近 1 越好）
- E_n' / E_m'  : 归一化矢量误差的补（越接近 1 越好）
- eps          : 总磁能比（pred/gt）
- CW_sin       : 电流加权 sinθ（无力度，越小越好）
- L_f / L_d    : 无力项 / 散度项残差（越小越好）
- l2_err       : 相对 L2 误差（越小越好）
- free_energy_rel_err : 自由磁能相对误差（需 ground truth）
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from benchmark.field import MagneticField


def _free_energy(b: np.ndarray, dV: float) -> float:
    """自由磁能 = 总磁能 - 同底面势场磁能（单位制随输入，相对误差时约去）。"""
    from nf2.potential.potential_field import get_potential_field

    nz = b.shape[2]
    b_pot = get_potential_field(b[:, :, 0, 2], nz, progress=False)
    e_total = (b ** 2).sum() / (8 * np.pi) * dV
    e_pot = (b_pot ** 2).sum() / (8 * np.pi) * dV
    return float(e_total - e_pot)


def compute_metrics(pred: MagneticField, gt: MagneticField | None = None,
                    free_energy: bool = True) -> dict:
    """计算指标。

    pred: 方法输出。
    gt:   ground truth；为 None 时只算自洽指标（CW_sin / L_d 等，供无真值的 SHARP 使用）。
    free_energy: 是否算自由磁能误差（需对底面解势场，O(N⁴)；原生大场建议关）。
    """
    from rtmag.utils.eval import metrics_j

    result: dict[str, float] = {}

    # 无 ground truth 也能算的自洽指标
    cw_sin, l_f, l_d = metrics_j(pred.b)
    result["CW_sin"] = float(cw_sin)
    result["L_f"] = float(l_f)
    result["L_d"] = float(l_d)

    if gt is None:
        return result

    from rtmag.utils.eval import (C_cs, C_vec, Em_prime, En_prime, eps,
                                  l2_error)

    b, B = pred.b, gt.b
    result["C_vec"] = float(C_vec(b, B))
    result["C_cs"] = float(C_cs(b, B))
    result["E_n'"] = float(En_prime(b, B))
    result["E_m'"] = float(Em_prime(b, B))
    result["eps"] = float(eps(b, B))
    result["l2_err"] = float(l2_error(b, B))

    if free_energy:
        fe_pred = _free_energy(pred.b, pred.dV)
        fe_gt = _free_energy(gt.b, gt.dV)
        result["free_energy_pred"] = fe_pred
        result["free_energy_gt"] = fe_gt
        result["free_energy_rel_err"] = (
            abs(fe_pred - fe_gt) / abs(fe_gt) if fe_gt != 0 else float("nan")
        )

    return result


@contextmanager
def time_it(result: dict, key: str = "time_s"):
    """上下文管理器：记录耗时（秒）写入 result[key]。"""
    t0 = time.perf_counter()
    yield
    result[key] = time.perf_counter() - t0
