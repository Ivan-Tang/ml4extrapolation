"""非线性无力场（NLFFF）优化法 —— Wheatland et al. (2000)。

忠实移植自 ../NLFFF_opti/nonlinearfff.py（原为读写 FITS 的脚本）。
以一个初始场（通常 LFFF/势场）为起点，最小化目标泛函
    L = ∫ [ |(∇×B)×B|² / |B|² + |∇·B|² ] dV
通过梯度流 dB/dt = F 演化，自适应步长。

约定坐标序 [nx, ny, nz, 3]。所有内部计算用 float64。

后端：默认 numpy（CPU）。整套运算全是 element-wise（roll/算术/sum），numpy 不走 BLAS
多线程 → CPU 单核瓶颈。传 backend="gpu" 切到 cupy（element-wise 的 GPU drop-in），
对 force-free 真值上需跑满数万迭代的情形可数十倍加速。结果始终以 numpy float32 返回。
"""

from __future__ import annotations

import numpy as np

try:
    import cupy as _cp
except ImportError:
    _cp = None

# 模块级后端，由 optimize_nlfff(backend=...) 切换；所有内部函数用 xp.* 调度。
xp = np
_DTYPE = np.float64


def _deriv(coord, f, axis):
    """沿给定轴对 f 求一阶导（非等距三点公式，端点单侧）。移植自原脚本 deriv_d{x,y,z}。"""
    n = coord.shape[0]
    n2 = n - 2
    c12 = coord - xp.roll(coord, -1)
    c01 = xp.roll(coord, 1) - coord
    c02 = xp.roll(coord, 1) - xp.roll(coord, -1)
    c1 = c12 / (c01 * c02)
    c2 = 1.0 / c12 - 1.0 / c01
    c3 = c01 / (c02 * c12)
    s1 = (c01[1] + c02[1]) / (c01[1] * c02[1])
    s2 = c02[1] / (c01[1] * c12[1])
    s3 = c01[1] / (c02[1] * c12[1])
    r1 = c12[n2] / (c01[n2] * c02[n2])
    r2 = c02[n2] / (c01[n2] * c12[n2])
    r3 = (c02[n2] + c12[n2]) / (c02[n2] * c12[n2])

    shape = [1, 1, 1]
    shape[axis] = n
    c1 = c1.reshape(shape); c2 = c2.reshape(shape); c3 = c3.reshape(shape)
    d = xp.roll(f, 1, axis=axis) * c1 + f * c2 - xp.roll(f, -1, axis=axis) * c3

    sl0 = [slice(None)] * 3; sl0[axis] = 0
    sl1 = [slice(None)] * 3; sl1[axis] = 1
    sl2 = [slice(None)] * 3; sl2[axis] = 2
    sln1 = [slice(None)] * 3; sln1[axis] = n - 1
    sln2 = [slice(None)] * 3; sln2[axis] = n - 2
    sln3 = [slice(None)] * 3; sln3[axis] = n - 3
    d[tuple(sl0)] = f[tuple(sl0)] * s1 - f[tuple(sl1)] * s2 + f[tuple(sl2)] * s3
    d[tuple(sln1)] = -f[tuple(sln3)] * r1 + f[tuple(sln2)] * r2 - f[tuple(sln1)] * r3
    return d


def _curl(ax, ay, az, x, y, z):
    cx = _deriv(y, az, 1) - _deriv(z, ay, 2)
    cy = _deriv(z, ax, 2) - _deriv(x, az, 0)
    cz = _deriv(x, ay, 0) - _deriv(y, ax, 1)
    return cx, cy, cz


def _div(ax, ay, az, x, y, z):
    return _deriv(x, ax, 0) + _deriv(y, ay, 1) + _deriv(z, az, 2)


def _cross(ax, ay, az, bx, by, bz):
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def _vector_ops(wf, x, y, z, bx, by, bz):
    cbx, cby, cbz = _curl(bx, by, bz, x, y, z)
    div_b = _div(bx, by, bz, x, y, z)
    ox, oy, oz = _cross(cbx, cby, cbz, bx, by, bz)
    b2 = bx ** 2 + by ** 2 + bz ** 2
    ok = b2 > 0.0
    ox[ok] = (ox[ok] - div_b[ok] * bx[ok]) / b2[ok]
    oy[ok] = (oy[ok] - div_b[ok] * by[ok]) / b2[ok]
    oz[ok] = (oz[ok] - div_b[ok] * bz[ok]) / b2[ok]
    omega2 = (ox ** 2 + oy ** 2 + oz ** 2) * wf
    ox *= wf; oy *= wf; oz *= wf
    return cbx, cby, cbz, div_b, ox, oy, oz, b2, omega2


def _trap_weights(d, n):
    return 0.5 * xp.concatenate([d[0:1], d[0:n - 2] + d[1:n - 1], d[n - 2:n - 1]])


def _obj_funct(bx, by, bz, b2, omega2, dx, dy, dz):
    nx, ny, nz = bx.shape
    wx = _trap_weights(dx, nx)
    wy = _trap_weights(dy, ny)
    wz = _trap_weights(dz, nz)
    dV = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
    return float(xp.sum(dV * b2 * omega2))


def _force(ox, oy, oz, cbx, cby, cbz, div_b, omega2, bx, by, bz, x, y, z):
    tx, ty, tz = _cross(ox, oy, oz, bx, by, bz)
    fx, fy, fz = _curl(tx, ty, tz, x, y, z)
    tx, ty, tz = _cross(ox, oy, oz, cbx, cby, cbz)
    fx -= tx; fy -= ty; fz -= tz
    temp = ox * bx + oy * by + oz * bz
    fx -= _deriv(x, temp, 0)
    fy -= _deriv(y, temp, 1)
    fz -= _deriv(z, temp, 2)
    fx += ox * div_b; fy += oy * div_b; fz += oz * div_b
    fx += omega2 * bx; fy += omega2 * by; fz += omega2 * bz
    return fx, fy, fz


def _to_numpy(arr):
    return _cp.asnumpy(arr) if (_cp is not None and xp is _cp) else np.asarray(arr)


def optimize_nlfff(b_init, iterations=200, dt=1.0e-5, afd=1.0e-6, verbose=False,
                   backend="cpu"):
    """对初始场做 Wheatland 优化。

    Args:
        b_init: 初始磁场 [nx, ny, nz, 3]（如 LFFF 结果）。
        iterations: 最大迭代数（原脚本默认 10000；benchmark 默认截断为 200）。
        dt: 初始时间步。
        afd: 收敛判据（目标函数相对变化阈值）。
        backend: "cpu"(numpy) 或 "gpu"(cupy)。GPU 数值等价（float64），仅加速。
    Returns:
        b: 优化后磁场 [nx, ny, nz, 3]（numpy float32）。
    """
    global xp
    if backend == "gpu" and _cp is not None:
        xp = _cp
    else:
        xp = np

    bx = xp.asarray(b_init[..., 0], dtype=_DTYPE).copy()
    by = xp.asarray(b_init[..., 1], dtype=_DTYPE).copy()
    bz = xp.asarray(b_init[..., 2], dtype=_DTYPE).copy()
    nx, ny, nz = bx.shape

    max_rst = max(nx, ny, nz)
    ddx = 2.0 / (max_rst - 1)
    x = ddx * xp.arange(nx) - ddx * (nx / 2.0)
    y = ddx * xp.arange(ny) - ddx * (ny / 2.0)
    z = ddx * xp.arange(nz)
    dx = xp.full(nx, ddx); dy = xp.full(ny, ddx); dz = xp.full(nz, ddx)
    wf = xp.ones_like(bx)

    cbx, cby, cbz, div_b, ox, oy, oz, b2, omega2 = _vector_ops(wf, x, y, z, bx, by, bz)
    l_value = _obj_funct(bx, by, bz, b2, omega2, dx, dy, dz)

    for i in range(iterations):
        tbx, tby, tbz = bx.copy(), by.copy(), bz.copy()
        fx, fy, fz = _force(ox, oy, oz, cbx, cby, cbz, div_b, omega2, bx, by, bz, x, y, z)
        localdt = dt
        done = False
        # 自适应步长：内点演化，目标函数下降则接受，否则减半重试
        while (localdt > dt / 1.0e4) and not done:
            sl = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz - 1))
            bx[sl] = tbx[sl] + fx[sl] * localdt
            by[sl] = tby[sl] + fy[sl] * localdt
            bz[sl] = tbz[sl] + fz[sl] * localdt
            cbx, cby, cbz, div_b, ox, oy, oz, b2, omega2 = _vector_ops(wf, x, y, z, bx, by, bz)
            local_l = _obj_funct(bx, by, bz, b2, omega2, dx, dy, dz)
            if abs((local_l - l_value) / l_value) < afd:
                if verbose:
                    print(f"  converged at iter {i}")
                return _to_numpy(xp.stack([bx, by, bz], axis=-1)).astype(np.float32)
            if local_l < l_value:
                done = True
            else:
                bx, by, bz = tbx.copy(), tby.copy(), tbz.copy()
                cbx, cby, cbz, div_b, ox, oy, oz, b2, omega2 = _vector_ops(wf, x, y, z, bx, by, bz)
                localdt /= 2.0
        if localdt <= dt / 1.0e4:
            if verbose:
                print(f"  stalled at iter {i}")
            break
        if local_l < l_value:
            l_value = local_l
        if verbose and i % 20 == 0:
            print(f"  iter {i}: L={local_l:.6e}")

    return _to_numpy(xp.stack([bx, by, bz], axis=-1)).astype(np.float32)


def nlfff_extrapolate(bx0, by0, bz0, height, iterations=200, dt=1.0e-5,
                      potlin=1, verbose=False, backend="cpu"):
    """完整 NLFFF-opt 流程：LFFF 初始化 -> Wheatland 优化。"""
    from benchmark.methods.lfff import linear_force_free
    b_init = linear_force_free(bx0, by0, bz0, height, potlin=potlin)
    return optimize_nlfff(b_init, iterations=iterations, dt=dt, verbose=verbose,
                          backend=backend)
