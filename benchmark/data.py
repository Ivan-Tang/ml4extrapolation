"""统一数据接口：把不同来源的磁场数据加载为 MagneticField。

- Low & Lou 解析场（服务器 /data1/yiwen/rtmag/{train,test}_lowlou/）：.npz，key='b'
- 解析场即时生成（无数据时本地验证骨架用）：nf2.data.analytical_field.get_analytic_b_field
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np

from benchmark.field import MagneticField


def load_lowlou_npz(path) -> MagneticField:
    """加载单个 Low & Lou .npz 解析场。

    npz 内 key 'b'，形状 [nx, ny, nz, 3]，z=0 为边界，整 cube 为 ground truth。
    与 rtmag LowLouDataset 一致，假设单位网格间距。
    """
    path = Path(path)
    b = np.load(path)["b"].astype(np.float32)
    return MagneticField(b=b, dx=1.0, dy=1.0, dz=1.0, meta={"name": path.stem, "source": "lowlou"})


def load_lowlou_testset(directory) -> list[MagneticField]:
    """加载目录下所有 Low & Lou .npz 样本（递归）。"""
    files = sorted(Path(directory).glob("**/*.npz"))
    if not files:
        raise FileNotFoundError(f"目录下未找到 .npz 文件: {directory}")
    return [load_lowlou_npz(f) for f in files]


def make_analytic_field(n=1, m=1, l=0.3, psi=np.pi / 4, resolution=64,
                        bounds=(-1, 1, -1, 1, 0, 2)) -> MagneticField:
    """即时生成 Low & Lou 解析场（本地无数据时验证骨架）。

    包装 nf2.data.analytical_field.get_analytic_b_field，返回 ground truth cube。
    """
    from nf2.data.analytical_field import get_analytic_b_field

    b = get_analytic_b_field(n=n, m=m, l=l, psi=psi, resolution=resolution, bounds=list(bounds))
    return MagneticField(
        b=b.astype(np.float32), dx=1.0, dy=1.0, dz=1.0,
        meta={"name": f"analytic_n{n}_m{m}", "source": "analytic"},
    )


# ---- 真实 SHARP 数据（HMI CEA，无 3D ground truth，仅自洽指标）----

def load_isee_nc(path, bin: int = 4) -> MagneticField:
    """读 ISEE NLFFF 数据库的 .nc（真实 AR 3D NLFFF 伪真值）。

    每文件含 NLFFF 场 Bx/By/Bz（+ 势场）。原生分辨率很大（如 513×257×257），
    bin>1 用块平均降采样到可跑尺寸。返回 [nx,ny,nz,3] 伪真值容器；底面即外推边界。
    """
    from rtmag.process.load_isee import load_xyz_b_bp
    from astropy.nddata import block_reduce
    x, y, z, b, bp = load_xyz_b_bp(str(path))  # b: [nx,ny,nz,3]
    if bin > 1:
        nx, ny, nz = (s - s % bin for s in b.shape[:3])
        b = block_reduce(b[:nx, :ny, :nz], (bin, bin, bin, 1), np.mean)
    # 裁到偶数水平尺寸（ISEE 含周期重复点；UNO/Fourier 算子需偶数）
    b = b[: b.shape[0] // 2 * 2, : b.shape[1] // 2 * 2]
    dx = float(x[1] - x[0]) * bin
    return MagneticField(b=b.astype(np.float32), dx=dx, dy=dx, dz=dx,
                         meta={"name": Path(path).stem, "source": "isee"})


def load_pynlfff_hdf(path) -> MagneticField:
    """读 pynlfff 数据集的 3D NLFFF cube（hdf5，dataset 'Bxyz' 形状 (3,Nx,Ny,Nz)）。

    转成统一容器 [nx,ny,nz,3]（分量序 Bx,By,Bz）。这些是已发表的 NLFFF 外推参考解，
    benchmark 中作为「伪真值」使用（论文须注明非观测真值）。
    """
    import h5py
    path = Path(path)
    with h5py.File(path, "r") as hf:
        bxyz = np.array(hf["Bxyz"])  # (3, Nx, Ny, Nz)
    b = bxyz.transpose(1, 2, 3, 0).astype(np.float32)  # [Nx, Ny, Nz, 3]
    return MagneticField(b=b, meta={"name": path.stem, "source": "pynlfff"})


def find_sharp_files(data_dir, time_str) -> dict:
    """按时刻定位 SHARP 的 Bp/Bt/Br FITS 路径。time_str 如 '20210419_000000'。"""
    out = {}
    for comp in ("Bp", "Bt", "Br"):
        matches = glob.glob(os.path.join(data_dir, f"*{time_str}*{comp}.fits"))
        if not matches:
            raise FileNotFoundError(f"未找到 {comp} @ {time_str} in {data_dir}")
        out[comp] = sorted(matches)[0]
    return out


def list_sharp_times(data_dir) -> list[str]:
    """列出 SHARP 目录里所有可用时刻串（按 Br 文件解析，去重排序）。"""
    times = []
    for f in glob.glob(os.path.join(data_dir, "*Br.fits")):
        for part in os.path.basename(f).split("."):
            if part.endswith("_TAI") and len(part) == 19:  # 20210419_000000_TAI
                times.append(part.replace("_TAI", ""))
                break
    return sorted(set(times))


def load_sharp_boundary(fits_path: dict, bin: int = 1, target=None) -> np.ndarray:
    """读 SHARP Bp/Bt/Br -> 底边界 [nx, ny, 3]，分量序 (Bx,By,Bz)=(Bp,-Bt,Br)（NF2 约定）。

    bin>1 用块平均降采样；target=(nx,ny) 时插值到该分辨率（供 ML 算子，分辨率/量级多半分布外）。
    """
    from astropy.io import fits as afits

    p = np.nan_to_num(afits.getdata(fits_path["Bp"]).astype(np.float32))
    t = np.nan_to_num(afits.getdata(fits_path["Bt"]).astype(np.float32))
    r = np.nan_to_num(afits.getdata(fits_path["Br"]).astype(np.float32))
    b = np.stack([p, -t, r], axis=-1)  # [H, W, 3]
    if bin > 1:
        from astropy.nddata import block_reduce
        b = block_reduce(b, (bin, bin, 1), np.mean)
    if target is not None:
        from scipy.ndimage import zoom
        zy, zx = target[0] / b.shape[0], target[1] / b.shape[1]
        b = np.stack([zoom(b[..., k], (zy, zx), order=1) for k in range(3)], axis=-1)
    return b.astype(np.float32)
