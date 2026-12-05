#!/usr/bin/env python3
"""为幻灯片生成图片:数据可视化(LL/TD/ISEE)+ 指标公式 PNG(LaTeX 质量)。
无中文(服务器缺中文字体)——标题由 HTML 加。输出 /tmp/slidefigs/。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

OUT = "/tmp/slidefigs"
os.makedirs(OUT, exist_ok=True)
DARK = "#0a0e1a"


def _trace_bidir(b, seed, steps=400, dl=0.4):
    """双向追踪磁力线(沿 +B 和 -B),拼成完整 loop。"""
    nx, ny, nz, _ = b.shape
    halves = []
    for sign in (1, -1):
        p = np.array(seed, float); pts = [p.copy()]
        for _ in range(steps):
            ix, iy, iz = np.clip(p.astype(int), 0, [nx - 1, ny - 1, nz - 1])
            v = b[ix, iy, iz] * sign
            n = np.linalg.norm(v)
            if n < 1e-6:
                break
            p = p + dl * v / n
            if not (0 <= p[0] < nx - 1 and 0 <= p[1] < ny - 1 and 0.0 <= p[2] < nz - 1):
                break
            pts.append(p.copy())
        halves.append(np.array(pts))
    line = np.vstack([halves[0][::-1], halves[1][1:]]) if len(halves[1]) > 1 else halves[0]
    return line if len(line) > 8 else None


def field_fig(path, color, out, n_lines=60):
    """3D 磁力线 + 底面 Bz(无标题)。种子取 Bz 强场点。"""
    d = np.load(path); b = d["b"].astype(float)
    nx, ny, nz, _ = b.shape
    fig = plt.figure(figsize=(5, 4.4), facecolor=DARK)
    ax = fig.add_subplot(111, projection="3d", facecolor=DARK)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    bz = b[:, :, 0, 2]
    vmax = np.percentile(np.abs(bz), 99) + 1e-6
    ax.contourf(X, Y, bz, zdir="z", offset=0, levels=24, cmap="RdBu_r",
                vmin=-vmax, vmax=vmax, alpha=0.85)
    strong = np.argwhere(np.abs(bz) > 0.25 * np.abs(bz).max())
    rng = np.random.default_rng(1)
    sel = strong[rng.choice(len(strong), min(n_lines, len(strong)), replace=False)]
    zmax = 0
    for q in sel:
        ln = _trace_bidir(b, [q[0], q[1], 1.0])
        if ln is not None:
            ax.plot(ln[:, 0], ln[:, 1], ln[:, 2], color=color, lw=0.9, alpha=0.65)
            zmax = max(zmax, ln[:, 2].max())
    ax.set_xlim(0, nx); ax.set_ylim(0, ny); ax.set_zlim(0, max(nz * 0.45, zmax * 1.1))
    ax.set_axis_off()
    ax.view_init(elev=18, azim=-65)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out, dpi=140, facecolor=DARK, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print("saved", out, len(sel), "seeds", flush=True)


def magnetogram_fig(path, out):
    """ISEE 光球 Bz magnetogram(无标题)。"""
    d = np.load(path); b = d["b"].astype(float)
    bz = b[:, :, 0, 2]
    vmax = np.percentile(np.abs(bz), 99) + 1e-6
    fig, ax = plt.subplots(figsize=(5, 3.2), facecolor=DARK)
    ax.imshow(bz.T, origin="lower", cmap="gray", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out, dpi=140, facecolor=DARK, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print("saved", out, flush=True)


def formula_png(latex, out, w=4.5, h=0.95, fs=24):
    fig = plt.figure(figsize=(w, h))
    fig.text(0.02, 0.5, latex, fontsize=fs, color="white", va="center", ha="left")
    fig.savefig(out, dpi=150, transparent=True, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", out, flush=True)


def collapse_fig(out):
    """单边界 vs 多高度 oracle 的逐层 C_vec(展示体内信息不足→多高度补上)。"""
    import torch
    import benchmark.fno3d as Fmod
    from benchmark.fno3d import _build_model, _make_cond
    from benchmark.diffusion3d import slog, c_vec
    dev = "cuda"
    d = np.load("/data1/yiwen/isee_heldout/11158.npz")
    b = slog(d["b"].astype(np.float32)); nz = b.shape[2]
    gt = np.transpose(b, (3, 0, 1, 2))
    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor=DARK); ax.set_facecolor(DARK)
    curves = {}
    for tag, ck, hs, col in [("single boundary (z0 only)", "/data1/yiwen/ufno_d1.pt", [0], "#ff6b6b"),
                             ("multi-height (z0,z16,z32)", "/data1/yiwen/ufno_oracle_0_16_32.pt", [0, 16, 32], "#5bd6a0")]:
        c = torch.load(ck, map_location=dev); cfg = c["cfg"]
        Fmod._HEIGHTS = cfg.get("heights", hs)
        m = _build_model(cfg["arch"], cfg["width"], cfg["modes"], cfg["layers"], cfg["z_pad"], cfg.get("n_ufourier", 2)).to(dev)
        m.load_state_dict(c["model"]); m.eval()
        with torch.no_grad():
            pred = m(torch.from_numpy(_make_cond(gt)).to(dev)[None])[0].cpu().numpy()
        cv = [c_vec(pred[:, :, :, z], gt[:, :, :, z]) for z in range(nz)]
        curves[tag] = cv
        ax.plot(range(nz), cv, color=col, lw=3.4, label=tag)
    # 标注单边界曲线的凹陷位置(磁绳/强电流体所在高度)
    sb = curves["single boundary (z0 only)"]
    zdip = int(np.argmin(sb[2:30])) + 2
    ax.scatter([zdip], [sb[zdip]], s=140, facecolor="none", edgecolor="#ffd166", lw=3, zorder=5)
    ax.annotate(f"collapse  z≈{zdip}\n(flux-rope / strong-current body)",
                xy=(zdip, sb[zdip]), xytext=(zdip + 10, sb[zdip] - 0.04),
                color="#ffd166", fontsize=15, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#ffd166", lw=2.2))
    ax.set_xlabel("height layer  z   (grid index, dx = 2.12 per cell)", color="#e3e9f5", fontsize=17)
    ax.set_ylabel(r"$C_{\rm vec}$  per layer", color="#e3e9f5", fontsize=18)
    ax.tick_params(colors="#cdd5e6", labelsize=14); ax.grid(alpha=0.2, color="#5a6788")
    for s in ax.spines.values():
        s.set_color("#3a4660")
    ax.legend(facecolor="#161d33", edgecolor="#2a3450", labelcolor="white",
              fontsize=15, loc="lower left")
    fig.savefig(out, dpi=150, facecolor=DARK, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig); print("saved", out, "dip@z=", zdip, flush=True)


if __name__ == "__main__":
    try:
        collapse_fig(f"{OUT}/fig_collapse.png")
    except Exception as e:
        print("collapse_fig FAIL:", e, flush=True)
    field_fig("/data1/yiwen/ll_test/ll_m1_psi0.7.npz", "#4ecdc4", f"{OUT}/fig_ll.png")
    field_fig("/data1/yiwen/td_test/td_twist_1.2.npz", "#ff8c42", f"{OUT}/fig_td.png")
    magnetogram_fig("/data1/yiwen/isee_heldout/11158.npz", f"{OUT}/fig_isee.png")
    formula_png(r"$C_{\rm vec}=\dfrac{\sum_i \mathbf{B}_i\cdot\mathbf{b}_i}{\sqrt{\sum_i|\mathbf{B}_i|^2\,\sum_i|\mathbf{b}_i|^2}}$", f"{OUT}/eq_cvec.png")
    formula_png(r"$C_{\rm cs}=\dfrac{1}{N}\sum_i \dfrac{\mathbf{B}_i\cdot\mathbf{b}_i}{|\mathbf{B}_i|\,|\mathbf{b}_i|}$", f"{OUT}/eq_ccs.png")
    formula_png(r"$\mathrm{CW}_{\sin\theta}=\dfrac{\sum_i |\mathbf{J}_i\times\mathbf{B}_i|}{\sum_i |\mathbf{J}_i|\,|\mathbf{B}_i|}$", f"{OUT}/eq_cwsin.png")
    formula_png(r"$l_2=\sqrt{\dfrac{\sum_i|\mathbf{b}_i-\mathbf{B}_i|^2}{\sum_i|\mathbf{B}_i|^2}}$", f"{OUT}/eq_l2.png")
    formula_png(r"$\epsilon_{\rm free}=\dfrac{|E_{\rm free}^{\rm pred}-E_{\rm free}^{\rm true}|}{E_{\rm free}^{\rm true}}$", f"{OUT}/eq_efree.png")
    print("ALL_FIGS_DONE", flush=True)
