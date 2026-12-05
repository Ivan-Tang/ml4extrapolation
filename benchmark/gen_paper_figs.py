#!/usr/bin/env python3
"""Generate publication-quality figures for docs/paper_draft.md.

All quantitative panels are computed from the archived CSV result files in
``docs/`` (no hard-coded performance numbers except the two LL entries that
were never dumped to CSV: NF2 0.997 and PF2nlfff 0.980, taken from
``docs/results.md`` §5.7.1).  The LL and TD cubes are generated on the fly from
their analytic definitions; the real-AR panel uses a local SHARP Br FITS file.

Usage::

    python benchmark/gen_paper_figs.py

Outputs ``docs/figs/fig{1,2,3,4,6,8}_*.{pdf,png}``.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, ConnectionPatch
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
DOCS = ROOT / "docs"

sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

C = {
    "rtmag": "#0072B2",
    "ours": "#009E73",
    "perar": "#E69F00",
    "sky": "#56B4E9",
    "pot": "#999999",
    "violet": "#CC79A7",
    "red": "#D55E00",
    "ink": "#222222",
}


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {name}.pdf/.png", flush=True)


def _rows(name: str):
    with open(DOCS / name, newline="") as f:
        return list(csv.DictReader(f))


def _mean(name: str, method: str | None = None, col: str = "C_vec") -> float:
    rows = _rows(name)
    if method is not None:
        rows = [r for r in rows if r["method"] == method]
    return float(np.mean([float(r[col]) for r in rows]))


def _multifile(pattern: str, col: str = "C_vec") -> list[float]:
    vals = []
    for p in sorted(DOCS.glob(pattern)):
        vals += [float(r[col]) for r in _rows(p.name)]
    return vals


# --------------------------------------------------------------------------
# field-line helpers
# --------------------------------------------------------------------------
def _trace_bidir(b: np.ndarray, seed, steps=320, dl=0.55):
    nx, ny, nz, _ = b.shape
    halves = []
    for sign in (1, -1):
        p = np.array(seed, float)
        pts = [p.copy()]
        for _ in range(steps):
            ix, iy, iz = np.clip(p.astype(int), 0, [nx - 1, ny - 1, nz - 1])
            v = b[ix, iy, iz] * sign
            n = np.linalg.norm(v)
            if n < 1e-9:
                break
            p = p + dl * v / n
            if not (0 <= p[0] < nx - 1 and 0 <= p[1] < ny - 1 and 0 <= p[2] < nz - 1):
                break
            pts.append(p.copy())
        halves.append(np.array(pts))
    line = np.vstack([halves[0][::-1], halves[1][1:]]) if len(halves[1]) > 1 else halves[0]
    return line if len(line) > 10 else None


def _field_lines(b: np.ndarray, n_lines=64):
    bmag = np.linalg.norm(b, axis=-1)
    nz = b.shape[2]
    zlo, zhi = int(0.10 * nz), int(0.75 * nz)
    sub = bmag[:, :, zlo:zhi]
    strong = np.argwhere(sub > 0.45 * sub.max())
    if len(strong) == 0:
        strong = np.argwhere(bmag > 0.45 * bmag.max())
        zlo = 0
    rng = np.random.default_rng(0)
    pick = strong[rng.choice(len(strong), min(n_lines, len(strong)), replace=False)]
    lines = []
    for q in pick:
        ln = _trace_bidir(b, [q[0], q[1], q[2] + zlo], steps=600, dl=0.40)
        if ln is not None:
            lines.append(ln)
    return lines


def _plot_3d(ax, lines, color, elev=20, azim=-60, lw=0.55):
    for ln in lines:
        ax.plot(ln[:, 0], ln[:, 1], ln[:, 2], color=color, lw=lw, alpha=0.60)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    if lines:
        pts = np.vstack(lines)
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.06 * (hi - lo + 1e-6)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
        ax.set_box_aspect(tuple(hi - lo + 1e-6))


# --------------------------------------------------------------------------
# Fig 1: three truth domains
# --------------------------------------------------------------------------
def fig1_domains():
    from benchmark.gen_td_testset import td_b_field

    b_td, _ = td_b_field(res=64, I0=1.2)

    # LL requires the external rtmag package
    rtmag_root = None
    for p in Path(__file__).resolve().parents:
        cand = p / "rtmag"
        if (cand / "rtmag" / "process" / "paper" / "analytical_field.py").exists():
            rtmag_root = cand
            break
    if rtmag_root is None:
        raise FileNotFoundError("rtmag repository not found (needed for the LL panel)")
    sys.path.insert(0, str(rtmag_root))
    from rtmag.process.paper.analytical_field import get_analytic_b_field

    b_ll = get_analytic_b_field(n=1, m=1, l=0.3, psi=0.7).astype(np.float32)

    fig = plt.figure(figsize=(7.1, 2.55))
    ax1 = fig.add_axes([0.005, 0.02, 0.30, 0.86], projection="3d")
    ax2 = fig.add_axes([0.315, 0.02, 0.30, 0.86], projection="3d")
    ax3 = fig.add_axes([0.655, 0.16, 0.26, 0.62])

    _plot_3d(ax1, _field_lines(b_ll), C["rtmag"])
    _plot_3d(ax2, _field_lines(b_td), C["red"], elev=18, azim=-68)
    ax1.set_title("(a) LL: force-free", pad=0)
    ax2.set_title("(b) TD: non-force-free", pad=0)

    from astropy.io import fits

    rel = ("data/202104190000-202104200000-12816/"
           "hmi.sharp_cea_720s.7570.20210419_000000_TAI.Br.fits")
    candidates = [ROOT / rel] + [p / rel for p in ROOT.parents]
    sharp = next((p for p in candidates if p.exists()), None)
    if sharp is None:
        raise FileNotFoundError(f"SHARP Br FITS not found (tried {rel} under {ROOT} and parents)")
    br = fits.getdata(sharp).astype(float)
    vmax = np.nanpercentile(np.abs(br), 99.5)
    im = ax3.imshow(br, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    interpolation="nearest", aspect="equal")
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_title("(c) Real AR: SHARP 7570", pad=3)
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.02)
    cb.set_label(r"$B_r$ [G]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    save(fig, "fig1_domains")


# --------------------------------------------------------------------------
# Fig 2: ISEE benchmark
# --------------------------------------------------------------------------
def fig2_isee():
    folds = [_mean(f"fb_cnf{i}.csv") for i in range(5)]
    cnf_mean, cnf_std = float(np.mean(folds)), float(np.std(folds, ddof=1))

    data = [
        ("RTMAG", _mean("fb_rtmag.csv"), 0.0, C["rtmag"]),
        ("NLFFF-opt", _mean("fb_peraR.csv", "nlfff_opt"), 0.0, C["sky"]),
        ("CNF$^2$", cnf_mean, cnf_std, C["ours"]),
        ("Potential", _mean("fb_pot.csv"), 0.0, C["pot"]),
        ("NF2", _mean("fb_peraR.csv", "nf2"), 0.0, C["perar"]),
        ("PF2nlfff", _mean("fb_peraR.csv", "pf2nlfff"), 0.0, C["red"]),
    ]

    fig, ax = plt.subplots(figsize=(3.45, 2.55), constrained_layout=True)
    y = np.arange(len(data))
    for i, (name, val, err, col) in enumerate(data):
        ax.barh(i, val, height=0.64, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        if err > 0:
            ax.errorbar(val, i, xerr=err, fmt="none", ecolor=C["ink"],
                        capsize=0, lw=1.0, zorder=4)
        label = f"{val:.3f}" if err == 0 else f"{val:.3f} ± {err:.3f}"
        if err > 0:
            ax.text(val, i - 0.36, label, va="bottom", ha="center", fontsize=7.4,
                    color=C["ink"], zorder=5)
        else:
            ax.text(val + 0.004, i, label, va="center", ha="left", fontsize=7.6,
                    color=C["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels([d[0] for d in data])
    ax.invert_yaxis()
    ax.set_xlim(0.70, 0.995)
    ax.set_xlabel(r"$C_{\mathrm{vec}}$  (higher is better)")
    ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig2_isee_benchmark")


# --------------------------------------------------------------------------
# Fig 3: truth-dependent ranking (slope graph)
# --------------------------------------------------------------------------
def fig3_ranking():
    td = {
        "RTMAG-LowLou": _mean("fb_td_rtmag_lowlou.csv"),
        "NF2": _mean("fb_td_peraR.csv", "nf2"),
        "CNF$^2$": _mean("fb_td_cnf.csv"),
        "NLFFF-opt": _mean("fb_td_peraR.csv", "nlfff_opt"),
        "Potential": _mean("fb_td_pot.csv"),
        "RTMAG-ISEE": _mean("fb_td_rtmag_isee.csv"),
        "PF2nlfff": _mean("fb_td_peraR.csv", "pf2nlfff"),
    }
    # NF2 / PF2nlfff on LL are not in the archived CSV; values from results.md §5.7.1
    ll = {
        "RTMAG-LowLou": _mean("fb_ll_rtmag_lowlou.csv"),
        "NF2": 0.997,
        "CNF$^2$": _mean("fb_ll_cnf.csv"),
        "NLFFF-opt": float(np.mean(_multifile("fb_ll_optgpu_g*.csv"))),
        "Potential": _mean("fb_ll_pot.csv"),
        "RTMAG-ISEE": _mean("fb_ll_rtmag_isee.csv"),
        "PF2nlfff": 0.980,
    }
    order = sorted(td, key=td.get, reverse=True)
    colors = {
        "RTMAG-LowLou": C["rtmag"], "RTMAG-ISEE": C["violet"],
        "NF2": C["perar"], "NLFFF-opt": C["sky"],
        "CNF$^2$": C["ours"], "Potential": C["pot"], "PF2nlfff": C["red"],
    }

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.90, wspace=1.05)

    for name in order:
        yl, yr = td[name], ll[name]
        axL.scatter(0, yl, s=48, color=colors[name], edgecolor="white",
                    linewidth=0.5, zorder=4)
        axR.scatter(0, yr, s=48, color=colors[name], edgecolor="white",
                    linewidth=0.5, zorder=4)
        con = ConnectionPatch(xyA=(0, yl), coordsA=axL.transData,
                              xyB=(0, yr), coordsB=axR.transData,
                              color=colors[name], lw=1.0, alpha=0.75, zorder=2)
        fig.add_artist(con)

    for ax in (axL, axR):
        ax.set_xlim(-0.25, 0.25)
        ax.set_xticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#dddddd", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylabel(r"$C_{\mathrm{vec}}$")
    axR.spines["left"].set_visible(False)
    axR.set_yticks([])
    axR.set_ylabel("")
    axL.set_ylim(0.20, 0.51)
    axR.set_ylim(0.70, 1.01)
    axL.set_title("TD (non-force-free)", pad=6)
    axR.set_title("LL (force-free)", pad=6)

    handles = [Line2D([0], [0], marker="o", color=colors[n], lw=1.0, ms=5,
                      label=n) for n in order]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=7.0, handlelength=1.2,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.22, top=0.90, wspace=0.55)
    save(fig, "fig3_rank_reversal")


# --------------------------------------------------------------------------
# Fig 4: U-FNO schematic
# --------------------------------------------------------------------------
def fig4_ufno():
    fig, ax = plt.subplots(figsize=(7.1, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=7.6, dashed=False):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.04,rounding_size=0.10",
                           fc=fc, ec=ec, lw=0.9,
                           linestyle="--" if dashed else "-")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=C["ink"], linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#555555", lw=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color=color, lw=lw))

    # input
    box(0.05, 0.85, 1.50, 1.45, "B(x,y,0)\n+ z-coord\n(4 ch)", "#eef4fb", C["rtmag"])
    arrow(1.60, 1.58, 2.15, 1.58)

    # U-FNO block
    block = FancyBboxPatch((2.20, 0.30), 4.25, 2.60,
                           boxstyle="round,pad=0.04,rounding_size=0.12",
                           fc="#f7fbf9", ec=C["ours"], lw=1.0, linestyle="--")
    ax.add_patch(block)
    ax.text(4.325, 2.72, "U-FNO block  × 4", ha="center", va="center",
            fontsize=8, color=C["ours"], fontweight="bold")

    box(2.40, 1.78, 3.85, 0.66,
        "Spectral conv  (16 modes)\nglobal low-frequency", "#eaf4fd", C["rtmag"], fs=7.4)
    box(2.40, 0.88, 3.85, 0.66,
        "UNet branch  (last 2 layers)\nlocal high-frequency", "#eaf7f0", C["ours"], fs=7.4)

    # plus
    ax.add_patch(Circle((6.72, 1.57), 0.17, fc="white", ec=C["red"], lw=1.2, zorder=5))
    ax.text(6.72, 1.57, "+", ha="center", va="center", fontsize=13,
            color=C["red"], zorder=6)
    arrow(6.28, 2.11, 6.58, 1.68)
    arrow(6.28, 1.21, 6.58, 1.46)

    arrow(6.92, 1.57, 7.42, 1.57)
    box(7.47, 0.85, 2.48, 1.45,
        "Projection\n→ B(x,y,z)\n(3 ch)", "#fdf1ec", C["red"], fs=7.8)

    save(fig, "fig4_ufno")


# --------------------------------------------------------------------------
# Fig 5: TD per-layer diagnostics
# --------------------------------------------------------------------------
def fig5_td_layers():
    rows = _rows("diag_td_layers.csv")
    z = np.array([int(r["z"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.7),
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.32})
    fig.subplots_adjust(left=0.075, right=0.93, bottom=0.20, top=0.95)

    series = [
        ("potential", "Potential", C["pot"]),
        ("nlfff_opt", "NLFFF-opt", C["sky"]),
        ("rtmag", "RTMAG", C["rtmag"]),
        ("cnf", "CNF$^2$", C["ours"]),
    ]
    for key, label, col in series:
        y = np.array([float(r[f"cvec_td_{key}"]) for r in rows])
        ax1.plot(z, y, color=col, lw=1.5, label=label)
    ax1.axvspan(12, 24, color="#ececec", zorder=0)
    ax1.text(18, 0.92, "current-carrying\nbody", ha="center", va="top",
             fontsize=7.2, color="#555555")
    ax1.set_xlim(0, 63)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Height layer  $z$  (grid index)")
    ax1.set_ylabel(r"$C_{\mathrm{vec}}$  (TD)")
    ax1.grid(axis="y", color="#dddddd", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7.0,
               ncol=2, loc="upper right")

    ax2.plot(z, [float(r["gt_Jmag"]) for r in rows], color=C["red"], lw=1.5,
             label=r"$|J|$ (truth)")
    ax2.set_xlim(0, 63)
    ax2.set_xlabel("Height layer  $z$  (grid index)")
    ax2.set_ylabel(r"$|J|$  (arb. units)", color=C["red"])
    ax2.tick_params(axis="y", colors=C["red"])
    ax2.grid(axis="y", color="#dddddd", lw=0.6)
    ax2.set_axisbelow(True)

    ax2b = ax2.twinx()
    ax2b.plot(z, [float(r["gt_CWsin"]) for r in rows], color="#555555",
              lw=1.3, ls="--", label=r"$CW\sin\theta$ (truth)")
    ax2b.set_ylim(0.80, 1.00)
    ax2b.set_ylabel(r"$CW\sin\theta$")

    for ax in (ax1, ax2, ax2b):
        ax.spines["top"].set_visible(False)
    for ax in (ax1, ax2):
        ax.spines["right"].set_visible(False)

    lines = ax2.get_lines() + ax2b.get_lines()
    ax2.legend(lines, [l.get_label() for l in lines], frameon=False,
               fontsize=7.0, loc="lower left")
    save(fig, "fig5_td_layers")


# --------------------------------------------------------------------------
# Fig 6: multi-height gain
# --------------------------------------------------------------------------
def fig6_gain():
    x = np.arange(4)
    y = np.array([0.954, 0.990, 0.993, 0.994])
    labels = ["0\n($z_0$)", "+1\n($z_{16}$)", "+2\n($z_{32}$)", "+3\n($z_{48}$)"]

    fig, ax = plt.subplots(figsize=(3.45, 2.65), constrained_layout=True)
    ax.plot(x, y, "-o", color=C["ours"], lw=1.8, ms=6, mfc="white",
            mew=1.4, zorder=3)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.3f}", (xi, yi), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.6)
    ax.annotate("+0.036\n(86% of total)", (0.5, 0.972), ha="center",
                fontsize=7.4, color=C["red"])
    ax.annotate("+0.003", (1.5, 0.9892), ha="center", fontsize=7.2, color="#555555")
    ax.annotate("+0.001", (2.5, 0.9912), ha="center", fontsize=7.2, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(0.948, 0.997)
    ax.set_xlabel("Input height layers")
    ax.set_ylabel(r"$C_{\mathrm{vec}}$  (ISEE test)")
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig6_gain")


# --------------------------------------------------------------------------
# Fig 7: EUV comparison, re-laid out from the archived composite
# --------------------------------------------------------------------------
def fig7_euv():
    from PIL import Image

    src = ROOT / "docs" / "assets" / "euv_AR11158.png"
    if not src.exists():
        print(f"skip fig7: {src} not found", flush=True)
        return
    im = Image.open(src)
    boxes = [
        (131, 144, 1286, 731),     # AIA 171 + Bz contours
        (1513, 144, 2668, 731),    # potential
        (131, 802, 1286, 1389),    # CNF^2
        (1513, 802, 2668, 1389),   # CNF^2-refine
    ]
    labels = ["(a) AIA 171 + $B_z$", "(b) Potential (33.3$^\\circ$)",
              "(c) CNF$^2$ (49.6$^\\circ$)", "(d) CNF$^2$-refine (35.8$^\\circ$)"]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.0))
    for ax, box, lab in zip(axes.flat, boxes, labels):
        ax.imshow(im.crop(box), interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(lab, fontsize=8.5, pad=3)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.94,
                        wspace=0.02, hspace=0.14)
    save(fig, "fig7_euv")


# --------------------------------------------------------------------------
# Fig 9: per-AR distribution
# --------------------------------------------------------------------------
def fig9_perar():
    def ar_map(name, method=None):
        rows = _rows(name)
        if method is not None:
            rows = [r for r in rows if r["method"] == method]
        return {r["AR"]: float(r["C_vec"]) for r in rows}

    maps = {
        "RTMAG": ar_map("fb_rtmag.csv"),
        "Potential": ar_map("fb_pot.csv"),
        "NLFFF-opt": ar_map("fb_peraR.csv", "nlfff_opt"),
        "NF2": ar_map("fb_peraR.csv", "nf2"),
        "PF2nlfff": ar_map("fb_peraR.csv", "pf2nlfff"),
    }
    folds = [ar_map(f"fb_cnf{i}.csv") for i in range(5)]
    ars = sorted(set.intersection(*[set(m) for m in folds]))
    maps["CNF$^2$"] = {a: float(np.mean([m[a] for m in folds])) for a in ars}

    order = sorted(maps, key=lambda k: np.median(list(maps[k].values())),
                   reverse=True)
    colors = {
        "RTMAG": C["rtmag"], "NLFFF-opt": C["sky"], "CNF$^2$": C["ours"],
        "Potential": C["pot"], "NF2": C["perar"], "PF2nlfff": C["red"],
    }
    data = [list(maps[k].values()) for k in order]

    fig, ax = plt.subplots(figsize=(7.1, 2.75), constrained_layout=True)
    parts = ax.violinplot(data, showextrema=False, widths=0.78)
    for body, key in zip(parts["bodies"], order):
        body.set_facecolor(colors[key])
        body.set_edgecolor(colors[key])
        body.set_alpha(0.30)
        body.set_linewidth(0.8)
    ax.boxplot(data, widths=0.16, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor="white", edgecolor="#444444", lw=0.8),
               medianprops=dict(color="black", lw=1.0),
               whiskerprops=dict(color="#444444", lw=0.8),
               capprops=dict(color="#444444", lw=0.8))
    rng = np.random.default_rng(0)
    for i, (vals, key) in enumerate(zip(data, order)):
        x = i + 1 + rng.normal(0, 0.045, len(vals))
        ax.scatter(x, vals, s=3.0, color=colors[key], alpha=0.45, lw=0)

    ax.set_xticks(np.arange(1, len(order) + 1))
    ax.set_xticklabels([f"{k}\n{np.median(v):.3f}" for k, v in zip(order, data)])
    ax.set_ylim(0.40, 1.00)
    ax.set_ylabel(r"$C_{\mathrm{vec}}$  (per AR)")
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig9_perar")


# --------------------------------------------------------------------------
# Fig 8: speed-accuracy Pareto
# --------------------------------------------------------------------------
def fig8_pareto():
    rows = _rows("pareto_strict.csv")
    groups = {}
    for r in rows:
        groups.setdefault(r["method"], []).append(
            (float(r["time_s"]), float(r["C_vec"]), r["setting"]))

    fig, ax = plt.subplots(figsize=(3.55, 3.45), constrained_layout=False)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.30, top=0.97)
    styles = {
        "cnf_refine": ("-o", C["ours"], "CNF$^2$-refine", 4.2),
        "nf2": ("-s", C["perar"], "NF2", 4.2),
        "nlfff_opt": ("-^", C["sky"], "NLFFF-opt", 4.2),
        "rtmag": ("*", C["rtmag"], "RTMAG", 10.0),
        "cnf": ("P", C["violet"], "CNF$^2$", 6.0),
        "pf2nlfff": ("D", C["red"], "PF2nlfff", 5.0),
        "potential": ("o", C["pot"], "Potential", 5.0),
        "lfff": ("X", "#777777", "LFFF", 5.0),
    }
    for name, pts in groups.items():
        pts = sorted(pts)
        t = [p[0] for p in pts]
        v = [p[1] for p in pts]
        marker, col, label, ms = styles[name]
        if len(pts) > 1:
            ax.plot(t, v, marker, color=col, lw=1.3, ms=ms, label=label,
                    mfc="white" if marker in ("o", "s", "^") else col,
                    mew=1.1, zorder=3)
        else:
            ax.plot(t, v, marker, color=col, ms=ms, label=label, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.012, 1300)
    ax.set_ylim(0.74, 1.008)
    ax.set_xlabel("Wall-clock time [s]  (log scale)")
    ax.set_ylabel(r"$C_{\mathrm{vec}}$  (higher is better)")
    ax.grid(color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax.annotate("RTMAG", (0.019, 0.999), xytext=(0.030, 0.973),
                textcoords="data", fontsize=7.2, color=C["ink"],
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666"))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=6.9, handlelength=1.3,
               columnspacing=1.0, labelspacing=0.35)
    save(fig, "fig8_pareto")


if __name__ == "__main__":
    fig1_domains()
    fig2_isee()
    fig3_ranking()
    fig4_ufno()
    fig5_td_layers()
    fig6_gain()
    fig7_euv()
    fig8_pareto()
    fig9_perar()
    print("DONE", flush=True)
