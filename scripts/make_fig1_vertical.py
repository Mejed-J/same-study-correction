"""
Figure 1, vertical draft (CPU, seconds).  Proposal only: NOT used by main.tex until accepted.
Each panel is drawn alone in its own cm coordinates (12 cm wide), saved as panel_<x>.png for checking,
then the same drawing functions are stacked into the full figure.

Run:  cd same-study-correction && .venv/bin/python scripts/make_fig1_vertical.py [a b c ...]
Out:  figures/fig1_vertical/panel_{a..e}.png, fig1_vertical.{png,pdf}
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

PP = RESULTS.parent
OUT = PP / "figures" / "fig1_vertical"
OUT.mkdir(parents=True, exist_ok=True)
L = json.loads((RESULTS / "ledger.json").read_text())


def V(k):
    return L[k]["value"]


BLUE, LBLUE, DBLUE, ORANGE = "#2a78d6", "#86b6ef", "#184f95", "#eb6834"
MBLUE = "#5d97df"
GREY, MUTED, INK, INK2 = "#c3c2b7", "#898781", "#0b0b0b", "#52514e"
PALEB, PALES, PALEO, PALEG, LORANGE = "#e5effa", "#f2f7fd", "#fdf3ef", "#efefeb", "#f3b49a"
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "pdf.fonttype": 42})
W = 12.0
CM = 1 / 2.54
FS = 6.5
GAS = ["He", "H2", "CO2", "O2", "N2", "CH4"]
GLAB = ["He", "H$_2$", "CO$_2$", "O$_2$", "N$_2$", "CH$_4$"]
ax = None  # the axes being drawn on, set by draw()


# ----------------------------------------------------------------------------- primitives (cm, y downwards)
def T(x, y, s, size=FS, c=INK2, ha="left", va="center", **k):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, zorder=k.pop("zorder", 8), **k)


def box(x, y, w, h, fc="white", ec=GREY, lw=0.6, r=0.12, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def arrow(p, q, c=INK2, lw=0.8, ms=6, z=3, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, zorder=z, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def line(xs, ys, c=GREY, lw=0.6, z=2, **k):
    ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle=k.pop("cap", "butt"), **k)


def dot(x, y, r=0.07, fc=BLUE, ec="white", lw=0.4, z=5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))


def bar(x0, x1, y, c=LBLUE, lw=3.2, z=3):
    line([x0, x1], [y, y], c=c, lw=lw, z=z)


def monomer(x, y, s=0.12, c=INK, kind=0, lw=0.55, z=6, n=True):
    """Repeat-unit glyph centred at (x, y): [ ring(s) ]n.  kind 0-3 varies the rings."""
    rings = [[0.0], [-0.5, 0.5], [0.0], [-0.5, 0.5]][kind % 4]
    for dx in rings:
        cx = x + dx * s * 1.75
        pts = [(cx + s * math.cos(math.radians(30 + 60 * i)), y + s * math.sin(math.radians(30 + 60 * i)))
               for i in range(6)]
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec=c, lw=lw, zorder=z))
        if kind in (2, 3):
            ax.add_patch(Circle((cx, y), s * 0.5, fc="none", ec=c, lw=lw * 0.8, zorder=z))
    half = (max(rings) - min(rings)) * s * 1.75 / 2 + s * 1.55
    line([x - half, x + half], [y, y], c=c, lw=lw, z=z - 1)
    for sg in (-1, 1):
        bx = x + sg * half
        line([bx, bx], [y - s * 1.15, y + s * 1.15], c=c, lw=lw, z=z)
        for yy in (y - s * 1.15, y + s * 1.15):
            line([bx, bx - sg * s * 0.4], [yy, yy], c=c, lw=lw, z=z)
    if n:
        T(x + half + 0.03, y + s * 1.1, "n", size=max(3.5, s * 30), c=c, style="italic", va="center")
    return half


def title(letter, text):
    T(0.05, 0.32, letter, size=9, c=INK, weight="bold")
    T(0.42, 0.32, text, size=7.5, c=INK)


# ----------------------------------------------------------------------------- panel a: curated data
def panel_a():
    title("a", "Curated dataset")
    src = V("rows_raw_by_source")
    srcs = [("polyVERSE", src["polyverse"]), ("compilation A", src["datasetA"]), ("compilation B", src["sptiwari"])]
    ys = [1.05, 1.95, 2.85]
    for (name, k), y in zip(srcs, ys):
        for j in (2, 1, 0):  # stacked sheets
            box(0.45 + j * 0.06, y - 0.3 - j * 0.06, 0.8, 0.6, ec=GREY, lw=0.5, r=0.05, z=2 + (2 - j))
        for r in range(3):
            line([0.58, 1.12], [y - 0.15 + r * 0.15] * 2, c=LBLUE, lw=0.9, z=6)
        T(1.55, y, name, c=INK)
    for y in ys:
        arrow((3.25, y), (3.8, 1.95), c=GREY, lw=0.7, ms=5)
    fx0, fx1, ftop, fbot, nx0, nx1 = 3.9, 7.5, 0.75, 3.35, 4.85, 6.55
    ax.add_patch(Polygon([(fx0, ftop), (fx1, ftop), (nx1, fbot), (nx0, fbot)], fc=PALEB, ec=BLUE, lw=0.6, zorder=1))
    cxm = (fx0 + fx1) / 2
    steps = ["identify each polymer", "check against\noriginal papers", "correct structures,\nflag re-reports"]
    sy = [1.15, 1.95, 2.8]
    for i, (s, y) in enumerate(zip(steps, sy)):
        T(cxm, y, s, size=5.8, c=INK, ha="center", linespacing=1.05)
        if i < 2:
            yl = (sy[i] + sy[i + 1]) / 2 + 0.03
            frac = (yl - ftop) / (fbot - ftop)
            line([fx0 + frac * (nx0 - fx0) + 0.2, fx1 - frac * (fx1 - nx1) - 0.2], [yl, yl], c=LBLUE, lw=0.5,
                 ls=(0, (2, 1.5)))
    arrow((7.3, 1.95), (7.95, 1.95), c=BLUE, lw=0.9, ms=6)
    # grid: real curated values of six studies (data/fig1_example_studies.csv), colour = measured log10 P
    ex = pd.read_csv(RESULTS / "fig1_example_studies.csv")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#dbe8f8", LBLUE, BLUE, DBLUE])
    vlo, vhi = -3.5, 3.8
    gx, gy, cw, ch, gap = 8.75, 0.8, 0.48, 0.15, 0.03
    ry = []
    yy = gy
    for st, sub in ex.groupby("study", sort=False):
        y_start = yy
        for _, r in sub.iterrows():
            for c, g in enumerate(GAS):
                v = r[g]
                fc = cmap((v - vlo) / (vhi - vlo)) if pd.notna(v) else PALEG
                ax.add_patch(Rectangle((gx + c * cw + 0.03, yy), cw - 0.06, ch, fc=fc, ec="none", zorder=3))
            yy += ch + gap
        ry.append((y_start, yy - gap))
        yy += 0.05
    for y0, y1 in ry:
        line([gx - 0.08, gx - 0.08], [y0, y1], c=INK2, lw=0.7)
    for c, g in enumerate(GLAB):
        T(gx + c * cw + cw / 2, gy - 0.2, g, size=5.6, ha="center")
    T(gx - 0.32, (gy + yy) / 2, "studies", size=5.6, rotation=90, ha="center")
    # colour key, under the grid: gradient low -> high, then the "not measured" swatch
    kx, ky = gx + 0.03, yy + 0.1
    T(kx, ky + 0.1, "low", size=5.6, c=MUTED)
    bx0, bw_ = kx + 0.36, 1.05
    for i in range(30):
        ax.add_patch(Rectangle((bx0 + i * bw_ / 30, ky + 0.05), bw_ / 30 + 0.005, 0.1, fc=cmap(i / 29), ec="none"))
    T(bx0 + bw_ + 0.06, ky + 0.1, r"high $\log_{10}P$", size=5.6, c=MUTED)
    ax.add_patch(Rectangle((kx, ky + 0.33), 0.3, 0.12, fc="#dcdcd5", ec="none", zorder=4))
    T(kx + 0.38, ky + 0.39, "not measured", size=5.6, c=MUTED)
    T(1.55 + 0.0, 3.75, f"{V('values'):,} values, {V('polymers'):,} polymers, {V('studies')} studies", size=6,
      c=INK)

# ----------------------------------------------------------------------------- panel b: studies disagree
def panel_b():
    title("b", "One shift per study")
    d = pd.read_csv(RESULTS / "example_polymer_values.csv")
    order = list(d[GAS].mean(axis=1).sort_values().index)
    x0, x1, y0, y1 = 1.15, 8.3, 0.85, 3.6
    vmin, vmax = 2.25, 4.2

    def X(i):
        return x0 + 0.4 + i * (x1 - x0 - 0.8) / 5

    def Y(v):
        return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)

    for t in (2.5, 3.0, 3.5, 4.0):
        line([x0, x1], [Y(t)] * 2, c=PALEG, lw=0.5, z=0)
        line([x0 - 0.07, x0], [Y(t)] * 2, c=GREY)
        T(x0 - 0.12, Y(t), f"{t:g}", size=5.8, ha="right")
    line([x0, x0, x1], [y0, y1, y1], c=GREY)
    T(0.35, (y0 + y1) / 2, r"$\log_{10}P$ (Barrer)", size=5.8, rotation=90, ha="center")
    for i, g in enumerate(GLAB):
        T(X(i), y1 + 0.2, g, size=5.8, ha="center")
    lo, hi = order[0], order[-1]
    xs = [X(i) for i in range(6)]
    # pale band = spread between the lowest and the highest study
    ax.fill_between(xs, [Y(d.loc[lo, g]) for g in GAS], [Y(d.loc[hi, g]) for g in GAS], color=PALEB, lw=0,
                    zorder=1)
    shades = [LBLUE, MBLUE, BLUE, DBLUE]
    for k, idx in enumerate(order):
        ys = [Y(d.loc[idx, g]) for g in GAS]
        line(xs, ys, c=shades[k], lw=0.9, z=3, cap="round", solid_joinstyle="round")
        for a, b in zip(xs, ys):
            dot(a, b, r=0.05, fc=shades[k], lw=0.5)
    # one shift arrow per gas, beside the points, ends level with the lowest and highest study
    for i, g in enumerate(GAS):
        ya, yb = Y(d.loc[lo, g]), Y(d.loc[hi, g])
        xa = X(i) + 0.22
        for yy in (ya, yb):
            line([X(i) + 0.07, xa + 0.05], [yy, yy], c=MUTED, lw=0.35, z=2)
        arrow((xa, ya), (xa, yb), c=INK2, lw=0.6, ms=3.5, style="<|-|>", z=4)
    lx = x1 - 1.75
    box(lx - 0.15, 0.88, 1.85, 0.95, fc="white", ec="none", r=0.05, z=1.5)
    h = monomer(lx + 0.2, 1.1, s=0.1, kind=3)
    T(lx + 0.2 + h + 0.22, 1.1, "PIM-1", size=6, c=INK)
    arrow((lx + 0.05, 1.38), (lx + 0.05, 1.68), c=INK2, lw=0.6, ms=3.5, style="<|-|>")
    T(lx + 0.2, 1.53, "study shift", size=6)

    # callout: the measured share (ledger), as a ring
    share = V("noise_per_pair_share")["median"]
    cx, cy, R = 10.15, 2.05, 0.82
    ax.add_patch(matplotlib.patches.Wedge((cx, cy), R, 90 - 360 * share, 90, width=0.2, fc=DBLUE, ec="white",
                                          lw=0.6, zorder=3))
    ax.add_patch(matplotlib.patches.Wedge((cx, cy), R, 90, 90 - 360 * share + 360, width=0.2, fc=ORANGE, ec="white",
                                          lw=0.6, zorder=3))
    T(cx, cy - 0.03, f"{share * 100:.0f}%", size=9, c=INK, ha="center", weight="bold")
    T(cx, 3.2, "of the difference between", size=6, ha="center")
    T(cx, 3.45, "two studies is one shift", size=6, ha="center")
    T(cx, 3.7, "for all gases", size=6, ha="center")
    T(cx, 0.95, "median study pair", size=5.6, c=MUTED, ha="center")


# ----------------------------------------------------------------------------- panel c: hidden-study test
def panel_c():
    title("c", "Hidden-study test")
    cx0, cy0, dxc, dyc, cw, ch = 0.45, 1.05, 1.02, 0.72, 0.86, 0.58
    box(cx0 + 4 * dxc - 0.08, cy0 - 0.1, cw + 0.16, 3 * dyc + ch + 0.2, fc=PALEB, ec="none", r=0.1, z=0)
    for col in range(5):
        hid = col == 4
        for row in range(4):
            x, y = cx0 + col * dxc, cy0 + row * dyc
            box(x, y, cw, ch, ec=BLUE if hid else GREY, lw=1.1 if (hid and row == 1) else 0.5, r=0.08, z=2)
            for k in range(4):
                kx = x + 0.17 + k * 0.173
                if hid and k == 3:
                    dot(kx, y + ch / 2, r=0.062, fc="white", ec=ORANGE, lw=0.8)
                else:
                    dot(kx, y + ch / 2, r=0.062, fc=BLUE if hid else MUTED, lw=0.3)
    T(cx0 + 1.5 * dxc + cw / 2, cy0 - 0.25, "training studies", ha="center")
    T(cx0 + 4 * dxc + cw / 2, cy0 - 0.25, "hidden", ha="center", c=BLUE)
    yb = cy0 + 3 * dyc + ch
    mx0, my0, mw, mh = 6.35, 0.85, 5.45, 2.75
    xr = cx0 + 4 * dxc + cw + 0.08
    arrow((xr + 0.05, my0 + 0.7), (mx0 - 0.05, my0 + 0.7), c=MUTED, lw=0.8, ms=6)
    T((xr + mx0) / 2, my0 + 0.52, "train", size=6, ha="center")
    arrow((mx0 - 0.05, my0 + 2.05), (xr + 0.05, my0 + 2.05), c=BLUE, lw=0.8, ms=6)
    T((xr + mx0) / 2, my0 + 1.87, "predict", size=6, ha="center", c=BLUE)
    box(mx0, my0, mw, mh, fc=PALES, ec=BLUE, lw=0.6)
    T(mx0 + mw / 2, my0 + 0.27, "six structure models", size=6.5, c=INK, ha="center")
    icx = [mx0 + 0.95, mx0 + mw / 2, mx0 + mw - 0.95]
    iy = my0 + 1.0
    for j, dxx in enumerate((-0.3, 0, 0.3)):
        tx = icx[0] + dxx
        ax.add_patch(Polygon([(tx, iy - 0.3), (tx - 0.17, iy + 0.12), (tx + 0.17, iy + 0.12)],
                             fc=BLUE if j == 1 else LBLUE, ec="none", zorder=3))
        line([tx, tx], [iy + 0.12, iy + 0.25], c=INK2, lw=0.6)
    lay = [3, 4, 4, 1]
    pos = [[(icx[1] - 0.55 + li * 0.37, iy - 0.02 + (j - (nn - 1) / 2) * 0.16) for j in range(nn)]
           for li, nn in enumerate(lay)]
    for a_, b_ in zip(pos, pos[1:]):
        for p in a_:
            for q in b_:
                line([p[0], q[0]], [p[1], q[1]], c=LBLUE, lw=0.3)
    for layer in pos:
        for p in layer:
            dot(*p, r=0.045, fc=BLUE)
    for j in range(3):
        box(icx[2] - 0.38, iy - 0.28 + j * 0.19, 0.76, 0.13, fc=BLUE if j == 1 else LBLUE, ec="none", r=0.03, z=3)
    for lab, x in zip(["random forests", "network ensembles", "Transformers"], icx):
        T(x, iy + 0.42, lab, size=5.8, ha="center", va="top")
        T(x, iy + 0.7, "×2", size=5.8, c=MUTED, ha="center", va="top")
    yy = my0 + 2.25
    h = monomer(mx0 + 0.75, yy, s=0.1, kind=2, c=ORANGE)
    arrow((mx0 + 0.75 + h + 0.3, yy), (mx0 + 2.1, yy), c=INK2, lw=0.7, ms=5)
    T(mx0 + 2.2, yy, r"structure-only $\log_{10}P$", size=6, c=INK)


# ----------------------------------------------------------------------------- panel d: correction
def panel_d():
    title("d", "Correction from the study")
    bx0, by0, bw, bh = 0.4, 0.75, 7.75, 3.55
    box(bx0, by0, bw, bh, fc=PALES, ec=BLUE, lw=0.8)
    T(bx0 + 0.2, by0 + 0.27, "one hidden study", size=6, c=BLUE)
    T(1.05, by0 + 0.62, "anchors", size=5.8, c=MUTED, ha="center")
    T(2.75, by0 + 0.62, "measured − predicted", size=5.8, c=MUTED, ha="center")
    ay = [1.75, 2.35, 2.95, 3.55]
    err = [0.38, 0.30, 0.42, 0.22]
    wts = [1.4, 1.1, 1.8, 0.6]
    sx, sy, sw, sh = 4.5, 2.27, 1.5, 0.76
    for i, (y, e, wt) in enumerate(zip(ay, err, wts)):
        monomer(0.9, y, s=0.1, kind=i)
        dot(1.55, y, r=0.065)
        line([1.95, 1.95], [y - 0.11, y + 0.11], c=INK2, lw=0.6)
        bar(1.95, 1.95 + e * 3.4, y)
        line([1.95 + e * 3.4 + 0.08, sx], [y, sy + 0.18 + i * 0.11], c=DBLUE, lw=wt, z=2)
    box(sx, sy, sw, sh, fc="white", ec=DBLUE, lw=0.9, r=0.1, z=5)
    T(sx + sw / 2, sy + 0.25, "study shift", size=6, c=INK, ha="center")
    T(sx + sw / 2, sy + 0.53, "weighted mean", size=5.6, c=MUTED, ha="center")
    nx = 6.85
    arrow((sx + sw, sy + sh / 2), (nx - 0.15, sy + sh / 2), c=DBLUE, lw=0.9, ms=6)
    monomer(nx, by0 + 0.55, s=0.1, kind=1, c=ORANGE)
    T(nx, by0 + 0.95, "new polymer", size=5.8, ha="center")
    ys_struct, ys_corr, ys_meas = 3.7, 2.62, 2.45
    line([nx, nx], [1.95, 3.95], c=GREY, lw=0.5)
    dot(nx, ys_struct, r=0.075, fc=LBLUE)
    arrow((nx, ys_struct - 0.1), (nx, ys_corr + 0.12), c=DBLUE, lw=1.0, ms=6)
    ax.add_patch(Polygon([(nx, ys_corr - 0.1), (nx + 0.09, ys_corr), (nx, ys_corr + 0.1), (nx - 0.09, ys_corr)],
                         fc=DBLUE, ec="white", lw=0.4, zorder=6))
    line([nx - 0.17, nx + 0.17], [ys_meas, ys_meas], c=INK, lw=1.1, z=6)
    T(nx + 0.22, ys_meas - 0.1, "measured", size=5.8)
    T(nx + 0.22, ys_corr + 0.1, "corrected", size=5.8)
    T(nx + 0.2, ys_struct, "structure\nonly", size=5.8, linespacing=1.0)
    cx0, cw = 8.45, 3.35
    box(cx0, by0, cw, bh, fc=PALEO, ec=ORANGE, lw=0.8)
    T(cx0 + 0.2, by0 + 0.27, "control", size=6, c=ORANGE)
    T(cx0 + cw / 2, by0 + 0.62, "most similar polymers,", size=5.8, c=MUTED, ha="center")
    T(cx0 + cw / 2, by0 + 0.85, "other studies", size=5.8, c=MUTED, ha="center")
    for i, (e, k) in enumerate(zip([0.36, 0.15, 0.27], (1, 2, 3))):
        y = 1.95 + i * 0.4
        monomer(cx0 + 0.55, y, s=0.1, kind=k, c=INK2)
        dot(cx0 + 1.2, y, r=0.065, fc=ORANGE)
        line([cx0 + 1.55, cx0 + 1.55], [y - 0.11, y + 0.11], c=INK2, lw=0.6)
        bar(cx0 + 1.55, cx0 + 1.55 + e * 3.6, y, c=LORANGE)
    T(cx0 + cw / 2, 3.55, "no gain", size=6.2, c=INK, ha="center", weight="bold")


PANELS = {"a": (panel_a, 4.0), "b": (panel_b, 4.15), "c": (panel_c, 4.0), "d": (panel_d, 4.45)}


def draw(a, fn, h):
    global ax
    ax = a
    ax.set_xlim(0, W)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fn()


def main(which):
    for p in which:
        fn, h = PANELS[p]
        fig = plt.figure(figsize=(W * CM, h * CM))
        draw(fig.add_axes([0, 0, 1, 1]), fn, h)
        fig.savefig(OUT / f"panel_{p}.png", dpi=400)
        plt.close(fig)
    if set(which) == set(PANELS):
        gap = 0.25
        Htot = sum(h for _, h in PANELS.values()) + gap * (len(PANELS) - 1)
        fig = plt.figure(figsize=(W * CM, Htot * CM))
        top = 0.0
        for p, (fn, h) in PANELS.items():
            draw(fig.add_axes([0, 1 - (top + h) / Htot, 1, h / Htot]), fn, h)
            top += h + gap
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"fig1_vertical.{ext}", dpi=400)
        print(f"full figure {W} x {Htot:.2f} cm")


if __name__ == "__main__":
    main(sys.argv[1:] or list(PANELS))
