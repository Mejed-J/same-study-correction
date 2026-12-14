"""
Graphical abstract for the Journal of Membrane Science submission (CPU, seconds).

Journal guide: one image, longest side horizontal, at least 1328 pixels wide, readable at a width of 13 cm.
Elsevier graphical-abstract rules: width:height = 500:200, no heading "graphical abstract", text part of the image,
fonts Arial/Times/Courier/Symbol, preferred types TIFF, EPS, PDF.  Drawn at exactly 13.0 x 5.2 cm (5:2) in Liberation
Sans (the metric twin of Arial), text at least 7 pt, saved as a 600 dpi TIFF (3071 x 1228 px; fonts become pixels, so
the font question does not arise), plus PDF and PNG.

Three panels, all from the paper's own numbers (nothing typed by hand):
  left   PIM-1 in its four studies (data/example_polymer_values.csv, as Fig. 2a): one shift moves every gas
  middle the same-study correction (schematic, as Fig. 1d)
  right  median error of the six structure models before and after the learned correction (ledger six_median_error,
         as Fig. 3a)

Run:  cd same-study-correction && .venv/bin/python scripts/make_graphical_abstract.py
Out:  figures/graphical_abstract.{tif,pdf,png}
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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from PIL import Image  # noqa: E402

PP = RESULTS.parent
FIG = PP / "figures"
L = {k: v["value"] for k, v in json.loads((RESULTS / "ledger.json").read_text()).items()}

# the paper's palette (Figs. 1-6)
INK, INK2, MUTED, GREY, GRID = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9"
LBLUE, MBLUE, BLUE, DBLUE, ORANGE = "#86b6ef", "#5d97df", "#2a78d6", "#184f95", "#eb6834"
# structure-only vs corrected marks: #3987e5 / #184f95 (the paper's fixed / learned blues) pass every check of the
# dataviz palette validator (lightness, chroma, CVD dE 18.9, normal dE 19.2, contrast >= 3:1); shapes differ too
C_STRUCT = "#3987e5"
PALES = "#f2f7fd"
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42})
W, H = 13.0, 5.2                       # cm, 5:2
FS = 7.0                               # smallest text, pt
GAS = ["He", "H2", "CO2", "O2", "N2", "CH4"]
GLAB = ["He", "H$_2$", "CO$_2$", "O$_2$", "N$_2$", "CH$_4$"]
ax = None


# ----------------------------------------------------------------------------- primitives (cm, y downwards)
def T(x, y, s, size=FS, c=INK2, ha="left", va="center", **k):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, zorder=k.pop("zorder", 8), **k)


def line(xs, ys, c=GREY, lw=0.6, z=2, **k):
    ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle=k.pop("cap", "butt"), **k)


def arrow(p, q, c=INK2, lw=0.8, ms=6, style="-|>", rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def dot(x, y, r=0.075, fc=C_STRUCT, ec="white", lw=0.5, z=5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))


def diamond(x, y, r=0.095, fc=DBLUE, ec="white", lw=0.5, z=6):
    ax.add_patch(Polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))


def box(x, y, w, h, fc="white", ec=GREY, lw=0.6, r=0.12, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def glyph(x, y, s=0.08, c=INK, kind=0, lw=0.55, z=6):
    """Repeat-unit glyph [ ring(s) ]n, as in Fig. 1."""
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
    return half


def header(xc, s):
    T(xc, 0.36, s, size=8.5, c=INK, ha="center", weight="bold")


# ----------------------------------------------------------------------------- left: one shift per study
def panel_studies(x0=0.85, x1=4.05, y0=1.15, y1=4.2):
    ex = L["example_polymer"]
    header((x0 + x1) / 2, "One shift per study")
    T((x0 + x1) / 2, 0.75, f"{ex['name']}, {ex['studies_all_six_gases']} studies", c=MUTED, ha="center")
    d = pd.read_csv(RESULTS / "example_polymer_values.csv")
    assert len(d) == ex["studies_all_six_gases"] == 4, len(d)
    vals = d[GAS].to_numpy()
    vmin, vmax = vals.min() - 0.15, vals.max() + 0.15

    def X(i):
        return x0 + 0.25 + i * (x1 - x0 - 0.5) / 5

    def Y(v):
        return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)

    for t in [k / 2 for k in range(math.ceil(vmin * 2), math.floor(vmax * 2) + 1)]:
        line([x0, x1], [Y(t)] * 2, c=GRID, lw=0.5, z=0)
        T(x0 - 0.08, Y(t), f"{t:.1f}", ha="right")
    line([x0, x0, x1], [y0, y1, y1], c=GREY)
    T(0.2, (y0 + y1) / 2, r"$\log_{10}P$ (Barrer)", rotation=90, ha="center")
    for i, g in enumerate(GLAB):
        T(X(i), y1 + 0.22, g, ha="center")
    order = list(d[GAS].mean(axis=1).sort_values().index)        # lowest to highest study, light to dark
    xs = [X(i) for i in range(6)]
    for k, idx in enumerate(order):
        ys = [Y(d.loc[idx, g]) for g in GAS]
        line(xs, ys, c=[LBLUE, MBLUE, BLUE, DBLUE][k], lw=1.0, z=3, cap="round", solid_joinstyle="round")
        for a, b in zip(xs, ys):
            dot(a, b, r=0.05, fc=[LBLUE, MBLUE, BLUE, DBLUE][k], lw=0.4)
    lo, hi = order[0], order[-1]
    for i, g in enumerate(GAS):                                    # the same shift at every gas
        xa = X(i) + 0.17
        arrow((xa, Y(d.loc[lo, g])), (xa, Y(d.loc[hi, g])), c=INK2, lw=0.55, ms=3.2, style="<|-|>")


# ----------------------------------------------------------------------------- middle: the same-study correction
def panel_correction(cx0=4.55, cx1=8.55, cy0=0.68, cy1=4.95):
    header((cx0 + cx1) / 2, "Same-study correction")
    box(cx0, cy0, cx1 - cx0, cy1 - cy0, fc=PALES, ec=LBLUE, lw=0.7, z=0)
    T(cx0 + 0.17, 1.0, "errors on measured polymers")
    ay, err, kinds, wts = [1.5, 2.05, 2.6], [0.55, 0.85, 0.4], [0, 2, 1], [1.2, 0.8, 1.6]
    bx, sx0, sx1, sy0, sy1 = 5.6, 6.85, 8.35, 1.8, 2.3              # bar start; study-shift box
    for i, (y, e, k, w) in enumerate(zip(ay, err, kinds, wts)):
        glyph(5.05, y, kind=k)
        line([bx, bx], [y - 0.1, y + 0.1], c=INK2, lw=0.6)
        line([bx, bx + e], [y, y], c=C_STRUCT, lw=3.0, z=3)
        line([bx + e + 0.06, sx0], [y, sy0 + 0.13 + i * 0.12], c=DBLUE, lw=w, z=2)
    box(sx0, sy0, sx1 - sx0, sy1 - sy0, fc="white", ec=DBLUE, lw=0.9, r=0.1, z=5)
    T((sx0 + sx1) / 2, (sy0 + sy1) / 2, "study shift", c=INK, ha="center")
    # the new polymer: structure-only prediction moved by the study shift to the measured value
    ry, xp, xc, xm = 4.08, 5.4, 7.55, 7.75
    glyph(4.95, ry, kind=3, c=ORANGE)
    T(cx0 + 0.17, 3.72, "new polymer")
    line([5.2, 8.3], [ry, ry], c=GREY, lw=0.5, z=1)
    arrow((7.6, sy1), (6.45, ry - 0.12), c=DBLUE, lw=0.9, ms=6)
    dot(xp, ry, r=0.08)
    arrow((xp + 0.11, ry), (xc - 0.13, ry), c=DBLUE, lw=1.0, ms=6)
    diamond(xc, ry)
    line([xm, xm], [ry - 0.16, ry + 0.16], c=INK, lw=1.1, z=7)
    T(xm, 3.72, "measured", ha="center")
    T(cx0 + 0.17, 4.47, "structure only")
    T(xc, 4.47, "corrected", ha="center")


# ----------------------------------------------------------------------------- right: every model improves
def panel_models(xa0=9.3, xa1=12.7, vlo=0.15, vhi=0.50):
    header((xa0 + xa1) / 2, "All six models improve")
    me = L["six_median_error"]
    models = sorted(me, key=lambda m: -me[m]["plain"])
    assert len(models) == 6

    def X(v):
        return xa0 + (v - vlo) / (vhi - vlo) * (xa1 - xa0)

    dot(9.15, 0.82)
    T(9.3, 0.82, "structure only")
    diamond(11.3, 0.82)
    T(11.45, 0.82, "corrected")
    ys = [1.3 + i * 0.4 for i in range(len(models))]
    for t in (0.2, 0.3, 0.4, 0.5):
        line([X(t)] * 2, [1.1, 3.55], c=GRID, lw=0.5, z=0)
        T(X(t), 3.84, f"{t:.1f}", ha="center")
    line([xa0, xa1], [3.6, 3.6], c=GREY)
    T((xa0 + xa1) / 2, 4.2, r"median error ($\log_{10}$ units)", ha="center")
    for y, m in zip(ys, models):
        p, q = me[m]["plain"], me[m]["learned"]
        arrow((X(p) - 0.1, y), (X(q) + 0.13, y), c=INK2, lw=0.6, ms=4)
        dot(X(p), y)
        diamond(X(q), y)
    gains = [1 - me[m]["learned"] / me[m]["plain"] for m in models]
    lo, hi = round(100 * min(gains)), round(100 * max(gains))
    assert (lo, hi) == (24, 49), (lo, hi)                          # as in the abstract
    T((xa0 + xa1) / 2, 4.72, f"{lo}–{hi}% lower error", size=8.5, c=INK, ha="center", weight="bold")


def main() -> None:
    global ax
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    panel_studies()
    panel_correction()
    panel_models()
    fig.savefig(FIG / "graphical_abstract.pdf", facecolor="white")
    fig.savefig(FIG / "graphical_abstract.png", dpi=600, facecolor="white")
    plt.close(fig)
    im = Image.open(FIG / "graphical_abstract.png").convert("RGB")
    assert im.size[0] >= 1328 and im.size[1] >= 531 and abs(im.size[0] / im.size[1] - 2.5) < 0.01, im.size
    im.save(FIG / "graphical_abstract.tif", compression="tiff_lzw", dpi=(600, 600))
    print(f"graphical abstract {W} x {H} cm, {im.size[0]} x {im.size[1]} px -> {FIG / 'graphical_abstract.tif'}")


if __name__ == "__main__":
    main()
