"""
Figures for the prediction paper (CPU, about a minute).  Reads results/ only
(ledger.json and the row tables written by collect_numbers.py, noise_v5.py and pair_test_splits.py:
example_polymer_values.csv for Fig. 2a, parity_transformer_split20261021.csv for Fig. 3b,c).
Every drawn number is a ledger value or comes from rows that collect_numbers.py checked against
the saved analyses.  Figures carry axis labels, legends and short in-panel labels only; all
explanation is in the captions.

Palette (checked with the dataviz validator on the light surface #fcfcfb):
  readings (ordinal blue ramp)  structure only #86b6ef, fixed #3987e5, learned #184f95   --ordinal PASS
  control (other studies)       #eb6834   all-pairs with the ramp PASS (CVD dE >= 14.6, normal >= 15.6)
  two series                    #2a78d6 / #eb6834                         all-pairs PASS (dE 24.7)
  three series                  #2a78d6 / #eb6834 / #1baf7a               reference slots 1-3, all-pairs PASS
  de-emphasis                   #c3c2b7
The light steps (#86b6ef, #1baf7a) are under 3:1 contrast, so they always carry a marker shape and a
legend, and every value is in a table (relief rule).  Text uses ink colours only, never series colours.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/make_figures.py [--only fig3]
Out:  figures/<name>.pdf (vector, for LaTeX) and <name>.png (300 dpi preview)
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = ROOT
PP = RESULTS.parent
DATA, FIG = RESULTS, PP / "figures"
OPP = ROOT
L = {k: v["value"] for k, v in json.loads((DATA / "ledger.json").read_text()).items()}

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
C_PLAIN, C_FIXED, C_LEARN, C_CTRL = "#86b6ef", "#3987e5", "#184f95", "#eb6834"
C1, C2, C3, C4, C_DE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c3c2b7"
GASES = ["He", "H2", "CO2", "O2", "N2", "CH4"]                 # order of kinetic diameter
GLAB = {"He": "He", "H2": "H$_2$", "CO2": "CO$_2$", "O2": "O$_2$", "N2": "N$_2$", "CH4": "CH$_4$"}
W1, W2 = 3.35, 7.0                                              # single / double column, inches
MODELS = ["transformer", "transformer_study", "rf_ours", "yang_rf", "yang_dnn", "yang_dnn_noimpute"]
MNAME = {"transformer": "Transformer", "transformer_study": "Transformer, study-shift training",
         "rf_ours": "Random forest", "yang_rf": "Yang et al. RF", "yang_dnn": "Yang et al. DNN",
         "yang_dnn_noimpute": "Yang et al. DNN, no imputation"}
READ = {"plain": ("Structure only", C_PLAIN, "o"), "matched_all": ("Control: similar polymers, other studies", C_CTRL, "^"),
        "same_all": ("Fixed correction", C_FIXED, "s"), "learned": ("Learned correction", C_LEARN, "D")}

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "lines.markersize": 4.5,
    "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left"})


def panel(ax, s: str, x: float = -0.16, y: float = 1.04) -> None:
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", flush=True)


def ygrid(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def xgrid(ax) -> None:
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def mark(ax, x, y, color, marker, size=4.5, filled=True, z=3, **kw):
    ax.plot(x, y, marker=marker, ls="none", ms=size, mfc=color if filled else SURF, mec=SURF if filled else color,
            mew=0.7 if filled else 1.0, color=color, zorder=z, **kw)


def letters(fig, axes, labels) -> None:
    """Bold panel letters at the left edge of each panel's tight box, all on one baseline above the row."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [inv.transform(ax.get_tightbbox(r)) for ax in axes]
    top = max(b[1][1] for b in boxes)
    for b, s in zip(boxes, labels):
        fig.text(b[0][0], top + 0.01, s, fontsize=9, fontweight="bold", ha="left", va="bottom", color=INK)


# ----------------------------------------------------------------------------- figure 2: the problem
def fig_noise() -> None:
    ex = pd.read_csv(DATA / "example_polymer_values.csv", index_col=0)[GASES]
    V = pd.read_csv(DATA / "noise_v5_values.csv")
    S = pd.read_csv(DATA / "noise_v5_selectivity.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.15), layout="constrained", gridspec_kw={"wspace": 0.08})
    x = np.arange(len(GASES))
    for _, r in ex.iterrows():
        a.plot(x, r.to_numpy(), "-", color=C1, lw=1.0, zorder=2)
        mark(a, x, r.to_numpy(), C1, "o", size=3.6)
    a.set_xticks(x, [GLAB[g] for g in GASES])
    a.set_xlim(-0.4, len(GASES) - 0.6)
    a.set_ylabel("log$_{10}$ P (Barrer)")
    a.text(0.97, 0.95, L["example_polymer"]["name"], transform=a.transAxes, ha="right", va="top", color=INK2)
    ygrid(a)

    lim = 2.5
    shift = V.d - V.spec
    b.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.6, zorder=1)
    b.scatter(shift.clip(-lim, lim), V.d.clip(-lim, lim), s=3, color=C1, alpha=0.25, lw=0, zorder=2)
    b.set_xlim(-lim, lim); b.set_ylim(-lim, lim)
    b.set_aspect("equal")
    b.set_xticks([-2, -1, 0, 1, 2]); b.set_yticks([-2, -1, 0, 1, 2])
    b.set_xlabel("shift shared by all gases (log$_{10}$)")
    b.set_ylabel("difference for one gas (log$_{10}$)")

    # blue / aqua / yellow: categorical slots 1, 3, 4, all-pairs PASS in the validator (orange is kept for
    # "other studies" in Figs 3 and 4); all three are direct-legended, and every value is in the text
    series = [(V.d.abs(), "one gas", C1), (V.spec.abs(), "gas-specific part", C3), (S["diff"], "selectivity", C4)]
    for vv, lab, col in series:
        s = np.sort(vv.to_numpy())
        c.plot(s, np.arange(1, len(s) + 1) / len(s), color=col, lw=1.3, label=lab)
    c.set_xlim(0, 1.0); c.set_ylim(0, 1.0)
    c.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    c.set_xlabel("|difference between studies| (log$_{10}$)")
    c.set_ylabel("cumulative fraction")
    c.legend(loc="lower right", handlelength=1.4)
    ygrid(c)
    letters(fig, (a, b, c), "abc")
    save(fig, "fig2_study_disagreement")


# ----------------------------------------------------------------------------- figure 3: main result
SHORT = {"transformer": "Transformer", "transformer_study": "Transformer, study shift", "rf_ours": "Random forest",
         "yang_rf": "Yang et al. RF", "yang_dnn": "Yang et al. DNN", "yang_dnn_noimpute": "Yang et al. DNN, no imputation"}
LEG3 = {"plain": "structure only", "same_all": "fixed correction", "learned": "learned correction",
        "matched_all": "similar polymers, other studies"}


def fig_main() -> None:
    me, P = L["six_median_error"], pd.read_csv(DATA / "parity_transformer_split20261021.csv")
    pr = L["parity_transformer_split20261021"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.45), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.06})
    ys = np.arange(len(MODELS))[::-1]
    for y, m in zip(ys, MODELS):
        e = me[m]
        a.plot([e["learned"], max(e["plain"], e["matched_all"])], [y, y], color=GRID, lw=0.8, zorder=1)
        for r in ("matched_all", "plain", "same_all", "learned"):
            mark(a, [e[r]], [y], READ[r][1], READ[r][2], size=5 if r == "learned" else 4.5)
    a.set_yticks(ys, [SHORT[m] for m in MODELS])
    a.tick_params(axis="y", length=0)
    a.set_xlim(0.18, 0.51)
    a.set_ylim(-0.6, len(MODELS) - 0.4)
    a.set_xlabel("median |error| (log$_{10}$)")
    xgrid(a)

    lo = np.floor(min(P.y.min(), P.pred_plain.min(), P.pred_learned.min()) - 0.3)
    hi = np.ceil(max(P.y.max(), P.pred_plain.max(), P.pred_learned.max()) + 0.3)
    for ax, col, key, lab, r2 in ((b, C_PLAIN, "pred_plain", "structure only", pr["r2_plain"]),
                                  (c, C_LEARN, "pred_learned", "learned correction", pr["r2_learned"])):
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.6, zorder=1)
        ax.scatter(P.y, P[key], s=3, color=col, alpha=0.45, lw=0, zorder=2)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        t = np.arange(np.ceil(lo / 2) * 2, hi + 0.1, 2)
        ax.set_xticks(t); ax.set_yticks(t)
        ax.text(0.04, 0.96, f"{lab}\nR$^2$ = {r2:.2f}", transform=ax.transAxes, ha="left", va="top", color=INK2)
        ax.set_xlabel("measured log$_{10}$ P")
    b.set_ylabel("predicted log$_{10}$ P")
    c.tick_params(axis="y", labelleft=False)
    h = [Line2D([], [], marker=READ[r][2], ls="none", mfc=READ[r][1], mec=SURF, mew=0.7, ms=5, label=LEG3[r])
         for r in ("plain", "same_all", "learned", "matched_all")]
    a.legend(handles=h, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, columnspacing=1.0,
             handletextpad=0.3, borderaxespad=0.3)
    letters(fig, (a, b, c), "abc")
    save(fig, "fig3_main_result")


# ----------------------------------------------------------------------------- figure 4: study or chemistry
BINS = ["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9"]
BLAB = ["0–0.3", "0.3–0.5", "0.5–0.7", "0.7–0.9"]
SPL = ("20261021", "1", "2")


def fig_pairs() -> None:
    R = {s: json.loads((DATA / f"pair_test_v5_split{s}.json").read_text())["all_anchors"]["by_similarity"] for s in SPL}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.1), layout="constrained", gridspec_kw={"wspace": 0.12})
    x = np.arange(len(BINS))
    for key, col, mk, lab, dx in (("slope_same", C1, "o", "same study", -0.14), ("slope_other", C2, "^", "different studies", 0.14)):
        for s in SPL:
            a.plot(x + dx, [R[s][bn][key] for bn in BINS], marker="_", ls="none", ms=6, mew=0.9, color=INK2, zorder=2)
        mark(a, x + dx, [np.mean([R[s][bn][key] for s in SPL]) for bn in BINS], col, mk, size=5.5, z=3)
    a.axhline(0, color=AXIS, lw=0.6, zorder=1)
    a.set_xticks(x, BLAB)
    a.set_xlim(-0.5, len(BINS) - 0.5)
    a.set_xlabel("Tanimoto similarity of the two polymers")
    a.set_ylabel("error shared (slope)")
    h = [Line2D([], [], marker="o", ls="none", mfc=C1, mec=SURF, ms=5.5, label="same study"),
         Line2D([], [], marker="^", ls="none", mfc=C2, mec=SURF, ms=5.5, label="different studies"),
         Line2D([], [], marker="_", ls="none", color=INK2, ms=6, mew=0.9, label="single split")]
    a.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0,
             handletextpad=0.3, borderaxespad=0.3)
    ygrid(a)

    off = dict(zip(SPL, (-0.16, 0.0, 0.16)))
    for s in SPL:
        for i, bn in enumerate(BINS):
            r = R[s][bn]
            lo, hi = r["slope_same_minus_other_ci95"]
            b.plot([i + off[s]] * 2, [lo, hi], color=C_LEARN, lw=1.0, zorder=2)
            mark(b, [i + off[s]], [r["slope_same"] - r["slope_other"]], C_LEARN, "o", size=4.2)
    b.axhline(0, color=AXIS, lw=0.6, zorder=1)
    b.set_xticks(x, BLAB)
    b.set_xlim(-0.5, len(BINS) - 0.5)
    b.set_xlabel("Tanimoto similarity of the two polymers")
    b.set_ylabel("same study − different studies")
    ygrid(b)
    letters(fig, (a, b), "ab")
    save(fig, "fig4_study_or_chemistry")


# ----------------------------------------------------------------------------- figure 5: one measured gas
def fig_one_gas() -> None:
    o = L["one_gas"]
    m, g = o["median_error"], o["by_known_gas"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 1.85), layout="constrained", gridspec_kw={"wspace": 0.1})
    rows = [("model_alone", "Structure model alone", C_PLAIN), ("ratio_rule", "Ratio rule", C_DE),
            ("line_rule", "Line rule", C_DE), ("model_plus_gas", "Model + one measured gas", C_LEARN)]
    y = np.arange(len(rows))[::-1]
    for yi, (k, lab, col) in zip(y, rows):
        a.barh(yi, m[k], height=0.5, color=col, zorder=2)
        a.text(m[k] + 0.006, yi, f"{m[k]:.3f}", va="center", color=INK)
    a.set_yticks(y, [r[1] for r in rows])
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 0.43)
    a.set_xlabel("median |error| (log$_{10}$)")
    xgrid(a)

    order = [k for k in GASES if k in g]
    yy = np.arange(len(order))[::-1]
    for yi, k in zip(yy, order):
        b.plot([g[k]["model_plus_gas"], g[k]["line_rule"]], [yi, yi], color=GRID, lw=0.9, zorder=1)
        mark(b, [g[k]["line_rule"]], [yi], MUTED, "s", size=4.5)
        mark(b, [g[k]["model_plus_gas"]], [yi], C_LEARN, "D", size=5)
    b.set_yticks(yy, [f"{GLAB[k]} measured" for k in order])
    b.tick_params(axis="y", length=0)
    b.set_xlim(0.07, 0.23)
    b.set_xlabel("median |error| (log$_{10}$)")
    h = [Line2D([], [], marker="s", ls="none", mfc=MUTED, mec=SURF, ms=4.5, label="line rule"),
         Line2D([], [], marker="D", ls="none", mfc=C_LEARN, mec=SURF, ms=5, label="model + one measured gas")]
    b.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    xgrid(b)
    letters(fig, (a, b), "ab")
    save(fig, "fig5_one_gas")


# ----------------------------------------------------------------------------- figure 6: structure model
def fig_backbone() -> None:
    me, seeds = L["bridge_median_error"], L["bridge_seedsum"]["median_error"]["learned"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.2), layout="constrained", gridspec_kw={"wspace": 0.1})
    rows = [("Transformer (original)", "transformer", "transformer_study"),
            ("R0, as compiled", "rep:R0_std8_median", "rep:R0_std8_study"),
            ("R2, all cuts (looped)", "rep:R2_loop8_rand_median", "rep:R2_loop8_rand_study"),
            ("R5, periodic (looped)", "rep:R5_loop8_rand_median", "rep:R5_loop8_rand_study"),
            ("R5, periodic", "rep:R5_std8_median", "rep:R5_std8_study")]
    y = np.arange(len(rows))[::-1]
    a.axvline(me["rf_ours"]["learned"], color=C_DE, lw=1.0, zorder=0)
    a.text(me["rf_ours"]["learned"] + 0.002, len(rows) - 0.5, "forest", color=INK2, ha="left", va="bottom")
    for yi, (lab, mm, ms) in zip(y, rows):
        for key, filled, dy in ((mm, False, 0.14), (ms, True, -0.14)):
            v = me[key]["learned"] if key in me else L["six_median_error"][key]["learned"]
            sd = [seeds[f"{key}:s{s}"] for s in (1, 2, 3) if f"{key}:s{s}" in seeds]
            if sd:
                a.plot(sd, [yi + dy] * len(sd), marker="|", ls="none", ms=4, mew=0.8, color=MUTED, zorder=2)
            mark(a, [v], [yi + dy], C_LEARN, "D", size=4.8, filled=filled)
    a.set_yticks(y, [r[0] for r in rows])
    a.tick_params(axis="y", length=0)
    a.set_xlim(0.17, 0.27)
    a.set_ylim(-0.6, len(rows) - 0.1)
    a.set_xlabel("median |error| after correction (log$_{10}$)")
    h = [Line2D([], [], marker="D", ls="none", mfc=SURF, mec=C_LEARN, mew=1.0, ms=4.8, label="plain training"),
         Line2D([], [], marker="D", ls="none", mfc=C_LEARN, mec=SURF, ms=4.8, label="study-shift training"),
         Line2D([], [], marker="|", ls="none", color=MUTED, ms=4, mew=0.8, label="single seed")]
    a.legend(handles=h, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, columnspacing=0.9,
             handletextpad=0.3, borderaxespad=0.3)
    xgrid(a)

    sec, pri = L["bridge_secondary"], L["bridge_primary"]
    diffs = [("R5 − R0, study shift", sec["R5_std8 - R0_std8 (study)"]["learned"]),
             ("R5 − R0, plain", sec["R5_std8 - R0_std8 (median)"]["learned"]),
             ("R5 − R2, study shift", sec["R5_loop8_rand - R2_loop8_rand (study)"]["learned"]),
             ("R5 − R2, plain", sec["R5_loop8_rand - R2_loop8_rand (median)"]["learned"]),
             ("R5 − Transformer†", pri["B1 rep:chosen - transformer_study:learned"]),
             ("R5 − forest", pri["B1 rep:chosen - rf_ours:learned"])]
    yy = np.arange(len(diffs))[::-1]
    for yi, (lab, d) in zip(yy, diffs):
        b.plot(d["ci95"], [yi, yi], color=C_LEARN, lw=1.0, zorder=2)
        mark(b, [d["diff"]], [yi], C_LEARN, "o", size=4.5)
    b.axvline(0, color=AXIS, lw=0.6, zorder=1)
    b.axhline(1.5, color=GRID, lw=0.6)
    b.set_yticks(yy, [d[0] for d in diffs])
    b.tick_params(axis="y", length=0)
    b.set_xlim(-0.1, 0.035)
    b.set_xlabel("difference in median |error| (log$_{10}$)")
    xgrid(b)
    letters(fig, (a, b), "bc")             # panel a (periodic writing) is make_fig6_periodic.py, stacked in LaTeX
    save(fig, "fig6_structure_model")


# ----------------------------------------------------------------------------- SI figure S1: number of partners
def fig_s1_anchor() -> None:
    cur = L["anchor_curve_transformer"]
    fig, a = plt.subplots(figsize=(W1, 2.2), layout="constrained")
    x = np.arange(5)
    a.plot(x, cur["same"], "-", color=C_FIXED, lw=1.2)
    mark(a, x, cur["same"], C_FIXED, "s")
    a.plot(x, cur["matched"], "-", color=C_CTRL, lw=1.2)
    mark(a, x, cur["matched"], C_CTRL, "^")
    mark(a, [4], [cur["learned"]], C_LEARN, "D", size=5)
    a.set_xticks(x, ["0", "1", "2", "3", "all"])
    a.set_xlim(-0.3, 4.3)
    a.set_xlabel("polymers used for the correction")
    a.set_ylabel("median |error| (log$_{10}$)")
    h = [Line2D([], [], marker="s", color=C_FIXED, mfc=C_FIXED, mec=SURF, ms=4.5, label="same study, fixed"),
         Line2D([], [], marker="D", ls="none", mfc=C_LEARN, mec=SURF, ms=5, label="same study, learned"),
         Line2D([], [], marker="^", color=C_CTRL, mfc=C_CTRL, mec=SURF, ms=4.5, label="similar polymers, other studies")]
    a.legend(handles=h, loc="lower left")
    ygrid(a)
    save(fig, "figS1_partners")


FIGS = {"fig2": fig_noise, "fig3": fig_main, "fig4": fig_pairs, "fig5": fig_one_gas, "fig6": fig_backbone,
        "figS1": fig_s1_anchor}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for k, f in FIGS.items():
        if not a.only or k in a.only.split(","):
            f()


if __name__ == "__main__":
    main()
