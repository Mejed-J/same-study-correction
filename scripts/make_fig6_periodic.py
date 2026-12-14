"""
Fig. 6a proposal: the periodic writing of the repeat unit, shown for PET (CPU, seconds).
Used by main.tex as Fig. 6a, stacked above fig6_structure_model (panels b, c).

Every string and structure is produced by the code used in the paper (representation/periodic_form.py and
representation/make_r5.py); nothing is typed by hand.  Structures are drawn from RDKit 2D coordinates as
vector lines, so the figure stays sharp and uses the paper font.

Run:  cd same-study-correction && .venv/bin/python scripts/make_fig6_periodic.py
Out:  figures/fig6a_periodic.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdDepictor  # noqa: E402

ROOT = ROOT
sys.path.insert(0, str(LIB))
import periodic_form as pf  # noqa: E402
from periodic_variants import variants  # noqa: E402

RDLogger.DisableLog("rdApp.*")
rdDepictor.SetPreferCoordGen(True)
OUT = FIGURES
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, AXIS = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BLUE, DBLUE, LBLUE, ORANGE, PALEB = "#2a78d6", "#184f95", "#86b6ef", "#eb6834", "#eef4fc"
HET = {"O": "#c0392b", "N": "#2a5db0", "S": "#b7950b", "F": "#1e8449", "Cl": "#1e8449"}
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "pdf.fonttype": 42, "font.size": 6.5})
MONO = {"family": "DejaVu Sans Mono", "size": 5.6}

# ----------------------------------------------------------------------------- the real strings
W1 = "[*:1]OCCOC(=O)c1ccc(C([*:2])=O)cc1"           # PET, cut at the ester O-C(alkyl) side
W2 = "[*:1]CCOC(=O)c1ccc(C(=O)O[*:2])cc1"           # PET, cut inside the glycol unit
PF = pf.periodic(W1)
assert pf.periodic(W2) == PF, "both writings must give one periodic string"
R5, _ = variants(PF)                                 # canonical + one string rooted at each link atom


# ----------------------------------------------------------------------------- drawing
def draw_mol(ax, smi, cx, cy, scale, rot=0.0, link_style="link", flip=False):
    """Draw a molecule centred at (cx, cy); bond length = scale.  Dummy atoms: 'link' = blue dot
    (periodic link atom), 'end' = bracket tick (open end of a compiled repeat unit)."""
    m = Chem.MolFromSmiles(smi, sanitize=False)
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY)
    Chem.Kekulize(m, clearAromaticFlags=False) if False else None
    mk = Chem.Mol(m)
    try:
        Chem.Kekulize(mk, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        mk = m
    rdDepictor.Compute2DCoords(mk)
    P = np.array([[mk.GetConformer().GetAtomPosition(i).x, mk.GetConformer().GetAtomPosition(i).y]
                  for i in range(mk.GetNumAtoms())])
    P -= P.mean(axis=0)
    c, s = np.cos(rot), np.sin(rot)
    P = P @ np.array([[c, -s], [s, c]]).T
    if flip:
        P[:, 0] *= -1
    bl = np.median([np.linalg.norm(P[b.GetBeginAtomIdx()] - P[b.GetEndAtomIdx()]) for b in mk.GetBonds()])
    P = P / bl * scale
    P[:, 1] *= -1
    P += [cx, cy]
    lab = {}
    for a in mk.GetAtoms():
        sym = a.GetSymbol()
        if sym != "C" and a.GetAtomicNum() != 0:
            lab[a.GetIdx()] = sym
    ring_centres = []
    ri = mk.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) == 6:
            ring_centres.append(P[list(ring)].mean(axis=0))
    gap = 0.38 * scale      # shorten bonds at labelled atoms
    for b in mk.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p, q = P[i].copy(), P[j].copy()
        d = (q - p) / np.linalg.norm(q - p)
        if i in lab:
            p = p + d * gap
        if j in lab:
            q = q - d * gap
        dummy = mk.GetAtomWithIdx(i).GetAtomicNum() == 0 or mk.GetAtomWithIdx(j).GetAtomicNum() == 0
        if dummy and link_style == "end":
            # bond to an open end: draw half-length, the bracket marks the cut
            if mk.GetAtomWithIdx(j).GetAtomicNum() == 0:
                q = p + (q - p) * 0.55
            else:
                p = q - (q - p) * 0.55
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.7, solid_capstyle="round", zorder=3)
        if b.GetBondType() == Chem.BondType.DOUBLE:
            n = np.array([-d[1], d[0]])
            # put the second line towards a ring centre if the bond is in a ring, else on one side
            off = 0.17 * scale
            if b.IsInRing() and ring_centres:
                mid = (P[i] + P[j]) / 2
                rc = min(ring_centres, key=lambda r: np.linalg.norm(r - mid))
                if np.dot(rc - mid, n) < 0:
                    n = -n
                sh = 0.15
                p2, q2 = p + (q - p) * sh + n * off, q - (q - p) * sh + n * off
            else:
                p2, q2 = p + n * off, q + n * off
                p, q = p - n * 0.0, q
            ax.plot([p2[0], q2[0]], [p2[1], q2[1]], color=INK, lw=0.7, solid_capstyle="round", zorder=3)
    for idx, sym in lab.items():
        ax.text(*P[idx], sym, ha="center", va="center", fontsize=7.2, color=HET.get(sym, INK), zorder=5)
    dummies = [a.GetIdx() for a in mk.GetAtoms() if a.GetAtomicNum() == 0]
    for idx in dummies:
        if link_style == "link":
            ax.add_patch(Circle(P[idx], 0.2 * scale, fc=BLUE, ec="white", lw=0.5, zorder=6))
        else:
            nb = mk.GetAtomWithIdx(idx).GetNeighbors()[0].GetIdx()
            d = P[idx] - P[nb]
            d /= np.linalg.norm(d)
            n = np.array([-d[1], d[0]])
            c0 = P[nb] + d * scale * 0.62
            h = 0.42 * scale
            ax.plot([c0[0] - n[0] * h, c0[0] + n[0] * h], [c0[1] - n[1] * h, c0[1] + n[1] * h], color=ORANGE,
                    lw=1.0, solid_capstyle="round", zorder=6)
    return P


def mono_string(ax, x, y, s, ha="left", star=BLUE, base=INK2, size=5.6):
    """Monospace SMILES with every '*' (and mapped end [*:k]) coloured."""
    import re
    parts = re.split(r"(\[\*:\d\]|\*)", s)
    cw = size * 0.6 / 72 * 2.54        # cm per character for DejaVu Sans Mono
    n = len(s)
    x0 = x - (n * cw if ha == "right" else n * cw / 2 if ha == "center" else 0)
    for p in parts:
        if not p:
            continue
        col = star if p == "*" else ORANGE if p.startswith("[*") else base
        ax.text(x0, y, p, fontdict={**MONO, "size": size}, color=col, ha="left", va="center", zorder=7,
                weight="bold" if col != base else "normal")
        x0 += len(p) * cw
    return n * cw


def arrow(ax, p, q, c=INK2, lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=c, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def main():
    Wc, Hc = 17.8, 6.2                    # cm, full text width
    fig = plt.figure(figsize=(Wc / 2.54, Hc / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wc)
    ax.set_ylim(Hc, 0)
    ax.axis("off")
    ax.set_aspect("equal")

    # column headers
    hy = 0.35
    ax.text(0.05, hy, "a", ha="left", va="center", fontsize=9, fontweight="bold", color=INK)
    for x, t in ((3.5, "Repeat unit as compiled (R0)"), (9.0, "Periodic form")):
        ax.text(x, hy, t, ha="center", va="center", fontsize=8.0, color=INK)

    # --- left: two writings of PET, two different strings
    sc = 0.30
    for k, (w, yc) in enumerate(((W1, 1.4), (W2, 4.0))):
        draw_mol(ax, w, 3.5, yc, sc, rot=0.0, link_style="end")
        mono_string(ax, 3.5, yc + 1.12, w.replace("[*:1]", "[*:1]").replace("[*:2]", "[*:2]"), ha="center",
                    size=5.8)
    ax.text(3.5, 2.95, "≠", ha="center", va="center", fontsize=11, color=ORANGE)
    ax.text(3.5, 5.75, "same polymer (PET), two strings", ha="center", va="center", fontsize=7.2, color=MUTED)

    # arrows into the middle
    arrow(ax, (6.0, 1.75), (6.65, 2.55))
    arrow(ax, (6.0, 3.85), (6.65, 3.05))
    ax.text(6.3, 2.8, "close\nthe loop", ha="center", va="center", fontsize=6.7, color=INK2, linespacing=1.05)

    # --- middle: periodic loop
    box = FancyBboxPatch((6.85, 0.7), 4.3, 5.05, boxstyle="round,pad=0,rounding_size=0.15", fc=PALEB, ec=LBLUE,
                         lw=0.7, zorder=0)
    ax.add_patch(box)
    draw_mol(ax, PF, 9.0, 2.7, 0.33, rot=0.0, link_style="link")
    mono_string(ax, 9.0, 4.45, PF, ha="center", size=6.0)
    ax.add_patch(Circle((8.6, 5.15), 0.08, fc=BLUE, ec="white", lw=0.4))
    ax.text(8.77, 5.15, "link atom", ha="left", va="center", fontsize=6.7,
            color=INK2, linespacing=1.05)

    # --- right: R5 rooted strings, in a box matching the middle one; block centred in the box
    rx0, rx1, ry0, ry1 = 11.85, 17.6, 0.7, 5.75
    rcx = (rx0 + rx1) / 2
    ax.add_patch(FancyBboxPatch((rx0, ry0), rx1 - rx0, ry1 - ry0, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#f7f9fc", ec=LBLUE, lw=0.7, zorder=0))
    arrow(ax, (11.25, 2.95), (11.75, 2.95))
    size = 6.1
    cw = size * 0.6 / 72 * 2.54
    num_w = 0.32
    block = num_w + max(len(x) for x in R5) * cw
    sx = rcx - block / 2
    top, step = 1.35, 0.68
    for i, st in enumerate(R5):
        y = top + i * step
        if i:
            ax.plot([sx, sx + block], [y - step / 2] * 2, color="#e3e9f2", lw=0.5, zorder=1)
        ax.text(sx, y, f"{i + 1}", ha="left", va="center", fontsize=6.7, color=MUTED)
        mono_string(ax, sx + num_w, y, st, ha="left", size=size)
    ny = top + len(R5) * step + 0.35
    ax.text(rcx, ny, f"{len(R5)} strings of one polymer", ha="center", va="center", fontsize=7.2, color=INK)
    ax.text(rcx, hy, "R5: written from each link atom", ha="center", va="center", fontsize=8.0, color=INK)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig6a_periodic.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02)
    print("PF:", PF)
    print("R5:", R5)


if __name__ == "__main__":
    main()
