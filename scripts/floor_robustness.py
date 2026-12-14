"""
Robustness of the 0.172 log10 error floor (Reviewer 2, comment 5).

The floor in the paper is 0.243 / sqrt(2): the median absolute difference between two studies of one
polymer, scaled by sqrt(2) on the assumption that the two studies' errors are independent and of
similar size.  Here:

  A  empirical floor   for every polymer measured by >= 3 (and >= 5) studies, each value's distance to
                       the median of the other studies of that polymer and gas; no sqrt(2) scaling.
  B  distribution      median|X - Y| / median|X| for normal, Laplace, t3, t5, contaminated normal and a
                       two-point mixture; the implied floor = 0.243 / ratio.
  C  correlation       floor = 0.243 / sqrt(2 (1 - rho)) for rho = 0, 0.1, 0.25, 0.5, i.e. how much
                       positive correlation between studies raises the floor.
  D  unequal precision median|D|/sqrt(2) estimates the root mean square of the two studies' precisions;
                       simulated for sigma2/sigma1 = 1, 2, 4 to show what it targets.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/floor_robustness.py
Out:  results/floor_robustness_v5.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
os.environ["PAPER_TEST_DATA"] = "v5"
from study_table import NO_PAPER, usable  # noqa: E402

N_BOOT = 2000
rng = np.random.default_rng(20261205)


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def boot_ci(units, stat, n=N_BOOT) -> list[float]:
    units = np.asarray(units, dtype=object)
    u = pd.unique(units)
    idx = [np.flatnonzero(units == x) for x in u]
    out = [stat(np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])) for _ in range(n)]
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def main() -> None:
    vals, _ = usable("v5")
    v = vals[vals.paper != NO_PAPER]
    rows = []
    for grp, g in v.groupby("group"):
        if g.paper.nunique() < 3:
            continue
        w = g.pivot_table(index="paper", columns="gas", values="y", aggfunc="first")
        for gas in w.columns:
            s = w[gas].dropna()
            if len(s) < 3:
                continue
            for p, y in s.items():
                others = s.drop(p)
                rows.append({"group": grp, "gas": gas, "y": y, "rest_median": float(others.median()),
                             "n_studies": int(len(s))})
    E = pd.DataFrame(rows)
    dev = (E.y - E.rest_median).abs().to_numpy()
    out = {"empirical_floor": {
        "values": int(len(E)), "polymers": int(E.group.nunique()),
        "median_abs_deviation": med(dev), "median_abs_deviation_ci95": boot_ci(E.group, lambda ix: np.median(dev[ix])),
        "by_min_studies": {k: {"values": int((E.n_studies >= k).sum()),
                               "median_abs_deviation": med(dev[(E.n_studies >= k).to_numpy()])} for k in (3, 4, 5)}}}

    n = 2_000_000
    def ratio(draw):
        X = draw(n); Y = draw(n)
        return float(np.median(np.abs(X - Y)) / np.median(np.abs(X)))
    dists = {
        "normal": lambda m: rng.normal(size=m),
        "laplace": lambda m: rng.laplace(size=m),
        "t3": lambda m: rng.standard_t(3, size=m),
        "t5": lambda m: rng.standard_t(5, size=m),
        "contaminated normal": lambda m: rng.normal(size=m) * np.where(rng.random(m) < 0.1, 4.0, 1.0),
        "two-point mixture": lambda m: rng.normal(size=m) * np.where(rng.random(m) < 0.05, 6.0, 1.0),
    }
    out["distribution"] = {k: {"ratio": round(r, 3), "implied_floor": round(0.243 / r, 3)}
                           for k, r in ((k, ratio(f)) for k, f in dists.items())}
    out["correlation"] = {f"rho={r}": round(0.243 / np.sqrt(2 * (1 - r)), 3) for r in (0.0, 0.1, 0.25, 0.5)}
    # unequal precision: what does median|D|/sqrt(2) estimate?
    unequal = {}
    for ratio_ in (1, 2, 4):
        a = rng.normal(size=n)
        b = rng.normal(size=n) * ratio_
        d = np.abs(a - b)
        unequal[f"sigma2/sigma1={ratio_}"] = {
            "d_over_sqrt2": round(float(np.median(d) / np.sqrt(2)), 3),
            "rms_of_two": round(float(np.sqrt((1 + ratio_ ** 2) / 2)), 3)}
    out["unequal_precision"] = unequal
    (OUT / "floor_robustness_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
