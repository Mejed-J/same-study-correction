"""
How the 871 scored values are spread over studies, and whether a few large studies drive the result
(Reviewer 2, comment 13).

A. Distribution: values and polymers per study, the share carried by the largest studies, the Gini
   coefficient of the value counts.
B. Weighting: the pooled median (every value counts once) next to the equal-study median (every
   study contributes its own median once) and next to the jackknife over studies.
C. Leave-one-study-out: drop each of the 75 studies in turn and recompute the medians of the three
   arms and the learned-minus-plain gain.  Reports the range across the 75 drops, the largest single
   move, and the same statistics after dropping the five largest studies together.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/study_dominance.py
Out:  results/study_dominance_v5.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def gini(n: np.ndarray) -> float:
    x = np.sort(np.asarray(n, float))
    k = len(x)
    return round(float((2 * np.arange(1, k + 1) - k - 1).dot(x) / (k * x.sum())), 3)


def main() -> None:
    R = pd.read_csv(OUT / "rows_six_models_split_averaged.csv").rename(
        columns={"transformer:plain": "plain", "transformer:same_all": "fixed",
                 "transformer:learned": "learned"})
    n = R.groupby("paper").size().sort_values(ascending=False)
    out = {"values": int(len(R)), "studies": int(len(n)), "polymers": int(R.group.nunique())}

    # ---------------------------------------------------------------- A. distribution
    out["distribution"] = {
        "per_study": {"min": int(n.min()), "q25": float(n.quantile(.25)), "median": float(n.median()),
                      "q75": float(n.quantile(.75)), "max": int(n.max())},
        "largest_study_share": round(float(n.iloc[0] / len(R)), 3),
        "top5_share": round(float(n.head(5).sum() / len(R)), 3),
        "top10_share": round(float(n.head(10).sum() / len(R)), 3),
        "studies_with_le3": int((n <= 3).sum()), "values_in_studies_with_le3": int(n[n <= 3].sum()),
        "gini": gini(n.to_numpy())}
    assert out["distribution"]["largest_study_share"] == round(54 / 871, 3)

    # ---------------------------------------------------------------- B. weighting
    pooled = {a: med(R[a]) for a in ("plain", "fixed", "learned")}
    per_study = R.groupby("paper")[["plain", "fixed", "learned"]].median()
    equal = {a: med(per_study[a]) for a in ("plain", "fixed", "learned")}
    out["weighting"] = {"pooled": pooled, "equal_study": equal,
                        "gain_pooled": round(pooled["plain"] - pooled["learned"], 3),
                        "gain_equal_study": round(equal["plain"] - equal["learned"], 3)}

    # ---------------------------------------------------------------- C. leave-one-study-out
    papers = list(n.index)
    drops = []
    for p in papers:
        s = R[R.paper != p]
        drops.append({"paper": p, "values": int(n[p]), "plain": med(s.plain), "fixed": med(s.fixed),
                      "learned": med(s.learned), "gain": round(med(s.plain) - med(s.learned), 3)})
    D = pd.DataFrame(drops)
    D["d_learned"] = (D.learned - pooled["learned"]).round(3)
    top = D.reindex(D.d_learned.abs().sort_values(ascending=False).index).head(1).iloc[0]
    big5 = n.head(5).index
    S5 = R[~R.paper.isin(big5)]
    out["leave_one_study_out"] = {
        "learned_min": float(D.learned.min()), "learned_max": float(D.learned.max()),
        "plain_min": float(D.plain.min()), "plain_max": float(D.plain.max()),
        "fixed_min": float(D.fixed.min()), "fixed_max": float(D.fixed.max()),
        "gain_min": float(D.gain.min()), "gain_max": float(D.gain.max()),
        "largest_move": {"study": str(top["paper"]), "values": int(top["values"]),
                         "learned_when_dropped": float(top["learned"]), "change": float(top["d_learned"])},
        "drop_5_largest": {"studies": int(len(big5)), "values_removed": int(n.head(5).sum()),
                           "plain": med(S5.plain), "fixed": med(S5.fixed), "learned": med(S5.learned),
                           "gain": round(med(S5.plain) - med(S5.learned), 3)},
        "studies_moving_learned_by_le_0.005": int((D.d_learned.abs() <= 0.005).sum())}
    assert out["leave_one_study_out"]["studies_moving_learned_by_le_0.005"] >= 60

    (OUT / "study_dominance_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
