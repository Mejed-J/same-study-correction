"""
Does the correction behave the same in every polymer family, and does its gain depend on the
character of the reference polymers?  Reviewer 2, comment 6.

Per value of the paper's scored set (871 values, Transformer), we record the polymer class of the
query, the highest and mean Tanimoto similarity of its anchors, the number of anchors and the mean
number of gases each anchor was measured on.  We report structure-only, fixed and learned errors by
class and by anchor similarity, and the gain of the fixed correction.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/family_anchors.py
Out:  results/family_anchors_v5.json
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
from quick_checks import GAS  # noqa: E402

N_BOOT = 5000
rng = np.random.default_rng(7)
KEYS = ["paper", "group", "gas"]
BINS = [(-0.01, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def boot_gain(m: pd.DataFrame, a: str, b: str) -> list[float]:
    d = (m[a] - m[b]).to_numpy()
    papers = m.paper.to_numpy()
    pp = pd.unique(papers)
    idx = {p: np.flatnonzero(papers == p) for p in pp}
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([idx[p] for p in rng.choice(pp, len(pp), replace=True)])
        out[i] = np.median(d[pick])
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def main() -> None:
    R = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")[KEYS + ["transformer:plain", "transformer:same_all",
                                                                        "transformer:learned"]]
    R = R.rename(columns={"transformer:plain": "plain", "transformer:same_all": "fixed", "transformer:learned": "learned"})
    H = pd.concat([pd.read_csv(RUNS / f"paper_test{t}" / "hidden_study_rows.csv")[KEYS + ["max_anchor_sim", "mean_anchor_sim", "n_anchors"]]
                   for t in ("_v5", "_v5_split1", "_v5_split2")])
    H = H.groupby(KEYS, as_index=False).mean(numeric_only=True)
    R = R.merge(H, on=KEYS, how="left")

    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(GAS) & v.exclude_reason.isna())
    r = v[keep].rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    cls = r.groupby("group").polymer_class_upstream.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
    R["cls"] = R.group.map(cls)
    # breadth of the anchors: mean number of gases measured on the study's other polymers
    ng = r.groupby(["paper", "group"]).gas.nunique()
    br = []
    for (paper, grp), g in ng.groupby(level=[0, 1]):
        others = ng.loc[paper].drop(grp)
        br.append({"paper": paper, "group": grp, "anchor_gases": float(others.mean()) if len(others) else np.nan})
    R = R.merge(pd.DataFrame(br), on=["paper", "group"], how="left")

    out = {"values": int(len(R)), "studies": int(R.paper.nunique())}

    def block(s: pd.DataFrame) -> dict:
        return {"values": int(len(s)), "polymers": int(s.group.nunique()), "studies": int(s.paper.nunique()),
                "plain": med(s.plain), "fixed": med(s.fixed), "learned": med(s.learned),
                "fixed_gain": med(s.fixed - s.plain), "fixed_gain_ci95": boot_gain(s, "fixed", "plain"),
                "learned_gain": med(s.learned - s.plain), "learned_gain_ci95": boot_gain(s, "learned", "plain")}

    fam = [(c, x) for c, x in R.groupby("cls") if len(x) >= 30 and x.group.nunique() >= 5]
    out["by_class"] = {str(c): block(x) for c, x in fam}
    out["class_values"] = int(sum(len(x) for _, x in fam))

    out["by_anchor_similarity"] = {f"{a}-{b}": block(R[(R.max_anchor_sim > a) & (R.max_anchor_sim <= b)])
                                   for a, b in BINS}
    out["similarity_spearman"] = {
        "max_sim_vs_fixed_gain": round(float(pd.Series(R.max_anchor_sim).corr(pd.Series(R.fixed - R.plain), method="spearman")), 3),
        "max_sim_vs_learned_gain": round(float(pd.Series(R.max_anchor_sim).corr(pd.Series(R.learned - R.plain), method="spearman")), 3)}

    R["gain"] = R.fixed - R.plain
    S = R.groupby("paper").agg(n=("gain", "size"), plain=("plain", "median"), gain=("gain", "median"),
                               k=("n_anchors", "median"), sim=("max_anchor_sim", "median"))
    out["study_level"] = {
        "studies": int(len(S)), "improved": int((S.gain < 0).sum()), "not_improved": int((S.gain > 0).sum()),
        "median_gain": med(S.gain), "quartiles": [round(float(x), 3) for x in S.gain.quantile([0.25, 0.75])],
        "values_improved": int((R.gain < 0).sum()), "values_not_improved": int((R.gain > 0).sum())}
    out["study_spearman"] = {
        "plain_vs_gain": round(float(S.plain.corr(S.gain, method="spearman")), 3),
        "max_anchor_sim_vs_gain": round(float(S.sim.corr(S.gain, method="spearman")), 3),
        "n_anchors_vs_gain": round(float(S.k.corr(S.gain, method="spearman")), 3)}

    B = pd.cut(R.anchor_gases, [0, 2, 4, 6.1], labels=["<2", "2-4", ">4"])
    out["by_anchor_breadth"] = {str(k): block(R[B == k]) for k in ("<2", "2-4", ">4") if (B == k).any()}
    (OUT / "family_anchors_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
