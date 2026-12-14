"""
Gas-specific errors, and the measured-gas x predicted-gas matrix (Reviewer 2, comment 10).

A. Per-gas median error of the structure model, the fixed correction and the learned correction on
   the 871 scored values (Transformer), with paired intervals for learned - plain and fixed - plain.
B. The one-gas correction: for a polymer of a hidden study measured on gases g0 and g, the prediction
   for g is pred_g + (y_g0 - pred_g0).  Errors are split by the measured gas g0 (rows) and the
   predicted gas g (columns), giving the 6 x 6 matrix; the diagonal has no second gas and is absent.
   Model-alone errors per predicted gas are reported for comparison.  The overall median must equal
   the 0.114 of the main text.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/gas_errors.py
Out:  results/gas_errors_v5.json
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
from quick_checks import GAS  # noqa: E402

N_BOOT = 5000
rng = np.random.default_rng(11)
KEYS = ["paper", "group", "gas"]
SPLITS = {"20261021": "", "1": "_split1", "2": "_split2"}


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
    R = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")[
        KEYS + ["transformer:plain", "transformer:same_all", "transformer:learned"]]
    R.columns = KEYS + ["plain", "fixed", "learned"]
    out = {"by_gas": {}, "values": int(len(R))}
    for g in GAS:
        s = R[R.gas == g]
        out["by_gas"][g] = {"values": int(len(s)), "studies": int(s.paper.nunique()),
                            "plain": med(s.plain), "fixed": med(s.fixed), "learned": med(s.learned),
                            "fixed_minus_plain": boot_gain(s, "fixed", "plain"),
                            "learned_minus_plain": boot_gain(s, "learned", "plain"),
                            "learned_minus_fixed": boot_gain(s, "learned", "fixed")}
    assert sum(v["values"] for v in out["by_gas"].values()) == 871

    # one-gas matrix
    # the columns are already absolute errors (calibration_checks.py): model_alone = |p - m|,
    # model_plus_gas = |p + m0 - p0 - m|
    rows = []
    for split, tag in SPLITS.items():
        d = pd.read_csv(RUNS / f"paper_test_v5{tag}" / "one_gas_rows.csv")
        d = d.rename(columns={"model_plus_gas": "err_model", "model_alone": "err_alone", "line_rule": "err_line"})
        rows.append(d[["paper", "group", "known_gas", "gas", "err_model", "err_alone", "err_line"]])
    K = ["paper", "group", "known_gas", "gas"]
    C = ("err_model", "err_alone", "err_line")
    parts = [rows[0].rename(columns={c: f"{c}_s0" for c in C})]
    for i, d in enumerate(rows[1:], 1):
        parts.append(d.rename(columns={c: f"{c}_s{i}" for c in C}))
    D = parts[0]
    for d in parts[1:]:
        D = D.merge(d, on=K, how="inner")
    for c in C:
        D[c] = D[[f"{c}_s{i}" for i in range(len(parts))]].mean(axis=1)
    D = D[K + list(C)]
    out["overall"] = {"pairs": int(len(D)), "polymers": int(D.group.nunique()), "studies": int(D.paper.nunique()),
                      "median": med(D.err_model), "model_alone": med(D.err_alone), "line_rule": med(D.err_line)}
    out["matrix"] = {}
    for g0 in GAS:
        out["matrix"][g0] = {}
        for g1 in GAS:
            s = D[(D.known_gas == g0) & (D.gas == g1)]
            out["matrix"][g0][g1] = None if g0 == g1 or not len(s) else {
                "pairs": int(len(s)), "polymers": int(s.group.nunique()), "median": med(s.err_model)}
    # ---- per gas pair (one direction; the two directions carry the same |error|)
    from itertools import combinations
    from scipy.stats import kruskal
    ded = D[[GAS.index(a) < GAS.index(b) for a, b in zip(D.known_gas, D.gas)]]
    out["by_pair"] = {}
    for g0, g1 in combinations(GAS, 2):
        s = ded[(ded.known_gas == g0) & (ded.gas == g1)]
        out["by_pair"][f"{g0}-{g1}"] = {
            "pairs": int(len(s)), "polymers": int(s.group.nunique()), "studies": int(s.paper.nunique()),
            "model_alone": med(s.err_alone), "line_rule": med(s.err_line), "corrected": med(s.err_model),
            "corrected_minus_line": boot_gain(s, "err_model", "err_line"),
            "corrected_minus_model": boot_gain(s, "err_model", "err_alone")}
    groups = [g.err_model.to_numpy() for _, g in ded.groupby(["known_gas", "gas"])]
    kw = kruskal(*groups)
    out["pair_heterogeneity"] = {"kruskal_H": round(float(kw.statistic), 3), "p": float(kw.pvalue),
                                 "pairs": int(len(groups)), "values": int(len(ded))}
    out["pair_summary"] = {
        "pairs": int(len(ded)),
        "corrected_min": min(v["corrected"] for v in out["by_pair"].values()),
        "corrected_max": max(v["corrected"] for v in out["by_pair"].values()),
        "below_line": int(sum(v["corrected"] < v["line_rule"] for v in out["by_pair"].values())),
        "below_line_significant": int(sum(v["corrected_minus_line"][1] < 0 for v in out["by_pair"].values())),
        "below_model": int(sum(v["corrected"] < v["model_alone"] for v in out["by_pair"].values())),
        "below_0.15": int(sum(v["corrected"] < 0.15 for v in out["by_pair"].values())),
        "line_below_model": int(sum(v["line_rule"] < v["model_alone"] for v in out["by_pair"].values()))}
    out["by_measured_gas"] = {g: {"pairs": int(len(D[D.known_gas == g])), "median": med(D.err_model[D.known_gas == g]),
                                  "model_alone": med(D.err_alone[D.known_gas == g]),
                                  "line_rule": med(D.err_line[D.known_gas == g])} for g in GAS}
    out["by_predicted_gas"] = {g: {"pairs": int(len(D[D.gas == g])), "median": med(D.err_model[D.gas == g]),
                                   "model_alone": med(D.err_alone[D.gas == g]),
                                   "line_rule": med(D.err_line[D.gas == g])} for g in GAS}
    (OUT / "gas_errors_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
