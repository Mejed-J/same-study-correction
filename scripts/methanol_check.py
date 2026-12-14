"""
Is the methanol effect the same for all six gases?  (Reviewer 1, comment 5)

The table records one preparation step, methanol treatment, and it raises permeability in every within-study
comparison of the same polymer.  The main text reports a median of 0.438 log10 units over 83 comparisons.  The
reviewer asks whether the increase is similar for all six gases.

This script measures:

  * the per-gas effect, with a bootstrap interval over polymers;
  * whether the between-gas differences exceed what shuffling the gas labels within a polymer gives
    (the comparisons are paired: most polymers are measured on all six gases in the same study);
  * the paired within-polymer differences between gases, so that overlapping marginal intervals are not
    mistaken for a null result;
  * the relation to the kinetic diameter and to the untreated permeability of the same film;
  * the consequence for gas-pair selectivity.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/methanol_check.py
Out:  results/methanol_v5.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(_HERE))
import noise_v5 as nv  # noqa: E402

DIA = {"He": 2.60, "H2": 2.89, "CO2": 3.30, "O2": 3.46, "N2": 3.64, "CH4": 3.80}   # kinetic diameter, A
PAIRS = [("CO2", "CH4"), ("CO2", "N2"), ("O2", "N2"), ("H2", "CH4"), ("H2", "N2"), ("He", "N2")]
rng = np.random.default_rng(20261209)


def main() -> None:
    r = nv.rows_v5()
    a = r[(r.source_dataset == "datasetA") & (r.paper != nv.NO_PAPER)].copy()
    a["meoh"] = a.post_treatment.astype(str).eq("methanol_treated")
    rows = []
    for (p, grp, gas), g in a.groupby(["paper", "group", "gas"]):
        if g.meoh.any() and (~g.meoh).any():
            unt = float(g.loc[~g.meoh, "log10_value"].median())
            rows.append({"paper": p, "group": grp, "gas": gas, "untreated": unt,
                         "shift": float(g.loc[g.meoh, "log10_value"].median() - unt)})
    x = pd.DataFrame(rows)
    x["name"] = x.paper + "|" + x.group
    assert len(x) == 83 and x.name.nunique() == 14 and x.paper.nunique() == 6

    def ci(v: np.ndarray, units: np.ndarray, n: int = 2000) -> list[float]:
        uu = pd.unique(units)
        idx = [np.flatnonzero(units == q) for q in uu]
        b = [np.median(v[np.concatenate([idx[j] for j in rng.integers(0, len(uu), len(uu))])]) for _ in range(n)]
        return [round(float(q), 3) for q in np.percentile(b, [2.5, 97.5])]

    out = {"comparisons": int(len(x)), "polymers": int(x.name.nunique()), "studies": int(x.paper.nunique()),
           "median_shift": round(float(x["shift"].median()), 3),
           "median_shift_ci95": ci(x["shift"].to_numpy(), x.name.to_numpy()),
           "all_positive": bool((x["shift"] > 0).all()),
           "by_gas": {}, "paired": {}, "spread": {}}
    G = nv.GAS
    for g in G:
        s = x[x.gas == g]
        out["by_gas"][g] = {"n": int(len(s)), "polymers": int(s.name.nunique()), "studies": int(s.paper.nunique()),
                            "median": round(float(s["shift"].median()), 3),
                            "ci95": ci(s["shift"].to_numpy(), s.name.to_numpy()),
                            "min": round(float(s["shift"].min()), 2), "max": round(float(s["shift"].max()), 2),
                            "share_positive": round(float((s["shift"] > 0).mean()), 3)}

    # ---- is the between-gas difference larger than label noise?  permute gases within a polymer
    med = x.groupby("gas")["shift"].median()
    obs = float(med.max() - med.min())
    per = []
    for _ in range(5000):
        y = x.copy()
        y["gas"] = y.groupby("name").gas.transform(lambda s: rng.permutation(s.to_numpy()))
        m = y.groupby("gas")["shift"].median()
        per.append(float(m.max() - m.min()))
    per = np.asarray(per)
    out["spread"] = {"max_minus_min": round(obs, 3), "permutation_p": round(float((per >= obs).mean()), 4),
                     "kruskal_p": round(float(stats.kruskal(*[x.loc[x.gas == g, "shift"] for g in G]).pvalue), 4),
                     "ratio_largest_over_smallest": round(float(med.max() / med.min()), 2)}
    # per study, the same contrast (each study contributes several polymers)
    out["spread"]["by_study_n2_minus_he"] = {
        p: round(float(g.loc[g.gas == "N2", "shift"].median() - g.loc[g.gas == "He", "shift"].median()), 3)
        for p, g in x.groupby("paper") if (g.gas == "He").any() and (g.gas == "N2").any()}

    # ---- paired within-polymer contrasts
    w = x.pivot_table(index="name", columns="gas", values="shift")
    out["polymers_all_six"] = int(w.notna().sum(axis=1).eq(6).sum())
    for slow, fast in [("He", "N2"), ("He", "CH4"), ("H2", "N2"), ("CO2", "CH4"), ("CO2", "O2"), ("N2", "CH4")]:
        d = (w[fast] - w[slow]).dropna()
        out["paired"][f"{fast} > {slow}"] = {"n": int(len(d)), "polymers_with_faster_larger": int((d > 0).sum()),
                                             "median_difference": round(float(d.median()), 3),
                                             "sign_test_p": float(stats.binomtest(int((d > 0).sum()), len(d)).pvalue)}

    # ---- kinetic diameter, and the untreated level of the same film
    x["dia"] = x.gas.map(DIA)
    rho = float(stats.spearmanr(x.dia, x["shift"]).statistic)
    uu = x.name.unique()
    idx = {q: np.flatnonzero(x.name.values == q) for q in uu}
    bs = []
    for _ in range(2000):
        take = np.concatenate([idx[q] for q in rng.choice(uu, len(uu))])
        bs.append(stats.spearmanr(x.dia.values[take], x["shift"].values[take]).statistic)
    per_pol = [stats.spearmanr(g.untreated, g["shift"]).statistic for _, g in x.groupby("name")
               if g.gas.nunique() >= 4]
    out["diameter"] = {"spearman_rho": round(rho, 3),
                       "ci95": [round(float(q), 3) for q in np.percentile(bs, [2.5, 97.5])],
                       "within_polymer_rho_shift_vs_untreated_level": {
                           "median": round(float(np.median(per_pol)), 3),
                           "negative": int(sum(1 for q in per_pol if q < 0)), "polymers": len(per_pol)}}

    # ---- selectivity: log(alpha) changes by shift(fast) - shift(slow); negative means the selectivity falls
    out["selectivity"] = {}
    for p1, p2 in PAIRS:
        d = (w[p1] - w[p2]).dropna()
        out["selectivity"][f"{p1}/{p2}"] = {
            "n": int(len(d)), "median_dlog_alpha": round(float(d.median()), 3),
            "factor": round(float(10 ** abs(d.median())), 2), "share_fall": round(float((d < 0).mean()), 2)}

    assert out["by_gas"]["He"]["median"] == 0.256 and out["by_gas"]["N2"]["median"] == 0.598
    assert out["by_gas"]["CH4"]["median"] == 0.552 and out["by_gas"]["H2"]["median"] == 0.315
    assert out["by_gas"]["CO2"]["median"] == 0.428 and out["by_gas"]["O2"]["median"] == 0.519
    assert out["spread"]["max_minus_min"] == 0.342 and out["spread"]["permutation_p"] == 0.0
    assert out["polymers_all_six"] == 13
    assert out["paired"]["N2 > He"]["polymers_with_faster_larger"] == 13
    assert out["paired"]["CH4 > He"]["polymers_with_faster_larger"] == 13

    (OUT / "methanol_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
