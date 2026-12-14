"""
How repeated measurements are aggregated, and whether the median hides condition effects.  (Reviewer 1, comment 3)

A value is the median of a study's rows for one polymer and gas.  A study may report the same polymer
under several temperatures, treatments, film states or gas mixtures, and the reviewer asks how those
rows are treated before aggregation and whether the median removes physically meaningful information.

This script measures:

  * how many values come from one row, and how many cells hold several;
  * what varies inside the multi-row cells (temperature, pressure, treatment, aging, mixed gas);
  * the spread inside those cells;
  * the sensitivity of the between-study result to the aggregation rule (median, mean, as-cast,
    dropping the cells that mix a treated and an untreated film);
  * the sensitivity of the hidden-study errors for the one affected hidden study, using its stored
    predictions and recomputing the fixed correction under each rule.

Run:  cd same-study-correction && .venv/bin/python scripts/aggregation_check.py
Out:  results/aggregation_v5.json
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
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
OPP = ROOT
sys.path.insert(0, str(LIB))
sys.path.insert(0, str(_HERE))
import noise_v5 as nv  # noqa: E402

RUNS = ("paper_test_v5", "paper_test_v5_split1", "paper_test_v5_split2")
STUDY = "doi:10.1021/ma501925j"       # the only mixed-treatment study among the 75 hidden studies
KEYS = ["paper", "group", "gas"]


def y_rule(df: pd.DataFrame, rule: str) -> pd.Series:
    """Cell values under one aggregation rule (df has paper, group, gas, log10_value, post_treatment)."""
    if rule == "median":
        return df.groupby(KEYS).log10_value.median().rename("y")
    if rule == "mean":
        return df.groupby(KEYS).log10_value.mean().rename("y")
    if rule == "as_cast":
        base = df.groupby(KEYS).log10_value.median().rename("y")
        ac = df[df.post_treatment == "as_cast"].groupby(KEYS).log10_value.median().rename("y")
        base.loc[ac.index] = ac
        return base
    if rule == "drop_mixed":
        post = df.groupby(KEYS).post_treatment.nunique()
        mixed = set(post[post > 1].index)
        x = df.set_index(KEYS)
        return x[~x.index.isin(mixed)].groupby(KEYS).log10_value.median().rename("y")
    raise ValueError(rule)


def cell_value(df: pd.DataFrame, rule: str) -> float:
    if rule == "median":
        return float(df.log10_value.median())
    if rule == "untagged":
        x = df[df.post_treatment.isna()]
    else:
        x = df[df.post_treatment == {"as_cast": "as_cast", "methanol": "methanol_treated"}[rule]]
    return float(x.log10_value.median()) if len(x) else np.nan


def main() -> None:
    r = nv.rows_v5()
    vals, _ = nv.usable("v5")
    temp = r.groupby(["paper", "group"]).temperature_token.first()

    # ---- what the median collapses
    n = r.groupby(KEYS).size()
    g = r.groupby(KEYS)
    cells = g.agg(rows=("log10_value", "size"), sd=("log10_value", lambda s: s.std(ddof=1)),
                  T=("temperature_token", lambda s: s.dropna().nunique()),
                  P=("pressure_token", lambda s: s.dropna().nunique()),
                  post=("post_treatment", lambda s: s.dropna().nunique()),
                  age=("aging", lambda s: s.dropna().nunique()),
                  mixed=("mixed_gas", lambda s: s.dropna().nunique()))
    multi = cells[cells.rows > 1]
    anatomy = {"rows": int(len(r)), "values": int(len(vals)),
               "single_row_values": int((n == 1).sum()), "single_row_share": round(float((n == 1).mean()), 3),
               "multi_row_cells": int(len(multi)), "rows_in_multi": int(multi.rows.sum()),
               "max_rows": int(n.max()),
               "vary_temperature": int((multi["T"] > 1).sum()),
               "vary_pressure": int((multi["P"] > 1).sum()),
               "vary_treatment": int((multi.post > 1).sum()),
               "vary_aging": int((multi.age > 1).sum()),
               "vary_mixed_gas": int((multi.mixed > 1).sum()),
               "within_cell_sd_median": round(float(multi.sd.median()), 3),
               "within_cell_sd_over_0.2": round(float((multi.sd > 0.2).mean()), 3)}

    # ---- sensitivity of the between-study result to the rule
    nv.OUT = Path(tempfile.mkdtemp())
    sens = {}
    for rule in ("median", "mean", "as_cast", "drop_mixed"):
        A, _ = nv.anatomy(y_rule(r, rule).reset_index(), temp)
        w = A["with_2plus_common_gases"]
        sens[rule] = {"values": int(len(y_rule(r, rule))),
                      "pairs": w["study_pairs"], "share": w["share_one_common_shift"],
                      "expected": w["share_expected_if_gases_independent"],
                      "median_disagreement": A["permeability"]["median_disagreement"],
                      "median_abs_shift": A["permeability"]["median_abs_common_shift"],
                      "median_gas_specific": A["permeability"]["median_gas_specific_part"]}

    # ---- the hidden study with three film states: recompute its errors under each rule
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict
            & ~v.blindset_twin & v.gas.isin(nv.GAS) & v.exclude_reason.isna())
    study = v[keep & v.paper_id_resolved.eq(STUDY)].rename(columns={"polymer_group": "group"})
    H = pd.concat([pd.read_csv(OPP / "runs" / run / "hidden_study_rows.csv").assign(run=run) for run in RUNS],
                  ignore_index=True)
    new, per_study = {}, {}
    for run in RUNS:
        outer = json.loads((OPP / "runs" / run / "folds.json").read_text())["outer"]
        fold = outer[STUDY]
        pr = pd.concat([pd.read_csv(OPP / "runs" / run / f"preds_s{s}.csv").query(
            "model == 'final' and outer == @fold") for s in (1, 2, 3)]).groupby(["group", "gas"]).pred.mean()
        for rule in ("median", "as_cast", "methanol"):
            rows = [{"group": gg, "gas": gas, "y": y, "pred": pr[(gg, gas)]}
                    for (gg, gas), y in ((k, cell_value(d, rule)) for k, d in study.groupby(["group", "gas"]))
                    if (gg, gas) in pr.index and np.isfinite(y)]
            D = pd.DataFrame(rows)
            D["res"] = D.y - D.pred
            rb = D.groupby("group").res.mean()
            D["cv"] = [rb.drop(x).sum() / (len(rb.drop(x)) + 1) for x in D.group]
            D["err_plain"] = (D.pred - D.y).abs()
            D["err_same"] = (D.pred + D["cv"] - D.y).abs()
            per_study.setdefault(rule, []).append((float(D.err_plain.median()), float(D.err_same.median())))
            for _, x in D.iterrows():
                new[(run, rule, x.group, x.gas)] = (x.err_plain, x.err_same)
    err = {}
    for rule in ("median", "as_cast", "methanol"):
        HH = H.copy()
        for i, (run, gg, gas) in enumerate(zip(HH.run, HH.group, HH.gas)):
            if HH.paper.iat[i] == STUDY:
                a, b = new[(run, rule, gg, gas)]
                HH.iloc[i, HH.columns.get_loc("err_plain")] = a
                HH.iloc[i, HH.columns.get_loc("err_same_all")] = b
        err[rule] = {"plain": round(float(HH.err_plain.median()), 4),
                     "fixed": round(float(HH.err_same_all.median()), 4)}
    # the fixed formula reproduces the stored correction
    chk = H[H.paper == STUDY]
    assert max(abs(new[(rw, "median", gg, gas)][1] - e) for rw, gg, gas, e
               in zip(chk.run, chk.group, chk.gas, chk.err_same_all)) < 1e-9

    err["max_change"] = round(max(abs(err[a][k] - err["median"][k])
                                  for a in ("as_cast", "methanol") for k in ("plain", "fixed")), 4)
    err["study_level"] = {rule: {"plain": round(float(np.mean([x[0] for x in v])), 4),
                                 "fixed": round(float(np.mean([x[1] for x in v])), 4)}
                          for rule, v in per_study.items()}
    out = {"anatomy": anatomy, "sensitivity": sens, "errors": err,
           "affected": {"hidden_study_scored_values": int((H.paper == STUDY).sum()),
                        "hidden_study_polymers": int(H[H.paper == STUDY].group.nunique()),
                        "other_mixed_studies": 2}}

    assert anatomy["rows"] == 5934 and anatomy["values"] == 5337
    assert anatomy["single_row_values"] == 4973 and anatomy["multi_row_cells"] == 364
    assert anatomy["rows_in_multi"] == 961 and anatomy["max_rows"] == 10
    assert (anatomy["vary_temperature"], anatomy["vary_pressure"], anatomy["vary_treatment"],
            anatomy["vary_aging"], anatomy["vary_mixed_gas"]) == (32, 0, 41, 12, 6)
    assert anatomy["within_cell_sd_median"] == 0.185
    assert sens["median"]["share"] == 0.969 and sens["mean"]["share"] == 0.971
    assert sens["as_cast"]["share"] == 0.969 and sens["drop_mixed"]["share"] == 0.969
    assert sens["median"]["median_disagreement"] == 0.243 and sens["mean"]["median_disagreement"] == 0.244
    assert err["median"] == {"plain": 0.3404, "fixed": 0.2862}
    assert err["as_cast"] == {"plain": 0.3457, "fixed": 0.3006}
    assert err["methanol"] == {"plain": 0.3506, "fixed": 0.2862}
    assert err["max_change"] == 0.0144
    assert err["study_level"]["median"] == {"plain": 0.2623, "fixed": 0.1489}
    assert err["study_level"]["methanol"] == {"plain": 0.4934, "fixed": 0.1666}
    assert err["study_level"]["as_cast"] == {"plain": 0.4389, "fixed": 0.4534}
    assert out["affected"]["hidden_study_scored_values"] == 72

    (OUT / "aggregation_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
