"""
Temperature and pressure: what the correction is asked to do (Reviewer 2, comment 11).

A. What the hidden-study test contains.  The 871 values carry a recorded temperature for 79 (11 studies) and a
   recorded pressure for 42 (two studies, 18 at 0.2 bar and 24 at 1 bar).  Within every one of those studies the
   temperature is the same for all of its values, so an anchor and its query are always at the same condition.
B. The test stratified by the study's temperature and pressure.  With 2--5 studies per bin, the bins cannot separate
   the condition from the study; the per-study medians are reported next to them for that reason.
C. The corpus's own temperature series: a polymer and a gas measured at two temperatures.  There are 9 such pairs in
   5,934 modelled values, in 4 polymers of 3 studies.  They show that a temperature step changes the gases by
   different amounts, which is why the common shift is a property of a study at fixed conditions.
D. Pressure: no study in the corpus spans more than one pressure, and 6 modelled values (none in the test) are at
   4 bar, so neither the corpus nor the test can exercise a pressure step.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/condition_dependence.py
Out:  results/condition_dependence_v5.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
GAS = ["He", "H2", "CO2", "O2", "N2", "CH4"]


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def short(paper: str) -> str:
    """First author of a citation string; the identifier itself for doi/pii keys."""
    p = re.sub(r"^(cite|doi|pii):", "", paper).strip()
    if re.match(r"^10\.", p) or p.lower().startswith("s0"):
        return p[:18]
    return p.split(",")[0].split(";")[0].strip().title()


def main() -> None:
    R = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")
    R = R.rename(columns={"transformer:plain": "plain", "transformer:same_all": "fixed",
                          "transformer:learned": "learned"})
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet").rename(
        columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(GAS) & v.exclude_reason.isna())
    c = v[keep]
    meta = (c.groupby(["paper", "group", "gas"])
            .agg(temp=("temperature_C", "median"), pres=("pressure_token", "first")).reset_index())
    D = R.merge(meta, on=["paper", "group", "gas"], how="left").rename(columns={"temp": "temperature_C",
                                                                                "pres": "pressure_token"})
    out = {}

    # ---------------------------------------------------------------- A. what the test contains
    tw = D[D.temperature_C.notna()]
    pw = D[D.pressure_token != "P:unknown"]
    rng = tw.groupby("paper").temperature_C.agg(lambda s: s.max() - s.min())
    out["test"] = {
        "values": int(len(D)), "studies": int(D.paper.nunique()),
        "with_temperature": {"values": int(len(tw)), "studies": int(tw.paper.nunique()),
                             "min": round(float(tw.temperature_C.min()), 1),
                             "max": round(float(tw.temperature_C.max()), 1)},
        "with_pressure": {"values": int(len(pw)), "studies": int(pw.paper.nunique()),
                          "at_0.2": int((pw.pressure_token == "P:0.2bar").sum()),
                          "at_1.0": int((pw.pressure_token == "P:1.0bar").sum()),
                          "at_4.0": int((pw.pressure_token == "P:4.0bar").sum())},
        "max_temperature_range_within_study": round(float(rng.max()), 1),
        "studies_with_two_temperatures": int((rng > 0).sum()),
    }
    assert out["test"]["with_temperature"]["values"] == 79 and out["test"]["with_temperature"]["studies"] == 11
    assert out["test"]["with_pressure"]["values"] == 42
    assert out["test"]["max_temperature_range_within_study"] == 0.0

    # ---------------------------------------------------------------- B. strata
    D["tbin"] = pd.cut(D.temperature_C, [-1, 20, 25, 45], labels=["20", "25", "30-35"])
    out["by_temperature"] = {}
    for b, s in D[D.temperature_C.notna()].groupby("tbin", observed=True):
        out["by_temperature"][str(b)] = {"values": int(len(s)), "studies": int(s.paper.nunique()),
                                         "plain": med(s.plain), "fixed": med(s.fixed), "learned": med(s.learned)}
    assert sum(b["values"] for b in out["by_temperature"].values()) == 79
    out["by_pressure"] = {}
    for b, s in D.groupby(D.pressure_token.map({"P:0.2bar": "0.2 bar", "P:1.0bar": "1 bar",
                                                "P:unknown": "not recorded"})):
        out["by_pressure"][b] = {"values": int(len(s)), "studies": int(s.paper.nunique()),
                                 "plain": med(s.plain), "fixed": med(s.fixed), "learned": med(s.learned)}
    # per-study rows, so that the bins can be read next to the studies that make them
    sel = D[D.temperature_C.notna() | (D.pressure_token != "P:unknown")]
    rows = []
    for p, s in sel.groupby("paper"):
        rows.append({"label": short(p), "paper": p,
                     "temperature_C": None if s.temperature_C.isna().all() else round(float(s.temperature_C.median()), 1),
                     "pressure": None if (s.pressure_token == "P:unknown").all() else s.pressure_token.mode()[0],
                     "values": int(len(s)), "polymers": int(s.group.nunique()),
                     "plain": med(s.plain), "fixed": med(s.fixed), "learned": med(s.learned)})
    out["studies"] = sorted(rows, key=lambda r: (r["temperature_C"] is None, r["temperature_C"] or 0))

    # ---------------------------------------------------------------- C. temperature series in the corpus
    T = c[c.temperature_C.notna()]
    ser = T.groupby(["paper", "group", "gas"]).temperature_C.nunique()
    ser = set(ser[ser >= 2].index)
    pairs = []
    for pp, gg, gas in ser:
        q = T[(T.paper == pp) & (T.group == gg) & (T.gas == gas)].sort_values("temperature_C")
        t1, t2 = q.temperature_C.iloc[0], q.temperature_C.iloc[-1]
        if t2 <= t1:
            continue
        pairs.append({"paper": pp, "group": gg, "gas": gas, "dT": round(float(t2 - t1), 1),
                      "dlog": round(float(q.log10_value.iloc[-1] - q.log10_value.iloc[0]), 3)})
    Pall = pd.DataFrame(pairs)
    # a usable series needs a step well above rounding and the physical direction (permeability rises with T);
    # the rest are three mislabelled ito pairs (one negative, two over 4 K) and a 0.1 K pair
    P = Pall[(Pall.dT >= 8) & (Pall.dlog > 0)].copy()
    P["per10"] = (P.dlog / P.dT * 10).round(3)
    polys = []
    for (pp, gg), s in P.groupby(["paper", "group"]):
        if len(s) < 2:
            continue
        m = float(np.median(s.dlog))
        polys.append({"label": short(pp), "paper": pp, "polymer": gg[:8], "gases": sorted(s.gas),
                      "n_gases": int(len(s)), "dT": round(float(np.median(s.dT)), 1),
                      "dlog_min": round(float(s.dlog.min()), 3), "dlog_max": round(float(s.dlog.max()), 3),
                      "per10_min": round(float(s.per10.min()), 3), "per10_max": round(float(s.per10.max()), 3),
                      "spread": round(float(np.median(np.abs(s.dlog - m))), 3)})
    out["series"] = {"pairs": int(len(P)), "polymers": len(polys), "studies": int(P.paper.nunique()),
                     "pairs_found": int(len(Pall)), "pairs_excluded": int(len(Pall) - len(P)),
                     "dT_min": round(float(P.dT.min()), 1), "dT_max": round(float(P.dT.max()), 1),
                     "dlog_min": round(float(P.dlog.min()), 3), "dlog_max": round(float(P.dlog.max()), 3),
                     "per10_min": round(float(P.per10.min()), 3), "per10_max": round(float(P.per10.max()), 3),
                     "rows": polys}
    assert out["series"]["pairs_found"] == 12
    assert out["series"]["pairs"] == 7 and out["series"]["polymers"] == 2

    # ---------------------------------------------------------------- D. pressure in the corpus
    pv = c.groupby("paper").pressure_token.agg(lambda s: len({x for x in s if x != "P:unknown"}))
    vals, _ = None, None
    vv = pd.read_parquet(ROOT / "property_measurements_v5.parquet").rename(
        columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    k2 = ((vv.confidence == "as_published") & vv.rereport_of_row.isna() & ~vv.value_conflict & ~vv.blindset_twin
          & vv.gas.isin(GAS) & vv.exclude_reason.isna())
    mod = vv[k2]
    out["corpus"] = {"values_raw": int(len(c)), "studies": int(c.paper.nunique()),
                     "studies_multi_temperature": int((T.groupby("paper").temperature_C.nunique() > 1).sum()),
                     "studies_multi_pressure": int((pv > 1).sum()),
                     "values_at_4bar": int((mod.pressure_token == "P:4.0bar").sum())}
    assert out["corpus"]["studies_multi_pressure"] == 0
    (OUT / "condition_dependence_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "studies"}, indent=1)[:3000])
    print("\nstudies:")
    print(pd.DataFrame(out["studies"]).to_string())


if __name__ == "__main__":
    main()
