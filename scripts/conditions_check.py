"""
Does the shared shift survive a comparison at matched conditions?  (Reviewer 1, comment 4)

Between-study disagreement is described as a shift shared by all gases.  The reviewer asks for a more
controlled comparison: pairs of studies at comparable temperature and pressure, and whether the shared
shift remains dominant once the experiment conditions are considered.

Two conditions are recorded often enough to use: temperature (3,215 of the 5,337 values) and pressure
(149).  This script measures:

  * how many study pairs record the condition on both sides, and how many agree per common gas;
  * the shared-shift share, the median disagreement and the gas-specific part on the pairs that agree
    in temperature, against all pairs and against the pairs that record a temperature and disagree;
  * the shift and its share in bins of temperature difference, for the pairs that record it;
  * pressure: coverage, the pairs that record it, and whether any study measures one polymer at two
    pressures (a direct pressure effect).

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/conditions_check.py
Out:  results/conditions_v5.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(_HERE))
os.environ["PAPER_TEST_DATA"] = "v5"
import noise_v5 as nv  # noqa: E402

KEYS = ["paper", "group", "gas"]


def labels(r: pd.DataFrame, col: str, unknown: str) -> pd.Series:
    """One label per value: the unique recorded token of its rows, 'mixed' or 'unknown'."""
    x = r[col].where(r[col] != unknown)
    g = r.assign(v=x).groupby(KEYS).v
    n = g.nunique(dropna=True)
    out = g.first().where(n == 1)
    out[n > 1] = "mixed"
    return out.fillna("unknown").rename(col)


def temp_number(t: str) -> float:
    return float(t.split(":")[1]) if isinstance(t, str) and t.startswith("T:") and t != "T:unknown" else np.nan


def main() -> None:
    r = nv.rows_v5()
    vals, _ = nv.usable("v5")
    L = pd.concat([labels(r, "temperature_token", "T:unknown"),
                   labels(r, "pressure_token", "P:unknown")], axis=1)
    v = vals.merge(L.reset_index(), on=KEYS, how="left")
    assert v.temperature_token.notna().all() and v.pressure_token.notna().all()

    rows, pairs = [], []
    for grp, g in v[v.paper != nv.NO_PAPER].groupby("group"):
        if g.paper.nunique() < 2:
            continue
        w = g.pivot_table(index="paper", columns="gas", values="y", aggfunc="first")
        t = g.pivot_table(index="paper", columns="gas", values="temperature_token", aggfunc="first")
        p = g.pivot_table(index="paper", columns="gas", values="pressure_token", aggfunc="first")
        for a, b in itertools.combinations(sorted(w.index), 2):
            d = (w.loc[a] - w.loc[b]).dropna()
            if len(d) < 2 or bool((d.abs() < 1e-6).all()):
                continue
            gases = list(d.index)
            ta, tb = t.loc[a, gases].fillna("unknown"), t.loc[b, gases].fillna("unknown")
            pa, pb = p.loc[a, gases].fillna("unknown"), p.loc[b, gases].fillna("unknown")
            known = lambda s: ~s.isin(["unknown", "mixed"])  # noqa: E731
            rec = {"group": grp, "p1": a, "p2": b, "k": len(d), "ss": float((d ** 2).sum()),
                   "ss_shift": len(d) * float(d.mean()) ** 2, "shift": float(d.mean()),
                   "t_known": bool(known(ta).all() and known(tb).all()),
                   "t_same": bool(((ta == tb) & known(ta)).all()),
                   "p_known": bool(known(pa).all() and known(pb).all()),
                   "p_same": bool(((pa == pb) & known(pa)).all())}
            if rec["t_known"]:
                num = np.array([temp_number(x) for x in ta])
                num2 = np.array([temp_number(x) for x in tb])
                rec["dt"] = float(np.mean(np.abs(num - num2)))
                rec["t1"] = float(np.mean(num))
            pairs.append(rec)
            for gas, x in d.items():
                rows.append({"group": grp, "p1": a, "p2": b, "gas": gas, "d": float(x),
                             "spec": float(x - d.mean()), "t_same": rec["t_same"],
                             "t_known": rec["t_known"], "p_same": rec["p_same"],
                             "p_known": rec["p_known"]})
    R, D = pd.DataFrame(pairs), pd.DataFrame(rows)
    assert len(R) == 703 and len(D) == 1830
    R["key"] = R.p1 + "|" + R.p2 + "|" + R.group
    D["key"] = D.p1 + "|" + D.p2 + "|" + D.group

    def stat(mask: pd.Series) -> dict:
        x = R[mask]
        if len(x) == 0:
            return {"pairs": 0, "polymers": 0, "values": 0}
        dz = D[D.key.isin(set(x.key))]
        dd, sp = dz.d.abs(), dz.spec.abs()
        return {"pairs": int(mask.sum()), "polymers": int(x.group.nunique()), "values": int(len(dd)),
                "share": round(float(x.ss_shift.sum() / x.ss.sum()), 3),
                "median_disagreement": round(float(dd.median()), 3),
                "median_abs_shift": round(float(x["shift"].abs().median()), 3),
                "median_gas_specific": round(float(sp.median()), 3),
                "median_pair_share": round(float((x.ss_shift / x.ss).median()), 3),
                "expected_share": round(float(len(x) / x.k.sum()), 3)}

    def boot_share(mask: pd.Series) -> list[float]:
        x = R[mask].reset_index(drop=True)
        ix = x.group.to_numpy().astype(object)
        return nv.boot_ci(ix, lambda idx, x=x: float(x.ss_shift.to_numpy()[idx].sum() /
                                                    x.ss.to_numpy()[idx].sum()))

    masks = {"all": R.index >= 0, "t_known": R.t_known, "t_same": R.t_same,
             "t_known_differ": R.t_known & ~R.t_same,
             "p_known": R.p_known, "p_same": R.p_same,
             "t_same_and_p_same": R.t_same & R.p_same}
    out = {k: stat(m) for k, m in masks.items()}
    out["t_same"]["share_ci95"] = boot_share(R.t_same)
    out["t_known_differ"]["share_ci95"] = boot_share(R.t_known & ~R.t_same)
    # which temperature the matched pairs sit at (one label per pair; all common gases agree)
    lab = {}
    for _, x in R[R.t_same].iterrows():
        g = v[(v.group == x.group) & (v.paper == x.p1)]
        tok = g.temperature_token.iloc[0]
        lab[tok] = lab.get(tok, 0) + 1
    out["t_same"]["temperature_labels"] = lab

    # ---- shift share against the temperature difference, where both sides record it
    tk = R[R.t_known].copy()
    tk["key"] = tk.p1 + "|" + tk.p2 + "|" + tk.group
    bins = [(-0.01, 0.01, "0 K"), (0.01, 5.0, "0-5 K"), (5.0, 15.0, "5-15 K"), (15.0, 1e9, "above 15 K")]
    out["by_temperature_difference"] = {}
    for lo, hi, name in bins:
        sel = (tk.dt > lo) & (tk.dt <= hi)
        x = tk[sel]
        dd = D[D.key.isin(set(x.key))].d.abs()
        out["by_temperature_difference"][name] = {
            "pairs": int(sel.sum()),
            "share": round(float(x.ss_shift.sum() / x.ss.sum()), 3),
            "median_abs_shift": round(float(x["shift"].abs().median()), 3),
            "median_disagreement": round(float(dd.median()), 3)}

    # pressure labels of the test values (the 871 scored triples)
    H = pd.concat([pd.read_csv(RUNS / run / "hidden_study_rows.csv").assign(run=run)
                   for run in ("paper_test_v5", "paper_test_v5_split1", "paper_test_v5_split2")], ignore_index=True)
    hk = H.merge(L.reset_index(), on=KEYS, how="left")
    # ---- pressure
    pv = v[v.pressure_token != "unknown"]
    out["pressure"] = {
        "values_recorded": int(len(pv)), "by_label": pv.pressure_token.value_counts().to_dict(),
        "polymers": int(pv.group.nunique()), "studies": int(pv.paper.nunique()),
        "pairs_both_recorded": int(R.p_known.sum()), "pairs_same": int((R.p_known & R.p_same).sum()),
        "cells_at_two_pressures": int((pv.groupby(["paper", "group"]).pressure_token.nunique() > 1).sum()),
        "four_bar": {"values": int((pv.pressure_token == "P:4.0bar").sum()),
                     "gases": sorted(pv[pv.pressure_token == "P:4.0bar"].gas.unique().tolist()),
                     "polymers": int(pv[pv.pressure_token == "P:4.0bar"].group.nunique()),
                     "in_scored_polymers": int(pv[pv.pressure_token == "P:4.0bar"].group
                                               .isin(H.group.unique()).sum())}}
    cnt = H.groupby(KEYS).size()
    hu = hk[hk.set_index(KEYS).index.isin(cnt[cnt == 3].index)].drop_duplicates(KEYS)
    out["scored"] = {"rows": int(len(H)), "values": int(len(hu)), "values_any_split": int(len(hk.drop_duplicates(KEYS))),
                     "temperature_recorded": int((hu.temperature_token != "unknown").sum()),
                     "pressure_recorded": int((hu.pressure_token != "unknown").sum()),
                     "pressure_labels": hu.pressure_token.value_counts().to_dict()}

    assert out["all"] == {**out["all"], "pairs": 703, "polymers": 107, "values": 1830,
                          "share": 0.969, "median_disagreement": 0.243, "expected_share": 0.384}
    assert (out["t_known"]["pairs"], out["t_known"]["polymers"], out["t_known"]["values"]) == (238, 31, 628)
    assert out["t_known"]["share"] == 0.964
    assert (out["t_same"]["pairs"], out["t_same"]["polymers"], out["t_same"]["values"]) == (77, 21, 202)
    assert out["t_same"]["share"] == 0.945 and out["t_same"]["median_disagreement"] == 0.287
    assert out["t_same"]["median_abs_shift"] == 0.249 and out["t_same"]["median_gas_specific"] == 0.066
    assert out["t_same"]["expected_share"] == 0.381 and out["t_same"]["median_pair_share"] == 0.894
    assert out["t_known_differ"]["pairs"] == 161 and out["t_known_differ"]["values"] == 426
    assert out["t_known_differ"]["share"] == 0.970 and out["t_known_differ"]["median_disagreement"] == 0.451
    assert out["pressure"]["values_recorded"] == 149 and out["pressure"]["polymers"] == 21
    assert (out["pressure"]["pairs_both_recorded"], out["pressure"]["pairs_same"]) == (5, 5)
    assert out["pressure"]["cells_at_two_pressures"] == 0
    assert out["pressure"]["four_bar"]["values"] == 6 and out["pressure"]["four_bar"]["in_scored_polymers"] == 0
    assert (out["scored"]["values"], out["scored"]["temperature_recorded"],
            out["scored"]["pressure_recorded"]) == (871, 79, 42)
    assert {k: v["pairs"] for k, v in out["by_temperature_difference"].items()} == {
        "0 K": 77, "0-5 K": 77, "5-15 K": 41, "above 15 K": 43}

    (OUT / "conditions_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
