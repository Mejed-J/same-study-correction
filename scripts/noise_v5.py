"""
Between-study disagreement on the v5 table (CPU, about a minute).  The same questions as
opportunities/noise_checks.py checks 6-8, which ran on the older v3 table (structure_id identity,
reference strings, no re-report flags).  Here everything uses the v5 identities and filters of the
hidden-study test, so the paper's numbers all come from one table:

  study    paper_id_resolved          (rows without a study, 'polyverse:unresolved', are left out)
  polymer  polymer_group              (one group per polymer, whatever the repeat-unit writing)
  rows     as_published, not a re-report, no value conflict, not a blindset twin, one of the six
           gases, no exclude_reason   (= opportunities/paper_test_transformer.usable, asserted)
  value    median log10 P of a (study, polymer, gas)

  A. anatomy     two studies measured the same polymer on >= 2 common gases: how much of their
                 disagreement is one shift shared by every gas?  Share = sum over pairs of
                 k * mean(d)^2 / sum of d^2 (k common gases); if gases varied independently the
                 share would be 1/k on average (sum k / sum k^2 ... reported as #pairs / sum k, as
                 the v3 check).  Pairs whose differences are all exactly 0 are copies and dropped.
  B. difference  two polymers measured in the same two studies (same gas): does their difference
                 agree better across studies than the values do?  offset share = 1 - r^2 / 2, with
                 r = median |difference disagreement| / median |value disagreement|.
  C. processing  dataset A rows only (the only source that records them): methanol-treated vs
                 untreated film and aged vs fresh film of the same polymer in the same study.
95 % intervals: bootstrap over polymers (A, C) or over study pairs (B), 2,000 draws.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/noise_v5.py
Out:  results/noise_v5.json, noise_v5_pairs.csv (study pairs), noise_v5_values.csv
      (per gas), noise_v5_selectivity.csv (per gas pair)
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
os.environ["PAPER_TEST_DATA"] = "v5"
from study_table import NO_PAPER, usable  # noqa: E402
from quick_checks import GAS  # noqa: E402

PAIRS = [("CO2", "CH4"), ("CO2", "N2"), ("O2", "N2"), ("H2", "CH4"), ("H2", "N2"), ("He", "N2")]
N_BOOT = 2000
rng = np.random.default_rng(20261108)
R2 = float(np.sqrt(2))


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def rows_v5() -> pd.DataFrame:
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(GAS) & v.exclude_reason.isna())
    r = v[keep].rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    vals, _ = usable("v5")
    chk = r.groupby(["paper", "group", "gas"]).log10_value.median().rename("y").reset_index()
    m = chk.merge(vals, on=["paper", "group", "gas"], suffixes=("", "_u"))
    assert len(m) == len(vals) == len(chk) and np.allclose(m.y, m.y_u), "row filter differs from usable()"
    return r


def boot_ci(units, stat, n=N_BOOT) -> list[float]:
    """stat(index array) over a cluster bootstrap of `units`."""
    units = np.asarray(units, dtype=object)
    u = pd.unique(units)
    idx = [np.flatnonzero(units == x) for x in u]
    out = [stat(np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])) for _ in range(n)]
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


# ----------------------------------------------------------------------------- A. anatomy
def anatomy(vals: pd.DataFrame, temp: pd.Series) -> tuple[dict, pd.DataFrame]:
    v = vals[vals.paper != NO_PAPER]
    R, D, S, copies = [], [], [], 0
    for grp, g in v.groupby("group"):
        if g.paper.nunique() < 2:
            continue
        w = g.pivot_table(index="paper", columns="gas", values="y", aggfunc="first")
        for p1, p2 in itertools.combinations(sorted(w.index), 2):
            d = (w.loc[p1] - w.loc[p2]).dropna()
            if len(d) < 2:
                continue
            if bool((d.abs() < 1e-6).all()):
                copies += 1
                continue
            t1, t2 = temp.get((p1, grp), "T:unknown"), temp.get((p2, grp), "T:unknown")
            same_t = bool(t1 == t2 and "unknown" not in str(t1))
            R.append({"group": grp, "p1": p1, "p2": p2, "k": len(d), "ss": float((d ** 2).sum()),
                      "ss_shift": len(d) * float(d.mean()) ** 2, "shift": float(d.mean()), "same_t": same_t})
            D += [{"group": grp, "p1": p1, "p2": p2, "gas": gas, "d": float(x), "spec": float(x - d.mean()),
                   "same_t": same_t} for gas, x in d.items()]
            for a, b in PAIRS:
                if a in d.index and b in d.index:
                    S.append({"group": grp, "pair": f"{a}/{b}", "diff": abs(float(d[a] - d[b])), "same_t": same_t})
    R, D, S = pd.DataFrame(R), pd.DataFrame(D), pd.DataFrame(S)
    D.to_csv(OUT / "noise_v5_values.csv", index=False)
    S.to_csv(OUT / "noise_v5_selectivity.csv", index=False)

    def share(ix, Rr=R):
        x = Rr.iloc[ix]
        return float(x.ss_shift.sum() / x.ss.sum())

    out = {"study_pairs": int(len(R)), "polymers": int(R.group.nunique()), "studies": int(len(set(R.p1) | set(R.p2))),
           "copied_pairs_dropped": copies}
    # robustness: the pooled share is a ratio of sums of squares, so a few very large disagreements weigh
    # heavily.  Per-pair share (median over pairs) and the pooled share without the largest shifts.
    R["pshare"] = R.ss_shift / R.ss
    out["per_pair_share"] = {"median": med(R.pshare), "median_ci95": boot_ci(R.group, lambda ix: np.median(R.pshare.to_numpy()[ix])),
                             "expected_median_if_independent": med(1.0 / R.k)}
    out["pooled_share_without_large_shifts"] = {
        f"abs_shift_below_{c}": {"pairs": int((R["shift"].abs() < c).sum()),
                                 "share": round(float(R[R["shift"].abs() < c].ss_shift.sum() / R[R["shift"].abs() < c].ss.sum()), 3),
                                 "expected": round(float((R["shift"].abs() < c).sum() / R[R["shift"].abs() < c].k.sum()), 3)}
        for c in (2.0, 1.0, 0.5)}
    big = R[R["shift"].abs() > 2]
    out["pairs_with_abs_shift_over_2_log"] = {"pairs": int(len(big)), "polymers": int(big.group.nunique()),
                                             "pairs_per_polymer": big.group.value_counts().to_dict()}
    f = R["shift"].abs()
    out["pairs_with_shift_within_0.05_of_an_integer_ge_1"] = int((((f - f.round()).abs() < 0.05) & (f > 0.9)).sum())
    for kmin in (2, 3):
        s = R[R.k >= kmin].reset_index(drop=True)
        out[f"with_{kmin}plus_common_gases"] = {
            "study_pairs": int(len(s)), "polymers": int(s.group.nunique()),
            "share_one_common_shift": round(share(np.arange(len(s)), s), 3),
            "share_one_common_shift_ci95": boot_ci(s.group, lambda ix, s=s: share(ix, s)),
            "share_expected_if_gases_independent": round(float(len(s) / s.k.sum()), 3)}
    ad = D.d.abs()
    out["permeability"] = {
        "values_compared": int(len(D)),
        "median_disagreement": med(ad), "median_disagreement_ci95": boot_ci(D.group, lambda ix: np.median(ad.to_numpy()[ix])),
        "factor": round(10 ** float(np.median(ad)), 2),
        "floor_single_measurement": round(float(np.median(ad)) / R2, 3),
        "median_abs_common_shift": med(R["shift"].abs()), "median_gas_specific_part": med(D.spec.abs()),
        "share_pairs_over_0.5_log": round(float((R["shift"].abs() > 0.5).mean()), 3),
        "same_temperature_only": {"values": int(D.same_t.sum()), "median_disagreement": med(ad[D.same_t])},
        "by_gas": {g: {"n": int((D.gas == g).sum()), "median_disagreement": med(ad[D.gas == g])} for g in GAS}}
    out["selectivity"] = {
        "pairs": int(len(S)), "median_disagreement": med(S["diff"]),
        "median_disagreement_ci95": boot_ci(S.group, lambda ix: np.median(S["diff"].to_numpy()[ix])),
        "floor_single_measurement": round(float(np.median(S["diff"])) / R2, 3),
        "same_temperature_only": med(S.loc[S.same_t, "diff"]) if S.same_t.any() else None,
        "by_gas_pair": {p: {"n": int(len(x)), "median_disagreement": med(x["diff"])} for p, x in S.groupby("pair")}}
    return out, R


# ----------------------------------------------------------------------------- B. difference floor
def difference_floor(vals: pd.DataFrame) -> dict:
    v = vals[vals.paper != NO_PAPER]
    by = defaultdict(list)
    for (grp, gas), g in v.groupby(["group", "gas"]):
        if len(g) < 2:
            continue
        d = dict(zip(g.paper, g.y))
        for p1, p2 in itertools.combinations(sorted(d), 2):
            by[(gas, p1, p2)].append((d[p1], d[p2]))
    dd, dv, unit_d, unit_v = [], [], [], []
    for key, lst in by.items():
        if len(lst) < 2 or all(abs(a - b) < 1e-6 for a, b in lst):
            continue
        u = f"{key[1]}|{key[2]}"
        for (a1, a2), (b1, b2) in itertools.combinations(lst, 2):
            dd.append(abs((a1 - b1) - (a2 - b2))); unit_d.append(u)
        for a, b in lst:
            dv.append(abs(a - b)); unit_v.append(u)
    dd, dv = np.array(dd), np.array(dv)
    ud, uv = np.array(unit_d, dtype=object), np.array(unit_v, dtype=object)
    units = pd.unique(np.r_[ud, uv])
    idd = {x: np.flatnonzero(ud == x) for x in units}
    idv = {x: np.flatnonzero(uv == x) for x in units}
    r = float(np.median(dd) / np.median(dv))
    bs = []
    for _ in range(N_BOOT):
        pk = rng.choice(units, len(units))
        a = np.concatenate([idd[x] for x in pk]); b = np.concatenate([idv[x] for x in pk])
        if len(a) and len(b):
            rr = np.median(dd[a]) / np.median(dv[b])
            bs.append(max(0.0, 1 - rr * rr / 2))
    return {"study_pair_gas_combinations": int(len(units)), "polymer_pairs": int(len(dd)),
            "median_value_disagreement": med(dv), "median_difference_disagreement": med(dd),
            "ratio": round(r, 3), "ratio_expected_if_no_study_offset": round(R2, 3),
            "share_of_value_disagreement_that_is_a_study_offset": round(max(0.0, 1 - r * r / 2), 3),
            "share_ci95": [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])]}


# ----------------------------------------------------------------------------- C. processing
def processing(r: pd.DataFrame) -> dict:
    a = r[(r.source_dataset == "datasetA") & (r.paper != NO_PAPER)].copy()
    a["meoh"] = a.post_treatment.astype(str).eq("methanol_treated")
    num = a.aging.astype(str).str.extract(r"([\d.]+)\s*(day|h|month)", expand=True)
    per = num[1].map({"day": 1.0, "h": 1 / 24, "month": 30.0})
    a["days"] = np.where(a.aging.isna(), 0.0, num[0].astype(float) * per)

    def summarise(rows: list[dict]) -> dict:
        x = pd.DataFrame(rows)
        if x.empty:
            return {"comparisons": 0}
        s = x["shift"].to_numpy()
        return {"comparisons": int(len(x)), "polymers": int(x.group.nunique()), "studies": int(x.paper.nunique()),
                "median_shift": med(s), "median_shift_ci95": boot_ci(x.group, lambda ix: np.median(s[ix])),
                "share_same_sign_as_median": round(float((np.sign(s) == np.sign(np.median(s))).mean()), 3),
                "by_gas": {g: {"n": int((x.gas == g).sum()), "median_shift": med(x.loc[x.gas == g, "shift"])}
                           for g in GAS if (x.gas == g).any()}}

    m_rows, a_rows = [], []
    for (p, grp, gas), g in a.groupby(["paper", "group", "gas"]):
        if g.meoh.any() and (~g.meoh).any():
            m_rows.append({"paper": p, "group": grp, "gas": gas,
                           "shift": float(g.loc[g.meoh, "log10_value"].median() - g.loc[~g.meoh, "log10_value"].median())})
        # ageing: oldest minus freshest film WITHIN one film treatment (methanol-treated and untreated
        # films are compared separately, so a treatment difference cannot pass for an ageing effect)
        for _, h in g[g.days.notna()].groupby("meoh"):
            if h.days.nunique() >= 2:
                old, new = h[h.days == h.days.max()], h[h.days == h.days.min()]
                a_rows.append({"paper": p, "group": grp, "gas": gas, "days": float(h.days.max() - h.days.min()),
                               "shift": float(old.log10_value.median() - new.log10_value.median())})
    out = {"methanol_treated_minus_untreated": summarise(m_rows), "aged_minus_fresh": summarise(a_rows)}
    if a_rows:
        out["aged_minus_fresh"]["median_days_apart"] = med(pd.DataFrame(a_rows).days)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r = rows_v5()
    vals, _ = usable("v5")
    temp = r.groupby(["paper", "group"]).temperature_token.first()
    A, R = anatomy(vals, temp)
    res = {"table": "property_measurements_v5.parquet, filters of paper_test_transformer.usable",
           "A_anatomy": A, "B_difference_floor": difference_floor(vals), "C_processing": processing(r)}
    R.to_csv(OUT / "noise_v5_pairs.csv", index=False)
    (OUT / "noise_v5.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
