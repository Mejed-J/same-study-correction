"""
Does the between-study shared shift depend on gas, polymer family, temperature, pressure or film
treatment?  Reviewer 2, comment 4.  Same table and filters as noise_v5.py.

For every pair of studies that measured the same polymer on >= 2 common gases, d_g is the difference
of log10 P for gas g, the shared shift is mean_g d_g, and the gas-specific part is d_g - shift.
Reported: the gas-specific part by gas; the shift size by the temperature difference of the pair and
by polymer class; the share of values with a recorded pressure; and the methanol effect of noise_v5.py
compared with the between-study gas-specific part.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/shift_dependence.py
Out:  results/shift_dependence_v5.json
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
from scipy import stats

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
os.environ["PAPER_TEST_DATA"] = "v5"
from study_table import NO_PAPER, usable  # noqa: E402
from quick_checks import GAS  # noqa: E402

N_BOOT = 2000
rng = np.random.default_rng(20261204)


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def boot_ci(units, stat, n=N_BOOT) -> list[float]:
    units = np.asarray(units, dtype=object)
    u = pd.unique(units)
    idx = [np.flatnonzero(units == x) for x in u]
    out = [stat(np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])) for _ in range(n)]
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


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


def main() -> None:
    r_all = rows_v5()
    r = r_all[r_all.paper != NO_PAPER]
    vals = r.groupby(["paper", "group", "gas"]).log10_value.median().rename("y").reset_index()

    meta = r.groupby(["paper", "group"]).agg(
        temp=("temperature_C", "median"),
        n_temp=("temperature_C", "count"),
        meth=("post_treatment", lambda s: bool((s == "methanol_treated").any())),
        post=("post_treatment", lambda s: None if s.notna().sum() == 0 else s.dropna().iloc[0]),
        cls=("polymer_class_upstream", lambda s: None if s.notna().sum() == 0 else s.dropna().iloc[0]),
    )
    cls_map = r.groupby("group").polymer_class_upstream.agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else None)
    P, D = [], []
    for grp, g in vals.groupby("group"):
        if g.paper.nunique() < 2:
            continue
        w = g.pivot_table(index="paper", columns="gas", values="y", aggfunc="first")
        for p1, p2 in itertools.combinations(sorted(w.index), 2):
            d = (w.loc[p1] - w.loc[p2]).dropna()
            if len(d) < 2:
                continue
            if bool((d.abs() < 1e-6).all()):
                continue
            t1, t2 = meta.temp.get((p1, grp)), meta.temp.get((p2, grp))
            c1, c2 = meta.cls.get((p1, grp)), meta.cls.get((p2, grp))
            P.append({"group": grp, "p1": p1, "p2": p2, "k": len(d), "shift": float(d.mean()),
                      "dt": abs(float(t1) - float(t2)) if (t1 == t1 and t2 == t2) else np.nan,
                      "t_min": min(t1, t2) if (t1 == t1 and t2 == t2) else np.nan,
                      "cls": cls_map.get(grp),
                      "meth1": bool(meta.meth.get((p1, grp), False)), "meth2": bool(meta.meth.get((p2, grp), False))})
            D += [{"group": grp, "p1": p1, "p2": p2, "gas": gas, "d": float(x), "spec": float(x - d.mean())}
                  for gas, x in d.items()]
    P, D = pd.DataFrame(P), pd.DataFrame(D)
    asb, asp = P["shift"].abs().to_numpy(), D.spec.abs()
    out = {"study_pairs": int(len(P)), "polymers": int(P.group.nunique()),
           "median_abs_shift": med(asb), "median_abs_specific": med(asp)}

    P["key"] = P.group + "|" + P.p1 + "|" + P.p2
    D["key"] = D.group + "|" + D.p1 + "|" + D.p2
    out["by_gas"] = {g: {"n": int((D.gas == g).sum()), "median_abs_specific": med(asp[D.gas == g]),
                         "share_specific_over_0.1": round(float((asp[D.gas == g] > 0.1).mean()), 3),
                         "median_abs_shift": med(P.loc[P.key.isin(set(D.loc[D.gas == g, "key"])), "shift"].abs()),
                         "median_abs_difference": med(D.d[D.gas == g].abs())} for g in GAS}

    T = P[P.dt.notna()].copy()
    # the first bin is the pairs that record the same temperature on both sides; it must be counted,
    # because it is the matched-condition group the comparison is about
    bins = [(0.0, 1e-12, "0", True), (0.0, 0.5, "0-0.5", False), (0.5, 2, "0.5-2", False),
            (2, 5, "2-5", False), (5, 15, "5-15", False), (15, 1e9, ">15", False)]
    def _sel(a, b, closed_lo):
        return (T.dt >= a) if closed_lo else (T.dt > a)
    out["temperature"] = {
        "pairs_with_both_temperatures": int(len(T)),
        "median_abs_dt": med(T.dt),
        "by_dt": {name: {"pairs": int((_sel(a, b, c) & (T.dt <= b)).sum()),
                         "median_abs_shift": med(T.loc[_sel(a, b, c) & (T.dt <= b), "shift"].abs())}
                  for a, b, name, c in bins},
        "spearman_absdt_absshift": {"rho": round(float(stats.spearmanr(T.dt, T["shift"].abs()).statistic), 3),
                                    "p": float(stats.spearmanr(T.dt, T["shift"].abs()).pvalue),
                                    "ci95": boot_ci(T.group, lambda ix: stats.spearmanr(T.dt.to_numpy()[ix],
                                                                                        T["shift"].abs().to_numpy()[ix]).statistic)},
    }
    # temperature level: does the shift size depend on the colder study's temperature?
    out["temperature"]["spearman_tmin_absshift"] = {
        "rho": round(float(stats.spearmanr(T.t_min, T["shift"].abs()).statistic), 3),
        "p": float(stats.spearmanr(T.t_min, T["shift"].abs()).pvalue)}

    # family: one value per polymer (pairs of one polymer are not independent)
    C = P[P.cls.notna() & (P.cls != "None")].copy()
    per = C.groupby(["group", "cls"]).agg(med_shift=("shift", lambda x: float(np.median(np.abs(x)))),
                                          med_spec=("spec_key", "first") if False else ("k", "first"))
    spec = D.copy()
    spec["key"] = spec.group + "|" + spec.p1 + "|" + spec.p2
    med_spec = spec.groupby(["group", "p1", "p2"]).spec.apply(lambda x: float(np.median(np.abs(x))))
    sm = med_spec.groupby(level=0).median()
    per["med_spec"] = per.index.get_level_values(0).map(sm)
    grp = [(c, x) for c, x in per.groupby("cls") if len(x) >= 5]
    if len(grp) >= 2:
        kw = stats.kruskal(*[x.med_spec.to_numpy() for _, x in grp])
        out["polymer_family"] = {
            "polymers_with_class": int(len(per)), "classes_with_5plus_polymers": len(grp),
            "kruskal_p_specific": round(float(kw.pvalue), 3),
            "by_class": {str(c): {"polymers": int(len(x)), "median_abs_specific": med(x.med_spec),
                                  "median_abs_shift": med(x.med_shift)} for c, x in grp}}
    M = P[(P.meth1 != P.meth2)]
    out["treatment"] = {"pairs_one_side_methanol": int(len(M)),
                        "median_abs_shift": med(M["shift"].abs()) if len(M) else None,
                        "median_abs_shift_same_treatment": med(P[P.meth1 == P.meth2]["shift"].abs())}
    nz = r[r.post_treatment.notna()]
    vp = r_all.groupby(["paper", "group", "gas"]).pressure_token.agg(
        lambda s: "P:unknown" if bool((s == "P:unknown").all()) else s[s != "P:unknown"].iloc[0])
    out["pressure"] = {"values_with_pressure": int((vp != "P:unknown").sum()), "values": int(len(vp)),
                       "pressure_tokens": {str(k): int(v) for k, v in vp.value_counts().items()}}
    out["treatment_records"] = {"values_with_post_treatment": int(len(nz)),
                                "tokens": {str(k): int(v) for k, v in nz.post_treatment.value_counts().items()}}
    (OUT / "shift_dependence_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
