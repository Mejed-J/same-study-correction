"""
Is the shared study shift a diffusivity or a solubility effect?  Reviewer 1, comment 8.

Permeability is P = D S.  A change in free volume acts on D and orders the gases by the square of
the kinetic diameter (D = A exp(-B d^2 / FFV)); a change in sorption affinity acts on S and orders
them by condensability, i.e. by critical temperature.  The table records P only, so the two are not
separated directly.  Two gas-resolved tests are possible:

  1. Between studies: for each pair of studies that measured the same polymer on all six gases,
     orient the difference so that the more permeable study comes first, and regress d_g on
     d_g^2 - mean(d^2) and on Tc_g - mean(Tc).  A positive d^2 slope with no Tc slope is the
     free-volume (diffusivity) signature.
  2. Within a study: the methanol comparison of noise_v5.py is a free-volume change measured on
     the same polymer, and gives the size ordering of a known preparation effect.

Also reported: the per-gas gas-specific part on all pairs and on the six-gas pairs only, because
the all-pairs value depends on how many gases a pair measured (a two-gas pair gives half the
difference mechanically) and is therefore not comparable across gases.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/transport_origin.py
Out:  results/transport_origin_v5.json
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

N_BOOT = 4000
rng = np.random.default_rng(20261209)

D2 = {"He": 0.260 ** 2, "H2": 0.289 ** 2, "CO2": 0.330 ** 2,
      "O2": 0.346 ** 2, "N2": 0.364 ** 2, "CH4": 0.380 ** 2}   # nm^2, Matteucci et al. 2006
TC = {"He": 5.19, "H2": 33.2, "CO2": 304.1, "O2": 154.6, "N2": 126.2, "CH4": 190.6}  # K
D_NM = {g: round(float(np.sqrt(v)), 3) for g, v in D2.items()}

PIN = {
    "pairs6": {"pairs": 21, "polymers": 12, "slope": 1.553, "slope_ci95": [0.728, 2.909],
               "share_pos": 0.762, "share_ci95": [0.667, 0.929]},
    "methanol": {"comparisons": 83, "polymers": 14, "studies": 6, "units6": 13,
                 "slope_d2": 4.497, "spearman_d2": 0.943, "p_d2": 0.005,
                 "spearman_tc": 0.486, "p_tc": 0.329},
    "by_gas_six": {"He": 0.097, "H2": 0.032, "CO2": 0.034, "O2": 0.016, "N2": 0.039, "CH4": 0.106},
}


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def rows_v5() -> pd.DataFrame:
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict
            & ~v.blindset_twin & v.gas.isin(GAS) & v.exclude_reason.isna())
    r = v[keep].rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    vals, _ = usable("v5")
    chk = r.groupby(["paper", "group", "gas"]).log10_value.median().rename("y").reset_index()
    m = chk.merge(vals, on=["paper", "group", "gas"], suffixes=("", "_u"))
    assert len(m) == len(vals) == len(chk) and np.allclose(m.y, m.y_u), "row filter differs from usable()"
    return r


def pair_rows(vals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for grp, g in vals.groupby("group"):
        if g.paper.nunique() < 2:
            continue
        w = g.pivot_table(index="paper", columns="gas", values="y", aggfunc="first")
        for p1, p2 in itertools.combinations(sorted(w.index), 2):
            a, b = w.loc[p1], w.loc[p2]
            gs = [x for x in GAS if pd.notna(a.get(x)) and pd.notna(b.get(x))]
            if len(gs) < 2:
                continue
            d = {x: float(a[x] - b[x]) for x in gs}
            sh = float(np.mean(list(d.values())))
            for x, y in d.items():
                rows.append({"pair": (grp, p1, p2), "group": grp, "gas": x,
                             "d": y, "shift": sh, "res": y - sh, "n": len(gs)})
    return pd.DataFrame(rows)


def slope_rows(P: pd.DataFrame, n_min: int) -> pd.DataFrame:
    out = []
    for (grp, p1, p2), q in P.groupby("pair"):
        gs = q.gas.tolist()
        if len(gs) < n_min:
            continue
        d = q.set_index("gas").loc[gs, "d"].to_numpy(float)
        y = d * np.sign(d.mean())
        x1 = np.array([D2[g] for g in gs]); x1 -= x1.mean()
        x2 = np.array([TC[g] for g in gs]); x2 -= x2.mean()
        b1 = float((x1 * y).sum() / (x1 * x1).sum())
        b2 = float((x2 * y).sum() / (x2 * x2).sum())
        sst = float(((y - y.mean()) ** 2).sum())
        pred = y.mean() + b1 * x1
        r2 = 1.0 - float(((y - pred) ** 2).sum()) / sst if sst > 0 else np.nan
        out.append({"group": grp, "n": len(gs), "b_d2": b1, "b_tc": b2, "r2": r2})
    return pd.DataFrame(out)


def boot(S: pd.DataFrame, cols: list[str], n=N_BOOT) -> dict:
    u = S.group.unique()
    idx = {p: S.index[S.group == p].to_numpy() for p in u}
    draws = []
    for _ in range(n):
        s = S.iloc[np.concatenate([idx[p] for p in rng.choice(u, len(u))])]
        draws.append([s[c].median() for c in cols] + [float((s.b_d2 > 0).mean())])
    draws = np.array(draws)
    ci = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {c: ci(draws[:, j]) for j, c in enumerate(cols)} | {"share_pos": ci(draws[:, -1])}


def methanol(r_all: pd.DataFrame) -> dict:
    a = r_all[(r_all.source_dataset == "datasetA") & (r_all.paper != NO_PAPER)].copy()
    a["meoh"] = a.post_treatment.astype(str).eq("methanol_treated")
    rows = []
    for (p, grp, gas), g in a.groupby(["paper", "group", "gas"]):
        if g.meoh.any() and (~g.meoh).any():
            rows.append({"paper": p, "group": grp, "gas": gas,
                         "sh": float(g.loc[g.meoh, "log10_value"].median()
                                     - g.loc[~g.meoh, "log10_value"].median())})
    M = pd.DataFrame(rows)
    med_g = M.groupby("gas")["sh"].median()
    rho, pv = stats.spearmanr([D2[g] for g in med_g.index], med_g.values)
    rhot, pt = stats.spearmanr([TC[g] for g in med_g.index], med_g.values)
    sl = []
    for _, q in M.groupby(["paper", "group"]):
        if len(q) != 6:
            continue
        y = q.set_index("gas").loc[list(GAS), "sh"].to_numpy(float)
        x1 = np.array([D2[g] for g in GAS]); x1 -= x1.mean()
        sl.append(float((x1 * y).sum() / (x1 * x1).sum()))
    return {"comparisons": int(len(M)), "polymers": int(M.group.nunique()), "studies": int(M.paper.nunique()),
            "units6": int(len(sl)), "slope_d2": round(float(np.median(sl)), 3),
            "spearman_d2": round(float(rho), 3), "p_d2": round(float(pv), 3),
            "spearman_tc": round(float(rhot), 3), "p_tc": round(float(pt), 3),
            "by_gas": {g: round(float(med_g[g]), 3) for g in GAS}}


def main() -> None:
    r_all = rows_v5()
    r_all = r_all[r_all.paper != NO_PAPER]
    vals = r_all.groupby(["paper", "group", "gas"]).log10_value.median().rename("y").reset_index()
    P = pair_rows(vals)

    S6 = slope_rows(P, 6)
    S4 = slope_rows(P, 4)
    assert (len(S6), S6.group.nunique()) == (PIN["pairs6"]["pairs"], PIN["pairs6"]["polymers"]), (len(S6), S6.group.nunique())
    assert abs(float(S6.b_d2.median()) - PIN["pairs6"]["slope"]) < 0.002
    assert abs(float((S6.b_d2 > 0).mean()) - PIN["pairs6"]["share_pos"]) < 0.002
    ci6 = boot(S6, ["b_d2", "b_tc", "r2"])
    assert ci6["b_d2"] == PIN["pairs6"]["slope_ci95"], ci6
    assert ci6["share_pos"] == PIN["pairs6"]["share_ci95"], ci6

    six = P[P.n == 6]
    by_gas_six = {g: med(six.loc[six.gas == g, "res"].abs()) for g in GAS}
    assert by_gas_six == PIN["by_gas_six"], by_gas_six

    M = methanol(r_all)
    assert (M["comparisons"], M["polymers"], M["studies"]) == (83, 14, 6)
    assert M["units6"] == PIN["methanol"]["units6"]
    assert abs(M["slope_d2"] - PIN["methanol"]["slope_d2"]) < 0.002
    assert abs(M["spearman_d2"] - PIN["methanol"]["spearman_d2"]) < 0.002

    res = {
        "design": {"unit": "study pair", "orientation": "the more permeable study of the pair first",
                   "bootstrap": N_BOOT, "cluster": "polymer", "d": "kinetic diameter (nm), Matteucci et al. 2006",
                   "tc": "critical temperature (K)"},
        "pairs6": {"pairs": int(len(S6)), "polymers": int(S6.group.nunique()),
                   "median_slope_d2": med(S6.b_d2), "slope_d2_ci95": ci6["b_d2"],
                   "median_slope_tc": med(S6.b_tc), "slope_tc_ci95": ci6["b_tc"],
                   "share_slope_positive": round(float((S6.b_d2 > 0).mean()), 3),
                   "share_positive_ci95": ci6["share_pos"],
                   "median_r2": med(S6.r2), "r2_ci95": ci6["r2"],
                   "range_d2": round(max(D2.values()) - min(D2.values()), 3),
                   "implied_spread_log": round(med(S6.b_d2) * (max(D2.values()) - min(D2.values())), 3)},
        "pairs4plus": {"pairs": int(len(S4)), "polymers": int(S4.group.nunique()),
                       "median_slope_d2": med(S4.b_d2), "median_slope_tc": med(S4.b_tc),
                       "share_slope_positive": round(float((S4.b_d2 > 0).mean()), 3)},
        "by_gas": {g: {"d_nm": D_NM[g], "d2_nm2": round(D2[g], 4), "tc_K": TC[g],
                       "gas_specific_all": med(P.loc[P.gas == g, "res"].abs()),
                       "gas_specific_six": by_gas_six[g],
                       "methanol": M["by_gas"][g]} for g in GAS},
        "methanol": M,
    }
    (OUT / "transport_origin_v5.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
