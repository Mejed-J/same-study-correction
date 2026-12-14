"""
Selectivity of the hidden-study predictions, before and after the correction (R1 comment 7).

Table 1 scores permeability.  For membrane screening the quantity is the ratio of two
permeabilities, so this script scores log10 selectivity, y_a - y_b, for the six gas pairs used in
the study-to-study analysis.  A polymer enters a pair when both gases are among its scored values;
the rows are the 871 values present in all three splits, so the counts match Table S16.

Predictions: signed structure-only (in-context runs), fixed_check and learned
(hidden_study_rows.csv).  The fixed correction adds the same offset to every gas of a study, so it
cancels exactly in the ratio (asserted); the learned correction moves each gas by its anchors'
residual on that gas.

95 % intervals: cluster bootstrap over studies, 2,000 draws, the three splits resampled with the
same papers and the per-split medians averaged inside each draw.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/selectivity.py
Out:  results/selectivity_v5.json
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

ROOT = ROOT
sys.path.insert(0, str(ROOT))
from baseline_analyze import SPLITS  # noqa: E402

OPP = ROOT
OUT = RESULTS
KEYS = ["paper", "group", "gas"]
PAIRS = [("CO2", "CH4"), ("CO2", "N2"), ("O2", "N2"), ("H2", "CH4"), ("H2", "N2"), ("He", "N2")]
N_BOOT = 2000
LOG2 = float(np.log10(2))
rng = np.random.default_rng(20261208)

PIN = {  # split-averaged medians, from the run that produced the table
    "CO2/CH4": (0.140, 0.090), "CO2/N2": (0.098, 0.066), "O2/N2": (0.110, 0.069),
    "H2/CH4": (0.275, 0.152), "H2/N2": (0.223, 0.169), "He/N2": (0.221, 0.161),
    "ALL": (0.134, 0.089)}


def load(tag: str) -> pd.DataFrame:
    H = pd.read_csv(OPP / "runs" / f"paper_test{tag}" / "hidden_study_rows.csv")
    R = pd.read_csv(OPP / "runs" / f"incontext{tag}" / "rows.csv")
    R = R[R.model == "transformer"][KEYS + ["pred"]].rename(columns={"y": "y_ic"})
    m = H.merge(R, on=KEYS)
    assert len(m) == len(H) == len(R), (tag, len(m), len(H), len(R))
    assert np.allclose((m.y - m.pred).abs(), m.err_plain, atol=1e-6)
    assert np.allclose((m.fixed_check - m.y).abs(), m.err_same_all, atol=1e-6)
    assert np.allclose((m.learned - m.y).abs(), m.err_learned, atol=1e-6)
    return m


def pair_rows(f: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    j = f[f.gas == a].merge(f[f.gas == b], on=["paper", "group"], suffixes=("_a", "_b"))
    meas = (j.y_a - j.y_b).to_numpy()
    out = pd.DataFrame({"paper": j.paper.to_numpy()})
    for name, c in (("plain", "pred"), ("fixed", "fixed_check"), ("learned", "learned")):
        out[name] = np.abs((j[c + "_a"] - j[c + "_b"]).to_numpy() - meas)
    out["sign"] = np.sign((j.pred_a - j.pred_b).to_numpy()) == np.sign(meas)
    out["measured_pos"] = meas > 0
    return out


def main() -> None:
    frames = {t: load(s).set_index(KEYS) for t, s in SPLITS.items()}
    common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
    assert len(common) == 871
    F = {t: f.loc[common].reset_index() for t, f in frames.items()}
    D = {(t, f"{a}/{b}"): pair_rows(f, a, b) for t, f in F.items() for a, b in PAIRS}
    for d in D.values():
        assert np.abs(d.fixed - d.plain).max() < 1e-9, "the fixed correction does not cancel in the ratio"
    allp = {t: pd.concat([D[(t, f"{a}/{b}")] for a, b in PAIRS], ignore_index=True) for t in F}

    def stats(ds):
        med = {w: float(np.mean([np.median(d[w].to_numpy()) for d in ds])) for w in ("plain", "learned")}
        n2 = {w: float(np.mean([(d[w].to_numpy() <= LOG2).mean() for d in ds])) for w in ("plain", "learned")}
        return med, n2

    def boot(ds, n=N_BOOT):
        papers = np.asarray(pd.unique(np.concatenate([d.paper.unique() for d in ds])), dtype=object)
        idx = [{p: np.flatnonzero(d.paper.to_numpy() == p) for p in papers} for d in ds]
        dl, dp, dd = np.empty(n), np.empty(n), np.empty(n)
        for b in range(n):
            pick = rng.choice(papers, len(papers))
            lp, ll = [], []
            for d, I in zip(ds, idx):
                rows = np.concatenate([I[p] for p in pick if p in I])
                dp_, dl_ = d.plain.to_numpy()[rows], d.learned.to_numpy()[rows]
                lp.append(np.median(dp_)); ll.append(np.median(dl_))
            dp[b], dl[b], dd[b] = np.mean(lp), np.mean(ll), np.mean(ll) - np.mean(lp)
        ci = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
        return ci(dp), ci(dl), ci(dd)

    res = {"table": "hidden_study_rows.csv + incontext rows.csv, 871 values of three splits",
           "design": {"bootstrap": N_BOOT, "unit": "study", "factor_two": round(LOG2, 3)}}
    for name in [f"{a}/{b}" for a, b in PAIRS] + ["ALL"]:
        ds = [allp[t] if name == "ALL" else D[(t, name)] for t in F]
        med, n2 = stats(ds)
        (p0, l0) = PIN[name]
        assert abs(med["plain"] - p0) < 0.002 and abs(med["learned"] - l0) < 0.002, (name, med)
        ci_p, ci_l, ci_d = boot(ds)
        d0 = ds[0]
        res[name] = {"comparisons": int(len(d0)), "studies": int(d0.paper.nunique()),
                     "plain": round(med["plain"], 3), "fixed": round(med["plain"], 3),
                     "learned": round(med["learned"], 3),
                     "plain_ci95": ci_p, "learned_ci95": ci_l, "learned_minus_plain_ci95": ci_d,
                     "within2x_plain": round(n2["plain"], 3), "within2x_learned": round(n2["learned"], 3),
                     "direction_plain": round(float(d0.sign.mean()), 3),
                     "measured_positive": round(float(d0.measured_pos.mean()), 3)}
        print(name, res[name], flush=True)
    nz = json.loads((OUT / "noise_v5.json").read_text())["A_anatomy"]["selectivity"]
    res["between_study_selectivity"] = {"median_disagreement": nz["median_disagreement"],
                                        "single_measurement_floor": nz["floor_single_measurement"]}
    assert res["between_study_selectivity"] == {"median_disagreement": 0.106, "single_measurement_floor": 0.075}
    (OUT / "selectivity_v5.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'selectivity_v5.json'}")


if __name__ == "__main__":
    main()
