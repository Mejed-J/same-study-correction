"""
Per-gas R2 of the structure-only prediction and of the two corrections (Transformer).

The reviewer asks for errors and R2 by gas before and after the correction.  The errors are
already in gas_errors (Table S16); this script adds R2 on the same values, each gas scored
against its own mean, averaged over the three splits exactly as the errors are.  The fixed
correction is `fixed_check` (prediction + the shrunk mean residual of the other polymers of the
same study, the same column paper_test_analyze.py asserts against err_same_all); the learned
correction is `learned`.  Signed structure-only predictions come from the in-context runs, the
only place they are stored; every merge is asserted against err_plain.

95 % intervals: cluster bootstrap over studies, 2,000 draws, the three splits resampled with the
same papers and the per-split R2 gains averaged inside each draw.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/gas_r2.py
Out:  results/gas_r2_v5.json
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
from quick_checks import GAS  # noqa: E402

OPP = ROOT
OUT = RESULTS
KEYS = ["paper", "group", "gas"]
N_BOOT = 2000
rng = np.random.default_rng(20261208)

# pinned from the run that produced the paper (three-split means, 3 dp)
PIN = {"He": (0.830, 0.860, 0.891), "H2": (0.803, 0.820, 0.848), "CO2": (0.840, 0.886, 0.900),
       "O2": (0.842, 0.902, 0.916), "N2": (0.824, 0.871, 0.888), "CH4": (0.859, 0.890, 0.907),
       "ALL": (0.867, 0.904, 0.917)}


def r2(y, p) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load(tag: str) -> pd.DataFrame:
    H = pd.read_csv(OPP / "runs" / f"paper_test{tag}" / "hidden_study_rows.csv")
    R = pd.read_csv(OPP / "runs" / f"incontext{tag}" / "rows.csv")
    R = R[R.model == "transformer"][KEYS + ["y", "pred"]].rename(columns={"y": "y_ic"})
    m = H.merge(R, on=KEYS)
    assert len(m) == len(H) == len(R), (tag, len(m), len(H), len(R))
    assert np.allclose(m.y, m.y_ic, atol=1e-9), "the two runs disagree on y"
    assert np.allclose((m.y - m.pred).abs(), m.err_plain, atol=1e-6), "plain prediction differs"
    assert np.allclose((m.fixed_check - m.y).abs(), m.err_same_all, atol=1e-6), "fixed correction differs"
    assert np.allclose((m.learned - m.y).abs(), m.err_learned, atol=1e-6), "learned correction differs"
    return m


def main() -> None:
    data = {t: load(sp) for t, sp in SPLITS.items()}
    res = {"table": "hidden_study_rows.csv + incontext rows.csv, three splits; R2 per gas vs its own mean",
           "design": {"splits": list(data), "bootstrap": N_BOOT, "unit": "study"}}
    for gas in GAS + ["ALL"]:
        subs = [d if gas == "ALL" else d[d.gas == gas] for d in data.values()]
        point = {k: round(float(np.mean([r2(s.y, s[c]) for s in subs])), 3)
                 for k, c in (("plain", "pred"), ("fixed", "fixed_check"), ("learned", "learned"))}
        n = int(round(float(np.mean([len(s) for s in subs]))))
        papers = np.asarray(pd.unique(np.concatenate([s.paper.unique() for s in subs])), dtype=object)
        idx = [{p: np.flatnonzero(s.paper.to_numpy() == p) for p in papers} for s in subs]
        dl, df = np.empty(N_BOOT), np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = rng.choice(papers, len(papers))
            gl, gf = [], []
            for s, I in zip(subs, idx):
                rows = np.concatenate([I[p] for p in pick if p in I])
                if len(rows) < 3:
                    continue
                x = s.iloc[rows]
                gl.append(r2(x.y, x.learned) - r2(x.y, x.pred))
                gf.append(r2(x.y, x.fixed_check) - r2(x.y, x.pred))
            dl[b], df[b] = float(np.mean(gl)), float(np.mean(gf))
        p = PIN[gas]
        for k, v in zip(("plain", "fixed", "learned"), p):
            assert abs(point[k] - v) < 0.002, (gas, k, point[k], v)
        res[gas] = {"values": n, "studies": int(len(papers)), **point,
                    "learned_minus_plain_ci95": [round(float(x), 3) for x in np.percentile(dl, [2.5, 97.5])],
                    "fixed_minus_plain_ci95": [round(float(x), 3) for x in np.percentile(df, [2.5, 97.5])]}
        print(gas, res[gas], flush=True)
    (OUT / "gas_r2_v5.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'gas_r2_v5.json'}")


if __name__ == "__main__":
    main()
