"""
Evaluation on multi-polymer studies (Reviewer 1, comment 10)

The reviewer suggests testing the correction on datasets in which different polymers were prepared and tested
under consistent conditions, citing a systematic comparison of PPSU, PSU, PES and PBI membranes
(J. Membr. Sci. 2026, 758, 125971).

A controlled study is one study; the correction is a study-level operation, so such a dataset is the setting the
hidden-study test already uses: every scored value is a polymer new to the model, and its correction is estimated
only from the other polymers of the same study.  This script measures how the correction behaves across the
studies of the table, grouped by how many polymers the study measures and by whether it measures structurally
distinct polymers (the closest analogue to a cross-chemistry comparison):

  * polymers per study (4--5, 6--9, 10 or more) and distinct Murcko scaffolds per study;
  * median error of the structure-only, fixed and learned arms, split-averaged, with a bootstrap over studies;
  * the paired gain (structure-only minus corrected) in each group, and the share of studies that improve;
  * the overall error, to check the grouping against Table 1.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/controlled_studies.py
Out:  results/controlled_studies_v5.json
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
OUT = RESULTS
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(_HERE))
import noise_v5 as nv  # noqa: E402

TAGS = ("_v5_split1", "_v5_split2", "_v5_splitv420261021")
ARMS = ("plain", "fixed", "learned")
N_BOOT = 2000
rng = np.random.default_rng(20261210)


def values() -> pd.DataFrame:
    fs = []
    for tag in TAGS:
        h = pd.read_csv(RUNS / f"paper_test{tag}" / "hidden_study_rows.csv")
        fs.append(h[["paper", "group", "gas", "err_plain", "err_same_all", "err_learned"]])
    m = fs[0].merge(fs[1], on=["paper", "group", "gas"], suffixes=("_1", "_2")).merge(
        fs[2], on=["paper", "group", "gas"])
    for a, b in (("err_plain", "plain"), ("err_same_all", "fixed"), ("err_learned", "learned")):
        m[b] = (m[a + "_1"] + m[a + "_2"] + m[a]) / 3
    assert len(m) == 871 and m.paper.nunique() == 75
    return m[["paper", "group", "gas", *ARMS]]


def descriptors() -> pd.DataFrame:
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = (v.confidence.eq("as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(nv.GAS) & v.exclude_reason.isna())
    v = v[keep]
    return v.groupby("paper_id_resolved").agg(polymers=("polymer_group", "nunique"),
                                              scaffolds=("scaffold", "nunique"))


def summarise(m: pd.DataFrame, label: str) -> dict:
    out = {"label": label, "studies": int(m.paper.nunique()), "values": int(len(m))}
    for a in ARMS:
        out[a] = round(float(np.median(m[a])), 3)
    u = m.paper.unique()
    idx = {p: m[m.paper == p] for p in u}
    draws = {a: [] for a in ARMS}
    gains = {a: [] for a in ("fixed", "learned")}
    for _ in range(N_BOOT):
        pp = rng.choice(u, len(u))
        d = pd.concat([idx[p] for p in pp])
        for a in ARMS:
            draws[a].append(float(np.median(d[a])))
        for a in gains:
            gains[a].append(float(np.median(d["plain"]) - np.median(d[a])))
    for a in ARMS:
        lo, hi = np.percentile(draws[a], [2.5, 97.5])
        out[a + "_ci95"] = [round(float(lo), 3), round(float(hi), 3)]
    per = m.groupby("paper")[list(ARMS)].median()
    for a in ("fixed", "learned"):
        lo, hi = np.percentile(gains[a], [2.5, 97.5])
        out[a + "_gain"] = round(float(np.median(m["plain"]) - np.median(m[a])), 3)
        out[a + "_gain_ci95"] = [round(float(lo), 3), round(float(hi), 3)]
        out[a + "_studies_improved"] = round(float((per[a] < per["plain"]).mean()), 3)
    return out


def main() -> None:
    m = values().merge(descriptors(), left_on="paper", right_index=True, how="left")
    assert m.polymers.notna().all() and m.polymers.min() >= 4
    groups = [
        ("all", m),
        ("polymers_4_5", m[m.polymers <= 5]),
        ("polymers_6_9", m[(m.polymers >= 6) & (m.polymers <= 9)]),
        ("polymers_10plus", m[m.polymers >= 10]),
        ("scaffolds_4plus", m[m.scaffolds >= 4]),
        ("scaffolds_under_4", m[m.scaffolds < 4]),
    ]
    out = {name: summarise(d, name) for name, d in groups}
    out["descriptors"] = {
        "studies": int(m.paper.nunique()),
        "polymers_median": int(m.drop_duplicates("paper").polymers.median()),
        "polymers_min": int(m.polymers.min()),
        "scaffolds_median": int(m.drop_duplicates("paper").scaffolds.median()),
        "studies_scaffolds_4plus": int((m.drop_duplicates("paper").scaffolds >= 4).sum()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "controlled_studies_v5.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
