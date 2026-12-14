"""
Where the 1,913 untraceable training values come from, and whether they can carry a hidden study's data.  (Reviewer 1, comment 1)

The 5,337 modelled values include 1,913 that have no study: polyVERSE rows carry no per-publication
reference (it records its experimental values against the Polymer Handbook, not against a paper), so
they cannot be assigned to a fold and are used for training only.  This script assembles the facts
needed to answer whether any of them can originate from a hidden-study measurement:

  * the size and composition of the block;
  * how many of its polymers a hidden study also measures, and whether the untraceable value of such
    a polymer equals the hidden study's value (the only way the row could BE that study's measurement);
  * the overlap with the scored polymers of the three study splits (must be zero: a scored polymer is
    by construction one that no training study contributes);
  * the re-report audit: polyVERSE rows removed because they repeat a dataset A value.

Run:  cd same-study-correction && .venv/bin/python scripts/provenance_check.py
Out:  results/provenance_v5.json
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
OPP = ROOT
sys.path.insert(0, str(LIB))
from study_table import NO_PAPER, usable  # noqa: E402

RUNS = ("paper_test_v5", "paper_test_v5_split1", "paper_test_v5_split2")
TOL = 0.005


def main() -> None:
    vals, _ = usable("v5")
    un = vals[vals.paper == NO_PAPER]
    res = vals[vals.paper != NO_PAPER]
    H = pd.concat([pd.read_csv(OPP / "runs" / r / "hidden_study_rows.csv") for r in RUNS], ignore_index=True)
    scored_polymers = set(H.group)
    hidden_polymers = set(vals[vals.paper.isin(set(H.paper))].group)

    # untraceable rows behind the values
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = (v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
    urows = v[keep & v.gas.isin(("He", "H2", "O2", "N2", "CO2", "CH4")) & v.exclude_reason.isna()
              & (v.paper_id_resolved == NO_PAPER)]
    assert set(urows.source_dataset) == {"polyverse"}
    rep = json.loads((ROOT / "build_v5_summary.json").read_text())["rereports"]["by_kind"]
    pv_repeats_a = int(rep["polyverse repeats datasetA"])
    others_repeat_pv = int(rep["sptiwari repeats polyverse"])

    # the re-report breakdown (identity vs tolerance) is computed by rereport_check.py
    out = {"block": {"rows": len(urows), "values": len(un), "polymers": un.group.nunique(),
                     "gases": sorted(un.gas.unique())},
           "reports": {"polyverse_rows_repeating_datasetA": pv_repeats_a,
                       "rows_of_other_sources_repeating_polyverse": others_repeat_pv,
                       "tolerance_log10": TOL},
           "scored": {"values_union": len(H), "polymers_union": len(scored_polymers),
                      "values_in_all_three": int((H.groupby(["paper", "group", "gas"]).size() == len(RUNS)).sum()),
                      "unresolved_polymers_among_scored": len(set(un.group) & scored_polymers)},
           "resolved_table": {"polymers_also_present": len(set(un.group) & set(res.group)),
                              "values_also_present": int(un.group.isin(set(res.group)).sum())}}

    # the only way an untraceable value can BE a hidden study's measurement: same polymer and gas,
    # same value.  Compare every such pair.
    it = vals[vals.paper.isin(set(H.paper))]
    m = un.merge(it, on=["group", "gas"], suffixes=("_u", "_h"))
    d = (m.y_u - m.y_h).abs()
    m["d"] = d
    out["hidden_studies"] = {
        "polymers_measured": len(hidden_polymers),
        "unresolved_polymers_also_measured": len(set(un.group) & hidden_polymers),
        "unresolved_values_on_those_polymers": int(un.group.isin(hidden_polymers).sum()),
        "pairs_same_polymer_and_gas": int(len(m)),
        "pairs_within_tolerance": int((d <= TOL).sum()), "pairs_within_0.05": int((d <= 0.05).sum()),
        "min_abs_diff": round(float(d.min()), 4), "median_abs_diff": round(float(d.median()), 3),
        "closest": m.nsmallest(5, "d")[["group", "gas", "y_u", "y_h", "d"]].round(4).to_dict("records")}

    assert out["block"] == {"rows": 1913, "values": 1913, "polymers": 589,
                            "gases": ["CH4", "CO2", "H2", "He", "N2", "O2"]}, out["block"]
    assert out["scored"]["unresolved_polymers_among_scored"] == 0
    assert out["hidden_studies"]["pairs_within_tolerance"] == 0
    assert out["reports"]["polyverse_rows_repeating_datasetA"] == 427
    (OUT / "provenance_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
