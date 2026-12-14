"""
Random copolymers and comonomer ratio  (Reviewer 1, comment 9)

The reviewer asks how the dataset distinguishes random copolymers of the same monomers at different monomer
ratios, citing two studies of PPSU-based and sulfonated PPSU membranes with composition-dependent permeability
(Polymers 2021, 13(16), 2745; J. Membr. Sci. 2024, 711, 123217).

The identity key is connectivity: a canonical form of the repeat unit that is invariant to where the chain is
cut, its direction, how many units are written and the stereo marks.  Composition is not part of the key, so
two ratios of the same random copolymer have the same key.  This script measures what that means in the
compiled table:

  * how many entries carry a multi-component SMILES (the usual way a random copolymer is written), and how
    many were dropped at corpus construction;
  * how many entries carry an explicit ratio in the name, and how many identity groups hold more than one
    ratio;
  * the measured spread across the ratios of the one such group in the table (poly(lactic acid), L:D series);
  * how many alternating copolymers the table does carry, since alternation fixes the composition and is
    therefore representable as one repeat unit;
  * whether the two cited papers are in the table at all.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/copolymers.py
Out:  results/copolymers_v5.json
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(_HERE))
import noise_v5 as nv  # noqa: E402

RATIO = re.compile(r"\d+\s*:\s*\d+|\b\d{1,2}\s*/\s*\d{1,2}\b|L:D")
ALT = re.compile(r"-alt-|alt-|alternating", re.I)
CO = re.compile(r"\bco-|copoly", re.I)


def scored_groups() -> set[str]:
    """groups of the 871 values scored in all three splits (the paper's 306 polymers)."""
    frames = []
    for tag in ("_v5_split1", "_v5_split2", "_v5_splitv420261021"):
        h = pd.read_csv(RUNS / f"paper_test{tag}" / "hidden_study_rows.csv")
        frames.append(h[["paper", "group", "gas"]].drop_duplicates())
    m = frames[0].merge(frames[1], on=["paper", "group", "gas"]).merge(frames[2], on=["paper", "group", "gas"])
    assert len(m) == 871 and m.group.nunique() == 296, (len(m), m.group.nunique())
    return set(m.group.unique())


def main() -> None:
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    assert len(v) == 8107 and v.structure_id.nunique() == 1526 and v.polymer_group.nunique() == 1136

    # 1. multi-component SMILES, the usual writing of a random copolymer
    multi = v.psmiles_typed.fillna("").str.contains(r"\.", regex=True)
    assert int(multi.sum()) == 0, "a multi-component SMILES reached v5"
    a = pd.read_csv(ROOT / "audit" / "processed" / "datasetA_experimental_long.csv")
    b = pd.read_csv(ROOT / "audit" / "processed" / "blindset_experimental_long.csv")
    a_multi = a.smiles_canonical.fillna("").str.contains(r"\.", regex=True)
    b_multi = b.smiles_canonical.fillna("").str.contains(r"\.", regex=True)

    # 2. explicit ratios in the name
    nm = v.polymer_name.fillna("")
    rat = nm.str.contains(RATIO)
    rtab = v[rat]
    multi_ratio_groups = (rtab.groupby("polymer_group").polymer_name.nunique() > 1)
    assert int(multi_ratio_groups.sum()) == 1

    # 3. the poly(lactic acid) series
    pla = rtab[rtab.polymer_group == multi_ratio_groups[multi_ratio_groups].index[0]]
    piv = pla.pivot_table(index="polymer_name", columns="gas", values="log10_value", aggfunc="median")
    spread = {g: round(float(piv[g].max() - piv[g].min()), 3) for g in piv.columns}
    assert len(piv) == 3 and set(piv.columns) == {"O2", "N2", "CO2"}
    assert spread == {"CO2": 0.334, "N2": 0.398, "O2": 0.185}, spread
    assert pla.paper_id_resolved.nunique() == 1 and len(pla) == 9

    # 4. alternating copolymers are representable (composition fixed by alternation)
    alt = nm.str.contains(ALT)
    co = nm.str.contains(CO)
    sg = scored_groups()
    assert len(sg) == 296

    # 5. the two cited papers
    yrs = v.reference_year.dropna()
    out = {
        "table": {"rows": int(len(v)), "structures": int(v.structure_id.nunique()),
                  "groups": int(v.polymer_group.nunique())},
        "by_source": {s: {"measurements": int(len(d)), "structures": int(d.structure_id.nunique())}
                      for s, d in v.groupby("source_dataset")},
        "multi_component": {
            "in_v5": int(multi.sum()),
            "datasetA_structures": int(a.loc[a_multi, "smiles_canonical"].nunique()),
            "datasetA_measurements": int(a_multi.sum()),
            "blindset_structures": int(b.loc[b_multi, "smiles_canonical"].nunique()),
            "blindset_measurements": int(b_multi.sum()),
        },
        "ratio_named": {
            "measurements": int(len(rtab)), "groups": int(rtab.polymer_group.nunique()),
            "groups_with_more_than_one_ratio": int(multi_ratio_groups.sum()),
        },
        "pla": {
            "group": multi_ratio_groups[multi_ratio_groups].index[0],
            "ratios": [str(x) for x in piv.index],
            "ratio_numbers": [[98.7, 1.3], [80, 20], [50, 50]],
            "values": int(len(pla)),
            "studies": int(pla.paper_id_resolved.nunique()),
            "spread_log10": spread,
            "in_scored_set": bool(pla.polymer_group.iloc[0] in sg),
        },
        "alternating": {
            "measurements": int(alt.sum()), "groups": int(v.loc[alt, "polymer_group"].nunique()),
            "groups_in_scored_set": int(len(set(v.loc[alt, "polymer_group"]) & sg)),
        },
        "co_named": {"measurements": int(co.sum()), "groups": int(v.loc[co, "polymer_group"].nunique())},
        "cited_papers": {
            "max_year": int(yrs.max()), "rows_from_2022_on": int((yrs >= 2022).sum()),
            "rows_from_polymers_journal": int(v.reference.fillna("").astype(str)
                                              .str.contains("Polymers", case=False).sum()),
        },
    }
    assert out["multi_component"]["blindset_structures"] == 17
    assert out["multi_component"]["blindset_measurements"] == 72
    assert out["ratio_named"]["measurements"] == 32 and out["ratio_named"]["groups"] == 9
    assert out["alternating"]["groups"] == 86 and out["alternating"]["groups_in_scored_set"] == 56
    assert out["cited_papers"] == {"max_year": 2021, "rows_from_2022_on": 0, "rows_from_polymers_journal": 0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "copolymers_v5.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
