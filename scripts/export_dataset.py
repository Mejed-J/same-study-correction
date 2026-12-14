"""
The 5,337 modelled values as one stand-alone file (CPU, seconds).

Built with the same function the models were trained and scored with (opportunities/paper_test_transformer.usable('v5')),
so the file holds exactly the values of the paper: one value per study, polymer and gas, the median of that study's usable
rows (log10 Barrer).  Each value carries its polymer (identity key, the repeat unit given to the structure models, a name),
its study (identifier, reference, DOI, year), how many compiled rows it summarises and from which compilation(s), and the
outer fold of the study in each of the three study splits.  The script checks the counts against data/ledger.json.

Run:  cd same-study-correction && .venv/bin/python scripts/export_dataset.py
Out:  results/modelled_values_v5.csv (+ README.md with the column descriptions)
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

import pandas as pd

ROOT = ROOT
sys.path.insert(0, str(ROOT))
from study_table import GAS, NO_PAPER, usable  # noqa: E402

PP = RESULTS.parent
OUT = RESULTS
LED = {k: v["value"] for k, v in json.loads((RESULTS / "ledger.json").read_text()).items()}
SPLITS = {"fold_split_20261021": "paper_test_v5", "fold_split_1": "paper_test_v5_split1",
          "fold_split_2": "paper_test_v5_split2"}


def first_non_null(s: pd.Series):
    s = s.dropna()
    return s.iloc[0] if len(s) else None


def main() -> None:
    vals, meta = usable("v5")
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(GAS) & v.exclude_reason.isna())          # the rule of usable('v5')
    r = v[keep].rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"})

    # per value: rows summarised and their compilations
    cell = (r.groupby(["paper", "group", "gas"])
            .agg(n_rows=("log10_value", "size"),
                 source_compilations=("source_dataset", lambda s: ";".join(sorted(set(s)))))
            .reset_index())
    # per polymer: most frequent name; per study: reference, DOI and year as compiled
    name = r.groupby("group").polymer_name.agg(lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None)
    study = r.groupby("paper").agg(reference=("reference", first_non_null), reference_year=("reference_year", first_non_null))
    # the table's reference_doi column is empty; studies identified by a DOI carry it in their identifier
    study["reference_doi"] = [p[4:] if p.startswith("doi:") else None for p in study.index]

    d = vals.merge(cell, on=["paper", "group", "gas"], how="left", validate="one_to_one")
    d["psmiles"] = d.group.map(meta.psmiles_typed)
    d["topology"] = d.group.map(meta.topology)
    d["polymer_name"] = d.group.map(name)
    d = d.merge(study, left_on="paper", right_index=True, how="left")
    d["has_study"] = d.paper != NO_PAPER
    for col, run in SPLITS.items():
        outer = json.loads((RUNS / run / "folds.json").read_text())["outer"]
        d[col] = d.paper.map(outer).astype("Int64")                 # missing for values without a study (training only)
    d["log10_permeability_barrer"] = d.y.round(6)
    d["permeability_barrer"] = (10 ** d.y).map(lambda x: float(f"{x:.6g}"))
    d = d.rename(columns={"paper": "study_id", "group": "polymer_id"})
    d.loc[~d.has_study, ["reference", "reference_doi", "reference_year"]] = None
    d["reference_year"] = d.reference_year.astype("Int64")
    cols = ["study_id", "reference", "reference_doi", "reference_year", "polymer_id", "polymer_name", "psmiles", "topology",
            "gas", "log10_permeability_barrer", "permeability_barrer", "n_rows", "source_compilations", "has_study",
            *SPLITS]
    d = d[cols].sort_values(["has_study", "study_id", "polymer_id", "gas"], ascending=[False, True, True, True])

    # the counts quoted in the paper
    st = d[d.has_study]
    assert len(d) == LED["values"] == 5337, len(d)
    assert d.polymer_id.nunique() == LED["polymers"], d.polymer_id.nunique()
    assert st.study_id.nunique() == LED["studies"], st.study_id.nunique()
    assert (~d.has_study).sum() == LED["values_without_study"], (~d.has_study).sum()
    assert st[list(SPLITS)].notna().all().all() and d[~d.has_study][list(SPLITS)].isna().all().all()
    assert d.psmiles.notna().all() and d.n_rows.ge(1).all()

    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "modelled_values_v5.csv", index=False)
    (OUT / "README.md").write_text(README % {"n": len(d), "pol": d.polymer_id.nunique(), "st": st.study_id.nunique(),
                                             "nost": int((~d.has_study).sum())})
    print(f"{len(d)} values, {d.polymer_id.nunique()} polymers, {st.study_id.nunique()} studies, "
          f"{(~d.has_study).sum()} values without a study -> {OUT / 'modelled_values_v5.csv'}")
    print(d.gas.value_counts().to_dict())


README = """# Modelled values (v5)

`modelled_values_v5.csv` holds the %(n)s pure-gas permeability values used to train and test the models of the paper
"The study matters: correcting machine-learned gas permeabilities with polymers measured in the same study":
%(pol)s polymers, %(st)s studies, and %(nost)s values that could not be traced to a study (used for training only).
It is written by `scripts/export_dataset.py` with the same selection the models use.

One row = one study, one polymer, one gas.  The value is the median of that study's usable compiled rows for the polymer
and gas (rows flagged as re-reports, conflicts, twins of held-out polymers or failed checks are not used; see the paper,
Section 4.1 and Table S1).

| column | meaning |
|---|---|
| study_id | study identifier (DOI, publisher identifier or normalised citation); `polyverse:unresolved` = no study known |
| reference, reference_year | the study as given in the source compilation |
| reference_doi | DOI of the study, where the study is identified by its DOI |
| polymer_id | polymer identity key (same polymer for any cut position, direction or number of written repeat units) |
| polymer_name | most frequent name of the polymer in the compilations |
| psmiles | repeat unit given to the structure models; `[*:1]`, `[*:2]` are the two connection points |
| topology | linear, ladder or other |
| gas | He, H2, O2, N2, CO2 or CH4 |
| log10_permeability_barrer | log10 of the permeability in Barrer (the modelled quantity) |
| permeability_barrer | the same value in Barrer |
| n_rows | number of compiled rows summarised by the value |
| source_compilations | compilation(s) of those rows: datasetA (Yang et al. 2022), polyverse, sptiwari (Tiwari et al. 2024) |
| has_study | False for the values without a known study |
| fold_split_20261021, fold_split_1, fold_split_2 | outer fold (0-4) of the study in each of the three random study splits |

The values come from three public compilations, each under its own terms: dataset A of Yang et al. (MIT licence),
polyVERSE (Georgia Tech Research Corporation General Public Use License) and the data of Tiwari et al. (no licence stated).
Check these terms before redistributing the file.
"""


if __name__ == "__main__":
    main()
