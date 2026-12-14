"""The compiled table and the study splits.

One value per (study, polymer, gas): the median log10 permeability that the study reports for that
polymer and gas.  Polymers are grouped across write-ups (``polymer_group``), so a polymer measured
in three studies is one polymer with three values.

The splits are over studies, not values: a study's polymers all fall in one outer fold, so a value
scored in an outer fold belongs to a study the model was not trained on.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from config import PARQUET, ROOT  # noqa: E402
from quick_checks import GAS  # noqa: E402

DATA = ROOT
NO_PAPER = "polyverse:unresolved"      # polyVERSE rows carry no per-study reference
OUTER, INNER, FOLD_SEED = 5, 4, 20261021
SPLIT = os.environ.get("PAPER_TEST_SPLIT", str(FOLD_SEED))
RUN_TAG = "_v5" + ("" if SPLIT == str(FOLD_SEED) else "_split" + SPLIT.replace(":", ""))
OUTD = ROOT / "runs" / f"paper_test{RUN_TAG}"


def usable(version: str = "v5") -> tuple[pd.DataFrame, pd.DataFrame]:
    """values: one row per (study, polymer, gas).  meta: per polymer, the input SMILES and topology."""
    v = pd.read_parquet(DATA / f"property_measurements_{version}.parquet")
    keep = (v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict \
        & ~v.blindset_twin & v.gas.isin(GAS) & v.exclude_reason.isna()
    r = v[keep]
    vals = (r.groupby(["paper_id_resolved", "polymer_group", "gas"]).log10_value.median().rename("y")
            .reset_index().rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"}))
    meta = (r.drop_duplicates("polymer_group").set_index("polymer_group")[["group_rep_psmiles", "topology"]]
            .rename(columns={"group_rep_psmiles": "psmiles_typed"}))
    meta.index.name = "group"
    return vals, meta


def random_folds(papers, seed: int) -> tuple[dict, dict]:
    """Outer folds over studies, and inner folds within each outer fold's training studies."""
    papers = sorted(papers)
    perm = np.random.default_rng(seed).permutation(len(papers))
    outer = {papers[i]: int(k % OUTER) for k, i in enumerate(perm)}
    inner = {}
    for k in range(OUTER):
        tr = sorted(p for p, f in outer.items() if f != k)
        perm2 = np.random.default_rng(seed + 1 + k).permutation(len(tr))
        inner[k] = {tr[i]: int(j % INNER) for j, i in enumerate(perm2)}
    return outer, inner


def folds(vals: pd.DataFrame, split: str | None = None, version: str | None = None) -> tuple[dict, dict]:
    split = split or SPLIT
    papers = [p for p in vals.paper.unique() if p != NO_PAPER]
    return random_folds(papers, int(split.split(":")[-1]))


def labels(vals: pd.DataFrame, meta: pd.DataFrame, train_papers: set) -> pd.DataFrame:
    """One label per (polymer, gas) from the training studies: the median over studies."""
    tr = vals[vals.paper.isin(train_papers) | (vals.paper == NO_PAPER)]
    t = tr.groupby(["group", "gas"]).y.median().unstack().reindex(columns=GAS)
    return t.join(meta)
