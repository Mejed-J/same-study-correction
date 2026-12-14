"""The three study splits, and the split average.

The hidden-study experiment is run three times, with studies assigned to the five outer folds (and
to the four inner folds within each) by three different random seeds.  Each value's error is
averaged over the three splits before medians are taken, so that a result does not rest on one draw
of the folds.
"""
from __future__ import annotations

import pandas as pd

SPLITS = {"20261021": "_v5", "1": "_v5_split1", "2": "_v5_split2"}


def split_average(parts: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Average the columns of per-split tables over the values every split scored."""
    cols = [c for c in parts[0].columns if c not in keys]
    m = parts[0]
    for i, D in enumerate(parts[1:], 1):
        m = m.merge(D[keys + cols], on=keys, suffixes=("", f"__{i}"))
    A = m[keys].copy()
    for c in cols:
        A[c] = m[[c] + [f"{c}__{i}" for i in range(1, len(parts))]].mean(axis=1)
    return A
