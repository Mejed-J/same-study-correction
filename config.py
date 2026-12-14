"""Paths used by every script.

The data bundle (Zenodo, restricted access, DOI in README) unpacks into one directory.  Point the
environment variable SSC_DATA at that directory, or unpack it as ``data/`` next to this file.

The scripts write their outputs into the bundle as well, in ``results/``, so a run leaves the
inputs untouched and the numbers it produced beside them.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SSC_DATA", HERE / "data")).expanduser().resolve()

LIB = HERE / "lib"
PARQUET = ROOT / "property_measurements_v5.parquet"
BLINDSET = ROOT / "blindset_clean.parquet"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# run directories of the hidden-study design, one per study split
SPLIT_TAGS = {"20261021": "paper_test_v5", "1": "paper_test_v5_split1", "2": "paper_test_v5_split2"}
OUTD_PATH = RUNS / "paper_test_v5"


def run_dir(tag: str) -> Path:
    return RUNS / SPLIT_TAGS.get(tag, tag)
