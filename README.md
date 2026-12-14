# same-study-correction

Code for the paper **"The study matters: correcting machine-learned gas permeabilities with polymers
measured in the same study"** (Journal of Membrane Science, manuscript MEMSCI-D-26-03737).

A model trained on a compiled permeability table predicts one value per polymer and gas, but the same
polymer measured in another study can be reported with a different number. This repository recomputes
every table, figure and number in the paper: the hidden-study design (whole studies held out), the
three study splits, the fixed and learned corrections built from the same study's anchors, the
benchmark against established statistical treatments, and the reviewer-requested checks.

## Data

The data bundle is not part of this repository. It is archived on Zenodo under restricted access (see
the DOI in the paper's Data Availability statement) because the underlying compilations carry their own
redistribution terms. The bundle holds the parquet tables, the frozen model predictions for the
hidden-study runs, the intermediate results and the ledger.

Unpack the bundle into one directory and point `SSC_DATA` at it:

```bash
export SSC_DATA=/path/to/bundle            # or unpack it as ./data next to config.py
```

The scripts write their outputs back into the bundle's `results/` (and `figures/`, `tex/` for the
figure and table scripts), so the inputs stay untouched and every regenerated file sits beside the one
it replaces.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Non-Python requirement: the figures are set in Liberation Sans, which most Linux systems have; without
it matplotlib falls back to DejaVu Sans and the appearance changes (the numbers do not).

## Run

Every script can be run on its own and prints the files it writes:

```bash
python scripts/noise_v5.py
python scripts/collect_numbers.py
```

`scripts/collect_numbers.py` is the last step: it reads the outputs of all the other scripts and writes
`results/ledger.json`, the single table of every number quoted in the manuscript and the supplementary
information, with the script each number came from. `scripts/make_tables.py` reads only that ledger, so
the LaTeX tables cannot drift from the numbers, and `scripts/make_figures.py` draws the figures from
`results/` alone.

Recommended order when rebuilding from scratch:

1. the analysis scripts (`test_set_facts`, `noise_v5`, `provenance_check`, `rereport_check`,
   `aggregation_check`, `conditions_check`, `methanol_check`, `transport_origin`, `copolymers`,
   `controlled_studies`, `condition_dependence`, `shift_dependence`, `gas_errors`, `gas_r2`,
   `selectivity`, `family_anchors`, `floor_robustness`, `study_dominance`, `external_validation`,
   `temporal_validation`, `pretraining_exposure`, `pair_test_splits`, `benchmark_mixed`);
2. `collect_numbers.py`;
3. `make_tables.py`, `make_figures.py`, `make_fig6_periodic.py`, `make_graphical_abstract.py`;
4. `export_dataset.py` for the stand-alone value file.

Several scripts regenerate one output per study split; run them with `PAPER_TEST_SPLIT` set to
`20261021` (default), `1` or `2`:

```bash
PAPER_TEST_SPLIT=1 python scripts/benchmark_mixed.py
```

The three pair-test files and the benchmark rows are written for all three splits.

## Layout

```
config.py             paths; SSC_DATA points at the data bundle
lib/                  shared code
  study_table.py        usable-value filter, random study folds, run directories
  paper_anchor_test.py  fingerprints and anchor features of the corrections
  paper_anchor_control.py  similarity, shrinkage, the controlled comparisons, bootstrap
  paper_test_analyze.py    tables of anchors, fixed/learned correction, fits
  baseline_analyze.py      split-averaged baselines
  series_vs_lab.py         equal-similarity pair test
  quick_checks.py          gas list and median helper
  periodic_form.py         periodic writing of a repeat unit (the model's representation)
  periodic_variants.py     the R5 strings written from each link atom
scripts/              one script per result; each header names its inputs and outputs
```

## What is not here

The Transformer itself is not retrained by these scripts. The bundle ships its frozen predictions
(`runs/paper_test_v5*`, `runs/baselines_v5*`, `runs/study_train_v5*`, `runs/incontext_v5*`) and the
derived results, which is what the analysis in the paper uses. The pretraining key table (1.83 million
structure keys, 5.2 GB) is summarised as a per-polymer class file
(`results/pretraining_exposure_classes_v5.csv`) for `pretraining_exposure.py`.

## Licence

MIT for the code (see `LICENSE`). The data are governed by the licences of the three compilations they
come from, listed in the bundle's `data_release/README.md`; the Zenodo record is restricted for that
reason.

## Citation

If you use this code, cite the paper above. The archived data bundle carries its own DOI.
