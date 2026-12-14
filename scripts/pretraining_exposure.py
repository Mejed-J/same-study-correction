"""
Does exposure in the representation pretraining affect the hidden-study result?  (Reviewer 2, comment 14)

The scored polymers are all unseen in supervised training: the hidden-study test holds out whole studies and
scores only polymer groups that no training study contributes.  They differ in one other respect: some of their
structures were in the corpus the Transformer was pretrained on (structures only, no property values), others
were deliberately held out (T2), others are in neither set, and ladder polymers are not linear.

This script splits the 871 scored values of the six structure models by that exposure and reports, for every
model and class, the structure-only, fixed and learned errors, the gain from the correction with a paired
bootstrap over studies, and the class contrast with an unpaired bootstrap over studies.  The random forest is
the control: it uses no pretrained representation, so a class difference it shares with the Transformer is the
studies, not the encoder.

Reading: on the Transformer, structure-only error on polymers seen in pretraining is if anything higher than on
polymers held out from it (the forest shows the same gap more strongly), and after the learned correction the
two classes are indistinguishable.  Pretraining the encoder on a structure therefore does not make its
permeability easier to predict, which is the claim the comparison is meant to test.

Run:  cd same-study-correction && .venv/bin/python scripts/pretraining_exposure.py
Out:  results/pretraining_exposure_v5.json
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
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(LIB))
from study_table import usable  # noqa: E402

MODELS = ("transformer", "transformer_study", "rf_ours", "yang_rf", "yang_dnn", "yang_dnn_noimpute")
ARMS = ("plain", "same_all", "learned")
KEYS = ["paper", "group", "gas"]
N_BOOT = 5000


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def rng_for(tag: str) -> np.random.Generator:
    return np.random.default_rng(11 + zlib.crc32(tag.encode()) % 100000)


def boot_paired(D: pd.DataFrame, a: str, b: str, tag: str) -> list[float]:
    r = rng_for(tag)
    d = D[a].to_numpy(float) - D[b].to_numpy(float)
    papers = D.paper.to_numpy()
    units = pd.unique(papers)
    idx = {p: np.flatnonzero(papers == p) for p in units}
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([idx[p] for p in r.choice(units, len(units))])
        out[i] = np.median(d[pick])
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def boot_unpaired(D: pd.DataFrame, a: str, b: str, col: str, tag: str) -> list[float]:
    """Median error difference between class a and class b, resampling studies inside each class."""
    r = rng_for(tag)
    parts = {}
    for name in (a, b):
        d = D[D.cls == name]
        papers = d.paper.to_numpy()
        units = pd.unique(papers)
        parts[name] = (d[col].to_numpy(float), {p: np.flatnonzero(papers == p) for p in units}, units)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        vals = []
        for name in (a, b):
            v, idx, units = parts[name]
            pick = np.concatenate([idx[p] for p in r.choice(units, len(units))])
            vals.append(np.median(v[pick]))
        out[i] = vals[0] - vals[1]
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def classes(meta: pd.DataFrame, scored: set) -> tuple[dict, int]:
    """in_pretraining / held_out_T2 / neither / ladder_or_other for every polymer, and the number of
    SCORED polymers whose key is in the typed holdout t1 (held out as well, but kept separate so the
    held-out class of the paper stays the T2 set its other results use).

    The per-polymer class is read from results/pretraining_exposure_classes_v5.csv, which was produced
    once by mapping each polymer to its periodic key and testing that key against the train/T1/T2 key
    lists of the representation pretraining (1.83 million keys, too large to distribute)."""
    C = pd.read_csv(RESULTS / "pretraining_exposure_classes_v5.csv")
    out = dict(zip(C.group, C.cls))
    missing = set(meta.index) - set(out)
    assert not missing, f"{len(missing)} polymers without a pretraining class"
    n_t1 = sum(out[g] == "held_out_T1" for g in scored)
    return out, n_t1


def main() -> None:
    _, meta = usable("v5")
    A = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")
    cls, n_t1 = classes(meta, set(A.group))
    assert n_t1 == 0, f"{n_t1} scored polymers in the typed holdout t1"
    A["cls"] = A.group.map(cls)
    assert A.cls.notna().all(), "unclassified scored polymer"
    assert "held_out_T1" not in set(A.cls), "a scored polymer is in T1: add it to the held-out class"

    order = ("in_pretraining", "held_out_T2", "neither", "ladder_or_other")
    out = {"values": int(len(A)), "studies": int(A.paper.nunique()), "scored_polymers_in_t1": n_t1,
           "classes": {}, "gains": {}, "class_contrast": {}, "within_study": {}}
    for c in order:
        D = A[A.cls == c]
        if not len(D):
            continue
        out["classes"][c] = {
            "values": int(len(D)), "studies": int(D.paper.nunique()), "polymers": int(D.group.nunique()),
            "median_error": {m: {a: med(D[f"{m}:{a}"]) for a in ARMS} for m in MODELS}}
        for m in MODELS:
            out["gains"][f"{c}|{m}"] = {
                "learned_minus_plain": round(med(D[f"{m}:learned"]) - med(D[f"{m}:plain"]), 3),
                "learned_minus_plain_ci95": boot_paired(D, f"{m}:learned", f"{m}:plain", f"gain|{c}|{m}|L"),
                "fixed_minus_plain": round(med(D[f"{m}:same_all"]) - med(D[f"{m}:plain"]), 3),
                "fixed_minus_plain_ci95": boot_paired(D, f"{m}:same_all", f"{m}:plain", f"gain|{c}|{m}|F")}

    # seen vs held out: is the error different for polymers the encoder was pretrained on?
    for m in MODELS:
        for a in ARMS:
            diff = round(med(A[A.cls == "in_pretraining"][f"{m}:{a}"]) - med(A[A.cls == "held_out_T2"][f"{m}:{a}"]), 3)
            out["class_contrast"][f"{m}|{a}"] = {
                "seen_minus_heldout": diff,
                "ci95": boot_unpaired(A, "in_pretraining", "held_out_T2", f"{m}:{a}", f"contrast|{m}|{a}")}

    # the studies that contain both classes: the one comparison free of study composition
    both = sorted(set(A[A.cls == "in_pretraining"].paper) & set(A[A.cls == "held_out_T2"].paper))
    B = A[A.paper.isin(both)]
    w = {"studies": len(both), "values_in_pretraining": int((B.cls == "in_pretraining").sum()),
         "values_held_out": int((B.cls == "held_out_T2").sum()),
         "median_error": {m: {c: med(B[B.cls == c][f"{m}:plain"]) for c in ("in_pretraining", "held_out_T2")}
                          for m in MODELS}}
    for m in MODELS:
        d = [B[(B.paper == p) & (B.cls == "in_pretraining")][f"{m}:plain"].median()
             - B[(B.paper == p) & (B.cls == "held_out_T2")][f"{m}:plain"].median() for p in both]
        w[f"{m}|median_within_study_difference"] = round(float(np.median(d)), 3)
        w[f"{m}|within_study_differences"] = [round(float(x), 3) for x in d]
    out["within_study"] = w

    (OUT / "pretraining_exposure_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
