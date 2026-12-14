"""
Facts about the scored hidden-study values used in Methods (CPU, ~3 min):
  * scored values, polymers, studies, gases and source compilation of the 871 split-averaged values
  * how many of those polymers have a structure in the encoder's pretraining corpus
  * similarity of the control partners: paper_anchor_control.controls pairs every same-study anchor
    with the most similar polymer of another hidden study (greedy, same trained-on status).  Here the
    same matching is redone (code copied, unchanged logic) to record the Tanimoto similarity of each
    partner to the query, so that the control's similarity gap can be stated.  The fixed and control
    errors this reproduces are asserted equal to the stored per-value errors.
Transformer predictions, each of the three study splits.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/test_set_facts.py
Out:  results/test_set_facts.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "lib"))
from config import FIGURES, LIB, PARQUET, RESULTS, ROOT, RUNS  # noqa: E402

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OPP = ROOT
os.environ["PAPER_TEST_DATA"] = "v5"
sys.path.insert(0, str(LIB))
from baseline_analyze import SPLITS  # noqa: E402
from paper_anchor_control import LAMBDA, MIN_ANCHORS, similarity  # noqa: E402
from paper_anchor_test import fingerprints  # noqa: E402
from paper_test_analyze import tables  # noqa: E402
from study_table import GAS, NO_PAPER, folds, usable  # noqa: E402

KEYS = ["paper", "group", "gas"]


def partner_gap(Rf: pd.DataFrame, ix: dict, S: np.ndarray) -> pd.DataFrame:
    """paper_anchor_control.controls, matching step only, recording similarities."""
    PG = (Rf.groupby(["paper", "group"]).agg(rbar=("resid", "mean"), seen=("seen", "first"), fold=("fold", "first"))
          .reset_index())
    PG["i"] = PG.group.map(ix)
    by_paper = {p: d for p, d in PG.groupby("paper")}
    by_fold = {f: d for f, d in PG.groupby("fold")}
    rows = []
    for r in Rf[~Rf.seen].itertuples(index=False):
        A = by_paper[r.paper]
        A = A[A.group != r.group]
        if len(A) < MIN_ANCHORS:
            continue
        qi = ix[r.group]
        sa, ar, aseen = S[qi, A.i.to_numpy()], A.rbar.to_numpy(), A.seen.to_numpy()
        pool = by_fold[r.fold]
        pool = pool[(pool.paper != r.paper) & (pool.group != r.group)]
        sp, prb, pseen = S[qi, pool.i.to_numpy()], pool.rbar.to_numpy(), pool.seen.to_numpy()
        used, partner, psim = np.zeros(len(pool), bool), np.empty(len(A)), np.empty(len(A))
        for j in np.argsort(-sa):
            cand = np.flatnonzero(~used & (pseen == aseen[j]))
            if not len(cand):
                cand = np.flatnonzero(~used)
            c = cand[np.argmin(np.abs(sp[cand] - sa[j]))]
            used[c] = True
            partner[j], psim[j] = prb[c], sp[c]
        rows.append({"paper": r.paper, "group": r.group, "gas": r.gas, "anchor_sim": float(sa.mean()),
                     "partner_sim": float(psim.mean()),
                     "err_same_all": abs(r.pred + ar.sum() / (len(ar) + LAMBDA) - r.y),
                     "err_matched_all": abs(r.pred + partner.sum() / (len(partner) + LAMBDA) - r.y)})
    return pd.DataFrame(rows)


def main() -> None:
    vals, meta = usable("v5")
    fps = fingerprints(meta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    emb = np.load(OPP / "runs" / "paper_test_v5" / "embeddings.npz")
    zix = set(emb["ids"].astype(str))
    vals = vals[vals.group.isin(set(ix) & zix) | (vals.paper == NO_PAPER)]
    A = pd.read_csv(RESULTS / "rows_six_models_split_averaged.csv")[KEYS]
    v5 = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v5.confidence == "as_published") & v5.rereport_of_row.isna() & ~v5.value_conflict & ~v5.blindset_twin
            & v5.gas.isin(GAS) & v5.exclude_reason.isna())
    src = v5[keep].groupby("paper_id_resolved").source_dataset.agg(lambda s: s.value_counts().index[0])   # majority source of the study's modelled rows
    # scored polymers with a structure in the encoder's pretraining corpus (any variant of the group counts;
    # the corpus holds the structures only, never a permeability value)
    corpus = set(pd.read_parquet(ROOT / "structure_corpus_v2.parquet", columns=["psmiles_typed"]).psmiles_typed)
    members = v5[keep].groupby("polymer_group").psmiles_typed.agg(set)
    n_corpus = int(sum(bool(members[g] & corpus) for g in set(A.group)))
    assert n_corpus == 176, n_corpus
    out = {"scored_values": int(len(A)), "scored_polymers": int(A.group.nunique()), "scored_studies": int(A.paper.nunique()),
           "scored_polymers_in_pretraining_corpus": n_corpus,
           "scored_values_by_gas": A.gas.value_counts().to_dict(),
           "scored_studies_by_source": A.drop_duplicates("paper").paper.map(src).value_counts().to_dict(),
           "scored_values_by_source": A.paper.map(src).value_counts().to_dict(), "partner_similarity": {}}
    for split, tag in SPLITS.items():
        outer, inner = folds(vals, split=split, version="v5")
        P = pd.concat([pd.read_csv(f) for f in sorted((OPP / "runs" / f"paper_test{tag}").glob("preds_s[0-9].csv"))])
        Rf, _ = tables(vals, P[P.outer >= 0], outer, inner)
        D = partner_gap(Rf, ix, S)
        H = pd.read_csv(OPP / "runs" / f"paper_test{tag}" / "hidden_study_rows.csv")
        m = D.merge(H[KEYS + ["err_same_all", "err_matched_all"]], on=KEYS, suffixes=("", "_stored"))
        assert len(m) == len(H) == len(D), (len(m), len(H), len(D))
        assert np.allclose(m.err_same_all, m.err_same_all_stored, atol=1e-9)
        assert np.allclose(m.err_matched_all, m.err_matched_all_stored, atol=1e-9), "matching differs from controls()"
        gap = D.anchor_sim - D.partner_sim
        out["partner_similarity"][split] = {
            "values": int(len(D)), "median_anchor_similarity": round(float(D.anchor_sim.median()), 3),
            "median_partner_similarity": round(float(D.partner_sim.median()), 3),
            "mean_gap": round(float(gap.mean()), 3), "share_gap_over_0.1": round(float((gap > 0.1).mean()), 3)}
        print(split, out["partner_similarity"][split], flush=True)
    (RESULTS / "test_set_facts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "partner_similarity"}, indent=1))


if __name__ == "__main__":
    main()
