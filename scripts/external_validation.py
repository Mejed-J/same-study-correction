"""
External validation on the blindset (Reviewer 2, comment 14).

The 54 blindset polymers were collected independently of the compiled table and were never used for
training, for the choice of a model, for the choice of a correction, or for any of the pretraining or
fine-tuning labels.  They are therefore the one set of measurements that is external to every choice in
the paper.  Each reference reports one to five of these polymers, so the same-reference anchors the
correction needs are available for part of the set: 195 values of 38 polymers in 15 references.

For each of the six structure models this script scores, on those values:
  plain     the structure-only prediction of the model trained on every study
  fixed     plus the shrunk mean residual of the reference's other blindset polymers (lambda = 1)
  control   plus the same number of anchors drawn at random from other references (mean of 20 draws)
  learned   plus the five-weight correction, with its weights fitted on the inner folds of the
            hidden-study design (never on blindset data) and applied to the blindset episodes
Intervals are a paired bootstrap over references (5,000 draws).

Reading: the same-reference correction lowers the error of every model, the other-reference anchors do
not, and the blindset error is close to the hidden-study error of the same model, so the correction
reproduces outside the data it was developed on.

Run:  cd same-study-correction && .venv/bin/python scripts/external_validation.py
Out:  results/external_validation_v5.json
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
import torch
from scipy.stats import wilcoxon

ROOT = ROOT
OPP = ROOT
OUT = RESULTS
sys.path.insert(0, str(LIB))
from paper_anchor_test import fingerprints  # noqa: E402
from paper_anchor_control import MIN_ANCHORS, similarity  # noqa: E402
from paper_test_analyze import correction, episodes, fit, pad, table_for  # noqa: E402
from study_table import INNER, folds, usable  # noqa: E402

MODELS = ("transformer", "transformer_study", "rf_ours", "yang_rf", "yang_dnn", "yang_dnn_noimpute")
KEYS = ["paper", "group", "gas"]
N_BOOT, DRAWS = 5000, 20
LAMBDA = 1.0
SPLIT_TAG = "20261021"
STUDY = OPP / "runs" / "study_train_v5"
BASE = OPP / "runs" / "baselines_v5"
PAPER = OPP / "runs" / "paper_test_v5"


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def boot(D: pd.DataFrame, a: str, b: str, tag: str) -> list[float]:
    r = np.random.default_rng(11 + zlib.crc32(tag.encode()) % 100000)
    d = (D[a] - D[b]).to_numpy(float)
    papers = D.paper.to_numpy()
    units = pd.unique(papers)
    idx = {p: np.flatnonzero(papers == p) for p in units}
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([idx[p] for p in r.choice(units, len(units))])
        out[i] = np.median(d[pick])
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def measurements() -> pd.DataFrame:
    bl = pd.read_parquet(ROOT / "blindset_clean.parquet")
    bl = bl[(bl.confidence == "as_published") & bl.gas.isin(("H2", "He", "N2", "O2", "CH4", "CO2"))]
    # the curated reference key covers every row; the printed citation is missing for eight polymers
    bl["paper"] = bl.reference_key.astype(str)
    bm = bl.groupby(["paper", "structure_id", "gas"]).log10_value.median().rename("y").reset_index()
    bm["group"] = "blind:" + bm.structure_id
    return bm


def blind_meta(bm: pd.DataFrame) -> pd.DataFrame:
    bl = pd.read_parquet(ROOT / "blindset_clean.parquet")
    bl["group"] = "blind:" + bl.structure_id
    m = bl.drop_duplicates("group").set_index("group")[["psmiles_typed", "topology"]]
    assert set(m.index) >= set(bm.group), "blindset polymer without a structure"
    return m.loc[sorted(set(bm.group))]


def hidden_parts(m: str, seed: int) -> pd.DataFrame:
    if m == "transformer":
        return pd.read_csv(PAPER / f"preds_s{seed}.csv")
    if m == "transformer_study":
        return pd.read_csv(STUDY / f"preds_study_s{seed}.csv")
    return pd.read_csv(BASE / f"preds_{m}_s{seed}.csv")


def blind_preds(m: str) -> pd.DataFrame:
    if m == "transformer":
        f = sorted(STUDY.glob("preds_median_s[0-9]_blindonly.csv"))
    elif m == "transformer_study":
        f = sorted(STUDY.glob("preds_study_s[0-9].csv"))
    else:
        f = sorted(BASE.glob(f"preds_{m}_s[0-9].csv"))
    P = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    P = P[P.model == "blind"]
    return P.groupby(["group", "gas"]).pred.mean().reset_index()


def theta_for(m: str, vals, meta, outer, inner, ix, S, Zn, zix) -> tuple[torch.Tensor, dict]:
    """The learned weights and their standardisation, from the inner folds of the first outer fold."""
    parts = []
    for j in range(INNER):
        papers = {p for p, f in inner[0].items() if f == j}
        P = pd.concat([hidden_parts(m, s) for s in (1, 2, 3)], ignore_index=True)
        parts.append(table_for(vals, P, 0, f"inner{j}", papers, j))
    Ri = pd.concat(parts, ignore_index=True)
    Ri = Ri[Ri.group.isin(set(ix) & set(zix))]
    Ttr, st = pad(episodes(Ri, ix, S, Zn, zix))
    return fit(Ttr), st


def main() -> None:
    torch.set_num_threads(4)
    vals, meta = usable("v5")
    outer, inner = folds(vals, version="v5")
    bm = measurements()

    # one fingerprint space and one embedding space for the compiled polymers and the blindset
    bmeta = blind_meta(bm)
    allmeta = pd.concat([meta[["psmiles_typed", "topology"]], bmeta])
    fps = fingerprints(allmeta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    emb = np.load(PAPER / "embeddings.npz")
    zc = {g: i for i, g in enumerate(emb["ids"].astype(str))}
    Zc = emb["Z"] / np.linalg.norm(emb["Z"], axis=1, keepdims=True)

    # the blindset structures are not in the stored embedding file: their embeddings are frozen in
    # blind_embeddings.npz, written with the same encoder the compiled polymers went through
    bemb = np.load(ROOT / "blind_embeddings.npz", allow_pickle=True)
    kept = pd.Series(bemb["ids"].astype(str))
    Zb = bemb["Z"]
    kept.index = kept.to_numpy()
    zix = dict(zc)
    Zn = np.vstack([Zc, np.zeros((len(kept), Zc.shape[1]), np.float32)])
    for i, g in enumerate(kept.index):
        zix[g] = len(Zc) + i
        Zn[len(Zc) + i] = Zb[i]
    Zn = Zn / np.linalg.norm(Zn, axis=1, keepdims=True)

    out = {"blindset": {"polymers": int(bm.group.nunique()), "values": int(len(bm)),
                        "references": int(bm.paper.nunique())}, "models": {}}
    for m in MODELS:
        Pb = blind_preds(m)
        B = bm.merge(Pb, on=["group", "gas"], how="inner")
        B["resid"] = B.y - B.pred
        BP = B.groupby(["paper", "group"]).resid.mean().rename("rbar").reset_index()
        th, st = theta_for(m, vals, meta, outer, inner, ix, S, Zn, zix)
        rows = []
        for (paper, group), d in B.groupby(["paper", "group"]):
            A = BP[(BP.paper == paper) & (BP.group != group)]
            if len(A) < 1:
                continue
            other = BP[(BP.paper != paper) & (BP.group != group)].rbar.to_numpy()
            n = len(A)
            r = np.random.default_rng(11 + zlib.crc32(f"{paper}|{group}".encode()) % 100000)
            ctrl = float(np.mean([r.choice(other, n, replace=False).sum() / (n + LAMBDA) for _ in range(DRAWS)]))
            for t in d.itertuples(index=False):
                rows.append({"paper": paper, "group": group, "gas": t.gas, "y": t.y, "pred": t.pred,
                             "n_anchors": n, "plain": abs(t.pred - t.y),
                             "fixed": abs(t.pred + A.rbar.sum() / (n + LAMBDA) - t.y),
                             "control": abs(t.pred + ctrl - t.y)})
        D = pd.DataFrame(rows)
        # learned: the same episodes the paper's module uses, on the blindset residuals
        R = B[B.group.isin(D.group)].copy()
        R["seen"] = False
        R["fold"] = 0
        E = episodes(R, ix, S, Zn, zix)
        T, _ = pad(E, st)
        with torch.no_grad():
            c = correction(th, T).numpy()
        L = pd.DataFrame([{"paper": e["paper"], "group": e["group"], "gas": e["gas"],
                           "learned": abs(e["pred"] + float(cc) - e["y"])} for e, cc in zip(E, c)])
        D = D.merge(L, on=KEYS, how="inner")
        per = D.groupby("paper")[["plain", "fixed", "control", "learned"]].median()
        gain = per.learned - per.plain
        out["models"][m] = {
            "values": int(len(D)), "polymers": int(D.group.nunique()), "references": int(D.paper.nunique()),
            "median_anchors": float(D.n_anchors.median()),
            "median_error": {a: med(D[a]) for a in ("plain", "fixed", "control", "learned")},
            "fixed_minus_plain_ci95": boot(D, "fixed", "plain", f"{m}|F-P"),
            "learned_minus_plain_ci95": boot(D, "learned", "plain", f"{m}|L-P"),
            "fixed_minus_control_ci95": boot(D, "fixed", "control", f"{m}|F-C"),
            "references_helped": {"fixed": int((per.fixed < per.plain).sum()),
                                  "learned": int((per.learned < per.plain).sum()),
                                  "control": int((per.control < per.plain).sum())},
            "wilcoxon_learned_vs_plain_p": round(float(wilcoxon(gain).pvalue), 4),
            "theta": {k: round(float(v), 4) for k, v in zip(
                ("b", "a_s", "a_c", "a_seen", "beta"), th.numpy())}}
        print(f"{m:20s} plain {out['models'][m]['median_error']['plain']:.3f} "
              f"fixed {out['models'][m]['median_error']['fixed']:.3f} "
              f"learned {out['models'][m]['median_error']['learned']:.3f} "
              f"control {out['models'][m]['median_error']['control']:.3f} "
              f"({len(D)} values, {D.group.nunique()} polymers, {D.paper.nunique()} references)", flush=True)
    (OUT / "external_validation_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["blindset"], indent=1))


if __name__ == "__main__":
    main()
