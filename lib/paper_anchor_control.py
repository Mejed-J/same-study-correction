"""The fixed correction and its controls.

For a new polymer in a held-out study, the study's other measured polymers give the study's own
offset.  The correction is the mean residual of those anchors, shrunk toward zero by n/(n + LAMBDA)
so that a study with few anchors moves the prediction less than one with many.

Two controls use the same anchors' count of polymers but different partners:
  matched     each anchor replaced by a polymer of another held-out study of comparable similarity
  neighbours  the k most similar polymers of other held-out studies
If the gain were chemistry rather than study, the matched and neighbour versions would show it too.

A third control fits an offset plus a slope on the square of the gas kinetic diameter, which allows
the anchors' errors to depend on gas size rather than being a single offset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paper_anchor_test import LAMBDA
from quick_checks import GAS, med

KS, DRAWS, MIN_ANCHORS = (1, 2, 3), 20, 3
LAM_V = 20.0                       # ridge on the size slope, about one anchor with three gases
N_BOOT = 5000
D_ANGSTROM = {"He": 2.60, "H2": 2.89, "CO2": 3.30, "O2": 3.46, "N2": 3.64, "CH4": 3.80}   # kinetic diameters
X = {g: D_ANGSTROM[g] ** 2 for g in GAS}
XC = float(np.mean(list(X.values())))
rng = np.random.default_rng(7)


def similarity(fps: dict) -> tuple[dict, np.ndarray]:
    """Tanimoto similarity on the on/off pattern of the Morgan count fingerprints."""
    G = sorted(fps)
    B = np.stack([fps[g] > 0 for g in G]).astype(np.float32)
    inter = B @ B.T
    cnt = B.sum(1)
    return {g: i for i, g in enumerate(G)}, inter / np.maximum(cnt[:, None] + cnt[None, :] - inter, 1)


def shrink(v: np.ndarray) -> float:
    return float(v.sum() / (len(v) + LAMBDA))


def controls(R: pd.DataFrame, ix: dict, S: np.ndarray) -> pd.DataFrame:
    """One row per scored value: the plain error and the error after each correction."""
    R = R.assign(x=R.gas.map(X) - XC)
    PG = (R.groupby(["paper", "group"])
           .agg(rbar=("resid", "mean"), seen=("seen", "first"), fold=("fold", "first")).reset_index())
    PG["i"] = PG.group.map(ix)
    per_gas = {k: (d.x.to_numpy(), d.resid.to_numpy()) for k, d in R.groupby(["paper", "group"])}
    by_paper = {p: d for p, d in PG.groupby("paper")}
    by_fold = {f: d for f, d in PG.groupby("fold")}
    rows = []
    for r in R[~R.seen].itertuples(index=False):
        A = by_paper[r.paper]
        A = A[A.group != r.group]
        if len(A) < MIN_ANCHORS:
            continue
        qi = ix[r.group]
        sa, ar, aseen = S[qi, A.i.to_numpy()], A.rbar.to_numpy(), A.seen.to_numpy()
        pool = by_fold[r.fold]
        pool = pool[(pool.paper != r.paper) & (pool.group != r.group)]
        sp, prb, pseen = S[qi, pool.i.to_numpy()], pool.rbar.to_numpy(), pool.seen.to_numpy()
        # give every anchor a partner of the same seen/new status and the closest similarity
        used, partner = np.zeros(len(pool), bool), np.empty(len(A))
        for j in np.argsort(-sa):
            cand = np.flatnonzero(~used & (pseen == aseen[j]))
            if not len(cand):
                cand = np.flatnonzero(~used)
            c = cand[np.argmin(np.abs(sp[cand] - sa[j]))]
            used[c] = True
            partner[j] = prb[c]
        o = {"paper": r.paper, "group": r.group, "gas": r.gas, "y": r.y, "n_anchors": len(A),
             "max_anchor_sim": float(sa.max()), "mean_anchor_sim": float(sa.mean()),
             "err_plain": abs(r.pred - r.y),
             "err_same_all": abs(r.pred + shrink(ar) - r.y),
             "err_matched_all": abs(r.pred + shrink(partner) - r.y)}
        nn = np.argsort(-sp)
        o["err_neighbours_all"] = abs(r.pred + shrink(prb[nn[:len(A)]]) - r.y)
        for k in KS:
            es, em = [], []
            for _ in range(DRAWS):
                pick = rng.choice(len(A), k, replace=False)
                es.append(abs(r.pred + shrink(ar[pick]) - r.y))
                em.append(abs(r.pred + shrink(partner[pick]) - r.y))
            o[f"err_same_k{k}"], o[f"err_matched_k{k}"] = float(np.mean(es)), float(np.mean(em))
            o[f"err_neighbours_k{k}"] = abs(r.pred + shrink(prb[nn[:k]]) - r.y)
        # offset and gas-size slope, from the anchors' per-gas residuals
        num = den = 0.0
        adj = []
        for g in A.group:
            xa, ra = per_gas[(r.paper, g)]
            num += float(((ra - ra.mean()) * (xa - xa.mean())).sum())
            den += float(((xa - xa.mean()) ** 2).sum())
            adj.append((ra.mean(), xa.mean()))
        v = num / (den + LAM_V)
        u = sum(rm - v * xm for rm, xm in adj) / (len(adj) + LAMBDA)
        o["err_same_tilt"] = abs(r.pred + u + v * (X[r.gas] - XC) - r.y)
        o["slope_v"] = v
        rows.append(o)
    return pd.DataFrame(rows)


def boot_err(D: pd.DataFrame, a: str, b: str) -> list[float]:
    """95 % interval of median(a) - median(b) for two error columns, resampling studies."""
    pa = D.paper.to_numpy(dtype=object)
    papers = np.asarray(pd.unique(pa), dtype=object)
    idx = {p: np.flatnonzero(pa == p) for p in papers}
    A, B = D[a].to_numpy(), D[b].to_numpy()
    d = np.empty(N_BOOT)
    for k in range(N_BOOT):
        pick = np.concatenate([idx[p] for p in rng.choice(papers, len(papers))])
        d[k] = np.median(A[pick]) - np.median(B[pick])
    return [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]


def summarise(D: pd.DataFrame) -> dict:
    cols = (["err_plain", "err_same_all", "err_matched_all", "err_neighbours_all", "err_same_tilt"]
            + [f"err_{w}_k{k}" for k in KS for w in ("same", "matched", "neighbours")])
    out = {"values": int(len(D)), "papers": int(D.paper.nunique()),
           "median_anchors": float(D.n_anchors.median()), "median_error": {c[4:]: med(D[c]) for c in cols}}
    out["bootstrap_over_papers"] = {
        "same_all_minus_matched_all": boot_err(D, "err_same_all", "err_matched_all"),
        "same_all_minus_neighbours_all": boot_err(D, "err_same_all", "err_neighbours_all"),
        "same_k1_minus_plain": boot_err(D, "err_same_k1", "err_plain"),
        "same_k1_minus_matched_k1": boot_err(D, "err_same_k1", "err_matched_k1"),
        "same_k3_minus_matched_k3": boot_err(D, "err_same_k3", "err_matched_k3"),
        "tilt_minus_same_all": boot_err(D, "err_same_tilt", "err_same_all")}
    out["by_anchor_similarity"] = {}
    for name, m in (("all anchors dissimilar (max sim < 0.5)", D.max_anchor_sim < 0.5),
                    ("some anchor similar (max sim >= 0.5)", D.max_anchor_sim >= 0.5)):
        s = D[m]
        if len(s) >= 20:
            out["by_anchor_similarity"][name] = {"values": int(len(s)), "papers": int(s.paper.nunique()),
                                                 **{c[4:]: med(s[c]) for c in ("err_plain", "err_same_all",
                                                                               "err_matched_all", "err_neighbours_all",
                                                                               "err_same_k1", "err_matched_k1")}}
            if s.paper.nunique() >= 10:
                out["by_anchor_similarity"][name]["same_all_minus_matched_all_ci95"] = boot_err(
                    s, "err_same_all", "err_matched_all")
    out["median_size_slope_v"] = med(D.slope_v)
    return out
