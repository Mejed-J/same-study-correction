"""Same-study and other-study pairs at equal chemical similarity.

For every scored value and every measured polymer of another study in the same outer fold, the pair
(queries' error, anchor's mean error) is formed.  Within bins of Tanimoto similarity the script
compares how strongly the two errors move together when the pair comes from one study and when it
comes from two.  A study offset makes same-study pairs agree more at every similarity; a pure
chemistry effect makes the two curves coincide.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
N_BOOT = 2000
rng = np.random.default_rng(20261022)


def pairs(Rf: pd.DataFrame, ix: dict, S: np.ndarray, new_anchors_only: bool) -> pd.DataFrame:
    PG = (Rf.groupby(["paper", "group"]).agg(rbar=("resid", "mean"), seen=("seen", "first"), fold=("fold", "first"))
          .reset_index())
    PG["i"] = PG.group.map(ix)
    out = []
    for k, A in PG.groupby("fold"):
        if new_anchors_only:
            A = A[~A.seen]
        Q = Rf[(Rf.fold == k) & ~Rf.seen]
        ai, ap, ag, ar = A.i.to_numpy(), A.paper.to_numpy(), A.group.to_numpy(), A.rbar.to_numpy()
        for q in Q.itertuples(index=False):
            m = ag != q.group
            out.append(pd.DataFrame({"qpaper": q.paper, "rq": q.resid, "ra": ar[m], "sim": S[ix[q.group], ai[m]],
                                     "same": ap[m] == q.paper}))
    D = pd.concat(out, ignore_index=True)
    D["bin"] = pd.cut(D.sim, BINS, right=False, labels=[f"{a:.1f}-{min(b, 1.0):.1f}" for a, b in zip(BINS[:-1], BINS[1:])])
    return D


def stats(rq: np.ndarray, ra: np.ndarray) -> tuple[float, float]:
    """Least-squares slope and Pearson correlation of the query error on the anchor error."""
    if len(rq) < 5:
        return np.nan, np.nan
    va = ra.var()
    slope = float(((ra - ra.mean()) * (rq - rq.mean())).mean() / va) if va > 0 else np.nan
    return slope, float(np.corrcoef(rq, ra)[0, 1])


def summary(D: pd.DataFrame) -> dict:
    """Slope and correlation per similarity bin, same study and other study, with bootstrapped differences."""
    res = {}
    for b, d in D.groupby("bin", observed=True):
        s, o = d[d.same], d[~d.same]
        if len(s) < 20:
            res[str(b)] = {"same_study_pairs": int(len(s)), "other_study_pairs": int(len(o)),
                           "note": "too few same-study pairs"}
            continue
        ss, sc = stats(s.rq.to_numpy(), s.ra.to_numpy())
        os_, oc = stats(o.rq.to_numpy(), o.ra.to_numpy())
        papers = d.qpaper.to_numpy(dtype=object)
        up = pd.unique(papers)
        idx = [np.flatnonzero(papers == p) for p in up]
        rq, ra, same = d.rq.to_numpy(), d.ra.to_numpy(), d.same.to_numpy()
        ds, dc = [], []
        for _ in range(N_BOOT):
            pk = np.concatenate([idx[j] for j in rng.integers(0, len(up), len(up))])
            a, b_ = same[pk], ~same[pk]
            if a.sum() < 5 or b_.sum() < 5:
                continue
            s1, c1 = stats(rq[pk][a], ra[pk][a])
            s2, c2 = stats(rq[pk][b_], ra[pk][b_])
            ds.append(s1 - s2)
            dc.append(c1 - c2)

        def ci(x):
            x = np.asarray(x, float)
            x = x[np.isfinite(x)]
            return [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])] if len(x) >= 200 else None

        res[str(b)] = {"same_study_pairs": int(len(s)), "other_study_pairs": int(len(o)),
                       "query_studies_with_same_pairs": int(s.qpaper.nunique()),
                       "slope_same": round(ss, 3), "slope_other": round(os_, 3),
                       "slope_same_minus_other_ci95": ci(ds),
                       "corr_same": round(sc, 3), "corr_other": round(oc, 3),
                       "corr_same_minus_other_ci95": ci(dc),
                       "bootstrap_draws_used": len(ds)}
    return res
