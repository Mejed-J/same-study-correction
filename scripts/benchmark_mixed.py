#!/usr/bin/env python
"""
Benchmark of the study correction against established statistical treatments.

Answers Reviewer 2 comments 3, 8 and 15 on the same folds, the same scored values and the same
hidden-study protocol as the paper:

  plain        structure model only
  fixed        the paper's correction, sum of anchor mean residuals / (k+1)
  lmm          mixed-effects BLUP, variance ratio fitted by REML on the training residuals
  lmm_prec     same, each anchor weighted by the number of gases it measured
  bayes        hierarchical Bayes, posterior mean of the new study's offset (Gibbs)
  combat       ComBat empirical-Bayes location correction (moment hyperparameters)
  calib_off    per-study offset calibrated on the anchors, no shrinkage
  calib_aff    per-study affine calibration (offset + slope) on the anchored rows
  da           correction from the k most similar polymers of OTHER hidden studies (no target labels)
  learned      the paper's five-weight correction
  ceiling      study mean over all its polymers including the query (optimistic)

Everything fitted (variance components, Bayes hyperparameters, ComBat hyperparameters, learned
weights) is estimated on inner-fold residuals of the training studies only; the hidden study never
enters a fit.  Uncertainty is a paired bootstrap over studies.

Run one split:  PAPER_TEST_DATA=v5 PAPER_TEST_SPLIT=20261021 nice -n 15 .venv/bin/python \
                    scripts/benchmark_mixed.py
                (repeat with PAPER_TEST_SPLIT=1 and 2)
Combine:        .venv/bin/python scripts/benchmark_mixed.py --combine
Out:            results/benchmark_mixed_v5.json
                results/benchmark_rows_v5_split<split>.csv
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
DATA = RESULTS
KS = (0, 1, 2, 3, 5, 10, "all")
DRAWS = 20
N_BOOT = 5000
BOOT_SEED = 7
ARMS = ["plain", "fixed", "lmm", "lmm_prec", "bayes", "combat", "calib_off", "calib_aff", "da", "learned",
        "ceiling"]
TAG = os.environ.get("BENCH_MODEL", "transformer")          # transformer | rf_ours | yang_rf | ...
SUFFIX = "v5" if TAG == "transformer" else TAG


def wide(D: pd.DataFrame, k) -> pd.DataFrame:
    W = D[D.k.astype(str) == str(k)]
    return W.pivot_table(index=["paper", "group", "gas"], columns="arm", values="err").reset_index()


def combine() -> None:
    files = sorted(DATA.glob(f"benchmark_rows_{SUFFIX}_split*.csv"))
    if len(files) != 3:
        sys.exit(f"need the three per-split row files, found {[f.name for f in files]}")
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    D = D.groupby(["paper", "group", "gas", "arm", "k"], as_index=False).err.mean()
    D["k"] = D.k.astype(str)
    keys = pd.read_csv(DATA / "rows_six_models_split_averaged.csv")[["paper", "group", "gas"]]
    D = D.merge(keys, on=["paper", "group", "gas"], how="inner")
    metas = [json.loads(f.read_text()) for f in sorted(DATA.glob(f"benchmark_meta_{SUFFIX}_split*.json"))]
    res = {"splits": [m["split"] for m in metas], "draws": DRAWS, "boot": N_BOOT}

    papers = D.paper.unique()
    rng = np.random.default_rng(BOOT_SEED)

    def boot(m: pd.DataFrame, a: str, b: str) -> tuple[list[float], float]:
        pp = m.paper.unique()
        ix = {p: np.flatnonzero(m.paper.values == p) for p in pp}
        A, B = m[a].to_numpy(), m[b].to_numpy()
        d = np.empty(N_BOOT)
        for i in range(N_BOOT):
            pick = np.concatenate([ix[p] for p in rng.choice(pp, len(pp))])
            d[i] = np.median(A[pick]) - np.median(B[pick])
        return [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])], round(float(np.median(d)), 3)

    res["main"] = {}
    for k, tag in ((3, "k3_all_anchors"), ("all", "all_anchors")):
        W = wide(D, k)
        med = {a: round(float(W[a].median()), 3) for a in ARMS if a in W}
        res["main"][tag] = {
            "values": {a: int(W[a].notna().sum()) for a in med},
            "studies": int(W.paper.nunique()),
            "median_error": med,
            "ci95_vs_fixed": {}, "ci95_vs_plain": {}}
        for a in med:
            for ref, store in (("fixed", "ci95_vs_fixed"), ("plain", "ci95_vs_plain")):
                if a == ref or ref not in W:
                    continue
                m = W[["paper", ref, a]].dropna()
                if len(m) > 50:
                    res["main"][tag][store][a] = boot(m, a, ref)
        best = min([a for a in ("lmm", "bayes", "combat", "calib_off", "calib_aff") if a in W],
                   key=lambda a: W[a].median())
        res["main"][tag]["best_classical"] = best
        for tag2, a, b in (("learned_minus_best_classical", "learned", best),
                           ("fixed_minus_plain", "fixed", "plain")):
            m = W[["paper", a, b]].dropna()
            if len(m) > 50:
                res["main"][tag][tag2] = boot(m, a, b)

    res["curve"] = {}
    for k in KS:
        W = wide(D, k)
        if W.empty:
            continue
        res["curve"][str(k)] = {
            "values": int(W["plain"].notna().sum()),
            "scored": int(W["fixed"].notna().sum()) if str(k) != "0" else int(W["plain"].notna().sum()),
            "studies": int(W[W.fixed.notna()].paper.nunique()) if str(k) != "0" else int(W.paper.nunique()),
            "median_error": {a: round(float(W[a].median()), 3) for a in ARMS if a in W}}

    k10 = D[(D.k == "10") & (D.arm == "fixed") & D.err.notna()][["paper", "group", "gas"]].drop_duplicates()
    Dc = D.merge(k10, on=["paper", "group", "gas"], how="inner")
    res["curve_common"] = {"values": int(len(k10)), "studies": int(k10.paper.nunique()),
                           "by_k": {str(k): {a: round(float(wide(Dc, k)[a].median()), 3)
                                             for a in ARMS if a in wide(Dc, k)}
                                    for k in KS if not wide(Dc, k).empty}}

    res["variance_components"] = {m["split"]: m["variance_components"] for m in metas}
    res["bayes_fit"] = {m["split"]: m["bayes_fit"] for m in metas}
    res["identifiability"] = {
        "per_split": {m["split"]: m["identifiability"] for m in metas},
        "mean_r2_embedding": round(float(np.mean([m["identifiability"]["r2_embedding"] for m in metas
                                                  if m["identifiability"].get("r2_embedding") is not None])), 3),
        "mean_r2_fingerprint": round(float(np.mean([m["identifiability"]["r2_fingerprint"] for m in metas
                                                    if m["identifiability"].get("r2_fingerprint") is not None])), 3)}

    cov = D[D.arm == "bayes_cov"]
    if len(cov):
        res["bayes_coverage"] = {k: round(float(g.err.mean()), 3) for k, g in cov.groupby("k") if k in ("3", "all")}

    (DATA / f"benchmark_mixed_{SUFFIX}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("wrote", DATA / f"benchmark_mixed_{SUFFIX}.json")


if "--combine" in sys.argv:
    combine()
    raise SystemExit

sys.path.insert(0, str(ROOT))
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from config import OUTD_PATH as OUTD  # noqa: E402
from paper_anchor_control import similarity  # noqa: E402
from paper_anchor_test import fingerprints  # noqa: E402
from paper_test_analyze import episodes, fit, pad, tables  # noqa: E402
from study_table import NO_PAPER, SPLIT, folds, usable  # noqa: E402

SMOKE = "--smoke" in sys.argv
FOLDS = [0] if SMOKE else list(range(5))
DRAWS = 2 if SMOKE else DRAWS


def load():
    vals, meta = usable("v5")
    outer, inner = folds(vals)
    if TAG == "transformer":
        files = sorted(OUTD.glob("preds_s[0-9].csv"))
    elif TAG == "transformer_study":
        tag = "" if str(SPLIT) == "20261021" else f"_split{SPLIT}"
        files = sorted((RUNS / f"study_train_v5{tag}").glob("preds_study_s[0-9].csv"))
    else:
        run = "baselines_v5" if str(SPLIT) == "20261021" else f"baselines_v5_split{SPLIT}"
        files = sorted((RUNS / run).glob(f"preds_{TAG}_s*.csv"))
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "arm" in P.columns:
        P = P[P.arm == ("study" if TAG == "transformer_study" else TAG)]
    fps = fingerprints(meta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    emb = np.load(OUTD / "embeddings.npz")
    zix = {g: i for i, g in enumerate(emb["ids"].astype(str))}
    Zn = emb["Z"] / np.linalg.norm(emb["Z"], axis=1, keepdims=True)
    vals = vals[vals.group.isin(set(ix) & set(zix)) | (vals.paper == NO_PAPER)]
    Rf, Ri = tables(vals, P, outer, inner)
    return vals, meta, outer, inner, Rf, Ri, ix, S, zix, Zn, fps


# ------------------------------------------------------------------ variance components
def reml_homo(R: pd.DataFrame) -> dict:
    """r_ij = a + u_i + e_ij, one random intercept per study, REML, polymer means."""
    P = R.groupby(["paper", "group"]).resid.mean().reset_index()
    y = P.resid.to_numpy(); g = pd.factorize(P.paper)[0]
    m = int(g.max()) + 1
    n_i = np.bincount(g, minlength=m).astype(float)
    state = {"lam": 1.0}

    def Vinv(a):
        lam = state["lam"]
        s = np.bincount(g, weights=a, minlength=m)
        return a - (lam / (1.0 + n_i * lam))[g] * s[g]

    def neg2ll(loglam):
        state["lam"] = float(np.exp(loglam))
        r = y - y.mean()
        rVr = float(r @ Vinv(r))
        return ((len(y) - 1) * np.log(rVr / (len(y) - 1)) + float(np.log1p(n_i * state["lam"]).sum())
                + np.log(len(y)) + (len(y) - 1))

    o = minimize_scalar(neg2ll, bounds=(-8, 8), method="bounded", options={"xatol": 1e-7})
    state["lam"] = float(np.exp(o.x))
    r = y - y.mean()
    s2 = float(r @ Vinv(r)) / (len(y) - 1)
    return {"tau2": state["lam"] * s2, "sigma2": s2, "lambda": state["lam"],
            "rho": state["lam"] / (1 + state["lam"]), "studies": m, "values": len(y)}


def gibbs(R: pd.DataFrame, n_iter: int = 6000, burn: int = 1000, A: float = 0.5, seed: int = 0) -> dict:
    """r_ij = alpha + u_i + e_ij with half-Cauchy(0, A) priors on sigma and tau."""
    P = R.groupby(["paper", "group"]).resid.mean().reset_index()
    y = P.resid.to_numpy(); g = pd.factorize(P.paper)[0]
    m = int(g.max()) + 1
    n_i = np.bincount(g, minlength=m).astype(float)
    nb = np.bincount(g, weights=y, minlength=m)
    N = len(y)
    rng = np.random.default_rng(seed)
    alpha, u = y.mean(), np.zeros(m)
    s2, t2 = y.var(), y.var()
    bsig = btau = 1.0
    draws = []
    for it in range(n_iter):
        w = n_i * t2 / (n_i * t2 + s2)
        u = w * (nb / n_i) + np.sqrt(t2 * s2 / (n_i * t2 + s2)) * rng.standard_normal(m)
        alpha = (y - u[g]).mean() + np.sqrt(s2 / N) * rng.standard_normal()
        e = y - alpha - u[g]
        s2 = 1.0 / rng.gamma(0.5 + N / 2, 1.0 / (1.0 / bsig + 0.5 * e @ e))
        t2 = 1.0 / rng.gamma(0.5 + m / 2, 1.0 / (1.0 / btau + 0.5 * u @ u))
        bsig = 1.0 / rng.gamma(1.0, 1.0 / (1.0 / A ** 2 + 1.0 / s2))
        btau = 1.0 / rng.gamma(1.0, 1.0 / (1.0 / A ** 2 + 1.0 / t2))
        if it >= burn:
            draws.append((t2, s2))
    D = np.asarray(draws)
    return {"tau2": D[:, 0], "sigma2": D[:, 1],
            "lambda_mean": float((D[:, 0] / D[:, 1]).mean()),
            "lambda_ci95": [float(x) for x in np.percentile(D[:, 0] / D[:, 1], [2.5, 97.5])]}


def combat_params(R: pd.DataFrame) -> dict:
    P = R.groupby(["paper", "group"]).resid.mean().reset_index()
    g = pd.factorize(P.paper)[0]
    s = P.groupby(g).resid
    n = s.size().to_numpy(float); mean = s.mean().to_numpy(); var = s.var(ddof=0).fillna(0).to_numpy()
    grand = float(P.resid.mean())
    sigma2 = float((var * (n - 1)).sum() / max((n - 1).sum(), 1))
    tau2 = max(0.0, float(np.var(mean) - np.mean(sigma2 / n)))
    return {"grand": grand, "sigma2": sigma2, "tau2": tau2}


# ------------------------------------------------------------------ per-value anchor data
def da_pools(Rf: pd.DataFrame) -> dict:
    return {f: (D.groupby("group").resid.mean().index.to_numpy(),
                D.groupby("group").resid.mean().to_numpy()) for f, D in Rf.groupby("fold")}


def anchor_pack(Rf: pd.DataFrame, ix, S, zix, Zn, eps: dict, pools: dict) -> dict:
    out = {}
    for paper, Pp in Rf.groupby("paper"):
        agg = Pp.groupby("group").agg(rbar=("resid", "mean"), seen=("seen", "first"), n=("gas", "size"),
                                      pbar=("pred", "mean"), ybar=("y", "mean"))
        G_all = agg.index.to_numpy()
        rbar_all = float(agg.rbar.mean())
        pg, prb = pools[int(Pp.fold.iloc[0])]
        gi_pool = np.array([ix[x] for x in pg])
        for r in Pp[~Pp.seen].itertuples(index=False):
            m = G_all != r.group
            if not m.any() or (paper, r.group, r.gas) not in eps:
                continue
            G, A = G_all[m], agg[m]
            gi = np.array([ix[x] for x in G])
            sel_rows = Pp[Pp.group.isin(G)]
            si = S[ix[r.group], gi_pool]
            own = set(Pp.group.unique())
            keep = np.array([x not in own for x in pg])
            si = np.where(keep, si, -np.inf)
            order = np.argsort(-si)
            out[(paper, r.group, r.gas)] = {
                "paper": paper, "group": r.group, "gas": r.gas, "fold": int(Pp.fold.iloc[0]),
                "y": r.y, "pred": r.pred, "allbar": rbar_all,
                "grp": G, "rbar": A.rbar.to_numpy(), "n": A.n.to_numpy(float), "seen": A.seen.to_numpy(float),
                "pbar": A.pbar.to_numpy(), "ybar": A.ybar.to_numpy(),
                "s": S[ix[r.group], gi], "c": Zn[zix[r.group]] @ Zn[[zix[x] for x in G]].T,
                "rg": eps[(paper, r.group, r.gas)]["rg"],
                "gpred": sel_rows.pred.to_numpy(), "gy": sel_rows.y.to_numpy(), "ggroup": sel_rows.group.to_numpy(),
                "da_rbar": prb[order]}
    return out


def errors(v: dict, sel: np.ndarray, c: dict) -> dict:
    pred, y, rb = v["pred"], v["y"], v["rbar"][sel]
    k = len(sel)
    if k == 0:
        return {"plain": abs(pred - y)}
    nn, sn = v["n"][sel], v["seen"][sel]
    out = {"fixed": abs(pred + rb.sum() / (k + 1) - y)}

    lam = c["lmm"]["lambda"]
    out["lmm"] = abs(pred + (k * lam / (k * lam + 1)) * rb.mean() - y)
    t2, s2 = c["lmm"]["tau2"], c["lmm"]["sigma2"]
    w = t2 / (t2 + s2 / nn)
    out["lmm_prec"] = abs(pred + (w * rb).sum() / (1 + w.sum()) - y)

    bt, bs = c["bayes"]["tau2"], c["bayes"]["sigma2"]
    wb = k * bt / (k * bt + bs)
    out["bayes"] = abs(pred + float((wb * rb.mean()).mean()) - y)
    out["bayes_cov"] = float((np.abs((y - pred) - wb * rb.mean())
                              <= 1.96 * np.sqrt(bt * bs / (k * bt + bs) + bs)).mean())

    cm = c["combat"]
    out["combat"] = abs(pred + k * cm["tau2"] * (rb.mean() - cm["grand"]) / (k * cm["tau2"] + cm["sigma2"]) - y)

    out["calib_off"] = abs(pred + rb.mean() - y)
    mask = np.isin(v["ggroup"], v["grp"][sel])
    xp, xy = v["gpred"][mask], v["gy"][mask]
    out["calib_aff"] = (abs(pred + np.polyfit(xp, xy, 1)[1] + (np.polyfit(xp, xy, 1)[0] - 1) * pred - y)
                        if len(xp) >= 2 and xp.std() > 1e-9 else np.nan)

    out["da"] = abs(pred + v["da_rbar"][:k].sum() / (k + 1) - y)

    b, a_s, a_c, a_seen, beta = c["theta"]
    st = c["st"]
    s_n = (v["s"][sel] - st["s"][0]) / st["s"][1]
    c_n = (v["c"][sel] - st["c"][0]) / st["c"][1]
    logit = np.clip(b + a_s * s_n + a_c * c_n + a_seen * sn, -20, 20)
    wl = np.exp(logit)
    rg = v["rg"][sel]
    has = ~np.isnan(rg)
    val = rb + beta * np.where(has, rg - rb, 0.0)
    out["learned"] = abs(pred + float((wl * val).sum() / (wl.sum() + 1.0)) - y)

    out["ceiling"] = abs(pred + v["allbar"] - y)
    return out


def identifiability(vals, Rf, fps, zix, Zn) -> dict:
    off = Rf.groupby("paper").resid.mean()
    rows = []
    for p, o in off.items():
        g = [x for x in vals[vals.paper == p].group.unique() if x in zix]
        if len(g) < 2:
            continue
        fp = [fps[x] for x in g if x in fps]
        rows.append((o, Zn[[zix[x] for x in g]].mean(0), np.stack(fp).mean(0) if fp else None))
    res = {"studies": len(rows)}
    for tag, pos in (("embedding", 1), ("fingerprint", 2)):
        R = [r for r in rows if r[pos] is not None]
        if len(R) < 10:
            res[f"r2_{tag}"] = None
            continue
        A = np.stack([r[pos] for r in R]); yy = np.array([r[0] for r in R])
        Z = PCA(n_components=min(20, len(A) - 1), random_state=0).fit_transform(A)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        pred = np.empty(len(yy))
        for i in range(len(yy)):
            m = np.ones(len(yy), bool); m[i] = False
            pred[i] = Ridge(alpha=10.0).fit(Z[m], yy[m]).predict(Z[i:i + 1])[0]
        res[f"r2_{tag}"] = float(1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    return res


def main() -> None:
    vals, meta, outer, inner, Rf, Ri, ix, S, zix, Zn, fps = load()
    print(f"split {SPLIT}: {len(vals)} values, {vals.paper.nunique() - 1} studies", flush=True)
    res = {"split": SPLIT, "variance_components": {}, "bayes_fit": {}, "combat": {}, "theta": {}}
    names = ["b (overall trust)", "a_s (Tanimoto)", "a_c (embedding cosine)",
             "a_seen (trained-on anchor)", "beta (same-gas residual)"]

    by_fold = {}
    for k in FOLDS:
        Ttr, stp = pad(episodes(Ri[k], ix, S, Zn, zix))
        theta = fit(Ttr)
        by_fold[k] = {"lmm": reml_homo(Ri[k]), "bayes": gibbs(Ri[k], seed=k),
                      "combat": combat_params(Ri[k]), "theta": theta.tolist(), "st": stp}
        res["variance_components"][k] = {kk: round(float(vv), 4) for kk, vv in by_fold[k]["lmm"].items()}
        res["bayes_fit"][k] = {"lambda_mean": round(by_fold[k]["bayes"]["lambda_mean"], 3),
                               "lambda_ci95": [round(x, 3) for x in by_fold[k]["bayes"]["lambda_ci95"]]}
        res["combat"][k] = {kk: round(float(vv), 4) for kk, vv in by_fold[k]["combat"].items()}
        res["theta"][k] = dict(zip(names, by_fold[k]["theta"]))
        print(f"  fold {k}: REML lambda {by_fold[k]['lmm']['lambda']:.2f}, "
              f"Bayes lambda {by_fold[k]['bayes']['lambda_mean']:.2f}", flush=True)

    pools = da_pools(Rf)
    packs = {}
    for k in FOLDS:
        eps = {(e["paper"], e["group"], e["gas"]): e
               for e in episodes(Rf[Rf.fold == k], ix, S, Zn, zix)}
        packs.update(anchor_pack(Rf[Rf.fold == k], ix, S, zix, Zn, eps, pools))

    keys = list(packs)
    frames = []
    rng = np.random.default_rng(20261203)
    for k in KS:
        store = {a: np.full(len(keys), np.nan) for a in ARMS}
        cov = np.full(len(keys), np.nan)
        for i, key in enumerate(keys):
            v = packs[key]
            c = dict(by_fold[v["fold"]], S=S, ix=ix)
            A = len(v["rbar"])
            if k == 0:
                store["plain"][i] = abs(v["pred"] - v["y"])
                continue
            if k != "all" and k > A:
                continue
            draws = [np.arange(A)] if k in ("all", A) else [rng.choice(A, k, replace=False) for _ in range(DRAWS)]
            acc = {a: [] for a in ARMS}
            for sel in draws:
                e = errors(v, sel, c)
                for a in ARMS:
                    if a in e and np.isfinite(e[a]):
                        acc[a].append(e[a])
                cov[i] = e.get("bayes_cov", np.nan)
            for a in ARMS:
                if acc[a]:
                    store[a][i] = float(np.mean(acc[a]))
        f = pd.DataFrame({"paper": [v["paper"] for v in packs.values()],
                          "group": [v["group"] for v in packs.values()],
                          "gas": [v["gas"] for v in packs.values()],
                          "fold": [v["fold"] for v in packs.values()], "k": str(k)})
        for a in ARMS:
            f[a] = store[a]
        f["bayes_cov"] = cov
        frames.append(f)
        print(f"  k={k}: {int(f.fixed.notna().sum()) if k != 0 else int(f.plain.notna().sum())} values", flush=True)

    base = frames[0][["paper", "group", "gas", "plain"]]
    for f in frames[1:]:
        f["plain"] = f[["paper", "group", "gas"]].merge(base, on=["paper", "group", "gas"], how="left").plain.to_numpy()
    F = pd.concat(frames, ignore_index=True)
    F = F.melt(id_vars=["paper", "group", "gas", "fold", "k"], value_vars=ARMS + ["bayes_cov"],
               var_name="arm", value_name="err").dropna(subset=["err"])
    F.to_csv(DATA / f"benchmark_rows_{SUFFIX}_split{SPLIT}.csv", index=False)
    res["identifiability"] = identifiability(vals, Rf, fps, zix, Zn)
    (DATA / f"benchmark_meta_{SUFFIX}_split{SPLIT}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("wrote", DATA / f"benchmark_rows_{SUFFIX}_split{SPLIT}.csv")


main()
