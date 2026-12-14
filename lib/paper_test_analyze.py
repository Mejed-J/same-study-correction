"""The fixed and the learned correction, and their evaluation on the hidden-study design.

Scored values are (study the model was not trained on, polymer the model never saw, gas).  On top
of a structure-only prediction the script reports:

  plain        the prediction as it is
  same_all, same_k1..3, matched_*, neighbours_*
               the fixed correction of paper_anchor_control, from the study's other polymers
  refs_only    the correction from the study's polymers the model was trained on
  learned      one attention head over the study's measured polymers, five numbers, fitted only on
               inner-fold studies and never on the fold it is scored on:
                 weight_j   = exp(b + a_s * Tanimoto_j + a_c * embedding-cosine_j + a_seen * seen_j)
                 value_j    = mean residual of anchor j, moved by beta toward its residual on the
                              query gas when that gas was measured
                 correction = sum_j weight_j * value_j / (sum_j weight_j + 1)
               With all five numbers at zero this is exactly the fixed same_all correction.

Intervals throughout are paired bootstraps over studies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OUTD_PATH, RESULTS, RUNS  # noqa: E402
from paper_anchor_control import MIN_ANCHORS, boot_err, controls, similarity, summarise  # noqa: E402
from paper_anchor_test import features, fingerprints  # noqa: E402
from quick_checks import GAS, med  # noqa: E402
from study_table import INNER, NO_PAPER, OUTER, folds, labels, usable  # noqa: E402

torch.set_num_threads(4)
OUT = RESULTS / "paper_test_results_v5.json"
LAMBDA = 1.0
KEYS = ["paper", "group", "gas"]
THETA_NAMES = ["b (overall trust)", "a_s (Tanimoto)", "a_c (embedding cosine)", "a_seen (trained-on anchor)",
               "beta (same-gas residual)"]


# ----------------------------------------------------------------------------- residual tables
def table_for(vals: pd.DataFrame, P: pd.DataFrame, k: int, model: str, papers: set, fold: int) -> pd.DataFrame:
    p = (P[(P.outer == k) & (P.model == model)]
         .groupby(["group", "gas"]).agg(pred=("pred", "mean"), seen=("seen", "first")).reset_index())
    R = vals[vals.paper.isin(papers)].merge(p, on=["group", "gas"], how="inner")
    R["fold"] = fold
    R["resid"] = R.y - R.pred
    return R


def tables(vals, P, outer, inner) -> tuple[pd.DataFrame, dict]:
    """Residuals on the outer folds (scored) and on the inner folds (used to fit the weights)."""
    Rf = pd.concat([table_for(vals, P, k, "final", {p for p, f in outer.items() if f == k}, k)
                    for k in range(OUTER)], ignore_index=True)
    Ri = {k: pd.concat([table_for(vals, P, k, f"inner{j}", {p for p, f in inner[k].items() if f == j}, j)
                        for j in range(INNER)], ignore_index=True) for k in range(OUTER)}
    return Rf, Ri


# ----------------------------------------------------------------------------- learned module
def episodes(R: pd.DataFrame, ix: dict, S: np.ndarray, Zn: np.ndarray, zix: dict) -> list[dict]:
    """One episode per scored value: its anchors' similarity, embedding cosine, residual and status."""
    E = []
    for paper, Pp in R.groupby("paper"):
        g = Pp.groupby("group")
        rbar, seen = g.resid.mean(), g.seen.first().astype(float)
        rg = Pp.pivot_table(index="group", columns="gas", values="resid", aggfunc="mean")
        G = rbar.index.to_numpy()
        gi, zi = np.array([ix[x] for x in G]), np.array([zix[x] for x in G])
        for r in Pp[~Pp.seen].itertuples(index=False):
            m = G != r.group
            if not m.any():
                continue
            rgg = rg[r.gas].reindex(G[m]).to_numpy() if r.gas in rg.columns else np.full(int(m.sum()), np.nan)
            E.append({"paper": paper, "group": r.group, "gas": r.gas, "y": r.y, "pred": r.pred,
                      "s": S[ix[r.group], gi[m]], "c": Zn[zix[r.group]] @ Zn[zi[m]].T,
                      "seen": seen.to_numpy()[m], "rbar": rbar.to_numpy()[m], "rg": rgg})
    return E


def pad(E: list[dict], stats: dict | None = None) -> tuple[dict, dict]:
    """Episodes of different lengths to one padded tensor dict, with the inputs standardised."""
    n = max(len(e["s"]) for e in E)
    M = np.zeros((len(E), n), np.float32)

    def arr(key, fill=0.0):
        A = np.full((len(E), n), fill, dtype=np.float32)
        for i, e in enumerate(E):
            A[i, :len(e[key])] = e[key]
        return A

    for i, e in enumerate(E):
        M[i, :len(e["s"])] = 1
    s, c, rb, rg = arr("s"), arr("c"), arr("rbar"), arr("rg", np.nan)
    if stats is None:
        on = M > 0
        stats = {"s": (float(s[on].mean()), float(s[on].std()) + 1e-6),
                 "c": (float(c[on].mean()), float(c[on].std()) + 1e-6)}
    has = ~np.isnan(rg)
    T = {"s": (s - stats["s"][0]) / stats["s"][1], "c": (c - stats["c"][0]) / stats["c"][1], "seen": arr("seen"),
         "rbar": rb, "rg": np.where(has, rg, rb), "has": has.astype(np.float32), "M": M,
         "y": np.array([e["y"] for e in E], np.float32), "pred": np.array([e["pred"] for e in E], np.float32)}
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in T.items()}, stats


def correction(theta: torch.Tensor, T: dict) -> torch.Tensor:
    b, a_s, a_c, a_seen, beta = theta
    logit = (b + a_s * T["s"] + a_c * T["c"] + a_seen * T["seen"]).clamp(-20, 20)
    w = torch.exp(logit) * T["M"]
    v = T["rbar"] + beta * T["has"] * (T["rg"] - T["rbar"])
    return (w * v).sum(1) / (w.sum(1) + 1.0)


def fit(T: dict, steps: int = 1500) -> torch.Tensor:
    theta = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.03)
    for _ in range(steps):
        loss = F.huber_loss(T["pred"] + correction(theta, T), T["y"], delta=1.0) + 1e-3 * (theta ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return theta.detach()


def learned(Rf, Ri, ix, S, Zn, zix) -> tuple[pd.DataFrame, dict]:
    """Fit the five weights on each outer fold's inner folds, then score that outer fold."""
    rows, th = [], {}
    for k in range(OUTER):
        Etr = episodes(Ri[k], ix, S, Zn, zix)
        Ttr, st = pad(Etr)
        theta = fit(Ttr)
        with torch.no_grad():
            e0 = (Ttr["pred"] + correction(torch.zeros(5), Ttr) - Ttr["y"]).abs().median().item()
            e1 = (Ttr["pred"] + correction(theta, Ttr) - Ttr["y"]).abs().median().item()
        th[k] = {"theta": dict(zip(THETA_NAMES, np.round(theta.numpy(), 3).tolist())),
                 "training_episodes": len(Etr), "inner_fold_error_fixed": round(e0, 3),
                 "inner_fold_error_learned": round(e1, 3)}
        Ete = episodes(Rf[Rf.fold == k], ix, S, Zn, zix)
        Tte, _ = pad(Ete, st)
        with torch.no_grad():
            c = correction(theta, Tte).numpy()
        for e, cc in zip(Ete, c):
            rows.append({"paper": e["paper"], "group": e["group"], "gas": e["gas"], "learned": e["pred"] + float(cc),
                         "fixed_check": e["pred"] + float(e["rbar"].sum() / (len(e["rbar"]) + LAMBDA))})
    return pd.DataFrame(rows), th


# ----------------------------------------------------------------------------- forest, extras
def forest(vals, meta, outer, fps) -> pd.DataFrame:
    """Fingerprint random forest on the same outer folds, for the same comparison."""
    out = []
    for k in range(OUTER):
        tr = labels(vals, meta, {p for p, f in outer.items() if f != k})
        lab = tr[list(GAS)]
        lab = lab.rename_axis(index="group", columns="gas").stack().dropna().rename("y").reset_index()
        lab = lab[lab.group.isin(fps)]
        rf = RandomForestRegressor(n_estimators=300, max_features=0.33, n_jobs=4, random_state=1)
        rf.fit(features(lab.group, lab.gas, fps), lab.y.to_numpy())
        v = vals[vals.paper.map(outer).eq(k)]
        q = v[["group", "gas"]].drop_duplicates()
        q = q[q.group.isin(fps)].copy()
        q["pred"] = rf.predict(features(q.group, q.gas, fps))
        q["seen"] = q.group.isin(set(lab.group))
        R = v.merge(q, on=["group", "gas"])
        R["fold"], R["resid"] = k, R.y - R.pred
        out.append(R)
        print(f"  forest fold {k}: {len(lab)} training pairs", flush=True)
    return pd.concat(out, ignore_index=True)


def refs_only(R: pd.DataFrame) -> dict:
    """Correction from the study's polymers the model was trained on, when it has any."""
    rows = []
    for paper, Pp in R.groupby("paper"):
        g = Pp.groupby("group")
        rbar, seen = g.resid.mean(), g.seen.first()
        refs = rbar[seen.to_numpy()]
        if refs.empty:
            continue
        for r in Pp[~Pp.seen].itertuples(index=False):
            rows.append({"paper": paper, "y": r.y, "err_plain": abs(r.pred - r.y),
                         "err_refs": abs(r.pred + refs.sum() / (len(refs) + LAMBDA) - r.y)})
    D = pd.DataFrame(rows)
    if D.empty:
        return {"values": 0}
    return {"values": len(D), "papers": int(D.paper.nunique()), "plain": med(D.err_plain),
            "refs_only": med(D.err_refs), "refs_minus_plain_ci95": boot_err(D, "err_refs", "err_plain")}


def same_all_light(R: pd.DataFrame) -> dict:
    """plain and same_all on new values with at least MIN_ANCHORS anchors, no controls."""
    ep, ea = [], []
    for _, Pp in R.groupby("paper"):
        rbar = Pp.groupby("group").resid.mean()
        for r in Pp[~Pp.seen].itertuples(index=False):
            o = rbar.drop(r.group)
            if len(o) >= MIN_ANCHORS:
                ep.append(abs(r.pred - r.y))
                ea.append(abs(r.pred + o.sum() / (len(o) + LAMBDA) - r.y))
    return {"values": len(ep), "plain": med(ep), "same_all": med(ea)}


def one_gas_same_film(R: pd.DataFrame) -> float:
    """Median absolute difference between two gases measured on the same new film."""
    d = []
    for _, Pp in R.groupby(["paper", "group"]):
        if Pp.seen.iloc[0] or len(Pp) < 2:
            continue
        r = Pp.resid.to_numpy()
        d += [abs(r[i] - r[j]) for i in range(len(r)) for j in range(len(r)) if i != j]
    return med(d)


def main() -> None:
    vals, meta = usable()
    outer, inner = folds(vals)
    files = sorted(OUTD_PATH.glob("preds_s[0-9].csv"))
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    seeds = sorted(int(s) for s in P.seed.unique())
    fps = fingerprints(meta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    emb = np.load(OUTD_PATH / "embeddings.npz")
    zix = {g: i for i, g in enumerate(emb["ids"].astype(str))}
    Zn = emb["Z"] / np.linalg.norm(emb["Z"], axis=1, keepdims=True)
    vals = vals[vals.group.isin(set(ix) & set(zix)) | (vals.paper == NO_PAPER)]
    print(f"seeds {seeds}; {len(vals)} values", flush=True)

    Rf, Ri = tables(vals, P, outer, inner)
    new = Rf[~Rf.seen]
    res = {"seeds": seeds, "hidden_paper_values": len(Rf), "new_polymer_values": len(new),
           "papers_with_new_polymers": int(new.paper.nunique()),
           "one_gas_of_same_film": one_gas_same_film(Rf)}

    D = controls(Rf, ix, S)
    L, th = learned(Rf, Ri, ix, S, Zn, zix)
    D = D.merge(L, on=KEYS, how="left")
    assert np.allclose((D.fixed_check - D.y).abs(), D.err_same_all, atol=1e-6), "fixed correction mismatch"
    D["err_learned"] = (D.learned - D.y).abs()
    D.to_csv(OUTD_PATH / "hidden_study_rows.csv", index=False)
    res["transformer_controls"] = summarise(D)
    res["transformer_controls"]["median_error"]["learned"] = med(D.err_learned)
    res["transformer_controls"]["bootstrap_over_papers"]["same_all_minus_plain"] = boot_err(D, "err_same_all", "err_plain")
    res["learned_module"] = {
        "learned_minus_same_all_ci95": boot_err(D, "err_learned", "err_same_all"),
        "learned_minus_plain_ci95": boot_err(D, "err_learned", "err_plain"),
        "learned_minus_matched_all_ci95": boot_err(D, "err_learned", "err_matched_all"),
        "per_outer_fold": th}
    La = new.merge(L, on=KEYS)
    res["all_new_values_with_an_anchor"] = {"values": len(La), "plain": med((La.pred - La.y).abs()),
                                            "fixed": med((La.fixed_check - La.y).abs()),
                                            "learned": med((La.learned - La.y).abs())}
    res["transformer_refs_only"] = refs_only(Rf)
    res["single_seeds"] = {int(s): same_all_light(tables(vals, P[P.seed == s], outer, inner)[0]) for s in seeds}

    print("forest on the same folds", flush=True)
    Rrf = forest(vals, meta, outer, fps)
    Drf = controls(Rrf, ix, S)
    m = D[KEYS + ["y", "err_plain", "err_same_all"]].merge(
        Drf[KEYS + ["err_plain", "err_same_all"]].rename(columns={"err_plain": "rf_plain", "err_same_all": "rf_same_all"}),
        on=KEYS)
    a = new[KEYS + ["y", "pred"]].merge(Rrf[~Rrf.seen][KEYS + ["pred"]].rename(columns={"pred": "rf"}), on=KEYS)
    a["err_tr"], a["err_rf"] = (a.pred - a.y).abs(), (a.rf - a.y).abs()
    res["transformer_vs_forest"] = {
        "all_new_values": {"values": len(a), "papers": int(a.paper.nunique()), "transformer": med(a.err_tr),
                           "forest": med(a.err_rf), "transformer_minus_forest_ci95": boot_err(a, "err_tr", "err_rf")},
        "values_with_3plus_anchors": {"values": len(m), "transformer_plain": med(m.err_plain),
                                      "forest_plain": med(m.rf_plain),
                                      "transformer_same_all": med(m.err_same_all),
                                      "forest_same_all": med(m.rf_same_all),
                                      "plain_transformer_minus_forest_ci95": boot_err(m, "err_plain", "rf_plain"),
                                      "same_all_transformer_minus_forest_ci95": boot_err(m, "err_same_all", "rf_same_all")}}
    res["forest_refs_only"] = refs_only(Rrf)
    print(json.dumps(res, indent=1, default=str))
    OUT.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
