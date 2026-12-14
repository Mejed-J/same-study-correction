"""
Temporal validation of the hidden-study design (Reviewer 2, comment 13).

Every study is placed by the year of its source reference.  The structure model is trained only on
studies published up to 2008 and tested on studies published after it: no test study can have been
seen, and none of its measurements could inform the training set through any route.  The training set
(studies with a year <= 2008) has 336 studies, the size of one random fold's training set (about 334
of the 418 year-known studies), so the comparison isolates the temporal restriction.

On the test studies the script repeats the whole correction: the fixed correction from the study's
other measured polymers, the learned module refitted on inner folds of the training studies only, and
the one measured gas of the same film against the two structure-free rules fitted on training
studies.  The same studies are also scored from the stored random-split run, so the two numbers differ
only in how the model was trained.

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/temporal_validation.py
Out:  results/temporal_validation_v5.json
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
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = ROOT
OUT = RESULTS
sys.path.insert(0, str(ROOT))
os.environ["PAPER_TEST_DATA"] = "v5"
from paper_anchor_control import MIN_ANCHORS  # noqa: E402
from paper_test_analyze import episodes, fit, pad  # noqa: E402
from paper_test_analyze import correction as corr_fn  # noqa: E402
from paper_anchor_control import similarity  # noqa: E402
from paper_anchor_test import fingerprints  # noqa: E402
from study_table import DATA, GAS, INNER, NO_PAPER, labels, usable  # noqa: E402

Y0 = 2008
SEEDS = (1, 2, 3)
LAMBDA = 1.0
N_BOOT = 5000
rng = np.random.default_rng(11)


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


def boot(m: pd.DataFrame, a: str, b: str) -> list[float]:
    # one seed per pair of columns, so an interval does not change when another interval is added
    r = np.random.default_rng(11 + zlib.crc32(f"{a}|{b}".encode()) % 100000)
    d = (m[a] - m[b]).to_numpy()
    papers = m.paper.to_numpy()
    pp = pd.unique(papers)
    idx = {p: np.flatnonzero(papers == p) for p in pp}
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([idx[p] for p in r.choice(pp, len(pp), replace=True)])
        out[i] = np.median(d[pick])
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def years() -> pd.Series:
    v = pd.read_parquet(DATA / "property_measurements_v5.parquet", columns=["paper_id_resolved", "reference_year"])
    return v.groupby("paper_id_resolved").reference_year.first()


def main() -> None:
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vals, meta = usable()
    # same group filter as paper_test_analyze.main: every group needs a fingerprint and an embedding
    fps = fingerprints(meta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    emb = np.load(RUNS / "paper_test_v5" / "embeddings.npz")
    zix = {g: i for i, g in enumerate(emb["ids"].astype(str))}
    Zn = emb["Z"] / np.linalg.norm(emb["Z"], axis=1, keepdims=True)
    vals = vals[vals.group.isin(set(ix) & set(zix)) | (vals.paper == NO_PAPER)]
    year = years()
    papers = [p for p in vals.paper.unique() if p != NO_PAPER]
    train = {p for p in papers if pd.notna(year.get(p)) and year[p] <= Y0}
    test = {p for p in papers if pd.notna(year.get(p)) and year[p] > Y0}
    tr = labels(vals, meta, train)
    te_groups = sorted(set(vals.loc[vals.paper.isin(test), "group"]))
    te = meta.loc[te_groups]
    print(f"{device}: train {len(train)} studies / {len(tr)} groups; test {len(test)} studies / {len(te)} groups", flush=True)

    # inner folds of the training studies only, so theta never sees a test study
    tags = sorted(train)
    perm = np.random.default_rng(SEEDS[0] + 1).permutation(len(tags))
    inner = {tags[i]: int(j % INNER) for j, i in enumerate(perm)}

    cache_P, cache_Pi = OUT / "temporal_preds_v5.csv", OUT / "temporal_inner_preds_v5.csv"
    if cache_P.exists() and cache_Pi.exists():
        P, Pi = pd.read_csv(cache_P), pd.read_csv(cache_Pi)
        print("  predictions loaded from cache", flush=True)
    else:
        from model.tokenizer import PolymerTokenizer
        from study_table import EPOCHS, PRE, train_predict
        tk = PolymerTokenizer.load(PRE / "tokenizer.json")
        ck = torch.load(PRE / "ckpt.pt", map_location="cpu")
        preds, inner_preds = [], []
        for seed in SEEDS:
            P, _ = train_predict(tk, ck, tr, te, seed, device, EPOCHS)
            long = P.stack().rename("pred").reset_index()
            long["seed"] = seed
            preds.append(long)
            for j in range(INNER):
                trp = {p for p, f in inner.items() if f != j}
                tep = {p for p, f in inner.items() if f == j}
                Q, _ = train_predict(tk, ck, labels(vals, meta, trp),
                                     meta.loc[sorted(set(vals.loc[vals.paper.isin(tep), "group"]))], seed, device, EPOCHS)
                q = Q.stack().rename("pred").reset_index()
                q["seed"], q["fold"] = seed, j
                inner_preds.append(q)
            print(f"  seed {seed} done", flush=True)
        P = pd.concat(preds, ignore_index=True).groupby(["group", "gas"]).pred.mean().reset_index()
        Pi = pd.concat(inner_preds, ignore_index=True).groupby(["fold", "group", "gas"]).pred.mean().reset_index()
        P.to_csv(cache_P, index=False)
        Pi.to_csv(cache_Pi, index=False)

    # residual tables in the layout paper_test_analyze.episodes expects; "seen" is per model, so the
    # inner tables are flagged against the groups each inner fold trained on, not all training groups
    V = vals[vals.paper.isin(test)].merge(P, on=["group", "gas"], how="inner")
    seen = set(tr.index)
    Rf = V.copy()
    Rf["seen"] = Rf.group.isin(seen)
    Rf["resid"] = Rf.y - Rf.pred
    Vi = vals[vals.paper.isin(set(inner))].copy()
    Vi["fold"] = Vi.paper.map(inner)
    Ri = Vi.merge(Pi, on=["fold", "group", "gas"], how="inner")
    seen_j = {j: set(labels(vals, meta, {p for p, f in inner.items() if f != j}).index) for j in range(INNER)}
    Ri["seen"] = [g in seen_j[f] for g, f in zip(Ri.group, Ri.fold)]
    Ri["resid"] = Ri.y - Ri.pred

    # fixed and plain on new groups with >= MIN_ANCHORS other measured groups
    rows = []
    for paper, Pp in Rf.groupby("paper"):
        g = Pp.groupby("group")
        rbar, iseen = g.resid.mean(), g.seen.first()
        for r in Pp[~Pp.seen].itertuples(index=False):
            o = rbar.drop(r.group)
            if len(o) < MIN_ANCHORS:
                continue
            rows.append({"paper": paper, "group": r.group, "gas": r.gas,
                         "err_plain": abs(r.pred - r.y), "err_fixed": abs(r.pred + o.sum() / (len(o) + LAMBDA) - r.y)})
    D = pd.DataFrame(rows)

    # learned module: theta fitted on inner-fold episodes of training studies, applied to the test
    Etr = episodes(Ri, ix, S, Zn, zix)
    Ttr, st = pad(Etr)
    theta = fit(Ttr)
    Ete = episodes(Rf, ix, S, Zn, zix)
    Tte, _ = pad(Ete, st)
    with torch.no_grad():
        c = corr_fn(theta, Tte).numpy()
    L = pd.DataFrame([{"paper": e["paper"], "group": e["group"], "gas": e["gas"], "learned": e["pred"] + float(cc)}
                      for e, cc in zip(Ete, c)])
    D = D.merge(L, on=["paper", "group", "gas"], how="inner")
    D = D.merge(Rf[["paper", "group", "gas", "pred", "y"]], on=["paper", "group", "gas"], how="inner")
    D["err_plain"] = (D.pred - D.y).abs()
    D["err_learned"] = (D.learned - D.y).abs()

    # one measured gas, and the two structure-free rules fitted on the training studies
    Ltr = labels(vals, meta, train)[GAS]
    rule = {}
    for g0 in GAS:
        for g in GAS:
            if g == g0:
                continue
            ok = Ltr[g0].notna() & Ltr[g].notna()
            b, a = np.polyfit(Ltr.loc[ok, g0], Ltr.loc[ok, g], 1)
            rule[(g0, g)] = (float((Ltr.loc[ok, g] - Ltr.loc[ok, g0]).mean()), a, b)
    og = []
    for (paper, grp), d in Rf[~Rf.seen].groupby(["paper", "group"]):
        y, p = dict(zip(d.gas, d.y)), dict(zip(d.gas, d.pred))
        if len(y) < 2:
            continue
        for g0 in y:
            for g in y:
                if g == g0:
                    continue
                ratio, a, b = rule[(g0, g)]
                og.append({"paper": paper, "group": grp, "known_gas": g0, "gas": g,
                           "model_alone": abs(p[g] - y[g]), "model_plus_gas": abs(p[g] + y[g0] - p[g0] - y[g]),
                           "ratio_rule": abs(y[g0] + ratio - y[g]),
                           "line_rule": abs(a + b * y[g0] - y[g])})
    O = pd.DataFrame(og)

    # the random-split run on exactly the same studies
    R = pd.read_csv(OUT / "rows_six_models_split_averaged.csv").rename(
        columns={"transformer:plain": "plain", "transformer:same_all": "fixed", "transformer:learned": "learned"})
    Rp = R[R.paper.isin(test)]
    OR = pd.concat([pd.read_csv(RUNS / f"paper_test_v5{t}" / "one_gas_rows.csv")
                    for t in ("", "_split1", "_split2")], ignore_index=True)
    OR = OR[OR.paper.isin(test)].groupby(["paper", "group", "known_gas", "gas"], as_index=False)[
        ["model_alone", "model_plus_gas", "line_rule", "ratio_rule"]].mean()

    # the like-for-like sample: values scored in the random design as well
    K = ["paper", "group", "gas"]
    Rr = Rp[K + ["plain", "fixed", "learned"]].rename(columns={"plain": "r_plain", "fixed": "r_fixed",
                                                               "learned": "r_learned"})
    Dm = D.merge(Rr, on=K, how="inner")
    # one gas on the pairs both designs score
    OK = ["paper", "group", "known_gas", "gas"]
    Oc = O.merge(OR[OK], on=OK, how="inner")
    ORc = OR.merge(O[OK], on=OK, how="inner")
    out = {
        "cut_year": Y0, "seeds": list(SEEDS),
        "train": {"studies": len(train), "groups": int(len(tr)), "values": int((vals.paper.isin(train)).sum())},
        "test": {"studies": len(test), "groups": int(len(te)), "values": int(len(Rf)),
                 "papers_with_fixed_correction": int(D.paper.nunique())},
        "temporal": {"values": int(len(D)), "studies": int(D.paper.nunique()),
                     "plain": med(D.err_plain), "fixed": med(D.err_fixed), "learned": med(D.err_learned),
                     "learned_minus_plain_ci95": boot(D, "err_learned", "err_plain"),
                     "fixed_minus_plain_ci95": boot(D, "err_fixed", "err_plain")},
        "temporal_same_values": {"values": int(len(Dm)), "studies": int(Dm.paper.nunique()),
                                 "plain": med(Dm.err_plain), "fixed": med(Dm.err_fixed), "learned": med(Dm.err_learned),
                                 "learned_minus_plain_ci95": boot(Dm, "err_learned", "err_plain"),
                                 "fixed_minus_plain_ci95": boot(Dm, "err_fixed", "err_plain"),
                                 "learned_minus_fixed_ci95": boot(Dm, "err_learned", "err_fixed")},
        "random_same_studies": {"values": int(len(Dm)), "studies": int(Dm.paper.nunique()),
                                "plain": med(Dm.r_plain), "fixed": med(Dm.r_fixed), "learned": med(Dm.r_learned),
                                "learned_minus_plain_ci95": boot(Dm, "r_learned", "r_plain"),
                                "fixed_minus_plain_ci95": boot(Dm, "r_fixed", "r_plain"),
                                "learned_minus_fixed_ci95": boot(Dm, "r_learned", "r_fixed")},
        "temporal_minus_random": {"plain_ci95": boot(Dm, "err_plain", "r_plain"),
                                  "fixed_ci95": boot(Dm, "err_fixed", "r_fixed"),
                                  "learned_ci95": boot(Dm, "err_learned", "r_learned")},
        "one_gas": {"temporal": {"pairs": int(len(O)), "polymers": int(O.groupby(["paper", "group"]).ngroups),
                                 "studies": int(O.paper.nunique()),
                                 **{c: med(O[c]) for c in ("model_alone", "model_plus_gas", "line_rule", "ratio_rule")},
                                 "model_plus_gas_minus_line_ci95": boot(O, "model_plus_gas", "line_rule"),
                                 "model_plus_gas_minus_alone_ci95": boot(O, "model_plus_gas", "model_alone")},
                    "random_same_studies": {"pairs": int(len(OR)),
                                            **{c: med(OR[c]) for c in ("model_alone", "model_plus_gas", "line_rule", "ratio_rule")}},
                    "common": {"pairs": int(len(Oc)),
                               "temporal": {"model_alone": med(Oc.model_alone), "model_plus_gas": med(Oc.model_plus_gas),
                                            "line_rule": med(Oc.line_rule),
                                            "model_plus_gas_minus_line_ci95": boot(Oc, "model_plus_gas", "line_rule"),
                                            "model_plus_gas_minus_alone_ci95": boot(Oc, "model_plus_gas", "model_alone")},
                               "random": {"model_alone": med(ORc.model_alone), "model_plus_gas": med(ORc.model_plus_gas),
                                          "line_rule": med(ORc.line_rule)}}},
    }
    assert out["random_same_studies"]["plain"] == med(Dm.r_plain), "random arm mismatch"
    # reference: what one random fold trains on, from the same corpus and the stored split
    from study_table import OUTER, folds  # noqa: PLC0415
    v0, _ = usable()
    o0, _ = folds(v0)
    fv = [int((v0.paper.map(o0) != k).sum()) for k in range(OUTER)]
    out["random_fold_reference"] = {"studies": int(v0[v0.paper.map(o0) != 0].paper.nunique()),
                                    "values_min": min(fv), "values_mean": int(np.mean(fv)), "values_max": max(fv),
                                    "includes_unresolved": int((v0.paper == NO_PAPER).sum())}
    # every run also receives the values that could not be traced to a study; count them on both sides
    out["train"]["values_unresolved"] = int((vals.paper == NO_PAPER).sum())
    out["train"]["values_total"] = out["train"]["values"] + out["train"]["values_unresolved"]
    assert out["random_fold_reference"]["studies"] == 357 and out["random_fold_reference"]["values_mean"] == 4652
    assert (out["train"]["values_unresolved"], out["train"]["values_total"]) == (1913, 4567)
    assert out["train"]["studies"] == 361 and out["train"]["values"] == 2654
    (OUT / "temporal_validation_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
