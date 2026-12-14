"""
Number ledger for the prediction paper (CPU, ~2 min).  Every number quoted in the manuscript or
the SI comes from this file's output, data/ledger.json (key -> value, source).  Nothing here
trains or refits a model: it reads the saved results of the experiments and, where a figure needs
row-level values, re-derives medians from the saved per-value errors and ASSERTS that they equal
the saved summaries (so a figure can never show a number that differs from the analysis).

Sources (all v5 table, hidden-study design, 3 study splits, split-averaged unless stated):
  baseline_comparison_v5.json      six structure models: plain / fixed / learned / matched
  runs/baselines_v5*/rows_all_models.csv   per-value errors of the same (re-averaged here)
  incontext_model_v5.json          R2, RMSE, within-2x; in-context model; TabPFN
  framework_no_embedding_v5.json   learned module without the embedding clue
  pairwise_results_v5.json         pairwise-difference model
  study_train_combined_v5.json     study-aware training (median / rows / study)
  side_checks_combined_v5.json     one measured gas; uncertainty
  series_vs_lab_v5.json            equal-similarity pair test (split 20261021 only)
  leakage_audit_v5*.json           leakage checks (per split)
  yang2022_reproduction.json       Yang et al. 2022 on their own split
  runs/paper_test_v5*/hidden_study_rows.csv  anchor-count curve (Transformer)
  bridge/results.json, bridge/runs/secondary/*.json, bridge/runs/rows_split_averaged.csv   R5 backbones
  results/noise_v5.json            between-study disagreement (noise_v5.py)
  corpus/data/property_measurements_v5.parquet   data funnel

Run:  cd same-study-correction && nice -n 15 .venv/bin/python scripts/collect_numbers.py
Out:  results/ledger.json, results/rows_six_models_split_averaged.csv,
      results/anchor_curve.csv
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
BR = ROOT / "bridge"
OUT = RESULTS
sys.path.insert(0, str(LIB))
os.environ["PAPER_TEST_DATA"] = "v5"
from baseline_analyze import SPLITS, split_average  # noqa: E402
from study_table import GAS, NO_PAPER, usable  # noqa: E402

KEYS = ["paper", "group", "gas"]
MODELS = ("transformer", "transformer_study", "rf_ours", "yang_rf", "yang_dnn", "yang_dnn_noimpute")
L: dict[str, dict] = {}


def J(p) -> dict:
    return json.loads(Path(p).read_text())


def put(key: str, value, source: str) -> None:
    assert key not in L, f"duplicate ledger key {key}"
    L[key] = {"value": value, "source": source}


def med(x) -> float:
    return round(float(np.median(np.asarray(x, float))), 3)


# ----------------------------------------------------------------------------- data funnel
def data_funnel() -> None:
    src = "property_measurements_v5.parquet"
    v = pd.read_parquet(ROOT / src)
    put("rows_raw", len(v), src)
    put("rows_raw_by_source", v.source_dataset.value_counts().to_dict(), src)
    m1 = v.confidence == "as_published"
    m2 = m1 & v.rereport_of_row.isna()
    m3 = m2 & ~v.value_conflict
    m4 = m3 & ~v.blindset_twin
    m5 = m4 & v.gas.isin(GAS)
    m6 = m5 & v.exclude_reason.isna()
    put("funnel", {"raw": len(v), "as_published": int(m1.sum()), "not_rereport": int(m2.sum()),
                   "no_conflict": int(m3.sum()), "not_blind_twin": int(m4.sum()), "six_gases": int(m5.sum()),
                   "not_excluded": int(m6.sum())}, src)
    put("removed", {"not_as_published": int((~m1).sum()), "rereports": int((m1 & ~m2).sum()),
                    "conflicts": int((m2 & ~m3).sum()), "blind_twins": int((m3 & ~m4).sum()),
                    "paper_check_exclusions": int((m5 & ~m6).sum())}, src)
    e = v[m5].exclude_reason.dropna()
    cats = {"polyverse_copy_of_other_polymer": int(e.str.startswith("polyVERSE value equal").sum()),
            "extrapolated_below_Tm": int(e.str.startswith("amorphous value extrapolated").sum()),
            "indirect_method": int(e.str.startswith("indirect method").sum()),
            "name_structure_mismatch": int(e.str.startswith("name and structure").sum()),
            "barex": int(e.str.startswith("value is Barex").sum())}
    assert sum(cats.values()) == len(e)
    put("exclusions_by_reason", cats, src)
    put("rows_kept_by_source", v[m6].source_dataset.value_counts().to_dict(), src)
    corr = pd.read_csv(ROOT / "v5_corrections_log.csv")
    put("v5_corrections", int(len(corr)), "corpus/data/v5_corrections_log.csv (field-level changes)")
    s = corr[corr.field == "psmiles_typed"]
    put("v5_corrections_detail", {"field_changes": int(len(corr)), "structures_corrected": int(s.new.nunique()),
                                  "rows_with_structure_fix": int(s.row_id.nunique()),
                                  "rows_with_name_fix": int((corr.field == "polymer_name").sum())},
        "corpus/data/v5_corrections_log.csv")
    vals, meta = usable("v5")
    st = vals[vals.paper != NO_PAPER]
    n = st.groupby("paper").group.nunique()
    put("values", int(len(vals)), "paper_test_transformer.usable('v5')")
    put("polymers", int(vals.group.nunique()), "usable")
    put("studies", int(st.paper.nunique()), "usable")
    put("values_without_study", int((vals.paper == NO_PAPER).sum()), "usable")
    put("studies_2plus_polymers", int((n >= 2).sum()), "usable")
    put("studies_4plus_polymers", int((n >= 4).sum()), "usable")
    put("topology", meta.topology.value_counts().to_dict(), "usable")
    put("values_by_gas", vals.gas.value_counts().to_dict(), "usable")


# ----------------------------------------------------------------------------- recorded conditions
def conditions() -> None:
    src = "property_measurements_v5.parquet"
    v = pd.read_parquet(ROOT / src)
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict
            & ~v.blindset_twin & v.gas.isin(GAS) & v.exclude_reason.isna())
    r = v[keep]
    val = (r.groupby(["paper_id_resolved", "polymer_group", "gas"])
           .agg(temperature=("temperature_C", "median"), pressure=("pressure_token", "first")).reset_index())
    t = val.temperature.dropna()
    put("conditions_temperature", {
        "values": int(len(val)), "values_with_temperature": int(len(t)), "range_C": [20, 40],
        "share_in_range_of_recorded": round(float(((t >= 20) & (t <= 40)).mean()), 4),
        "median_C": round(float(t.median()), 1)},
        src + " (one value = median of a study's rows for one polymer and gas)")
    has_p = ~val.pressure.fillna("P:unknown").str.startswith("P:unknown")
    put("conditions_pressure", {"values_with_pressure": int(has_p.sum()),
                                "share_with_pressure": round(float(has_p.mean()), 4)}, src)


# ----------------------------------------------------------------------------- noise
def noise() -> None:
    src = "results/noise_v5.json"
    d = J(ROOT / src)
    a = d["A_anatomy"]
    put("noise_pairs", a["study_pairs"], src)
    put("noise_polymers", a["polymers"], src)
    put("noise_studies", a["studies"], src)
    w2 = a["with_2plus_common_gases"]
    put("noise_share_common", w2["share_one_common_shift"], src)
    put("noise_share_common_ci", w2["share_one_common_shift_ci95"], src)
    put("noise_share_expected", w2["share_expected_if_gases_independent"], src)
    w3 = a["with_3plus_common_gases"]
    put("noise_share_common_3gas", {"pairs": w3["study_pairs"], "share": w3["share_one_common_shift"],
                                    "ci": w3["share_one_common_shift_ci95"],
                                    "expected": w3["share_expected_if_gases_independent"]}, src)
    p = a["permeability"]
    for k in ("values_compared", "median_disagreement", "median_disagreement_ci95", "factor", "floor_single_measurement",
              "median_abs_common_shift", "median_gas_specific_part", "share_pairs_over_0.5_log"):
        put(f"noise_{k}", p[k], src)
    put("noise_same_temperature", p["same_temperature_only"], src)
    put("noise_by_gas", p["by_gas"], src)
    s = a["selectivity"]
    put("noise_selectivity", {k: s[k] for k in ("pairs", "median_disagreement", "median_disagreement_ci95",
                                                "floor_single_measurement", "same_temperature_only")}, src)
    put("noise_selectivity_by_pair", s["by_gas_pair"], src)
    put("noise_per_pair_share", a["per_pair_share"], src)
    put("noise_pooled_share_without_large_shifts", a["pooled_share_without_large_shifts"], src)
    put("noise_pairs_over_2_log", a["pairs_with_abs_shift_over_2_log"], src)
    put("noise_pairs_integer_shift", a["pairs_with_shift_within_0.05_of_an_integer_ge_1"], src)
    R = pd.read_csv(OUT / "noise_v5_pairs.csv")
    f = R["shift"].abs()
    big = f > 0.95                       # pairs whose shift could lie within 0.05 of a whole number of decades
    put("noise_integer_shift_chance", {"pairs_abs_shift_over_0.95": int(big.sum()),
                                       "expected_if_fractional_part_uniform": round(float(0.1 * big.sum()), 1),
                                       "observed": int((((f - f.round()).abs() < 0.05) & big).sum())},
        "data/noise_v5_pairs.csv (fraction within 0.05 of an integer = 0.1 under a uniform fractional part)")
    put("noise_difference_floor", d["B_difference_floor"], src)
    put("noise_methanol", {k: v for k, v in d["C_processing"]["methanol_treated_minus_untreated"].items()}, src)
    put("noise_ageing", {k: v for k, v in d["C_processing"]["aged_minus_fresh"].items()}, src)


# ----------------------------------------------------------------------------- six models
def six_models() -> pd.DataFrame:
    src = "baseline_comparison_v5.json"
    b = J(OPP / "baseline_comparison_v5.json")
    sa = b["split_averaged"]
    put("test_values", sa["values"], src)
    put("test_studies", sa["studies"], src)
    put("test_values_per_split", {s: b["per_split"][s]["values"] for s in b["per_split"]}, src)
    put("six_median_error", sa["median_error"], src)
    put("six_framework_gain", sa["framework_gain"], src)
    put("six_vs_transformer", sa["vs_transformer"], src)
    put("six_per_split_median_error", {s: b["per_split"][s]["median_error"] for s in b["per_split"]}, src)
    put("six_per_split_learned_minus_plain_ci", {s: {m: b["per_split"][s]["framework_gain"][m]["learned_minus_plain_ci95"]
                                                     for m in MODELS} for s in b["per_split"]}, src)
    put("six_per_split_fixed_minus_plain_ci", {s: {m: b["per_split"][s]["framework_gain"][m]["same_all_minus_plain_ci95"]
                                                   for m in MODELS} for s in b["per_split"]}, src)
    put("all_new_values_structure_only", b["all_new_values_structure_only"], src)
    put("blindset_six", b["blindset"], src)
    # re-derive the split-averaged medians from the saved per-value errors (figure source) and check
    parts = [pd.read_csv(OPP / "runs" / f"baselines{t}" / "rows_all_models.csv") for t in SPLITS.values()]
    A = split_average(parts, KEYS)
    for m in MODELS:
        for c in ("plain", "same_all", "learned", "matched_all"):
            assert med(A[f"{m}:{c}"]) == sa["median_error"][m][c], (m, c, med(A[f"{m}:{c}"]), sa["median_error"][m][c])
    assert len(A) == sa["values"]
    A.to_csv(OUT / "rows_six_models_split_averaged.csv", index=False)
    pm = J(OPP / "incontext_model_v5.json")["point_metrics_mean_over_splits"]
    put("six_point_metrics", {m: {r: pm[m][r] for r in ("plain", "same_all", "learned")} for m in MODELS},
        "incontext_model_v5.json point_metrics_mean_over_splits")
    # share of values within a factor of 2 (|err| < log10 2), recomputed from rows (point metrics are per split)
    put("six_share_within_2x_split_averaged_rows",
        {m: {c: round(float((A[f"{m}:{c}"] < np.log10(2)).mean()), 3) for c in ("plain", "learned")} for m in MODELS},
        "data/rows_six_models_split_averaged.csv")
    ne = J(OPP / "framework_no_embedding_v5.json")["split_averaged"]["models"]
    put("six_no_embedding", ne, "framework_no_embedding_v5.json")
    put("six_relative_reduction_learned_vs_plain",
        {m: round(1 - sa["median_error"][m]["learned"] / sa["median_error"][m]["plain"], 4) for m in MODELS}, src)
    put("six_reduction_learned_vs_plain_abs",
        {m: round(sa["median_error"][m]["plain"] - sa["median_error"][m]["learned"], 3) for m in MODELS}, src)
    fl = J(OUT / "noise_v5.json")["A_anatomy"]["permeability"]["floor_single_measurement"]
    put("plain_error_over_floor", {"min": round(min(sa["median_error"][m]["plain"] for m in MODELS) / fl, 2),
                                   "max": round(max(sa["median_error"][m]["plain"] for m in MODELS) / fl, 2), "floor": fl},
        src + " / noise_v5.json floor")
    put("six_factor", {m: {c: round(10 ** sa["median_error"][m][c], 2) for c in ("plain", "same_all", "learned")}
                       for m in MODELS}, src)
    # learned - fixed (not in the saved analyses): same paired bootstrap over studies, 5,000 draws
    rng = np.random.default_rng(20261108)
    pa = A.paper.to_numpy(dtype=object)
    up = pd.unique(pa)
    idx = [np.flatnonzero(pa == p) for p in up]
    picks = [np.concatenate([idx[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(5000)]
    lf = {}
    for m in MODELS:
        a_, b_ = A[f"{m}:learned"].to_numpy(), A[f"{m}:same_all"].to_numpy()
        d = [np.median(a_[k]) - np.median(b_[k]) for k in picks]
        lf[m] = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
    put("six_learned_minus_fixed_ci", lf, "data/rows_six_models_split_averaged.csv, paired bootstrap over studies")
    nsig = {"learned": sum(b["per_split"][s]["framework_gain"][m]["learned_minus_plain_ci95"][1] < 0
                           for s in b["per_split"] for m in MODELS),
            "fixed": sum(b["per_split"][s]["framework_gain"][m]["same_all_minus_plain_ci95"][1] < 0
                         for s in b["per_split"] for m in MODELS),
            "cells": len(b["per_split"]) * len(MODELS)}
    put("six_per_split_significant_counts", nsig, src)
    return A


# ----------------------------------------------------------------------------- anchor curve
def anchor_curve() -> None:
    parts = [pd.read_csv(OPP / "runs" / f"paper_test{t}" / "hidden_study_rows.csv") for t in SPLITS.values()]
    cols = [c for c in parts[0].columns if c.startswith("err_")] + ["n_anchors", "max_anchor_sim"]
    A = split_average([p[KEYS + cols] for p in parts], KEYS)
    b = J(OPP / "baseline_comparison_v5.json")["split_averaged"]["median_error"]["transformer"]
    assert len(A) == 871 and med(A.err_plain) == b["plain"] and med(A.err_same_all) == b["same_all"] \
        and med(A.err_learned) == b["learned"] and med(A.err_matched_all) == b["matched_all"]
    curve = {"same": [med(A.err_plain)] + [med(A[f"err_same_k{k}"]) for k in (1, 2, 3)] + [med(A.err_same_all)],
             "matched": [med(A.err_plain)] + [med(A[f"err_matched_k{k}"]) for k in (1, 2, 3)] + [med(A.err_matched_all)],
             "neighbours": [med(A.err_plain)] + [med(A[f"err_neighbours_k{k}"]) for k in (1, 2, 3)] + [med(A.err_neighbours_all)],
             "learned": med(A.err_learned)}
    put("anchor_curve_transformer", curve, "runs/paper_test_v5*/hidden_study_rows.csv (split-averaged)")
    n = pd.concat([p[["paper", "group", "gas", "n_anchors"]] for p in parts]).drop_duplicates(KEYS)
    put("anchors_per_value", {"median": float(A.n_anchors.median()), "min": float(A.n_anchors.min()),
                              "max": float(A.n_anchors.max())}, "hidden_study_rows.csv")
    A.to_csv(OUT / "anchor_curve_rows.csv", index=False)
    t = J(OPP / "paper_test_results_v5.json")
    put("learned_theta_split20261021", {k: v["theta"] for k, v in t["learned_module"]["per_outer_fold"].items()},
        "paper_test_results_v5.json")
    th = []
    for f in ("paper_test_results_v5.json", "paper_test_results_v5_split1.json", "paper_test_results_v5_split2.json"):
        th += [list(v["theta"].values()) for v in J(OPP / f)["learned_module"]["per_outer_fold"].values()]
    th = np.array(th)
    names = ["b", "a_s", "a_c", "a_seen", "beta"]
    put("learned_theta_15_folds", {n: {"min": round(float(th[:, i].min()), 2), "max": round(float(th[:, i].max()), 2),
                                       "median": round(float(np.median(th[:, i])), 2),
                                       "n_positive": int((th[:, i] > 0).sum()), "n": int(len(th))}
                                   for i, n in enumerate(names)},
        "paper_test_results_v5{,_split1,_split2}.json (Transformer, 3 splits x 5 outer folds)")


# ----------------------------------------------------------------------------- pair test
def pair_test() -> None:
    src = "series_vs_lab_v5.json (split 20261021, Transformer)"
    s = J(OPP / "series_vs_lab_v5.json")
    put("pair_test_all_anchors", s["all_anchors"], src)
    put("pair_test_new_anchors", s["new_anchors_only"], src)
    per = {}
    for sp in ("20261021", "1", "2"):
        d = J(OUT / f"pair_test_v5_split{sp}.json")
        per[sp] = {k: {b: {x: v.get(x) for x in ("same_study_pairs", "other_study_pairs", "slope_same", "slope_other",
                                                   "slope_same_minus_other_ci95")}
                       for b, v in d[k]["by_similarity"].items()} for k in ("all_anchors", "new_anchors_only")}
    assert per["20261021"]["all_anchors"]["0.0-0.3"]["slope_same"] == s["all_anchors"]["by_similarity"]["0.0-0.3"]["slope_same"]
    put("pair_test_by_split", per, "results/pair_test_v5_split*.json (pair_test_splits.py)")


# ----------------------------------------------------------------------------- correction models
def correction_models() -> None:
    src = "incontext_model_v5.json"
    ic = J(OPP / "incontext_model_v5.json")
    put("incontext_split_averaged", ic["split_averaged"]["models"], src)
    put("incontext_context_curve", ic["context_curve"], src)
    put("incontext_intervals", ic["intervals_mean_over_splits"], src)
    put("incontext_point_metrics", ic["point_metrics_mean_over_splits"], src)
    chosen = {}
    for sp, fl in ic["chosen_configs"].items():
        for k, v in fl.items():
            chosen[v["chosen"]] = chosen.get(v["chosen"], 0) + 1
    put("incontext_chosen_configs", chosen, src)
    pw = J(OPP / "pairwise_results_v5.json")["split_averaged"]
    put("pairwise", pw, "pairwise_results_v5.json")
    st = J(OPP / "study_train_combined_v5.json")
    put("study_train", st, "study_train_combined_v5.json")


# ----------------------------------------------------------------------------- one gas, uncertainty
def side() -> None:
    src = "side_checks_combined_v5.json"
    s = J(OPP / "side_checks_combined_v5.json")
    put("one_gas", s["one_gas_split_averaged"], src)
    put("one_gas_per_split", s["one_gas_per_split"], src)
    put("uncertainty", s["uncertainty"], src)


# ----------------------------------------------------------------------------- audit, Yang
def audit() -> None:
    out = {}
    for t, name in (("", "20261021"), ("_split1", "1"), ("_split2", "2")):
        d = J(OPP / f"leakage_audit_v5{t}.json")
        out[name] = {k: d[k] for k in ("1a_table_rebuilt_equals_usable", "1b_folds", "3_headline_recomputed",
                                       "2a_new_polymers_with_an_equal_valued_training_polymer", "2b_anchors_duplicating_their_query",
                                       "2c_hidden_studies_listed_twice", "2d_pretraining_corpus", "4_negative_controls",
                                       "5_robustness", "6_learned_module_settings")}
        out[name]["prediction_files_problems"] = int(sum(v["seen_flag_mismatches"] + v["scored_new_but_in_training"]
                                                         + v["blind_rows_seen_or_in_v4"] for v in d["1c_prediction_files"].values()))
        out[name]["prediction_files"] = len(d["1c_prediction_files"])
    put("leakage_audit", out, "leakage_audit_v5{,_split1,_split2}.json")
    put("leakage_prediction_files_total", int(sum(v["prediction_files"] for v in out.values())),
        "sum over the three split audits")
    put("yang_reproduction", J(OPP / "yang2022_reproduction.json"), "yang2022_reproduction.json")


# ----------------------------------------------------------------------------- bridge (R5)
def bridge() -> None:
    r = J(BR / "results.json")
    sa = r["split_averaged"]
    put("bridge_median_error", sa["median_error"], "bridge/results.json")
    put("bridge_chosen", sa["chosen"], "bridge/results.json")
    put("bridge_primary", sa["primary"], "bridge/results.json")
    put("bridge_secondary", sa["secondary"], "bridge/results.json")
    put("bridge_blindset", r["blindset"], "bridge/results.json")
    ch = {}
    for sp, x in r["per_split"].items():
        for k, v in x["info"]["choices"].items():
            ch[v["chosen"]] = ch.get(v["chosen"], 0) + 1
    put("bridge_rep_chosen_counts", ch, "bridge/results.json per_split choices")
    put("bridge_holm", J(BR / "runs/secondary/holm.json"), "bridge/runs/secondary/holm.json")
    put("bridge_seen", J(BR / "runs/secondary/seen.json"), "bridge/runs/secondary/seen.json")
    put("bridge_select", J(BR / "runs/secondary/select.json"), "bridge/runs/secondary/select.json")
    put("bridge_seedsum", J(BR / "runs/secondary/seedsum.json"), "bridge/runs/secondary/seedsum.json")
    A = pd.read_csv(BR / "runs/rows_split_averaged.csv")
    assert len(A) == 871
    for m, e in sa["median_error"].items():
        for c, v in e.items():
            assert med(A[f"{m}:{c}"]) == v, (m, c)
    assert med(A["rep:chosen"]) == sa["chosen"]["rep:chosen"]
    B = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")
    m = A[KEYS + ["rf_ours:learned", "transformer:learned"]].merge(B[KEYS + ["rf_ours:learned", "transformer:learned"]], on=KEYS)
    assert len(m) == 871 and np.allclose(m["rf_ours:learned_x"], m["rf_ours:learned_y"], atol=1e-12)
    put("bridge_rows_match_six_model_rows", True, "check: bridge rows = baseline rows for rf_ours/transformer")


# ----------------------------------------------------------------------------- method constants
def constants() -> None:
    """Settings quoted in Methods.

    The pretraining and baseline runs are not part of this repository; their settings are recorded
    in results/method_constants.json, written from the run directories when the results were
    produced.  The analysis settings are read from the modules in lib/ at run time.
    """
    import rdkit
    import sklearn
    import torch

    import noise_v5 as nv
    import paper_anchor_control as pac
    import paper_test_analyze as pta
    import series_vs_lab as svl
    from study_table import INNER, OUTER

    for key, d in J(RESULTS / "method_constants.json").items():
        put(key, d["value"], d["source"])
    put("folds", {"outer": OUTER, "inner": INNER, "min_anchors": pac.MIN_ANCHORS, "lambda": pta.LAMBDA,
                  "n_boot": pac.N_BOOT, "k_draws": pac.DRAWS}, "lib/study_table.py, lib/paper_anchor_control.py")
    put("rf_recipe", {"trees": 300, "max_features": 0.33, "morgan_radius": 2, "bits": 2048},
        "lib/paper_test_analyze.py forest()")
    put("module_recipe", {"steps": 1500, "adam_lr": 0.03, "l2": 1e-3, "huber_delta": 1.0},
        "lib/paper_test_analyze.py fit()")
    put("pair_test_boot", svl.N_BOOT, "lib/series_vs_lab.py N_BOOT")
    put("pair_test_method", {"bins": svl.BINS, "n_boot": svl.N_BOOT, "min_same_pairs": 20},
        "lib/series_vs_lab.py BINS, N_BOOT, summary() (bins with < 20 same-study pairs not reported)")
    put("noise_method", {"n_boot": nv.N_BOOT, "min_common_gases": 2},
        "scripts/noise_v5.py N_BOOT; anatomy() (pairs need >= 2 common gases)")

    def mm(v: str) -> float:
        return float(".".join(v.split("+")[0].split(".")[:2]))
    put("software", {"python": mm(sys.version.split()[0]), "torch": mm(torch.__version__), "sklearn": mm(sklearn.__version__),
                     "rdkit": mm(rdkit.__version__), "numpy": mm(np.__version__), "pandas": mm(pd.__version__)},
        "versions used when the ledger is built")


# ----------------------------------------------------------------------------- test set, by source
def test_set() -> None:
    f = J(OUT / "test_set_facts.json")
    put("test_set_facts", f, "results/test_set_facts.json (test_set_facts.py)")
    ps = f["partner_similarity"]
    put("control_partner_gap", {"mean_gap_range": [min(v["mean_gap"] for v in ps.values()), max(v["mean_gap"] for v in ps.values())],
                                "share_gap_over_0.1_range": [min(v["share_gap_over_0.1"] for v in ps.values()),
                                                             max(v["share_gap_over_0.1"] for v in ps.values())],
                                "median_anchor_similarity": ps["20261021"]["median_anchor_similarity"]},
        "test_set_facts.json")
    A = pd.read_csv(OUT / "rows_six_models_split_averaged.csv")
    v5 = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v5.confidence == "as_published") & v5.rereport_of_row.isna() & ~v5.value_conflict & ~v5.blindset_twin
            & v5.gas.isin(GAS) & v5.exclude_reason.isna())
    src = v5[keep].groupby("paper_id_resolved").source_dataset.agg(lambda s: s.value_counts().index[0])   # majority source of the study's modelled rows
    A["source"] = A.paper.map(src)
    rng = np.random.default_rng(20261109)
    res = {}
    for s, D in A.groupby("source"):
        pa = D.paper.to_numpy(dtype=object)
        up = pd.unique(pa)
        idx = [np.flatnonzero(pa == p) for p in up]
        picks = [np.concatenate([idx[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(5000)]
        r = {"values": int(len(D)), "studies": int(len(up))}
        for m in MODELS:
            a_, b_ = D[f"{m}:learned"].to_numpy(), D[f"{m}:plain"].to_numpy()
            d = [np.median(a_[k]) - np.median(b_[k]) for k in picks]
            r[m] = {"plain": med(b_), "same_all": med(D[f"{m}:same_all"]), "learned": med(a_),
                    "learned_minus_plain_ci95": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]}
        res[s] = r
    put("by_source_split_averaged", res, "data/rows_six_models_split_averaged.csv + majority source of each study")
    lk = J(OPP / "leakage_audit_v5.json")["7_blindset_replication"]
    put("blindset_replication", lk, "leakage_audit_v5.json (7)")


# ----------------------------------------------------------------------------- figure inputs
def example_polymer() -> None:
    """Fig. 2a: the polymer with the most studies that report all six gases (rule fixed before looking at its values)."""
    vals, meta = usable("v5")
    v = vals[vals.paper != NO_PAPER]
    full = {}
    for grp, g in v.groupby("group"):
        w = g.pivot_table(index="paper", columns="gas", values="y")
        if set(GAS) <= set(w.columns):
            full[grp] = int(w[list(GAS)].notna().all(axis=1).sum())
    best = max(full.values())
    top = sorted(k for k, n in full.items() if n == best)
    assert len(top) == 1, f"rule does not pick one polymer: {top}"
    grp = top[0]
    w = v[v.group == grp].pivot_table(index="paper", columns="gas", values="y").reindex(columns=list(GAS))
    c = w[w.notna().all(axis=1)]
    d = c.sub(c.mean(axis=1), axis=0)
    c.to_csv(OUT / "example_polymer_values.csv")
    put("example_polymer", {"group": grp, "psmiles": meta.loc[grp, "psmiles_typed"], "name": "PIM-1",
                            "studies_total": int(len(w)), "studies_all_six_gases": int(len(c)),
                            "runner_up_studies_all_six": int(sorted(full.values())[-2]),
                            "spread_per_gas": {k: round(float(x), 3) for k, x in (c.max() - c.min()).items()},
                            "spread_min": round(float((c.max() - c.min()).min()), 2),
                            "spread_max": round(float((c.max() - c.min()).max()), 2),
                            "spread_max_factor": round(10 ** float((c.max() - c.min()).max()), 1),
                            "spread_after_study_mean_removed_max": round(float((d.max() - d.min()).max()), 2)},
        "usable('v5'); rule: most studies with all six gases; values in data/example_polymer_values.csv")


def parity() -> None:
    """Fig. 3b,c: measured vs predicted for the Transformer on study split 20261021 (signed predictions)."""
    tag = SPLITS["20261021"]
    H = pd.read_csv(OPP / "runs" / f"paper_test{tag}" / "hidden_study_rows.csv")[KEYS + ["y", "learned", "err_plain", "err_learned"]]
    R = pd.read_csv(OPP / "runs" / f"incontext{tag}" / "rows.csv")
    R = R[R.model == "transformer"][KEYS + ["y", "pred"]].rename(columns={"y": "y_ic"})
    B = pd.read_csv(OPP / "runs" / f"baselines{tag}" / "rows_all_models.csv")[KEYS + ["transformer:plain", "transformer:learned"]]
    m = H.merge(R, on=KEYS).merge(B, on=KEYS)
    assert len(m) == len(H) == len(R) == len(B), (len(m), len(H), len(R), len(B))
    assert np.allclose(m.y, m.y_ic, atol=1e-9)
    assert np.allclose((m.y - m.pred).abs(), m.err_plain, atol=1e-6), "plain prediction differs"
    assert np.allclose((m.y - m.learned).abs(), m.err_learned, atol=1e-6), "learned prediction differs"
    assert np.allclose(m.err_plain, m["transformer:plain"], atol=1e-6)
    assert np.allclose(m.err_learned, m["transformer:learned"], atol=1e-6)

    def r2(p):
        return float(1 - ((m.y - p) ** 2).sum() / ((m.y - m.y.mean()) ** 2).sum())
    pm = J(OPP / "incontext_model_v5.json")["point_metrics"]["20261021"]["transformer"]
    r_plain, r_learn = r2(m.pred), r2(m.learned)
    assert abs(r_plain - pm["plain"]["r2_all_gases"]) < 1e-9 and abs(r_learn - pm["learned"]["r2_all_gases"]) < 1e-9
    m[KEYS + ["y", "pred", "learned"]].rename(columns={"pred": "pred_plain", "learned": "pred_learned"}).to_csv(
        OUT / "parity_transformer_split20261021.csv", index=False)
    put("parity_transformer_split20261021", {"values": int(len(m)), "r2_plain": round(r_plain, 3), "r2_learned": round(r_learn, 3),
                                              "y_min": round(float(m.y.min()), 2), "y_max": round(float(m.y.max()), 2)},
        "runs/paper_test_v5/hidden_study_rows.csv + runs/incontext_v5/rows.csv; R2 asserted = incontext_model_v5.json")


def benchmark() -> None:
    """Comparison with established statistical treatments (scripts/benchmark_mixed.py, three splits combined)."""
    src = "results/benchmark_mixed_v5.json, benchmark_mixed_rf_ours.json (benchmark_mixed.py)"
    b = J(OPP / "baseline_comparison_v5.json")["split_averaged"]["median_error"]
    out = {}
    for tag, f, model in (("transformer", "benchmark_mixed_v5.json", "transformer"),
                          ("rf", "benchmark_mixed_rf_ours.json", "rf_ours")):
        d = J(OUT / f)
        A, K3 = d["main"]["all_anchors"], d["main"]["k3_all_anchors"]
        assert A["values"]["plain"] == L["test_values"]["value"] and A["studies"] == L["test_studies"]["value"]
        # the three arms that are also in the paper must reproduce the paper's split-averaged medians exactly
        me = A["median_error"]
        assert me["plain"] == b[model]["plain"] and me["fixed"] == b[model]["same_all"] \
            and me["learned"] == b[model]["learned"], (tag, me, b[model])
        out[tag] = {
            "median_error": me, "vs_fixed": A["ci95_vs_fixed"], "vs_plain": A["ci95_vs_plain"],
            "best_classical": A["best_classical"], "learned_minus_best_classical": A["learned_minus_best_classical"],
            "fixed_minus_plain": A["fixed_minus_plain"], "median_error_k3": K3["median_error"],
            "vs_fixed_k3": K3["ci95_vs_fixed"], "best_classical_k3": K3["best_classical"],
            "learned_minus_best_classical_k3": K3["learned_minus_best_classical"],
            "curve": {k: v["median_error"] for k, v in d["curve"].items()},
            "curve_n": {k: {"values": v["values"], "scored": v["scored"], "studies": v["studies"]}
                        for k, v in d["curve"].items()},
            "curve_common_n": {"values": d["curve_common"]["values"], "studies": d["curve_common"]["studies"]},
        }
        if tag == "transformer":
            out["curve_common"] = d["curve_common"]["by_k"]
    # every structure model on the same arms (Table S10)
    out["models"] = {}
    for model, f in (("transformer", "benchmark_mixed_v5.json"), ("transformer_study", "benchmark_mixed_transformer_study.json"),
                     ("rf_ours", "benchmark_mixed_rf_ours.json"), ("yang_rf", "benchmark_mixed_yang_rf.json"),
                     ("yang_dnn", "benchmark_mixed_yang_dnn.json"), ("yang_dnn_noimpute", "benchmark_mixed_yang_dnn_noimpute.json")):
        A = J(OUT / f)["main"]["all_anchors"]
        me = A["median_error"]
        assert A["values"]["plain"] == L["test_values"]["value"] and A["studies"] == L["test_studies"]["value"]
        assert me["plain"] == b[model]["plain"] and me["fixed"] == b[model]["same_all"] \
            and me["learned"] == b[model]["learned"], (model, me, b[model])
        out["models"][model] = {"median_error": me, "best_classical": A["best_classical"],
                                "learned_minus_best_classical": A["learned_minus_best_classical"]}
    lam = [v["lambda"] for sp in ("20261021", "1", "2") for v in
           J(OUT / "benchmark_mixed_v5.json")["variance_components"][sp].values()]
    ci1 = [x for sp in ("20261021", "1", "2") for x in J(OUT / "benchmark_mixed_v5.json")["bayes_fit"][sp].values()]
    out["lambda"] = {"min": round(min(lam), 2), "max": round(max(lam), 2), "median": round(float(np.median(lam)), 2),
                     "folds": len(lam), "ci_contains_1": sum(1 for x in ci1 if x["lambda_ci95"][0] <= 1 <= x["lambda_ci95"][1])}
    out["bayes_coverage"] = J(OUT / "benchmark_mixed_v5.json")["bayes_coverage"]
    out["identifiability"] = J(OUT / "benchmark_mixed_v5.json")["identifiability"]["mean_r2_embedding"], \
        J(OUT / "benchmark_mixed_v5.json")["identifiability"]["mean_r2_fingerprint"]
    put("benchmark", out, src)
    put("benchmark_method", {"gibbs_draws": 6000, "gibbs_burn": 1000, "bootstrap_draws": 5000,
                             "anchor_draws": 20}, "scripts/benchmark_mixed.py (constants)")


# ----------------------------------------------------------------------------- shift dependence (R2 C4)
def shift_dependence() -> None:
    src = "results/shift_dependence_v5.json (shift_dependence.py)"
    d = J(OUT / "shift_dependence_v5.json")
    n = J(OUT / "noise_v5.json")["A_anatomy"]["permeability"]
    assert d["study_pairs"] == L["noise_pairs"]["value"] == 703
    assert d["median_abs_shift"] == n["median_abs_common_shift"] and d["median_abs_specific"] == n["median_gas_specific_part"]
    put("shift_dependence", d, src)


# ----------------------------------------------------------------------------- error floor (R2 C5)
def floor_robustness() -> None:
    src = "results/floor_robustness_v5.json (floor_robustness.py)"
    d = J(OUT / "floor_robustness_v5.json")
    assert d["distribution"]["normal"]["implied_floor"] == 0.172 and d["correlation"]["rho=0.0"] == 0.172
    put("floor_robustness", d, src)


# ----------------------------------------------------------------------------- family and anchors (R2 C6)
def family_anchors() -> None:
    src = "results/family_anchors_v5.json (family_anchors.py)"
    d = J(OUT / "family_anchors_v5.json")
    sl = d["study_level"]
    assert sl["studies"] == L["test_studies"]["value"] == 75 and sl["values_improved"] + sl["values_not_improved"] == 871
    put("family_anchors", d, src)


# ----------------------------------------------------------------------------- component ablation (R2 C7)
def ablation() -> None:
    src = "results/ablation_v5.json (framework_ablation.py)"
    d = J(OUT / "ablation_v5.json")
    sa = d["split_averaged"]["models"]
    six = L["six_median_error"]["value"]
    for m, v in sa.items():
        assert v["full"] == six[m]["learned"] and v["fixed"] == six[m]["same_all"], (m, v["full"], v["fixed"])
    put("ablation", d, src)


# ----------------------------------------------------------------------------- what is recorded (R2 C9)
def recording() -> None:
    src = "corpus/data/property_measurements_v5.parquet (filters of usable)"
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    keep = ((v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict & ~v.blindset_twin
            & v.gas.isin(GAS) & v.exclude_reason.isna())
    r = v[keep].rename(columns={"paper_id_resolved": "paper", "polymer_group": "group"})
    g = r.groupby(KEYS)
    agg = pd.DataFrame({
        "temperature": g.temperature_C.count(),
        "pressure": g.pressure_token.apply(lambda s: int((s != "P:unknown").any())),
        "thickness": g.film_thickness_um.count(),
        "ageing": g.aging.count(),
        "post_treatment": g.post_treatment.count(),
        "thermal": g.thermal_treatment.count(),
        "mixed_gas": g.mixed_gas.apply(lambda s: int((s == True).any())),  # noqa: E712
        "method": g.measurement_method.apply(lambda s: int((s != "UNKNOWN").any())),
    }).reset_index()
    vals, _ = usable("v5")
    m = vals[KEYS].merge(agg, on=KEYS, how="left")
    out = {c: int((m[c] > 0).sum()) for c in agg.columns if c not in KEYS}
    out["values"] = int(len(m))
    t = r.dropna(subset=["temperature_C"]).groupby(KEYS).temperature_C.median()
    out["temperature_20_40_share"] = round(float(((t >= 20) & (t <= 40)).mean()), 3)
    out["temperature_values"] = int(len(t))
    put("recording", out, src)


# ----------------------------------------------------------------------------- per gas and gas pairs (R2 C10)
def gas_errors() -> None:
    src = "results/gas_errors_v5.json (gas_errors.py)"
    d = J(OUT / "gas_errors_v5.json")
    assert d["values"] == 871
    o = d["overall"]
    assert (o["pairs"], o["polymers"], o["studies"]) == (3756, 346, 147) and o["median"] == 0.114
    M = d["matrix"]
    tot = 0
    for g0, row in M.items():
        for g1, c in row.items():
            if g0 == g1 or c is None:
                continue
            tot += c["pairs"]
            opp = M[g1][g0]
            # the error is the difference of the two model residuals, so |error| is the same in both directions
            assert (opp["pairs"], opp["median"]) == (c["pairs"], c["median"]), (g0, g1)
    # each ordered (measured, predicted) row sits in exactly one cell; the two directions of a
    # polymer pair are separate rows whose |error| is identical, hence the symmetric table
    assert tot == o["pairs"], tot
    ps = d["pair_summary"]
    assert (ps["pairs"], ps["below_line"], ps["below_model"], ps["below_0.15"]) == (1878, 15, 15, 10)
    assert ps["corrected_min"] == 0.04 and ps["corrected_max"] == 0.242
    assert len(d["by_pair"]) == 15 and d["pair_heterogeneity"]["kruskal_H"] == 223.575
    assert sum(v["corrected"] < v["line_rule"] for v in d["by_pair"].values()) == 15
    put("gas_errors", d, src)


# ----------------------------------------------------------------------------- R2 by gas (R1 C6)
def gas_r2() -> None:
    src = "results/gas_r2_v5.json (gas_r2.py)"
    d = J(OUT / "gas_r2_v5.json")
    assert (d["ALL"]["plain"], d["ALL"]["fixed"], d["ALL"]["learned"]) == (0.867, 0.904, 0.917)
    assert d["ALL"]["studies"] == 75 and d["ALL"]["values"] == 888
    # every gas improves under both corrections; plain R2 spans 0.80 (H2) to 0.86 (CH4)
    pin = {"He": (0.830, 0.860, 0.891), "H2": (0.803, 0.820, 0.848), "CO2": (0.840, 0.886, 0.900),
           "O2": (0.842, 0.902, 0.916), "N2": (0.824, 0.871, 0.888), "CH4": (0.859, 0.890, 0.907)}
    for g, (a, b, c) in pin.items():
        assert (d[g]["plain"], d[g]["fixed"], d[g]["learned"]) == (a, b, c), (g, d[g])
        assert d[g]["learned"] > d[g]["plain"], g
        assert d[g]["learned_minus_plain_ci95"][0] > 0, g
    # the fixed correction's gain is not resolved for He and H2 (their intervals include zero)
    for g in ("He", "H2"):
        assert d[g]["fixed_minus_plain_ci95"][0] < 0 < d[g]["fixed_minus_plain_ci95"][1], g
    put("gas_r2", d, src)


# ----------------------------------------------------------------------------- selectivity by gas pair (R1 C7)
def selectivity() -> None:
    src = "results/selectivity_v5.json (selectivity.py)"
    d = J(OUT / "selectivity_v5.json")
    a = d["ALL"]
    assert (a["comparisons"], a["studies"]) == (598, 61)
    assert (a["plain"], a["fixed"], a["learned"]) == (0.134, 0.134, 0.089)
    assert a["learned_minus_plain_ci95"] == [-0.058, -0.028]
    assert (a["within2x_plain"], a["within2x_learned"]) == (0.818, 0.902)
    pin = {"CO2/CH4": (0.14, 0.09), "CO2/N2": (0.098, 0.066), "O2/N2": (0.11, 0.069),
           "H2/CH4": (0.275, 0.152), "H2/N2": (0.223, 0.169), "He/N2": (0.221, 0.161)}
    tot = 0
    for g, (p, l) in pin.items():
        assert (d[g]["plain"], d[g]["fixed"], d[g]["learned"]) == (p, p, l), (g, d[g])
        assert d[g]["learned_minus_plain_ci95"][1] < 0, g  # the gain excludes zero for every pair
        tot += d[g]["comparisons"]
    assert tot == a["comparisons"], tot
    assert d["between_study_selectivity"] == {"median_disagreement": 0.106, "single_measurement_floor": 0.075}
    put("selectivity", d, src)


def transport_origin() -> None:  # R1 C8: diffusivity or solubility
    src = "results/transport_origin_v5.json (transport_origin.py)"
    d = J(OUT / "transport_origin_v5.json")
    p6 = d["pairs6"]
    assert (p6["pairs"], p6["polymers"]) == (21, 12)
    assert (p6["median_slope_d2"], p6["slope_d2_ci95"]) == (1.553, [0.728, 2.909])
    assert p6["median_slope_tc"] == 0.0
    assert (p6["share_slope_positive"], p6["share_positive_ci95"]) == (0.762, [0.667, 0.929])
    assert (p6["median_r2"], p6["implied_spread_log"]) == (0.604, 0.119)
    p4 = d["pairs4plus"]
    assert (p4["pairs"], p4["polymers"], p4["share_slope_positive"]) == (57, 23, 0.702)
    six = {"He": 0.097, "H2": 0.032, "CO2": 0.034, "O2": 0.016, "N2": 0.039, "CH4": 0.106}
    for g, v in six.items():
        assert d["by_gas"][g]["gas_specific_six"] == v, (g, d["by_gas"][g])
    assert [d["by_gas"][g]["gas_specific_all"] for g in ("He", "H2", "CO2", "O2", "N2", "CH4")] \
        == [0.11, 0.083, 0.071, 0.062, 0.052, 0.051]
    m = d["methanol"]
    assert (m["comparisons"], m["polymers"], m["studies"], m["units6"]) == (83, 14, 6, 13)
    assert (m["slope_d2"], m["spearman_d2"], m["p_d2"]) == (4.497, 0.943, 0.005)
    assert (m["spearman_tc"], m["p_tc"]) == (0.486, 0.329)
    assert m["by_gas"] == {"He": 0.256, "H2": 0.315, "CO2": 0.428, "O2": 0.519, "N2": 0.598, "CH4": 0.552}
    put("transport_origin", d, src)


def copolymers() -> None:  # R1 C9: random copolymers and comonomer ratio
    src = "results/copolymers_v5.json (copolymers.py)"
    d = J(OUT / "copolymers_v5.json")
    assert d["table"] == {"rows": 8107, "structures": 1526, "groups": 1136}
    assert d["by_source"]["datasetA"]["measurements"] == 2383 and d["by_source"]["polyverse"]["structures"] == 720
    mc = d["multi_component"]
    assert (mc["in_v5"], mc["datasetA_structures"], mc["datasetA_measurements"]) == (0, 0, 0)
    assert (mc["blindset_structures"], mc["blindset_measurements"]) == (17, 72)
    rn = d["ratio_named"]
    assert (rn["measurements"], rn["groups"], rn["groups_with_more_than_one_ratio"]) == (32, 9, 1)
    p = d["pla"]
    assert (p["values"], p["studies"], p["in_scored_set"]) == (9, 1, False)
    assert p["spread_log10"] == {"CO2": 0.334, "N2": 0.398, "O2": 0.185}
    assert (d["alternating"]["measurements"], d["alternating"]["groups"],
            d["alternating"]["groups_in_scored_set"]) == (181, 86, 56)
    assert d["cited_papers"] == {"max_year": 2021, "rows_from_2022_on": 0, "rows_from_polymers_journal": 0}
    put("copolymers", d, src)


def controlled() -> None:  # R1 C10: evaluation on multi-polymer studies
    src = "results/controlled_studies_v5.json (controlled_studies.py)"
    d = J(OUT / "controlled_studies_v5.json")
    a = d["all"]
    assert (a["studies"], a["values"]) == (75, 871)
    assert (a["plain"], a["fixed"], a["learned"]) == (0.339, 0.284, 0.254)
    assert (a["learned_gain"], a["learned_gain_ci95"], a["learned_studies_improved"]) == (0.085, [0.027, 0.158], 0.6)
    p = d["polymers_4_5"]
    assert (p["studies"], p["values"], p["plain"], p["learned"], p["learned_studies_improved"]) \
        == (39, 362, 0.29, 0.194, 0.538)
    p = d["polymers_6_9"]
    assert (p["studies"], p["values"], p["plain"], p["learned"], p["learned_studies_improved"]) \
        == (24, 287, 0.453, 0.351, 0.625)
    p = d["polymers_10plus"]
    assert (p["studies"], p["values"], p["plain"], p["learned"], p["learned_studies_improved"]) \
        == (12, 222, 0.293, 0.215, 0.75)
    s = d["scaffolds_4plus"]
    assert (s["studies"], s["values"], s["plain"], s["fixed"], s["learned"], s["learned_gain_ci95"]) \
        == (35, 337, 0.232, 0.202, 0.186, [-0.028, 0.151])
    s = d["scaffolds_under_4"]
    assert (s["studies"], s["values"], s["plain"], s["learned"], s["learned_gain_ci95"]) \
        == (40, 534, 0.4, 0.294, [0.03, 0.226])
    assert d["descriptors"]["polymers_min"] == 4 and d["descriptors"]["studies_scaffolds_4plus"] == 35
    put("controlled_studies", d, src)


# ----------------------------------------------------------------------------- temperature and pressure (R2 C11)
def temperature_pressure() -> None:
    src = "results/condition_dependence_v5.json (condition_dependence.py)"
    d = J(OUT / "condition_dependence_v5.json")
    t = d["test"]
    assert t["with_temperature"]["values"] == 79 and t["with_temperature"]["studies"] == 11
    assert t["with_pressure"]["values"] == 42 and t["with_pressure"]["studies"] == 2
    assert t["max_temperature_range_within_study"] == 0.0
    assert sum(b["values"] for b in d["by_temperature"].values()) == 79
    assert d["series"]["pairs"] == 7 and d["series"]["polymers"] == 2 and d["series"]["pairs_found"] == 12
    assert d["corpus"]["studies_multi_pressure"] == 0 and d["corpus"]["values_at_4bar"] == 6
    assert d["by_temperature"]["20"]["learned"] == 0.597 and d["by_temperature"]["30-35"]["learned"] == 0.154
    put("conditions", d, src)


# ----------------------------------------------------------------------------- study sizes and influence (R2 C13)
def study_dominance() -> None:
    src = "results/study_dominance_v5.json (study_dominance.py)"
    d = J(OUT / "study_dominance_v5.json")
    assert (d["values"], d["studies"], d["polymers"]) == (871, 75, 296)
    q = d["distribution"]
    assert (q["per_study"]["min"], q["per_study"]["median"], q["per_study"]["max"]) == (1, 9.0, 54)
    assert (q["largest_study_share"], q["top5_share"], q["top10_share"], q["gini"]) == (0.062, 0.227, 0.359, 0.42)
    assert (q["studies_with_le3"], q["values_in_studies_with_le3"]) == (15, 35)
    w = d["weighting"]
    assert (w["pooled"]["plain"], w["pooled"]["fixed"], w["pooled"]["learned"]) == (0.339, 0.284, 0.258)
    assert (w["equal_study"]["plain"], w["equal_study"]["fixed"], w["equal_study"]["learned"]) == (0.319, 0.274, 0.262)
    assert (w["gain_pooled"], w["gain_equal_study"]) == (0.081, 0.057)
    j = d["leave_one_study_out"]
    assert (j["learned_min"], j["learned_max"]) == (0.239, 0.268)
    assert (j["plain_min"], j["plain_max"]) == (0.331, 0.354)
    assert (j["gain_min"], j["gain_max"]) == (0.07, 0.092)
    assert j["largest_move"]["change"] == -0.019 and j["largest_move"]["values"] == 54
    s5 = j["drop_5_largest"]
    assert (s5["values_removed"], s5["plain"], s5["fixed"], s5["learned"], s5["gain"]) == (198, 0.291, 0.251, 0.228, 0.063)
    put("study_dominance", d, src)


# ----------------------------------------------------------------------------- temporal holdout (R2 C13)
def temporal() -> None:
    src = "results/temporal_validation_v5.json (temporal_validation.py)"
    d = J(OUT / "temporal_validation_v5.json")
    assert d["cut_year"] == 2008 and d["seeds"] == [1, 2, 3]
    assert (d["train"]["studies"], d["train"]["values"]) == (361, 2654)
    assert (d["train"]["values_unresolved"], d["train"]["values_total"]) == (1913, 4567)
    assert (d["test"]["studies"], d["test"]["values"]) == (83, 767)
    rf = d["random_fold_reference"]
    assert (rf["studies"], rf["values_mean"]) == (357, 4652)
    t, r = d["temporal_same_values"], d["random_same_studies"]
    assert (t["values"], t["studies"], r["values"], r["studies"]) == (327, 20, 327, 20)
    assert (t["plain"], t["fixed"], t["learned"]) == (0.419, 0.257, 0.27)
    assert (r["plain"], r["fixed"], r["learned"]) == (0.329, 0.288, 0.258)
    assert t["learned_minus_plain_ci95"] == [-0.29, -0.065] and t["fixed_minus_plain_ci95"] == [-0.267, -0.076]
    assert r["learned_minus_plain_ci95"] == [-0.179, 0.01] and r["fixed_minus_plain_ci95"] == [-0.179, 0.013]
    assert t["learned_minus_fixed_ci95"] == [-0.044, 0.001] and r["learned_minus_fixed_ci95"] == [-0.056, -0.015]
    dm = d["temporal_minus_random"]
    assert dm["plain_ci95"] == [-0.024, 0.138] and dm["fixed_ci95"] == [-0.085, 0.035]
    assert dm["learned_ci95"] == [-0.067, 0.051]
    c = d["one_gas"]["common"]
    assert c["pairs"] == 1890
    assert (c["temporal"]["model_alone"], c["temporal"]["model_plus_gas"], c["temporal"]["line_rule"]) == (0.392, 0.113, 0.155)
    assert (c["random"]["model_alone"], c["random"]["model_plus_gas"], c["random"]["line_rule"]) == (0.32, 0.105, 0.153)
    put("temporal", d, src)


# ----------------------------------------------------------------------------- pretraining exposure (R2 C14)
def exposure() -> None:
    src = "results/pretraining_exposure_v5.json (pretraining_exposure.py)"
    d = J(OUT / "pretraining_exposure_v5.json")
    assert (d["values"], d["studies"]) == (871, 75)
    c = d["classes"]
    got = {k: [v["values"], v["studies"], v["polymers"]] for k, v in c.items()}
    assert got == {"in_pretraining": [180, 22, 103], "held_out_T2": [327, 45, 120],
                   "neither": [308, 14, 63], "ladder_or_other": [56, 3, 10]}
    assert sum(v[0] for v in got.values()) == 871
    e = {m: {k: v["median_error"][m] for k, v in c.items()} for m in MODELS}
    assert e["transformer"]["in_pretraining"]["plain"] == 0.33 and e["transformer"]["held_out_T2"]["plain"] == 0.21
    assert e["transformer"]["in_pretraining"]["learned"] == 0.228 and e["transformer"]["held_out_T2"]["learned"] == 0.23
    assert e["rf_ours"]["in_pretraining"]["plain"] == 0.612 and e["rf_ours"]["held_out_T2"]["plain"] == 0.3
    k = d["class_contrast"]
    assert k["transformer|plain"] == {"seen_minus_heldout": 0.12, "ci95": [-0.046, 0.253]}
    assert k["transformer|learned"] == {"seen_minus_heldout": -0.002, "ci95": [-0.128, 0.173]}
    assert k["rf_ours|plain"] == {"seen_minus_heldout": 0.312, "ci95": [0.086, 0.494]}
    w = d["within_study"]
    assert (w["studies"], w["values_in_pretraining"], w["values_held_out"]) == (5, 31, 32)
    assert w["transformer|median_within_study_difference"] == 0.082 and w["rf_ours|median_within_study_difference"] == 0.1
    put("exposure_classes", got, src)
    put("exposure_errors", e, src)
    put("exposure_contrast", k, src)
    put("exposure_within_study", {x: w[x] for x in ("studies", "values_in_pretraining", "values_held_out",
                                                    "transformer|median_within_study_difference",
                                                    "rf_ours|median_within_study_difference")}, src)
    put("exposure", d, src)


# ----------------------------------------------------------------------------- external validation on the blindset (R2 C14)
def external() -> None:
    src = "results/external_validation_v5.json (external_validation.py)"
    d = J(OUT / "external_validation_v5.json")
    assert d["blindset"] == {"polymers": 54, "values": 269, "references": 30}
    assert set(d["models"]) == set(MODELS)
    for m in MODELS:
        v = d["models"][m]
        assert (v["values"], v["polymers"], v["references"], v["median_anchors"]) == (205, 40, 16, 1.0), m
        assert list(v["median_error"]) == ["plain", "fixed", "control", "learned"]
        assert v["median_error"]["learned"] == min(v["median_error"].values()), m
    me = {m: d["models"][m]["median_error"] for m in MODELS}
    assert me["transformer"] == {"plain": 0.287, "fixed": 0.202, "control": 0.286, "learned": 0.167}
    assert me["transformer_study"] == {"plain": 0.289, "fixed": 0.216, "control": 0.279, "learned": 0.147}
    assert me["yang_dnn"] == {"plain": 0.205, "fixed": 0.212, "control": 0.229, "learned": 0.171}
    assert d["models"]["transformer_study"]["fixed_minus_plain_ci95"] == [-0.182, -0.013]
    assert d["models"]["transformer"]["learned_minus_plain_ci95"] == [-0.194, 0.04]
    put("external_blindset", d["blindset"], src)
    v0 = d["models"]["transformer"]
    put("external_scored", {"values": v0["values"], "polymers": v0["polymers"], "references": v0["references"],
                            "median_anchors": v0["median_anchors"]}, src)
    put("external_median_error", me, src)
    put("external_ci", {m: {a: d["models"][m][a] for a in ("fixed_minus_plain_ci95", "learned_minus_plain_ci95",
                                                           "fixed_minus_control_ci95")} for m in MODELS}, src)
    put("external_references_helped", {m: d["models"][m]["references_helped"] for m in MODELS}, src)
    put("external", d, src)


def provenance() -> None:
    """The 1,913 training values without a study (R1 C1)."""
    src = "results/provenance_v5.json (provenance_check.py)"
    d = J(OUT / "provenance_v5.json")
    assert d["block"] == {"rows": 1913, "values": 1913, "polymers": 589,
                          "gases": ["CH4", "CO2", "H2", "He", "N2", "O2"]}
    s, h = d["scored"], d["hidden_studies"]
    assert (s["values_union"], s["polymers_union"], s["values_in_all_three"]) == (2664, 306, 871)
    assert s["unresolved_polymers_among_scored"] == 0
    assert h["pairs_within_tolerance"] == 0 and h["pairs_same_polymer_and_gas"] == 136
    assert (h["min_abs_diff"], h["median_abs_diff"], h["pairs_within_0.05"]) == (0.0053, 0.147, 37)
    assert d["reports"]["polyverse_rows_repeating_datasetA"] == 427
    put("provenance_block", d["block"], src)
    put("provenance_scored", s, src)
    put("provenance_hidden", {k: h[k] for k in ("polymers_measured", "unresolved_polymers_also_measured",
                                                "unresolved_values_on_those_polymers", "pairs_same_polymer_and_gas",
                                                "pairs_within_tolerance", "pairs_within_0.05",
                                                "min_abs_diff", "median_abs_diff")}, src)
    put("provenance_reports", d["reports"], src)
    put("provenance", d, src)


def rereport() -> None:
    """What the re-report flags rest on, and what the 0.005 step costs (R1 C2)."""
    src = "results/rereport_v5.json (rereport_check.py)"
    d = J(OUT / "rereport_v5.json")
    fl, pr, bd, se = d["flags"], d["pairs"], d["band"], d["sensitivity"]
    assert fl["flagged"] == 1434 and fl["within_1e-9"] == 1050 and fl["within_1e-6"] == 1301
    assert fl["within_base"] == 1327 and fl["tolerance_dependent"] == 107
    assert fl["by_pair"] == {"polyverse -> datasetA": 36, "sptiwari -> polyverse": 71}
    assert fl["all_wide_involve_polyverse"]
    assert pr["listing_pairs"] == 1388 and pr["multi_gas"] == 17 and pr["single_gas"] == 1371
    assert pr["wide_pairs"] == 107 and pr["wide_pairs_single_gas"] == 107
    assert pr["multi_gas_worst_diff"] <= 1e-6
    assert bd["retained_polyverse_comparisons"] == 1236 and bd["retained_within_wide"] == 0
    assert bd["retained_next_bin"] == 55 and round(bd["widest_flagged_diff"], 4) == 0.0049
    assert se["now"] == {"values": 2664, "polymers": 306, "triples": 922, "in_all_three": 871}
    assert se["if_all_kept"] == {"values": 2622, "polymers": 303, "triples": 908, "in_all_three": 857}
    assert se["lost"] == 48 and se["gained"] == 6 and se["net"]["values"] == 42
    assert d["orphans"] == 11 and d["orphan_pairs"] == 5
    put("rereport_flags", fl, src)
    put("rereport_pairs", pr, src)
    put("rereport_band", bd, src)
    put("rereport_sensitivity", se, src)
    put("rereport", d, src)


def aggregation() -> None:
    """How repeated measurements are aggregated (R1 C3)."""
    src = "results/aggregation_v5.json (aggregation_check.py)"
    d = J(OUT / "aggregation_v5.json")
    a, s, e = d["anatomy"], d["sensitivity"], d["errors"]
    assert (a["rows"], a["values"], a["single_row_values"], a["multi_row_cells"]) == (5934, 5337, 4973, 364)
    assert a["single_row_share"] == 0.932 and a["within_cell_sd_median"] == 0.185
    assert (a["vary_temperature"], a["vary_pressure"], a["vary_treatment"],
            a["vary_aging"], a["vary_mixed_gas"]) == (32, 0, 41, 12, 6)
    assert s["median"]["share"] == 0.969 and s["mean"]["share"] == 0.971
    assert s["as_cast"]["share"] == 0.969 and s["drop_mixed"]["share"] == 0.969
    assert e["median"] == {"plain": 0.3404, "fixed": 0.2862}
    assert e["as_cast"] == {"plain": 0.3457, "fixed": 0.3006}
    assert e["methanol"] == {"plain": 0.3506, "fixed": 0.2862}
    assert e["max_change"] == 0.0144
    assert d["affected"]["hidden_study_scored_values"] == 72
    put("aggregation_anatomy", a, src)
    put("aggregation_sensitivity", s, src)
    put("aggregation_errors", e, src)
    put("aggregation", d, src)


def condition_match() -> None:
    """Comparison at matched conditions (R1 C4)."""
    src = "results/conditions_v5.json (conditions_check.py)"
    d = J(OUT / "conditions_v5.json")
    a, t, s, df, p = d["all"], d["t_known"], d["t_same"], d["t_known_differ"], d["pressure"]
    assert (a["pairs"], a["polymers"], a["values"]) == (703, 107, 1830)
    assert a["share"] == 0.969 and a["median_disagreement"] == 0.243
    assert (t["pairs"], t["polymers"], t["values"]) == (238, 31, 628) and t["share"] == 0.964
    assert (s["pairs"], s["polymers"], s["values"]) == (77, 21, 202)
    assert s["share"] == 0.945 and s["median_disagreement"] == 0.287
    assert s["expected_share"] == 0.381
    assert (df["pairs"], df["values"]) == (161, 426) and df["share"] == 0.970
    assert df["median_disagreement"] == 0.451
    assert p["values_recorded"] == 149 and (p["pairs_both_recorded"], p["pairs_same"]) == (5, 5)
    assert p["cells_at_two_pressures"] == 0 and p["four_bar"]["in_scored_polymers"] == 0
    put("condition_match", d, src)


def methanol() -> None:
    """Methanol effect by gas (R1 C5)."""
    src = "results/methanol_v5.json (methanol_check.py)"
    d = J(OUT / "methanol_v5.json")
    b, p, sel = d["by_gas"], d["paired"], d["selectivity"]
    assert (d["comparisons"], d["polymers"], d["studies"]) == (83, 14, 6)
    assert d["median_shift"] == 0.438 and d["all_positive"]
    assert [b[g]["median"] for g in ("He", "H2", "CO2", "O2", "N2", "CH4")] == [0.256, 0.315, 0.428, 0.519, 0.598, 0.552]
    assert d["spread"]["max_minus_min"] == 0.342 and d["spread"]["permutation_p"] == 0.0
    assert d["polymers_all_six"] == 13
    assert p["N2 > He"]["polymers_with_faster_larger"] == 13 and p["CH4 > CO2"]["polymers_with_faster_larger"] == 14
    assert d["diameter"]["spearman_rho"] == 0.489
    assert d["diameter"]["within_polymer_rho_shift_vs_untreated_level"]["negative"] == 14
    assert sel["CO2/CH4"]["factor"] == 1.41 and sel["H2/CH4"]["factor"] == 1.99
    put("methanol", d, src)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data_funnel(); conditions(); noise(); six_models(); anchor_curve(); pair_test(); correction_models(); side(); audit(); bridge()
    constants(); test_set(); example_polymer(); parity(); benchmark(); shift_dependence(); floor_robustness(); family_anchors(); ablation(); recording(); gas_errors(); gas_r2(); selectivity(); transport_origin(); copolymers(); controlled(); temperature_pressure(); study_dominance(); temporal(); exposure(); external(); provenance(); rereport(); aggregation(); condition_match(); methanol()
    (OUT / "ledger.json").write_text(json.dumps(L, indent=1, default=str))
    print(f"ledger: {len(L)} entries -> {OUT / 'ledger.json'}")
    for k in ("funnel", "removed", "exclusions_by_reason", "values", "polymers", "studies", "studies_2plus_polymers",
              "studies_4plus_polymers", "anchors_per_value", "anchor_curve_transformer", "bridge_rep_chosen_counts",
              "six_share_within_2x_split_averaged_rows", "incontext_chosen_configs"):
        print(k, json.dumps(L[k]["value"]))


if __name__ == "__main__":
    main()
