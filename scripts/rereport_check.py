"""
What the re-report flags rest on, and what the 0.005 step costs.  (Reviewer 1, comment 2)

The rule in Methods 4.1 flags a row as a re-report when another listing gives the same polymer and
gas the same value: within 0.0005 log10 units, or 0.005 when polyVERSE is involved.  The reviewer
asks how a repeated value is told from an independent measurement that happens to land nearby,
especially when the sources round.

This script measures:

  * how many flags rest on exact identity rather than on the tolerance;
  * how many depend on the 0.005 step, and which listings they compare;
  * whether a matched listing shares its other gases (a copy repeats the whole listing) or only one
    gas (a coincidence is possible);
  * the density of differences just above the step, from which the chance rate is read;
  * the consequence of the step: the scored set and the median errors if every one of the 107
    tolerance-dependent rows were kept instead of flagged.

Run:  cd same-study-correction && .venv/bin/python scripts/rereport_check.py
Out:  results/rereport_v5.json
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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = ROOT
OUT = RESULTS
OPP = ROOT
sys.path.insert(0, str(LIB))
from study_table import NO_PAPER, usable  # noqa: E402

RUNS = ("paper_test_v5", "paper_test_v5_split1", "paper_test_v5_split2")
BASE = 5e-4          # tolerance against any source other than polyVERSE
WIDE = 5e-3          # tolerance against polyVERSE, which rounds


def main() -> None:
    v = pd.read_parquet(ROOT / "property_measurements_v5.parquet")
    vals, _ = usable("v5")
    kept = v.drop_duplicates(["row_id", "gas"]).set_index(["row_id", "gas"])

    f = v[v.rereport_of_row.notna()].copy()
    key = pd.MultiIndex.from_arrays([f.rereport_of_row.values, f.gas.values])
    f["d"] = (f.log10_value - kept.log10_value.reindex(key).to_numpy()).abs()
    f["kept_source"] = kept.source_dataset.reindex(key).to_numpy()

    # ---- how the flags split between identity and the two tolerances
    flags = {"flagged": int(len(f)),
             "within_1e-9": int((f.d <= 1e-9).sum()),
             "within_1e-6": int((f.d <= 1e-6).sum()),
             "within_base": int((f.d <= BASE).sum()),
             "tolerance_dependent": int((f.d > BASE).sum())}
    wide = f[f.d > BASE]
    flags["by_pair"] = {f"{a} -> {b}": int(n) for (a, b), n in
                        wide.groupby(["source_dataset", "kept_source"]).size().items()}
    flags["all_wide_involve_polyverse"] = bool(
        (wide.source_dataset.eq("polyverse") | wide.kept_source.eq("polyverse")).all())

    # ---- do the matched listings share more than one gas?
    pairs = f.groupby(["row_id", "rereport_of_row"]).agg(
        gases=("gas", "nunique"), worst=("d", "max"))
    wp = wide.groupby(["row_id", "rereport_of_row"]).agg(gases=("gas", "nunique"))
    multi = pairs[pairs.gases > 1]
    pairsout = {"listing_pairs": int(len(pairs)),
                "multi_gas": int(len(multi)),
                "multi_gas_worst_diff": round(float(multi.worst.max()), 9),
                "single_gas": int((pairs.gases == 1).sum()),
                "wide_pairs": int(len(wp)),
                "wide_pairs_single_gas": int((wp.gases == 1).sum())}

    # ---- density just above the step, among retained comparisons involving polyVERSE
    r = v[(v.confidence == "as_published") & v.rereport_of_row.isna()]
    above = []
    for _, d in r.groupby(["polymer_group", "gas"]):
        d = d.drop_duplicates("row_id")
        for i in range(len(d)):
            for j in range(i + 1, len(d)):
                a, b = d.iloc[i], d.iloc[j]
                if "polyverse" not in (a.source_dataset, b.source_dataset):
                    continue
                if (a.source_dataset, a.paper_id, a.structure_id) == (b.source_dataset, b.paper_id, b.structure_id):
                    continue
                above.append(abs(a.log10_value - b.log10_value))
    above = np.asarray(above)
    band = {"widest_flagged_diff": round(float(wide.d.max()), 5),
            "retained_polyverse_comparisons": int(len(above)),
            "retained_within_wide": int((above <= WIDE).sum()),
            "retained_next_bin": int(((above > WIDE) & (above <= 2 * WIDE)).sum())}

    # ---- what the step costs if every one of the 107 is a coincidence
    keep_all = wide[wide.exclude_reason.isna()]          # one row is excluded for an independent reason
    V2 = pd.concat([vals, keep_all.rename(columns={"paper_id_resolved": "paper", "polymer_group": "group",
                                                    "log10_value": "y"})[["paper", "group", "gas", "y"]]],
                   ignore_index=True)
    H = pd.concat([pd.read_csv(OPP / "runs" / r / "hidden_study_rows.csv").assign(run=r) for r in RUNS],
                  ignore_index=True)
    lost, gained = [], []
    for run in RUNS:
        outer = json.loads((OPP / "runs" / run / "folds.json").read_text())["outer"]
        h = H[H.run == run]
        for k in sorted(set(outer.values())):
            train = {p for p, ff in outer.items() if ff != k}
            test = {p for p, ff in outer.items() if ff == k}
            strict = set(V2[V2.paper.isin(train) | (V2.paper == NO_PAPER)].group)
            now = set(vals[vals.paper.isin(train) | (vals.paper == NO_PAPER)].group)
            for _, x in h[h.paper.isin(test) & h.group.isin(strict - now)].iterrows():
                lost.append({"run": run, "paper": x.paper, "group": x.group, "gas": x.gas})
            a = keep_all[keep_all.paper_id_resolved.isin(test) & ~keep_all.polymer_group.isin(strict)]
            for _, x in a.iterrows():
                gained.append({"run": run, "paper": x.paper_id_resolved, "group": x.polymer_group, "gas": x.gas})
    L, G = pd.DataFrame(lost), pd.DataFrame(gained)
    L["k"] = L.paper + "|" + L.group + "|" + L.gas
    G["k"] = G.paper + "|" + G.group + "|" + G.gas
    HH = H.assign(k=H.paper + "|" + H.group + "|" + H.gas)
    U = pd.concat([HH[~HH.k.isin(set(L.k))], G[["run", "paper", "group", "gas", "k"]]], ignore_index=True)

    def summary(D):
        c = D.groupby("k").size()
        return {"values": int(len(D)), "polymers": int(D.group.nunique()),
                "triples": int(len(c)), "in_all_three": int((c == 3).sum())}
    lostmask = HH.k.isin(set(L.k))
    sensitivity = {"now": summary(HH), "if_all_kept": summary(U),
                   "lost": int(len(L)), "gained": int(len(G)),
                   "lost_per_split": int(len(L) / len(RUNS)), "gained_per_split": int(len(G) / len(RUNS)),
                   "median_error": {}}
    for c in ("err_plain", "err_same_all", "err_learned"):
        sensitivity["median_error"][c] = [round(float(HH[c].median()), 4),
                                          round(float(HH[~lostmask][c].median()), 4)]
    sensitivity["net"] = {k: sensitivity["now"][k] - sensitivity["if_all_kept"][k]
                          for k in ("values", "polymers", "in_all_three")}
    sensitivity["lost_polymers"] = int(L.group.nunique())
    sensitivity["lost_gases"] = int(L.gas.nunique())
    sensitivity["gained_polymers"] = int(G.group.nunique())
    sensitivity["max_median_error_change"] = round(max(
        abs(b - a) for a, b in sensitivity["median_error"].values()), 4)

    # ---- measurements that leave the modelled table because the kept copy is unusable
    use = v[(v.confidence == "as_published") & v.rereport_of_row.isna() & ~v.value_conflict
            & ~v.blindset_twin & v.exclude_reason.isna()]
    orphans = 0
    orphan_pairs = set()
    for _, x in wide.iterrows():
        kept_unusable = pd.notna(kept.exclude_reason.loc[(x.rereport_of_row, x.gas)]) or \
            bool(kept.value_conflict.loc[(x.rereport_of_row, x.gas)]) or \
            bool(kept.blindset_twin.loc[(x.rereport_of_row, x.gas)])
        others = use[(use.polymer_group == x.polymer_group) & (use.gas == x.gas)]
        if (kept_unusable or pd.notna(x.exclude_reason)) and len(others) == 0:
            orphans += 1
            orphan_pairs.add((x.polymer_group, x.gas))

    out = {"flags": flags, "pairs": pairsout, "band": band, "sensitivity": sensitivity,
           "orphans": int(orphans), "orphan_pairs": len(orphan_pairs)}

    assert flags["flagged"] == 1434
    assert flags["within_1e-9"] == 1050 and flags["within_1e-6"] == 1301
    assert flags["within_base"] == 1327 and flags["tolerance_dependent"] == 107
    assert flags["by_pair"] == {"polyverse -> datasetA": 36, "sptiwari -> polyverse": 71}
    assert flags["all_wide_involve_polyverse"]
    assert pairsout["listing_pairs"] == 1388 and pairsout["multi_gas"] == 17
    assert pairsout["multi_gas_worst_diff"] <= 1e-6 and pairsout["wide_pairs_single_gas"] == 107
    assert band["retained_polyverse_comparisons"] == 1236 and band["retained_within_wide"] == 0
    assert band["retained_next_bin"] == 55
    assert round(band["widest_flagged_diff"], 4) == 0.0049
    assert sensitivity["lost"] == 48 and sensitivity["gained"] == 6
    assert sensitivity["now"] == {"values": 2664, "polymers": 306, "triples": 922, "in_all_three": 871}
    assert sensitivity["if_all_kept"] == {"values": 2622, "polymers": 303, "triples": 908, "in_all_three": 857}
    assert sensitivity["lost_polymers"] == 4 and sensitivity["lost_gases"] == 4
    assert sensitivity["gained_polymers"] == 1 and sensitivity["max_median_error_change"] == 0.0067
    assert orphans == 11 and len(orphan_pairs) == 5, (orphans, orphan_pairs)

    (OUT / "rereport_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
