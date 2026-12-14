"""
Equal-similarity pair test (opportunities/series_vs_lab.py) on every study split (CPU, minutes).

series_vs_lab.py was run once, on study split 20261021 (opportunities/series_vs_lab_v5.json).  This
wrapper runs the same functions, unchanged, on split 20261021 again (must reproduce the stored file
exactly) and on splits 1 and 2, and writes the results here.  Nothing in opportunities/ is written.

Run:  cd same-study-correction && PAPER_TEST_SPLIT=<split> nice -n 15 .venv/bin/python scripts/pair_test_splits.py
Out:  results/pair_test_v5_split<split>.json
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

import pandas as pd

ROOT = ROOT
os.environ["PAPER_TEST_DATA"] = "v5"
sys.path.insert(0, str(ROOT))
import series_vs_lab as svl  # noqa: E402  (reads PAPER_TEST_SPLIT at import, as every hidden-study script)
from paper_anchor_control import similarity  # noqa: E402
from paper_anchor_test import fingerprints  # noqa: E402
from paper_test_analyze import tables  # noqa: E402
from study_table import NO_PAPER, OUTD, SPLIT, folds, usable  # noqa: E402


def main() -> None:
    vals, meta = usable()
    outer, inner = folds(vals)
    P = pd.concat([pd.read_csv(f) for f in sorted(OUTD.glob("preds_s[0-9].csv"))], ignore_index=True)
    fps = fingerprints(meta.psmiles_typed.to_dict())
    ix, S = similarity(fps)
    vals = vals[vals.group.isin(set(ix)) | (vals.paper == NO_PAPER)]
    Rf, _ = tables(vals, P, outer, inner)
    res = {"split": SPLIT, "run_dir": OUTD.relative_to(ROOT).as_posix()}
    for name, flag in (("all_anchors", False), ("new_anchors_only", True)):
        D = svl.pairs(Rf, ix, S, flag)
        res[name] = {"pairs": int(len(D)), "same_study_pairs": int(D.same.sum()), "by_similarity": svl.summary(D)}
    out = RESULTS / f"pair_test_v5_split{SPLIT}.json"
    out.write_text(json.dumps(res, indent=1))
    if SPLIT == "20261021":
        ref = json.loads((ROOT / "series_vs_lab_v5.json").read_text())
        same = all(ref[k] == res[k] for k in ("all_anchors", "new_anchors_only"))
        print("reproduces opportunities/series_vs_lab_v5.json exactly:", same)
        assert same
    print(json.dumps({k: {b: (v.get("slope_same"), v.get("slope_other"), v.get("slope_same_minus_other_ci95"))
                          for b, v in res[k]["by_similarity"].items()} for k in ("all_anchors", "new_anchors_only")}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
