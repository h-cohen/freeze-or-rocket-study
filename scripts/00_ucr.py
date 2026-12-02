"""T2: describe all 128 UCR datasets -> data/eligible.csv (audit set, large-fit, ladder subsets).

Resumable: rows already in data/eligible_partial.csv are skipped.
"""
import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT, load_config, write_manifest  # noqa: E402
from freeze_or_rocket.data_ucr import describe_dataset, ucr_names  # noqa: E402

COLS = ["name", "T", "T_max", "n_train", "n_test", "n_classes", "n_classes_test", "min_class_train",
        "equal_length", "missing", "audit_set", "audit_fail", "large_fit", "large_fit_fail",
        "ladder", "ladder_fail", "pilot", "error"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    cfg = load_config()
    part = ROOT / "data" / "eligible_partial.csv"
    done = pd.read_csv(part, keep_default_na=False) if part.exists() else pd.DataFrame(columns=COLS)
    rows = [r for r in done.to_dict("records") if not r.get("error")]
    have = {r["name"] for r in rows}
    for n in [args.dataset] if args.dataset else ucr_names():
        if n in have:
            continue
        try:
            r = describe_dataset(n, cfg)
        except Exception as e:  # log and continue
            r = {c: "" for c in COLS}
            r.update(name=n, audit_set=False, large_fit=False, ladder=False,
                     audit_fail="download_or_parse_error", error=f"{type(e).__name__}: {e}"[:300])
            traceback.print_exc()
        rows.append(r)
        pd.DataFrame(rows, columns=COLS).to_csv(part, index=False)
        print(n, r["audit_set"], r["audit_fail"], flush=True)
    df = pd.DataFrame(rows, columns=COLS).sort_values("name")
    if not args.dataset:
        df.to_csv(ROOT / "data" / "eligible.csv", index=False)
        ta = cfg["track_a"]
        na, nl, nd = (int(df[c].astype(str).eq("True").sum()) for c in ("audit_set", "large_fit", "ladder"))
        write_manifest(ROOT / "data" / "eligible.manifest.json",
                       dict(n_rows=len(df), audit_set=na, large_fit=nl, ladder=nd))
        print(f"rows={len(df)} audit_set={na} large_fit={nl} ladder={nd} "
              f"errors={int((df.error.astype(str) != '').sum())}")
        if na < ta["min_audit_set"] or nd < ta["min_ladder"]:
            print("STOP: audit set or ladder subset below the plan minimum")


if __name__ == "__main__":
    main()
