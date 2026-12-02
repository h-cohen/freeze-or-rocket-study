"""DESCRIPTIVE (no hypothesis; coordinator request after A2): the three new encoders (Chronos-2, TimesFM-2.5,
Toto; pretrained + 5 twins) on the four original Track B datasets (uci_har, mhealth, harth, wisdm, all folds).
Track B protocol: macro-F1 x 100 over pooled eval windows, linear probe with learned w, n = 5, draws 0-9,
subject-clustered bootstrap (2,000, seed 0); percentile and BCa (subject jackknife) intervals.
Reuses the Scorer of scripts/20_a2_stats.py. Output: results/a1b_wearables/table.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
A2 = import_module("20_a2_stats")
from freeze_or_rocket.pipeline import NEW_ENCODERS  # noqa: E402

OUT = ROOT / "results" / "a1b_wearables"
DS = ("uci_har", "mhealth", "harth", "wisdm")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in DS:
        sc = A2.Scorer(ds)
        for fam in NEW_ENCODERS:
            q = A2.encoder_quantities(sc, fam)
            rows.append(A2.report_rows(ds, fam, q, n="5", mean_w_pre=A2.mean_w(ds, f"{fam}__pre")))
        print(ds, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table.csv", index=False)
    cols = ["dataset", "encoder", "acc_R", "acc_E_pre", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_pre_bca_lo95",
            "B_pre_bca_hi95", "B_twin", "B_twin_lo95", "B_twin_hi95", "G_cond", "G_cond_lo95", "G_cond_hi95",
            "G_cond_bca_lo95", "G_cond_bca_hi95"]
    pd.set_option("display.width", 250)
    print(t[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
