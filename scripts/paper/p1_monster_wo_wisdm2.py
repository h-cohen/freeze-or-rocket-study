"""EXPLORATORY P1 (DEVIATIONS X18 addendum): M1 statistics on the 21 MONSTER datasets without WISDM2, n = 5.

Exactly the A4 functions (24_a4_stats: load, complete, primary_set, report_row; positive control by
03_stats.validity on the same 21 datasets). Primary five: Holm over 5. @L encoders (results/r3): Holm over 3.
Writes results/paper/p1_monster_wo_wisdm2.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/b"))
S = import_module("03_stats")
U = import_module("17_uea_stats")
A4 = import_module("24_a4_stats")
BS = import_module("bstats")
B45 = import_module("b45_stats")
from freeze_or_rocket.units import monster_set  # noqa: E402

DROP = "WISDM2"
LN = {"mantis": "Mantis-8M@L2", "mantis_plus": "Mantis+@L1", "mantis_v2": "MantisV2@L2"}


def main():
    df, names = A4.load()
    lin = U.pdf_for(df, "linear")
    keep = [d for d in A4.complete(lin, A4.ENC) if d != DROP]
    linP = lin[lin.dataset.isin(keep)]
    _, pc = S.validity(linP, ["5"])
    pc5 = bool(pc["5"])
    rows = []
    p = A4.primary_set(linP, "5", A4.ENC, pc5, "primary (Holm over 5), without WISDM2")
    for fam in A4.ENC:
        rows.append(dict(A4.report_row(linP, "5", fam, p), set="primary", positive_control=pc5))
    d = BS.load_dir(ROOT / "results" / "r3")
    d = d[d.dataset.isin(monster_set()) & (d.dataset != DROP)].copy()
    d["score"] = d.acc * 100
    linL = S.per_dataset(B45.rename_layer(d))
    fams = list(LN)
    linL = linL[linL.dataset.isin([x for x in A4.complete(linL, fams) if x != DROP])]
    pl = A4.primary_set(linL, "5", fams, pc5, "@L (Holm over 3), without WISDM2")
    for fam in fams:
        r = A4.report_row(linL, "5", fam, pl)
        r["encoder"] = LN[fam]
        rows.append(dict(r, set="@L", positive_control=pc5))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "paper" / "p1_monster_wo_wisdm2.csv", index=False)
    print(t[["set", "encoder", "n_datasets", "G_cond", "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95",
             "G_cond_bca_hi95", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_pre_bca_lo95", "B_pre_bca_hi95",
             "p_signflip", "p_holm", "verdict_prereg", "verdict_A17_2", "positive_control"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
