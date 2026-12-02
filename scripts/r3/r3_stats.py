"""EXPLORATORY R3 (DEVIATIONS X18): A5 list for the B5 Mantis setting on MONSTER and UEA.

Same functions as A4 (24_a4_stats.primary_set / report_row; sign-flip 100,000, percentile 10,000 seed 0,
BCa 10,000 seed 20261111), accuracy x 100, dataset = unit. Holm over the three Mantis @L encoders within each
benchmark (and budget). Positive control reused: results/a4/summary.json, results/uea/summary.json.
Inputs: results/r3/<ds>__f0/ (R + L blocks). Writes results/r3/r3_per_encoder.csv, r3_per_dataset.csv.
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/b"))
from freeze_or_rocket.units import monster_set, uea_set  # noqa: E402

S = import_module("03_stats")
A4 = import_module("24_a4_stats")
BS = import_module("bstats")
B45 = import_module("b45_stats")
OUT = ROOT / "results" / "r3"
FAMS = ["mantis", "mantis_plus", "mantis_v2"]
LNAME = {"mantis": "Mantis-8M@L2", "mantis_plus": "Mantis+@L1", "mantis_v2": "MantisV2@L2"}


def main():
    d = BS.load_dir(OUT)
    d["score"] = d.acc * 100
    lin = S.per_dataset(B45.rename_layer(d))
    rep, per = [], []
    for bench, names, summ in (("MONSTER", monster_set(), "results/a4/summary.json"),
                               ("UEA", uea_set(), "results/uea/summary.json")):
        L = lin[lin.dataset.isin(names)]
        pcs = json.loads((ROOT / summ).read_text())["positive_control_detected"]
        for n in [b for b in ("5", "20") if (L.n == b).any()]:
            done = A4.complete(L, FAMS, n)
            Ln = L[L.dataset.isin(done)]
            p = A4.primary_set(Ln, n, FAMS, bool(pcs[n]), f"{bench}: Holm over 3 Mantis @L")
            for fam in FAMS:
                r = A4.report_row(Ln, n, fam, p)
                q = S.quantities(Ln, n, fam)
                b = q.B_pre
                r.update(benchmark=bench, encoder=LNAME[fam], positive_control=bool(pcs[n]),
                         B_pre_median=float(b.median()), n_B_pre_pos=int((b > 0).sum()),
                         status="EXPLORATORY R3")
                rep.append(r)
                for ds, x in q.iterrows():
                    per.append(dict(benchmark=bench, n=n, dataset=ds, encoder=LNAME[fam], B_pre=x.B_pre,
                                    B_twin=x.B_rand, G_cond=x.G_cond, G_alone=x.G_alone, w_pre=x.w_pre,
                                    w_twin=x.w_rand))
    rep = pd.DataFrame(rep)
    per = pd.DataFrame(per)
    # "mean without the largest dataset, as for A4": A4 dropped InsectSound, the largest B(E_pre) contributor
    # (results/a4/m1_without_insectsound_exploratory.csv); here: mean B(E_pre) without the dataset with the
    # largest B(E_pre) for that encoder.
    for i, r in rep.iterrows():
        b = per[(per.benchmark == r.benchmark) & (per.n == r.n) & (per.encoder == r.encoder)].set_index("dataset").B_pre
        rep.loc[i, "B_pre_mean_wo_largest"] = float(b.drop(b.idxmax()).mean())
        rep.loc[i, "largest_dataset"] = b.idxmax()
        if "InsectSound" in b.index:   # A4's exploratory drop (m1_without_insectsound_exploratory.csv)
            rep.loc[i, "B_pre_mean_wo_InsectSound"] = float(b.drop("InsectSound").mean())
    rep.to_csv(OUT / "r3_per_encoder.csv", index=False)
    per.to_csv(OUT / "r3_per_dataset.csv", index=False)
    cols = ["benchmark", "n", "encoder", "n_datasets", "G_alone", "G_cond", "G_cond_lo95", "G_cond_hi95", "B_pre",
            "B_pre_lo95", "B_pre_hi95", "B_twin", "p_signflip", "p_holm", "verdict_prereg", "verdict_A17_2",
            "mean_w_pre", "mean_w_twin", "B_pre_median", "n_B_pre_pos", "B_pre_mean_wo_largest", "largest_dataset", "B_pre_mean_wo_InsectSound"]
    print(rep[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
