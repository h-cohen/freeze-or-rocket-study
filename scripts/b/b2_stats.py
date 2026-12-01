"""B2 (EXPLORATORY, DEVIATIONS X15) on the four original wearables (uci_har, mhealth, harth, wisdm).

a: the A2b design. D = mean over 4 datasets x 3 Mantis encoders of B(E_pre); subject split = Stage 1 results
   (results/audit; subject resampling, seeds 100 + i), window split = results/b2a (<ds>_win units; window
   resampling, seeds 200 + i); 2,000 each, independent; percentile interval of the ratio D_window / D_subject;
   the A2b reading rule applied descriptively.  -> results/b2/b2a.csv, b2a_cells.csv
b: no per-window z-normalisation (<ds>_raw units, results/b2b): acc(R), acc(E_pre), B(E_pre), B(E_twin), G_cond for
   the 5 primary and 3 new encoders, B of Hydra / Catch22 / QUANT / MR-Hydra / planted, next to the z-normalised
   Stage 1 values (results/audit). Pooled macro-F1, subject bootstrap 2,000 (seed 0), percentile and BCa;
   Holm over the 5 primary x 4 datasets and over the 3 new x 4.  -> results/b2/b2b.csv, b2b_reference.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b")); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import b2_patch  # noqa: E402

b2_patch.apply()
import bstats as BS  # noqa: E402

A2 = import_module("20_a2_stats")
OUT = ROOT / "results" / "b2"
DS = ("uci_har", "mhealth", "harth", "wisdm")
MANTIS = ("mantis", "mantis_plus", "mantis_v2")
PRIM = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
NEW = ["chronos2", "timesfm", "toto"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def b2a():
    rootw = ROOT / "results" / "b2a"
    scs = {ds: A2.Scorer(ds, seed=100 + i) for i, ds in enumerate(DS)}
    wscs = {ds: A2.Scorer(f"{ds}_win", cluster="window", seed=200 + i) for i, ds in enumerate(DS)}
    sub = {(ds, f): A2.encoder_quantities(scs[ds], f)["B_pre"] for ds in DS for f in MANTIS}
    win = {(ds, f): BS.tb_quantities(wscs[ds], rootw, f)["B_pre"] for ds in DS for f in MANTIS}
    Dsub, Dwin = A2.Est.mean(list(sub.values())), A2.Est.mean(list(win.values()))
    ratio = Dwin.bs / Dsub.bs
    rlo, rhi = np.percentile(ratio, [2.5, 97.5])
    slo, shi = Dsub.pct()
    if slo <= 0 <= shi or rlo <= 0.5 <= rhi:
        rd = "undecided"
    elif rhi < 0.5:
        rd = "interval entirely below 0.5: unseen subjects carry the exception"
    else:
        rd = "interval entirely at or above 0.5: unseen subjects do not carry the exception"
    r = dict(D_subject=Dsub.pt, D_subject_lo95=slo, D_subject_hi95=shi, D_subject_bca=str(Dsub.bca()),
             D_window=Dwin.pt, D_window_lo95=Dwin.pct()[0], D_window_hi95=Dwin.pct()[1],
             ratio=Dwin.pt / Dsub.pt, ratio_lo95=float(rlo), ratio_hi95=float(rhi),
             reading_descriptive=rd, label="EXPLORATORY B2a")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r]).to_csv(OUT / "b2a.csv", index=False)
    cells = [e.row(dataset=ds, encoder=f, split="subject") for (ds, f), e in sub.items()] + \
            [e.row(dataset=ds, encoder=f, split="window") for (ds, f), e in win.items()]
    pd.DataFrame(cells).to_csv(OUT / "b2a_cells.csv", index=False)
    print(pd.DataFrame([r]).round(3).T.to_string())
    print(pd.DataFrame(cells).round(2).to_string(index=False))


def b2b():
    rootr = ROOT / "results" / "b2b"
    rows, ref = [], []
    for ds in DS:
        scr, scz = A2.Scorer(f"{ds}_raw"), A2.Scorer(ds)
        Rr = scr.score(rootr, "R", "R")
        for fam in PRIM + NEW:
            try:
                q = BS.tb_quantities(scr, rootr, fam)
            except KeyError as e:
                print("missing", ds, fam, e); continue
            r = BS.tb_row(ds, fam, q, family="primary" if fam in PRIM else "new", input="raw (no z-norm)")
            try:
                z = A2.encoder_quantities(scz, fam)
                r.update(znorm_acc_R=z["acc_R"].pt, znorm_acc_E_pre=z["acc_E_pre"].pt, znorm_B_pre=z["B_pre"].pt,
                         znorm_B_twin=z["B_twin"].pt, znorm_G_cond=z["G_cond"].pt)
            except KeyError:
                pass
            rows.append(r)
        for b in ("hydra", "catch22", "quant", "mr_hydra", "planted__g1"):
            try:
                e = scr.score(rootr, b, "fused") - Rr
                ref.append(e.row(dataset=ds, block=b, p=BS.boot_p(e), acc_R=Rr.pt,
                                 acc_R_znorm=scz.score(A2.AUD, "R", "R").pt))
            except KeyError as ex:
                print("missing", ds, b, ex)
    t = pd.concat([BS.tb_verdicts(g) for _, g in pd.DataFrame(rows).groupby("family")], ignore_index=True)
    t["label"] = "EXPLORATORY B2b"
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "b2b.csv", index=False)
    pd.DataFrame(ref).to_csv(OUT / "b2b_reference.csv", index=False)
    print(t[["dataset", "encoder", "acc_R", "znorm_acc_R", "acc_E_pre", "znorm_acc_E_pre", "B_pre", "B_pre_lo95",
             "B_pre_hi95", "B_pre_bca_lo95", "B_pre_bca_hi95", "znorm_B_pre", "B_twin", "B_twin_lo95", "B_twin_hi95",
             "G_cond", "G_cond_lo95", "G_cond_hi95", "p_holm_G_cond", "verdict_prereg", "verdict_A17_2"]]
          .round(2).to_string(index=False))
    print(pd.DataFrame(ref).round(2).to_string(index=False))


if __name__ == "__main__":
    {"a": b2a, "b": b2b}[sys.argv[1]]()
