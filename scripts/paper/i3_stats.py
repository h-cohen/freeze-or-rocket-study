"""EXPLORATORY I3 statistics (DEVIATIONS X20): MR-Hydra as R, built like SE1 (07_stage2.se_frames): the "R" arm is
MR-Hydra alone (results/i3 "MRH"), fused arms from results/i3, alone arms from the stored A4 / R-B / A2 rows.

monster: n = 5, A4 functions (24_a4_stats.primary_set / report_row; Holm over the encoders with twins; pc from A4).
all:     R-B summary (rbc_stats style) at budget "all", E_pre only, Holm over 5.
wear:    A2 functions (20_a2_stats.Scorer / encoder_quantities with base MRH; W1 one-sided p, Holm over 9; G_cond
         verdicts with two-sided bootstrap p, Holm over the 9 as A2's primary group).
Output: results/i3/*.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/b"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import monster_set  # noqa: E402

S = import_module("03_stats"); U = import_module("17_uea_stats"); A4 = import_module("24_a4_stats")
I3 = ROOT / "results" / "i3"
FAM_T = ["moment", "mantis", "mantis_plus", "mantis_v2"]
ALLF = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]


def load_i3(tag):
    fs = [f for f in I3.glob(f"*/*~{tag}.csv")]
    d = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    d["n"] = d["n"].astype(str); d["score"] = d.acc * 100; d["probe"] = "linear"
    m = d.block == "MRH"
    d.loc[m, "arm"] = "R"
    d.loc[m, ["block", "family", "variant"]] = ["R", "R", "-"]
    return d


def bstats(B, w):
    m, lo, hi = (lambda c: (c["mean"], c["lo95"], c["hi95"]))(M.mean_ci(B.values, 10000, 0))
    blo, bhi = M.bca_ci(B.values, 10000, seed=20261111)
    big = B.idxmax()
    return dict(n_datasets=len(B), B_pre=m, B_pre_lo95=lo, B_pre_hi95=hi, B_pre_bca_lo95=blo, B_pre_bca_hi95=bhi,
                B_pre_median=B.median(), n_B_pos=int((B > 0).sum()), largest=big, B_pre_wo_largest=B.drop(big).mean(),
                B_pre_wo_WISDM2=B.drop("WISDM2").mean() if "WISDM2" in B.index else np.nan, mean_w_pre=w,
                p_signflip=M.signflip_test(B.values, 100000, seed=0))


def monster():
    names = monster_set()
    a4, _ = A4.load()
    a4 = a4[(a4.probe == "linear") & (a4.n == "5") & (a4.arm == "alone") & a4.family.isin(ALLF)]
    i3 = load_i3("n5"); i3 = i3[i3.dataset.isin(names)]
    df = pd.concat([i3[i3.arm.isin(["R", "fused"])], a4], ignore_index=True)
    lin = U.pdf_for(df, "linear")
    done = A4.complete(lin, FAM_T)
    linP = lin[lin.dataset.isin(done)]
    pc = True   # A4 positive control at n = 5 (results/a4/summary.json), as SE1 takes Stage 1's
    prim = A4.primary_set(linP, "5", FAM_T, pc, "I3 MR-Hydra as R (Holm over 4)")
    rows = []
    R, a, f, w = S.wide(linP, "5")
    for fam in FAM_T:
        r = A4.report_row(linP, "5", fam, prim)
        B = (f[f"{fam}__pre"] - R).dropna()
        r.update({k: v for k, v in bstats(B, w[f"{fam}__pre"].mean()).items() if k not in ("n_datasets",)})
        rows.append(r)
    # Chronos-T5: B(E_pre) only (twins cut, X20)
    dch = lin[lin.dataset.isin(done)]
    R, a, f, w = S.wide(dch, "5")
    if "chronos__pre" in f:
        B = (f["chronos__pre"] - R).dropna()
        rows.append(dict(encoder="chronos", n="5", **bstats(B, w["chronos__pre"].mean()),
                         acc_R=R[B.index].mean(), acc_E_pre=a.loc[B.index, "chronos__pre"].mean(),
                         acc_R_E_pre=f.loc[B.index, "chronos__pre"].mean(), status="B(E_pre) only; twins cut (X20)"))
    t = pd.DataFrame(rows)
    t["datasets"] = len(done); t["missing"] = ";".join(sorted(set(names) - set(done)))
    t.to_csv(I3 / "i3_monster_n5_per_encoder.csv", index=False)
    per = (f.sub(R, axis=0)).reset_index()
    per.to_csv(I3 / "i3_monster_n5_per_dataset_B.csv", index=False)
    # check: MR-Hydra alone reproduces A4's stored mr_hydra alone rows
    a4m = A4.load()[0]; a4m = a4m[(a4m.block == "mr_hydra") & (a4m.arm == "alone") & (a4m.n == "5") & (a4m.probe == "linear")]
    chk = i3[i3.arm == "R"].merge(a4m, on=["dataset", "n", "draw"], suffixes=("", "_a4"))
    chk["diff"] = chk.acc - chk.acc_a4
    print("MRH vs A4 mr_hydra alone: rows", len(chk), "max |diff|", chk["diff"].abs().max())
    chk[["dataset", "draw", "acc", "acc_a4", "diff"]].to_csv(I3 / "i3_check_mrh_vs_a4.csv", index=False)
    print(t.round(3).to_string(index=False))
    return t


def all_budget():
    BS = import_module("bstats")
    i3 = load_i3("all"); i3 = i3[i3.dataset.isin(monster_set())]
    rb = BS.load_dir(ROOT / "results" / "rb")
    rb = rb[(rb.probe == "linear") & (rb.n.astype(str) == "all")].copy(); rb["score"] = rb.acc * 100
    R = i3[i3.arm == "R"].groupby("dataset").score.mean()
    f = i3[i3.arm == "fused"].groupby(["dataset", "block"]).score.mean().unstack()
    w = i3[i3.arm == "fused"].groupby(["dataset", "block"]).w.mean().unstack()
    a = rb[rb.arm == "alone"].groupby(["dataset", "block"]).score.mean().unstack()
    rows = []
    for fam in ALLF:
        b = f"{fam}__pre"
        if b not in f:
            continue
        B = (f[b] - R).dropna()
        r = dict(encoder=fam, acc_R=R[B.index].mean(), acc_E_pre=a.loc[B.index, b].mean(), acc_R_E_pre=f.loc[B.index, b].mean(),
                 **bstats(B, w.loc[B.index, b].mean()))
        r["B_R_given_E_pre"] = (f.loc[B.index, b] - a.loc[B.index, b]).mean()
        rows.append(r)
    t = pd.DataFrame(rows); t["p_holm"] = M.holm(t.p_signflip.values)
    rbm = rb[rb.block == "mr_hydra"]; rbm = rbm[rbm.arm == "alone"].set_index("dataset").acc
    mr = i3[i3.arm == "R"].set_index("dataset").acc
    print("MRH(all) vs R-B mr_hydra alone: max |diff|", (mr - rbm.reindex(mr.index)).abs().max())
    t.to_csv(I3 / "i3_monster_all_per_encoder.csv", index=False)
    print(t.round(3).to_string(index=False))


def wear():
    A2 = import_module("20_a2_stats")
    rows, Q = [], {}
    for ds in ("capture24", "hhar", "pamap2"):
        sc = A2.Scorer(ds)
        for fam in ("mantis", "mantis_plus", "mantis_v2"):
            q = A2.encoder_quantities(sc, fam, base_root=I3, fused_root=I3, base_block="MRH")
            Q[ds, fam] = q
            ws = pd.concat(pd.read_csv(p) for p in I3.glob(f"{ds}__f*/{fam}__pre~n5.csv")).w.mean()
            wt = pd.concat(pd.read_csv(p) for t in A2.TWINS for p in I3.glob(f"{ds}__f*/{fam}__{t}~n5.csv")).w.mean()
            e = q["B_pre"]
            rows.append(A2.report_rows(ds, fam, q, n="5", mean_w_pre=ws, mean_w_twin=wt,
                                       p_one_sided_B_pre=(np.sum(e.bs <= 0) + 1) / (len(e.bs) + 1),
                                       p_boot_G_cond=min(1.0, 2 * min((q["G_cond"].bs <= 0).mean(), (q["G_cond"].bs >= 0).mean()))))
    t = pd.DataFrame(rows)
    t["p_holm_B_pre_W1"] = M.holm(t.p_one_sided_B_pre.values)
    t["p_holm_G_cond"] = M.holm(t.p_boot_G_cond.values)
    pc = {r.dataset: bool(r.lo95 > 0) for r in pd.read_csv(ROOT / "results/a2/controls.csv").query("quantity == 'B(hydra)'").itertuples()}
    t["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                     r.p_holm_G_cond, pc[r.dataset]) for r in t.itertuples()]
    t["bca_rejects"] = (t.G_cond_bca_lo95 > 0) | (t.G_cond_bca_hi95 < 0)
    t["verdict_A17_2"] = [v if ((p < 0.05) == b or v not in ("adds beyond MiniRocket", "does not add"))
                          else "inconclusive (test-sensitive)" for v, p, b in zip(t.verdict_prereg, t.p_holm_G_cond, t.bca_rejects)]
    t.to_csv(I3 / "i3_wearables_n5.csv", index=False)
    print(t[["dataset", "encoder", "acc_R", "G_alone", "G_cond", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_twin",
             "p_holm_B_pre_W1", "p_holm_G_cond", "verdict_prereg", "verdict_A17_2", "mean_w_pre"]].round(3).to_string(index=False))


if __name__ == "__main__":
    for w in sys.argv[1:] or ["monster", "all", "wear"]:
        {"monster": monster, "all": all_budget, "wear": wear}[w]()
