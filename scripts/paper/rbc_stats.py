"""EXPLORATORY R-B and R-C statistics (DEVIATIONS X19).

rb: results/rb -> results/rb/rb_per_encoder.csv, rb_per_dataset.csv; per-dataset rows (budget = all) appended to
    results/paper/per_dataset_all_rb.csv (per_dataset_all.csv gets a `budget` column; existing rows budget = "5").
rc: results/rc -> results/rc/rc_per_encoder.csv, rc_per_dataset.csv.
Means: percentile 10,000 resamples seed 0 (M.mean_ci), BCa 10,000 seed 20261111 (M.bca_ci); sign-flip 100,000 seed 0
(M.signflip_test); TOST +/-1 as B6b (one-sided sign-flips of d + 1 and 1 - d). Tie |diff| < 0.005 points.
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

BS = import_module("bstats")
TIE = 0.005
NAME = {"moment__pre": "MOMENT", "mantis__pre": "Mantis-8M", "mantis_plus__pre": "Mantis+", "mantis_v2__pre": "MantisV2",
        "chronos__pre": "Chronos-T5", "mantis__L2pre": "Mantis-8M@L2", "mantis_plus__L1pre": "Mantis+@L1",
        "mantis_v2__L2pre": "MantisV2@L2", "hydra": "Hydra", "mr_hydra": "MR-Hydra"}
PRIM = ["moment__pre", "mantis__pre", "mantis_plus__pre", "mantis_v2__pre", "chronos__pre"]
LB = ["mantis__L2pre", "mantis_plus__L1pre", "mantis_v2__L2pre"]


U = import_module("17_uea_stats")
one_sided_p = U.one_sided_p   # the B6b TOST helper


def ci_all(x):
    c = M.mean_ci(np.asarray(x, float), 10000, 0)
    b = M.bca_ci(np.asarray(x, float), 10000, seed=20261111)
    return c["mean"], c["lo95"], c["hi95"], b[0], b[1]


def wtl(x):
    x = np.asarray(x, float)
    return int((x >= TIE).sum()), int((np.abs(x) < TIE).sum()), int((x <= -TIE).sum())


def rb():
    d = BS.load_dir(ROOT / "results" / "rb")
    d = d[(d.probe == "linear") & (d.n == "all") & d.dataset.isin(monster_set())].copy()
    d["score"] = d.acc * 100
    R = d[d.arm == "R"].groupby("dataset").score.mean()
    a = d[d.arm == "alone"].groupby(["dataset", "block"]).score.mean().unstack()
    f = d[d.arm == "fused"].groupby(["dataset", "block"]).score.mean().unstack()
    w = d[d.arm == "fused"].groupby(["dataset", "block"]).w.mean().unstack()
    per, rows = [], []
    for b in PRIM + LB + ["hydra", "mr_hydra"]:
        ds = f[b].dropna().index.intersection(R.index)
        B = f.loc[ds, b] - R[ds]
        for x in ds:
            per.append(dict(benchmark="MONSTER", budget="all", dataset=x, encoder=NAME[b],
                            row_type="reference" if b in ("hydra", "mr_hydra") else "encoder", score_type="accuracy",
                            units=1, acc_R=R[x], acc_E_pre=a.loc[x, b], acc_R_E_pre=f.loc[x, b], B_pre=B[x],
                            B_R_given_E_pre=f.loc[x, b] - a.loc[x, b], mean_w_pre=w.loc[x, b],
                            source=f"results/rb/{x}__f0/{b}.csv"))
        m, lo, hi, blo, bhi = ci_all(B)
        big = B.idxmax()
        r = dict(encoder=NAME[b], n_datasets=len(ds), acc_R=R[ds].mean(), acc_E_pre=a.loc[ds, b].mean(),
                 acc_R_E_pre=f.loc[ds, b].mean(), B_pre=m, B_pre_lo95=lo, B_pre_hi95=hi, B_pre_bca_lo95=blo,
                 B_pre_bca_hi95=bhi, B_R_given_E_pre=(f.loc[ds, b] - a.loc[ds, b]).mean(), B_pre_median=B.median(),
                 n_B_pos=int((B > 0).sum()), B_pre_mean_wo_largest=B.drop(big).mean(), largest=big,
                 B_pre_mean_wo_WISDM2=B.drop("WISDM2").mean() if "WISDM2" in B.index else np.nan,
                 mean_w=w.loc[ds, b].mean(), p_signflip=M.signflip_test(B.values, 100000, seed=0))
        r["p_tost_lower"] = one_sided_p(B.values + 1.0)          # H1: mean > -1
        r["p_tost_upper"] = one_sided_p(1.0 - B.values)          # H1: mean < +1
        rows.append(r)
    t = pd.DataFrame(rows)
    for grp in (PRIM, LB):
        m = t.encoder.isin([NAME[b] for b in grp])
        t.loc[m, "p_holm"] = M.holm(t.loc[m, "p_signflip"].values)
        t.loc[m, "p_tost_holm"] = M.holm(np.maximum(t.loc[m, "p_tost_lower"], t.loc[m, "p_tost_upper"]).values)
        t.loc[m, "holm_family"] = "5 primary" if grp is PRIM else "3 @L"
    t["equivalent_pm1"] = t.p_tost_holm < 0.05
    t.to_csv(ROOT / "results" / "rb" / "rb_per_encoder.csv", index=False)
    p = pd.DataFrame(per)
    p.to_csv(ROOT / "results" / "rb" / "rb_per_dataset.csv", index=False)
    allt = pd.read_csv(ROOT / "results" / "paper" / "per_dataset_all.csv")
    if "budget" not in allt:
        allt.insert(3, "budget", "5")
    allt = allt[allt.budget.astype(str) != "all"]
    allt = pd.concat([allt, p], ignore_index=True)
    allt.to_csv(ROOT / "results" / "paper" / "per_dataset_all.csv", index=False)
    print(t.round(3).to_string(index=False))


def rc():
    from freeze_or_rocket.units import all_unit_keys
    names = [k[0] for k in all_unit_keys("A")]
    d = BS.load_dir(ROOT / "results" / "rc")
    d = d[d.dataset.isin(names)].copy()
    d["score"] = d.acc * 100
    d["ft"] = d.acc_FT * 100
    st = BS.load_dir(ROOT / "results" / "audit", "*__f0/*.csv")
    st = st[(st.track == "A") & (st.probe == "linear") & st.dataset.isin(names)].copy()
    st["score"] = st.acc * 100
    per, rows = [], []
    for enc in ("mantis", "mantis_v2"):
        for n in ("5", "all"):
            q = d[(d.n == n) & (d.block.isin(["R", f"{enc}__ft"]))]
            # R rows exist once per (enc, draw) file; keep the rows of this encoder's files
            files = d[(d.n == n) & (d.block == f"{enc}__ft")][["dataset", "draw"]].drop_duplicates()
            if not len(files):
                continue
            g = []
            for (ds, dr), _ in files.groupby(["dataset", "draw"]):
                x = d[(d.dataset == ds) & (d.draw == dr) & (d.n == n)]
                xe = x[x.block == f"{enc}__ft"]
                R = x[x.arm == "R"].score.iloc[0]
                s = st[(st.dataset == ds) & (st.n == n) & (st.draw == dr)]
                Rs = s[s.arm == "R"].score
                fpre = s[(s.block == f"{enc}__pre") & (s.arm == "fused")].score
                g.append(dict(dataset=ds, draw=dr, acc_R=R, acc_FT=xe.ft.iloc[0],
                              acc_E_ft=xe[xe.arm == "alone"].score.iloc[0],
                              acc_R_E_ft=xe[xe.arm == "fused"].score.iloc[0], w=xe[xe.arm == "fused"].w.iloc[0],
                              R_stage1=Rs.iloc[0] if len(Rs) else np.nan,
                              B_pre=(fpre.iloc[0] - Rs.iloc[0]) if len(fpre) and len(Rs) else np.nan))
            g = pd.DataFrame(g)
            u = g.groupby("dataset").mean(numeric_only=True)
            u["FT_minus_R"] = u.acc_FT - u.acc_R
            u["B_ft"] = u.acc_R_E_ft - u.acc_R
            u["B_ft_minus_B_pre"] = u.B_ft - u.B_pre
            u["n_draws"] = g.groupby("dataset").size()
            u = u[u.n_draws == (10 if n == "5" else 1)]   # only datasets with every draw (R-C stopped at its cap)
            for ds, x in u.iterrows():
                per.append(dict(encoder=enc, n=n, dataset=ds, **x.to_dict()))
            r = dict(encoder=enc, n=n, n_datasets=len(u), mean_draws=u.n_draws.mean(),
                     R_mismatch_vs_stage1=float(np.nanmax(np.abs(g.acc_R - g.R_stage1))))
            for k in ("FT_minus_R", "B_ft", "B_ft_minus_B_pre"):
                m, lo, hi, blo, bhi = ci_all(u[k].dropna())
                r.update({k: m, f"{k}_lo95": lo, f"{k}_hi95": hi, f"{k}_bca_lo95": blo, f"{k}_bca_hi95": bhi,
                          f"p_{k}": M.signflip_test(u[k].dropna().values, 100000, seed=0)})
            for k, lab in (("FT_minus_R", "ft"), ("B_ft", "fused")):
                r[f"win_{lab}"], r[f"tie_{lab}"], r[f"loss_{lab}"] = wtl(u[k])
            r["acc_FT"], r["acc_E_ft"], r["acc_R"], r["mean_w"] = u.acc_FT.mean(), u.acc_E_ft.mean(), u.acc_R.mean(), u.w.mean()
            rows.append(r)
    t = pd.DataFrame(rows)
    for n in t.n.unique():
        m = t.n == n
        for k in ("FT_minus_R", "B_ft", "B_ft_minus_B_pre"):
            t.loc[m, f"p_{k}_holm"] = M.holm(t.loc[m, f"p_{k}"].values)
    t.to_csv(ROOT / "results" / "rc" / "rc_per_encoder.csv", index=False)
    pd.DataFrame(per).to_csv(ROOT / "results" / "rc" / "rc_per_dataset.csv", index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    {"rb": rb, "rc": rc}[sys.argv[1]]()
