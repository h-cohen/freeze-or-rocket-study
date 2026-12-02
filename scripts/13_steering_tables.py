"""Tables requested by the paper-writing side (steering message of 2026-11-16, item 6). No new model
fits: every number is read from Stage 1 (results/audit), Stage 2, X1/X2 outputs and re-summarised.
Points (x 100). Intervals: percentile bootstrap over datasets (10,000, seed 0) unless a column says BCa.
Output: results/steering/6<letter>_*.csv
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import glob
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT  # noqa: E402

S3 = import_module("03_stats")
OUT = ROOT / "results" / "steering"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
NS = ["1", "5", "10", "20", "all"]


def ci(x, bca=False, **kw):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    r = M.mean_ci(x, 10000, 0)
    out = dict(**kw, n_units=r["n"], mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"])
    if bca:
        b = M.bca_ci(x, 10000, seed=20261111)
        out["bca_lo95"], out["bca_hi95"] = b
    return out


def stage1_A():
    st = S3.load_all()
    return st[st.track == "A"]


# ------------------------------------------------------------------ 6a
def t6a(A):
    pdf = S3.per_dataset(A, "linear")
    prim = pd.read_csv(ROOT / "results" / "stats" / "primary_trackA.csv")
    prim = prim[prim.set == "all"]
    rows = []
    for n in NS:
        for fam in ENC:
            q = S3.quantities(pdf, n, fam)
            base = dict(encoder=fam, track="A", n=n, probe="linear")
            for col, name in [("R", "acc(R)"), ("alone_pre", "acc(E_pre)"), ("alone_rand", "acc(E_twin)"),
                              ("fused_pre", "acc(R+E_pre)"), ("fused_rand", "acc(R+E_twin)"),
                              ("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)"), ("G_alone", "G_alone"),
                              ("w_pre", "mean chosen w (pretrained; weight on R)"),
                              ("w_rand", "mean chosen w (twins; weight on R)")]:
                rows.append(ci(q[col], bca=col in ("B_pre", "B_rand"), quantity=name, **base))
            p = prim[(prim.encoder == fam) & (prim.n == n)].iloc[0]
            rows.append(dict(**base, quantity="G_cond", n_units=p.n_datasets, mean=p.G_cond, lo95=p.G_cond_lo95,
                             hi95=p.G_cond_hi95, bca_lo95=p.G_cond_bca_lo95, bca_hi95=p.G_cond_bca_hi95,
                             p_signflip_raw=p.p_signflip, p_holm=p.p_holm, verdict_prereg=p.verdict_prereg,
                             verdict_A17_2=p.verdict))
            rows.append(dict(**base, quantity="share of datasets where R+E_pre beats all five twins",
                             n_units=len(q), mean=q.beats_all_twins.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "6a_trackA_linear.csv", index=False)
    # dataset counts and common subset
    sets = {n: set(S3.quantities(pdf, n, "moment").index) for n in NS}
    common = set.intersection(*sets.values())
    cnt = [dict(n=n, n_datasets=len(s)) for n, s in sets.items()] + [dict(n="common to all n", n_datasets=len(common))]
    pd.DataFrame(cnt).to_csv(OUT / "6a_dataset_counts.csv", index=False)
    (OUT / "6a_common_subset.txt").write_text("\n".join(sorted(common)) + "\n")
    # same table on the common subset (G_cond, B_pre, B_rand)
    rows = []
    for n in NS:
        for fam in ENC:
            q = S3.quantities(pdf, n, fam).loc[sorted(common)]
            for col in ("B_pre", "B_rand", "G_alone", "G_cond"):
                rows.append(ci(q[col], encoder=fam, track="A", n=n, probe="linear", subset="common", quantity=col))
    pd.DataFrame(rows).to_csv(OUT / "6a_trackA_linear_common_subset.csv", index=False)
    return pdf


# ------------------------------------------------------------------ 6b, 6c
def t6bc(A):
    v = pd.read_csv(ROOT / "results" / "stats" / "validity_trackA.csv")
    v = v[v.set == "all"]
    v[v.label.str.match(r"B\((hydra|catch22|quant|mr_hydra)\)")].to_csv(OUT / "6b_positive_controls.csv", index=False)
    pl = v[v.label.str.contains("planted") | v.label.str.contains("gamma")].copy()
    pl.to_csv(OUT / "6c_planted.csv", index=False)
    # standalone accuracy of each planted block and chance, per n
    pdf = S3.per_dataset(A, "linear")
    el = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False).set_index("name")
    rows = []
    for n in NS:
        R, a, f, w = S3.wide(pdf, n)
        for g in (0, 0.5, 1, 2, 4, 8):
            b = f"planted__g{g}"
            if b in a:
                x = a[b].dropna()
                rows.append(ci(x, n=n, gamma=g, quantity="acc(planted alone)"))
        ds = R.dropna().index
        rows.append(ci(100 / el.loc[ds, "n_classes"].astype(float), n=n, gamma="-",
                       quantity="chance = mean over datasets of 100 / number of classes"))
    pd.DataFrame(rows).to_csv(OUT / "6c_planted_standalone_and_chance.csv", index=False)


# ------------------------------------------------------------------ 6d
def t6d():
    S2 = import_module("07_stage2")
    sens = pd.read_csv(ROOT / "results" / "sensitivity.csv")
    rows = []
    for label, d, note in S2.se_frames():
        pdf = S3.per_dataset(d, "linear")
        for fam in ENC:
            q = S3.quantities(pdf, "5", fam)
            s = sens[(sens.se == label) & (sens.encoder == fam)].iloc[0]
            base = dict(se=label, encoder=fam, n="5", probe="linear")
            rows.append(dict(**base, quantity="G_cond", n_units=s.n_datasets, mean=s.G_cond, lo95=s.G_cond_lo95,
                             hi95=s.G_cond_hi95, bca_lo95=s.G_cond_bca_lo95, bca_hi95=s.G_cond_bca_hi95,
                             p_signflip_raw=s.p_signflip, p_holm=s.p_holm, verdict_prereg=s.verdict_prereg,
                             verdict_A17_2=s.verdict))
            for col, name in [("G_alone", "G_alone"), ("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)"),
                              ("R", "acc(baseline)"), ("w_pre", "mean w pretrained"), ("w_rand", "mean w twins")]:
                rows.append(ci(q[col], bca=col in ("B_pre", "B_rand"), quantity=name, **base))
    pd.DataFrame(rows).to_csv(OUT / "6d_stage2.csv", index=False)


# ------------------------------------------------------------------ 6e
def t6e():
    c = pd.read_csv(ROOT / "results" / "x2" / "c1_asymmetry.csv")
    c[c.track == "A"].to_csv(OUT / "6e_c1_trackA.csv", index=False)
    c[c.track == "B"].to_csv(OUT / "6e_c1_trackB.csv", index=False)


# ------------------------------------------------------------------ 6f
def t6f(A):
    fs = [f for f in glob.glob(str(ROOT / "results" / "x2" / "c2" / "*.csv")) if ".tmp." not in f]
    d = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    d = d[(d.track == "A") & (d.m.astype(str).isin(["all", "-"]))]
    d["family"] = d.block.str.split("__").str[0]
    d["kind"] = d.block.str.split("__").str[1].map(lambda v: "twins" if v.startswith("twin") else v)
    per = d.groupby(["dataset", "family", "kind", "quantity"]).score.mean().reset_index()
    r2 = d[d.quantity == "X_hat alone"].groupby(["dataset", "family", "kind"]).r2.mean().reset_index()
    ds66 = sorted(d.dataset.unique())
    pdf = S3.per_dataset(A, "linear")
    R, a, f, w = S3.wide(pdf, "5")
    el = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False).set_index("name")
    chance = 100 / el.loc[ds66, "n_classes"].astype(float)
    rows = [ci(chance, quantity="chance (100 / classes)", encoder="-", kind="-"),
            ci(R.reindex(ds66), quantity="acc(R)", encoder="-", kind="-")]
    for fam in ENC:
        for kind, cols in (("pre", [f"{fam}__pre"]), ("twins", [f"{fam}__{t}" for t in TWINS])):
            rows.append(ci(a.reindex(ds66)[cols].mean(1), quantity="acc(X) alone", encoder=fam, kind=kind))
            rr = r2[(r2.family == fam) & (r2.kind == kind)].set_index("dataset").r2
            rows.append(dict(ci(rr, quantity="held-out R^2 of X from R", encoder=fam, kind=kind)))
            for qn in ("X_hat alone", "X_res alone", "R + X_res"):
                x = per[(per.family == fam) & (per.kind == kind) & (per.quantity == qn)].set_index("dataset").score
                rows.append(ci(x, quantity=f"acc({qn})", encoder=fam, kind=kind))
                if qn == "X_res alone":
                    rows.append(ci(x - chance.reindex(x.index), quantity="acc(X_res alone) - chance",
                                   encoder=fam, kind=kind))
        x = per[(per.family == fam) & (per.kind == "randproj")].set_index("dataset").score
        rows.append(ci(x, quantity="acc(random projection of R to the width of X) alone", encoder=fam,
                       kind="calibration"))
    pd.DataFrame(rows).to_csv(OUT / "6f_c2_trackA_large_fit.csv", index=False)


# ------------------------------------------------------------------ 6g
def t6g(A):
    res = pd.read_csv(ROOT / "results" / "secondary" / "residual.csv")
    res[res.track == "A"].to_csv(OUT / "6g_residual_G_perp.csv", index=False)
    d = A[(A.probe == "resid") & (A.n == "5") & (A.arm == "alone")]
    rows = []
    for fam in ENC:
        x = d[d.family == fam]
        sc = x.groupby(["dataset", "block"]).score.mean().unstack()
        pre = sc[[c for c in sc.columns if "twin" not in c]].mean(1)
        tw = sc[[c for c in sc.columns if "twin" in c]].mean(1)
        rows.append(ci(pre, encoder=fam, quantity="acc(residual of E_pre) alone"))
        rows.append(ci(tw, encoder=fam, quantity="acc(residual of E_twin) alone"))
    pd.DataFrame(rows).to_csv(OUT / "6g_residual_accuracies.csv", index=False)


# ------------------------------------------------------------------ 6h, 6i, 6j, 6k
def t6hijk(A):
    pd.read_csv(ROOT / "results" / "exploratory" / "e2_pre_vs_free_block.csv").to_csv(OUT / "6h_e2.csv", index=False)
    pd.read_csv(ROOT / "results" / "secondary" / "practical_vs_mrhydra.csv").to_csv(OUT / "6h_7_3_5.csv", index=False)
    pd.read_csv(ROOT / "results" / "secondary" / "published_contrast.csv").to_csv(OUT / "6h_7_3_8.csv", index=False)
    e3 = pd.read_csv(ROOT / "results" / "exploratory" / "e3_support_signals.csv")
    e3.to_csv(OUT / "6i_e3.csv", index=False)
    # 6j nonlinear probe (256 PCs), n = 5
    pdf = S3.per_dataset(A, "nonlinear")
    nl = pd.read_csv(ROOT / "results" / "stats" / "nonlinear_trackA.csv")
    nl = nl[(nl.n.astype(str) == "5") & (nl.set == "all")]
    lin = S3.per_dataset(A[A.draw.isin([0, 1, 2])], "linear")   # same draws as TabPFN (0-2)
    Rlin = S3.wide(lin, "5")[0]
    rows = []
    for fam in ENC:
        q = S3.quantities(pdf, "5", fam)
        p = nl[nl.encoder == fam].iloc[0]
        base = dict(encoder=fam, track="A", n="5", probe="TabPFN-3.5, R 256 PCs + X 64 PCs")
        for col, name in [("R", "acc(R)"), ("alone_pre", "acc(E_pre)"), ("alone_rand", "acc(E_twin)"),
                          ("fused_pre", "acc(R+E_pre)"), ("fused_rand", "acc(R+E_twin)"),
                          ("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)")]:
            rows.append(ci(q[col], quantity=name, **base))
        rows.append(dict(**base, quantity="G_cond", n_units=p.n_datasets, mean=p.G_cond, lo95=p.G_cond_lo95,
                         hi95=p.G_cond_hi95, p_holm=p.p_holm, verdict_prereg=p.verdict_prereg,
                         verdict_A17_2=p.verdict))
        rows.append(ci(q.fused_pre - Rlin.reindex(q.index), quantity="acc(TabPFN R+E_pre) - acc(linear R)", **base))
        rows.append(ci(q.R - Rlin.reindex(q.index), quantity="acc(TabPFN R) - acc(linear R)", **base))
    pd.DataFrame(rows).to_csv(OUT / "6j_nonlinear_256pc.csv", index=False)
    tb = pd.read_csv(ROOT / "results" / "stats" / "trackB_n5.csv")
    tb["positive_definition"] = "G_cond > 0 and Holm p < 0.05 (primary family of 20)"
    tb["positive"] = (tb.G_cond > 0) & (tb.p_holm < 0.05)
    tb.to_csv(OUT / "6k_trackB_gcond.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = stage1_A()
    todo = sys.argv[1:] or ["a", "bc", "d", "e", "f", "g", "hijk"]
    for t in todo:
        fn = {"a": t6a, "bc": t6bc, "d": lambda _: t6d(), "e": lambda _: t6e(), "f": t6f, "g": t6g,
              "hijk": t6hijk}[t]
        fn(A)
        print(t, "done", flush=True)


if __name__ == "__main__":
    main()
