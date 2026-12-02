"""T9: quantities of section 6.7 and decisions of section 7 from results/audit/ (reproducible from files).

Usage:
  python scripts/03_stats.py --stage g1      # pilot: fusion-loss check + timing (writes results/g1.json)
  python scripts/03_stats.py --stage audit   # full: section 7.1, 7.2, Track B (writes results/stats/*)
Accuracy points everywhere (x 100). Track A metric: accuracy; Track B: macro-F1.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT, config_hash, git_commit, load_config  # noqa: E402

ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]  # chronos: A13
OUTSIDE = ["ts2vec"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
GAMMAS = [0, 0.5, 1, 2, 4, 8]  # A11
REF = ["hydra", "catch22", "quant", "mr_hydra"]
STATS = ROOT / "results" / "stats"
# A17.2: skewness of the "Skewed" case of scripts/sim_fpr.py: sqrt(.5)(X1 + X2), Xi centred lognormal(0, 1)
SIM_SKEW = 2 * 0.5 ** 1.5 * (np.e + 2) * np.sqrt(np.e - 1)


def load_all(pattern="*"):
    fs = glob.glob(str(ROOT / "results" / "audit" / pattern / "*.csv"))
    fs = [f for f in fs if not f.endswith(".tmp.csv")]
    df = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    df["n"] = df["n"].astype(str)
    df["score"] = np.where(df.track == "A", df.acc, df.macro_f1) * 100
    return df


def per_dataset(df, probe="linear"):
    """Mean score per (dataset, block, arm, n), averaged over draws (and folds for Track B, as a
    simple point summary; Track B inference uses the pooled-window bootstrap)."""
    d = df[df.probe == probe]
    return d.groupby(["track", "dataset", "block", "family", "variant", "arm", "n"], as_index=False).agg(
        score=("score", "mean"), w=("w", "mean"), k=("score", "size"))


def wide(pdf, n):
    """Per dataset: R, and for each block alone/fused scores and w (fused)."""
    d = pdf[pdf.n == n]
    R = d[d.arm == "R"].set_index("dataset")["score"].rename("R")
    # groupby/unstack (not pivot_table) keeps all-NaN columns, e.g. w of the nonlinear probe
    a = d[d.arm == "alone"].groupby(["dataset", "block"]).score.mean().unstack()
    f = d[d.arm == "fused"].groupby(["dataset", "block"]).score.mean().unstack()
    w = d[d.arm == "fused"].groupby(["dataset", "block"]).w.mean().unstack()
    return R, a, f, w


def quantities(pdf, n, fam):
    R, a, f, w = wide(pdf, n)
    pre = f"{fam}__pre"
    tw = [f"{fam}__{t}" for t in TWINS] if fam != "ts2vec" else [f"ts2vec__{t}" for t in TWINS]
    pres = [pre] if fam != "ts2vec" else ["ts2vec__s0", "ts2vec__s1", "ts2vec__s2"]
    cols = pres + tw
    ok = [c for c in cols if c in f.columns]
    if len(ok) < len(cols):
        missing = sorted(set(cols) - set(ok))
        raise KeyError(f"{fam}: missing blocks {missing}")
    ds = f[cols].dropna().index.intersection(a[cols].dropna().index).intersection(R.dropna().index)
    Rv = R[ds]
    pre_f, pre_a = f.loc[ds, pres].mean(1), a.loc[ds, pres].mean(1)
    tw_f, tw_a = f.loc[ds, tw].mean(1), a.loc[ds, tw].mean(1)
    q = pd.DataFrame({
        "R": Rv, "fused_pre": pre_f, "fused_rand": tw_f, "alone_pre": pre_a, "alone_rand": tw_a,
        "B_pre": pre_f - Rv, "B_rand": tw_f - Rv,
        "G_alone": pre_a - tw_a, "G_cond": pre_f - tw_f, "S": pre_a - Rv,
        "w_pre": w.loc[ds, pres].mean(1), "w_rand": w.loc[ds, tw].mean(1),
        "beats_all_twins": (f.loc[ds, pres].mean(1).values[:, None] > f.loc[ds, tw].values).all(1),
    })
    q["RER_pre"] = np.where(Rv < 99, q.B_pre / (100 - Rv), np.nan)
    q["RER_rand"] = np.where(Rv < 99, q.B_rand / (100 - Rv), np.nan)
    return q


def block_B(pdf, n, block):
    R, a, f, w = wide(pdf, n)
    ds = f[block].dropna().index.intersection(R.dropna().index)
    return pd.DataFrame({"B": f.loc[ds, block] - R[ds], "alone": a.loc[ds, block], "R": R[ds],
                         "w": w.loc[ds, block]})


# ------------------------------------------------------------------ G1
def g1():
    cfg = load_config()
    units = cfg["g1"]["fusion_loss_units"]
    df = load_all()
    df = df[df.dataset.isin(units)]
    out = {"manifest": dict(config_hash=config_hash(), git_commit=git_commit()), "units": units}
    rows = []
    for probe in ("linear_w05", "linear"):
        d = df[(df.probe == probe) & (df.n == "5")]
        pdf = d.groupby(["dataset", "block", "arm"], as_index=False).score.mean()
        R = df[(df.probe == "linear") & (df.n == "5") & (df.arm == "R")].groupby("dataset").score.mean()
        for block in [f"{e}__twin0" for e in ENC] + ["planted__g0"]:
            x = pdf[(pdf.block == block) & (pdf.arm == "fused")].set_index("dataset").score
            B = (x - R[x.index]).reindex(units)
            rows.append(dict(probe=probe, block=block, **{u: round(float(v), 2) for u, v in B.items()},
                             mean_B=round(float(B.mean()), 2),
                             mean_B_UCR=round(float(B.drop("uci_har", errors="ignore").mean()), 2)))
    fl = pd.DataFrame(rows)
    out["fusion_loss"] = fl.to_dict("records")
    lin = fl[fl.probe == "linear"]
    out["fusion_loss_pass"] = bool((lin.mean_B >= cfg["g1"]["fusion_loss_min_B_pts"]).all())
    # all twins (descriptive)
    d = df[(df.probe == "linear") & (df.n == "5") & (df.arm == "fused") & df.variant.astype(str).str.startswith("twin")]
    R = df[(df.probe == "linear") & (df.n == "5") & (df.arm == "R")].groupby("dataset").score.mean()
    allt = d.groupby(["family", "dataset"]).score.mean().unstack()
    out["all_twins_mean_B_learned"] = (allt.sub(R, axis=1)).mean(1).round(2).to_dict()
    (ROOT / "results" / "g1.json").write_text(json.dumps(out, indent=1, default=float))
    print(fl.to_string(index=False))
    print("fusion-loss pass (learned w, mean B >= -1 for every block):", out["fusion_loss_pass"])
    print("all twins, learned w, mean B:", out["all_twins_mean_B_learned"])
    # R alone at full labels on pilots (T8 acceptance)
    full = df[(df.probe == "linear") & (df.arm == "R") & (df.n == "all")].groupby("dataset").score.mean()
    print("R alone, all labels:", full.round(2).to_dict())
    return out


# ------------------------------------------------------------------ Track A: sections 7.1 and 7.2
def ci_row(x, label, **kw):
    r = M.mean_ci(np.asarray(x, float), n_boot=10000, seed=0)
    r["n_datasets"] = r.pop("n")  # "n" is the label budget in these tables
    return dict(label=label, **kw, **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


def validity(pdf, budgets):
    """Section 7.1: positive control (Hydra), planted sensitivity curve, per budget."""
    rows, pc = [], {}
    for n in budgets:
        Bh = block_B(pdf, n, "hydra")
        r = ci_row(Bh.B, "B(hydra)", n=n)
        pc[n] = r["lo95"] > 0
        r["detected"] = pc[n]
        rows.append(r)
        for b in ("catch22", "quant", "mr_hydra"):
            rows.append(ci_row(block_B(pdf, n, b).B, f"B({b})", n=n))
        B0 = block_B(pdf, n, "planted__g0")
        thr = None
        for g in GAMMAS:
            Bg = block_B(pdf, n, f"planted__g{g}")
            ds = Bg.index.intersection(B0.index)
            r = ci_row(Bg.B[ds] - B0.B[ds], f"B(planted g{g}) - B(planted g0)", n=n)
            r["alone_acc_mean"] = round(float(Bg.alone[ds].mean()), 2)
            r["mean_w"] = round(float(Bg.w[ds].mean()), 3)
            if g > 0 and thr is None and r["lo95"] > 0:
                thr = g
            rows.append(r)
        rows.append(dict(label="detection threshold gamma", n=n, mean=thr))
    return pd.DataFrame(rows), pc


def primary(pdf, n, families, pc_detected, exclude=()):
    p2 = pdf[~pdf.dataset.isin(exclude)]
    res = []
    for fam in families:
        q = quantities(p2, n, fam)
        ga, gc = M.mean_ci(q.G_alone), M.mean_ci(q.G_cond)
        p = M.signflip_test(q.G_cond.values, 100000, seed=0)
        bca = M.bca_ci(q.G_cond.values, 10000, seed=20261111)  # A17.2
        r = dict(encoder=fam, n=n, n_datasets=len(q),
                 G_alone=ga["mean"], G_alone_lo95=ga["lo95"], G_alone_hi95=ga["hi95"],
                 G_cond=gc["mean"], G_cond_lo95=gc["lo95"], G_cond_hi95=gc["hi95"],
                 G_cond_lo90=gc["lo90"], G_cond_hi90=gc["hi90"], p_signflip=p,
                 G_cond_bca_lo95=bca[0], G_cond_bca_hi95=bca[1], skew_G_cond=skew(q.G_cond.values, bias=False),
                 MDE=(gc["hi95"] - gc["lo95"]) / 2,
                 B_pre=q.B_pre.mean(), B_rand=q.B_rand.mean(), S=q.S.mean(),
                 frac_beats_all_twins=q.beats_all_twins.mean(), w_pre=q.w_pre.mean(), w_rand=q.w_rand.mean(),
                 RER_pre=np.nanmean(q.RER_pre), RER_rand=np.nanmean(q.RER_rand))
        if ga["lo95"] > 0 or ga["hi95"] < 0:
            s = M.bootstrap_means(q.G_cond.values, 10000, 0) / M.bootstrap_means(q.G_alone.values, 10000, 0)
            r["ratio"] = gc["mean"] / ga["mean"]
            r["ratio_lo95"], r["ratio_hi95"] = M.ci(s)
        res.append(r)
    out = pd.DataFrame(res)
    prim = out.encoder.isin(ENC)
    out.loc[prim, "p_holm"] = M.holm(out.loc[prim, "p_signflip"].values)
    out.loc[~prim, "p_holm"] = np.nan  # outside the family: uncorrected, labelled
    out["family"] = np.where(prim, "primary", "outside family (uncorrected)")
    out["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                       r.p_holm if r.family == "primary" else r.p_signflip, pc_detected)
                             for r in out.itertuples()]
    # A17.2: robustness check; the verdict stands only if sign-flip and BCa agree on rejecting 0
    p_used = np.where(out.family == "primary", out.p_holm, out.p_signflip)
    out["signflip_rejects"] = p_used < 0.05
    out["bca_rejects"] = (out.G_cond_bca_lo95 > 0) | (out.G_cond_bca_hi95 < 0)
    out["tests_agree"] = out.signflip_rejects == out.bca_rejects
    out["verdict"] = [v if (ok or v not in ("adds beyond MiniRocket", "does not add"))
                      else "inconclusive (test-sensitive)"
                      for v, ok in zip(out.verdict_prereg, out.tests_agree)]
    out["skew_sim_skewed"] = SIM_SKEW
    return out


def planted_ratio(pdf, n):
    """Reference value of mean(G_cond)/mean(G_alone) from the planted blocks (g vs g0)."""
    R, a, f, w = wide(pdf, n)
    rows = []
    for g in GAMMAS[1:]:
        b, b0 = f"planted__g{g}", "planted__g0"
        ds = f[[b, b0]].dropna().index
        ga, gc = (a.loc[ds, b] - a.loc[ds, b0]), (f.loc[ds, b] - f.loc[ds, b0])
        rows.append(dict(gamma=g, n=n, G_alone=ga.mean(), G_cond=gc.mean(), ratio=gc.mean() / ga.mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Track B (section 7.2, supporting)
def trackB(df, families, n="5", n_boot=2000):
    from freeze_or_rocket.units import get_unit, trackb_unit_keys

    rows = []
    for ds in sorted(df[df.track == "B"].dataset.unique()):
        keys = [k for k in trackb_unit_keys() if k[0] == ds]
        ys, gs, cls = [], [], set()
        for k in keys:
            u = get_unit(*k)
            ys.append(u.yE[u.probeE]); gs.append(u.gE[u.probeE]); cls |= set(u.classes.tolist())
        y, g, cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        W = M.subject_weights(g, n_boot, 0)

        def pooled(block, arm, probe="linear"):
            """Mean over draws of pooled macro-F1 (point, bootstrap samples)."""
            pts, sams = [], []
            draws = range(10) if n != "all" else [0]
            for d in draws:
                pr = []
                for k in keys:
                    key = f"{probe}|{arm}|{n}|{d}"
                    ud = ROOT / "results" / "audit" / f"{k[0]}__f{k[1]}"
                    for f in [ud / f"{block}.preds.npz"] + sorted(ud.glob(f"{block}~*.preds.npz")):  # A15 split
                        if not f.exists():
                            continue
                        z = np.load(f)
                        if key in z:
                            pr.append(z[key]); break
                    else:
                        raise KeyError(f"{k} {block} {key}")
                pr = np.concatenate(pr)
                pts.append(M.macro_f1(y, pr, cls)); sams.append(M.macro_f1_weighted_batch(y, pr, cls, W))
            return np.mean(pts), np.mean(sams, 0)

        for fam in families:
            pres = [f"{fam}__pre"] if fam != "ts2vec" else [f"ts2vec__s{s}" for s in (0, 1, 2)]
            tws = [f"{fam}__{t}" for t in TWINS]
            fp = [pooled(b, "fused") for b in pres]; ft = [pooled(b, "fused") for b in tws]
            ap = [pooled(b, "alone") for b in pres]; at = [pooled(b, "alone") for b in tws]
            gc = 100 * (np.mean([x[0] for x in fp]) - np.mean([x[0] for x in ft]))
            gcs = 100 * (np.mean([x[1] for x in fp], 0) - np.mean([x[1] for x in ft], 0))
            ga = 100 * (np.mean([x[0] for x in ap]) - np.mean([x[0] for x in at]))
            gas = 100 * (np.mean([x[1] for x in ap], 0) - np.mean([x[1] for x in at], 0))
            p = min(1.0, 2 * min((gcs <= 0).mean(), (gcs >= 0).mean()))
            rows.append(dict(dataset=ds, encoder=fam, n=n, G_cond=gc, G_cond_lo95=np.percentile(gcs, 2.5),
                             G_cond_hi95=np.percentile(gcs, 97.5), G_alone=ga,
                             G_alone_lo95=np.percentile(gas, 2.5), G_alone_hi95=np.percentile(gas, 97.5),
                             p_boot=p, family="primary" if fam in ENC else "outside family (uncorrected)"))
    out = pd.DataFrame(rows)
    prim = out.family == "primary"
    out.loc[prim, "p_holm"] = M.holm(out.loc[prim, "p_boot"].values)
    return out


def headroom(pdf, n, families):
    """7.3.3 + A12 (descriptive): headline quantities by acc(R) < 90 vs >= 90 and by terciles of acc(R)."""
    rows = []
    for fam in families:
        q = quantities(pdf, n, fam)
        q["R90"] = np.where(q.R < 90, "R<90", "R>=90")
        q["tercile"] = pd.qcut(q.R.rank(method="first"), 3, labels=["T1 (low R)", "T2", "T3 (high R)"])
        for col in ("R90", "tercile"):
            for g, d in q.groupby(col, observed=True):
                rows.append(dict(encoder=fam, n=n, split=col, group=str(g), n_datasets=len(d),
                                 **{k: d[k].mean() for k in ["R", "B_pre", "B_rand", "G_alone", "G_cond", "S",
                                                              "RER_pre", "RER_rand", "w_pre", "w_rand"]}))
    for b in REF + [f"planted__g{g}" for g in GAMMAS]:
        Bb = block_B(pdf, n, b)
        Bb["R90"] = np.where(Bb.R < 90, "R<90", "R>=90")
        for g, d in Bb.groupby("R90"):
            rows.append(dict(encoder=b, n=n, split="R90", group=g, n_datasets=len(d), R=d.R.mean(),
                             B_pre=d.B.mean(), w_pre=d.w.mean()))
    return pd.DataFrame(rows)


def mantis_pair(pdf, n, exclude=()):
    """A17.3: paired difference Mantis+ - Mantis-8M in G_cond (identical twins, so twin noise cancels)."""
    p2 = pdf[~pdf.dataset.isin(exclude)]
    qa, qb = quantities(p2, n, "mantis"), quantities(p2, n, "mantis_plus")
    ds = qa.index.intersection(qb.index)
    d = qb.G_cond[ds] - qa.G_cond[ds]
    tw = (qb.fused_rand[ds] - qa.fused_rand[ds]).abs().max()
    return ci_row(d, "G_cond(mantis_plus) - G_cond(mantis)", n=n, max_abs_twin_fused_diff=float(tw))


def audit_stage():
    cfg = load_config()
    df = load_all()
    STATS.mkdir(parents=True, exist_ok=True)
    A = df[df.track == "A"]
    pdf = per_dataset(A, "linear")
    nl = per_dataset(A, "nonlinear")
    budgets = ["1", "5", "10", "20", "all"]
    fams = ENC + (["ts2vec"] if (A.family == "ts2vec").any() else [])
    fam_n = [f for f in fams if f != "ts2vec"]
    sets = [((), "all"), (tuple(cfg["track_a"]["pilots"]), "no_pilots")]  # A17.4
    vals, prims, nls, pairs = [], {}, [], []
    for excl, tag in sets:
        p_set = pdf[~pdf.dataset.isin(excl)]
        val, pc = validity(p_set, budgets)   # positive control recomputed on the same set (A17.4)
        vals.append(val.assign(set=tag))
        for n in budgets:
            pr = primary(pdf, n, fam_n, pc[n], excl)
            if "ts2vec" in fams:
                lf = pdf[pdf.dataset.isin(A[A.family == "ts2vec"].dataset.unique())]
                pr = pd.concat([pr, primary(lf, n, ["ts2vec"], pc[n], excl)])
            pr["set"] = tag
            pr["positive_control_detected"] = pc[n]
            prims[(n, tag)] = pr
            pairs.append(mantis_pair(pdf, n, excl) | {"set": tag})
        if len(nl):
            for n in ["5", "10", "20"]:   # positive control from the linear probe (conservative)
                nls.append(primary(nl, n, fam_n, pc[n], excl).assign(set=tag, positive_control_detected=pc[n]))
    pd.concat(vals).to_csv(STATS / "validity_trackA.csv", index=False)
    allp = pd.concat(prims.values())
    allp.to_csv(STATS / "primary_trackA.csv", index=False)
    pd.DataFrame(pairs).to_csv(STATS / "mantis_pair_trackA.csv", index=False)
    if nls:
        pd.concat(nls).to_csv(STATS / "nonlinear_trackA.csv", index=False)
    pd.concat([planted_ratio(pdf, n) for n in budgets]).to_csv(STATS / "planted_ratio.csv", index=False)
    pd.concat([headroom(pdf, n, fam_n) for n in budgets]).to_csv(STATS / "headroom_trackA.csv", index=False)
    pd.concat([quantities(pdf, "5", f).assign(encoder=f) for f in ENC]).to_csv(STATS / "per_dataset_trackA_n5.csv")
    tb = df[df.track == "B"]
    if len(tb):
        trackB(df, fams).to_csv(STATS / "trackB_n5.csv", index=False)
    print(allp[(allp.n == "5")].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["g1", "audit"], required=True)
    a = ap.parse_args()
    if a.stage == "g1":
        g1()
    else:
        audit_stage()


if __name__ == "__main__":
    main()
