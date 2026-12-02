"""PREREG-ADDENDUM-2 A2 (new wearable datasets) and A2b (Q-W2: does the gain need unseen subjects?).

Reads stored per-window predictions results/audit/<unit>/<block>.preds.npz (02_audit.py, linear probe,
--skip-nonlinear) and results/x3/x3a/<unit>/ (14_x3_channels.py x3a). Writes results/a2/.
Score: macro-F1 x 100 over the pooled eval windows of all folds of a dataset (Track B, section 7.2).

Preregistered (A2, A2b):
  W1   for Mantis-8M, Mantis+, MantisV2 x {capture24, hhar, pamap2}: mean B(E_pre) > 0, n = 5, learned w.
       One-sided paired bootstrap clustered by held-out subject (2,000 resamples, subjects pooled over
       folds, seed 0): p = (#{B* <= 0} + 1) / (2,000 + 1). Holm over the 9 tests, alpha 0.05.
       Reading: holds for >= 2 encoders on >= 2 datasets -> generalises; none significant -> does not
       generalise beyond HARTH, MHEALTH, WISDM; else undecided.
  A2b  D = mean of B(E_pre) over the 3 Mantis encoders and the 3 datasets; D_subject (subject folds) and
       D_window (five window folds, sizes matched); 95% percentile interval of D_window / D_subject with
       subjects resampled for the subject split (seed 0) and windows for the window split (seed 1),
       independently, 2,000 each. Reading: interval < 0.5 -> unseen subjects carry the exception;
       interval >= 0.5 -> they do not; contains 0.5, or the D_subject interval includes 0 -> undecided.
Descriptive (no hypothesis): every encoder (5 primary + 3 new) x dataset: A5 list (acc(R), acc(E_pre),
acc(E_twin), fused arms, G_alone, G_cond, B(E_pre), B(E_twin) with percentile and BCa intervals, mean
chosen w), G_cond verdicts in both columns (preregistered rule with Holm p; A17.2 column needs the BCa
interval to agree), B(Hydra), controls (B of Hydra, QUANT, MR-Hydra, Catch22; planted curve; positive
control), chance macro-F1, classes dropped, embedding time, other budgets, w = 0.5, X3a.
G_cond p (descriptive verdicts): two-sided subject-bootstrap p = 2 min(P(G* <= 0), P(G* >= 0)) as in
03_stats.trackB; Holm within the 5 primary encoders x 3 datasets and, separately, within the 3 new
encoders x 3 datasets (A0: each block is its own family; A1 family = the new encoders).
BCa: bias from the bootstrap samples, acceleration from the leave-one-cluster-out jackknife.
Usage: python scripts/20_a2_stats.py
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import config_hash, git_commit  # noqa: E402
from freeze_or_rocket.data_new import NEW_DATASETS  # noqa: E402
from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, PLANTED_GAMMA, TWIN_SEEDS  # noqa: E402
from freeze_or_rocket.units import get_unit, trackb_unit_keys  # noqa: E402

AUD = ROOT / "results" / "audit"
X3A = ROOT / "results" / "x3" / "x3a"
OUT = ROOT / "results" / "a2"
MANTIS = ("mantis", "mantis_plus", "mantis_v2")
ALL_ENC = tuple(ENCODERS) + tuple(NEW_ENCODERS)
TWINS = [f"twin{s}" for s in TWIN_SEEDS]
NB = 2000


def load_pred(root, key, block, pkey):
    ud = root / key
    for f in [ud / f"{block}.preds.npz"] + sorted(ud.glob(f"{block}~*.preds.npz")):
        if f.exists():
            z = np.load(f)
            if pkey in z:
                return z[pkey]
    raise KeyError(f"{root.name} {key} {block} {pkey}")


class Est:
    """A score with its point value, bootstrap samples and jackknife values (linear ops allowed)."""

    def __init__(self, pt, bs, jk):
        self.pt, self.bs, self.jk = float(pt), np.asarray(bs, float), np.asarray(jk, float)

    def __sub__(self, o):
        return Est(self.pt - o.pt, self.bs - o.bs, self.jk - o.jk)

    @staticmethod
    def mean(xs):
        jl = {len(x.jk) for x in xs}   # across datasets the jackknife has no common index: dropped (no BCa)
        jk = np.mean([x.jk for x in xs], 0) if len(jl) == 1 else np.full(1, np.nan)
        return Est(np.mean([x.pt for x in xs]), np.mean([x.bs for x in xs], 0), jk)

    def pct(self, lv=0.95):
        a = (1 - lv) / 2
        return float(np.percentile(self.bs, 100 * a)), float(np.percentile(self.bs, 100 * (1 - a)))

    def bca(self, lv=0.95):
        b, t = self.bs, self.pt
        prop = (np.sum(b < t) + 0.5 * np.sum(b == t)) / len(b)
        z0 = norm.ppf(np.clip(prop, 1e-6, 1 - 1e-6))
        d = self.jk.mean() - self.jk
        den = 6 * (np.sum(d ** 2)) ** 1.5
        acc = np.sum(d ** 3) / den if den > 0 else 0.0
        out = []
        for q in ((1 - lv) / 2, 1 - (1 - lv) / 2):
            z = norm.ppf(q)
            out.append(float(np.percentile(b, 100 * norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))))
        return tuple(out)

    def row(self, **kw):
        lo, hi = self.pct(0.95)
        lo9, hi9 = self.pct(0.90)
        blo, bhi = self.bca()
        return dict(**kw, mean=self.pt, lo95=lo, hi95=hi, lo90=lo9, hi90=hi9, bca_lo95=blo, bca_hi95=bhi)


class Scorer:
    """Pooled macro-F1 over all folds of one Track B dataset; cluster bootstrap over subjects (subject
    split) or windows (window split, A2b), and the leave-one-cluster-out jackknife for BCa."""

    def __init__(self, ds, cluster="subject", seed=0, n_boot=NB):
        self.keys = [f"{d}__f{f}" for d, f in trackb_unit_keys((ds,))]
        ys, gs, cls = [], [], set()
        win = json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text()) if cluster == "window" else None
        for i, k in enumerate(self.keys):
            u = get_unit(ds, i)
            ys.append(u.yE[u.probeE]); cls |= set(u.classes.tolist())
            gs.append(u.gE[u.probeE] if cluster == "subject" else np.asarray(win["folds"][i]["eval_idx"])[u.probeE])
        self.y, g, self.cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        self.W = M.subject_weights(g, n_boot, seed)
        ug, inv = np.unique(g, return_inverse=True)
        self.n_clusters = len(ug)
        if cluster == "subject":
            self.J = (inv[None, :] != np.arange(len(ug))[:, None]).astype(float)
        else:   # windows: grouped jackknife over 50 blocks of clusters (one row per cluster is too many)
            blk = np.random.default_rng(0).permutation(len(ug)) % 50
            self.J = (blk[inv][None, :] != np.arange(50)[:, None]).astype(float)
        self._c = {}

    def score(self, root, block, arm, probe="linear", n="5"):
        ck = (str(root), block, arm, probe, n)
        if ck not in self._c:
            pts, bss, jks = [], [], []
            for d in (range(10) if n != "all" else [0]):
                pr = np.concatenate([load_pred(root, k, block, f"{probe}|{arm}|{n}|{d}") for k in self.keys])
                pts.append(M.macro_f1(self.y, pr, self.cls))
                bss.append(M.macro_f1_weighted_batch(self.y, pr, self.cls, self.W))
                jks.append(M.macro_f1_weighted_batch(self.y, pr, self.cls, self.J))
            self._c[ck] = Est(100 * np.mean(pts), 100 * np.mean(bss, 0), 100 * np.mean(jks, 0))
        return self._c[ck]

    def chance(self):
        """Expected macro-F1 (x100) of a predictor drawing each label uniformly from the probe classes."""
        K = len(self.cls)
        p = np.array([(self.y == c).mean() for c in self.cls])
        return 100 * float(np.mean(2 * p * (1 / K) / (p + 1 / K))), 100 / K


def mean_w(ds, block, probe="linear", n="5"):
    ws = []
    for k in [f"{d}__f{f}" for d, f in trackb_unit_keys((ds,))]:
        for f in [AUD / k / f"{block}.csv"] + sorted((AUD / k).glob(f"{block}~*.csv")):   # A15 budget split
            if f.exists():
                d = pd.read_csv(f)
                d = d[(d.arm == "fused") & (d.probe == probe) & (d.n.astype(str) == n)]
                if len(d):
                    ws.append(d.w.mean())
                    break
    return float(np.mean(ws)) if ws else np.nan


def encoder_quantities(sc, fam, n="5", fused_probe="linear", base_root=AUD, fused_root=AUD, base_block="R"):
    pre, tw = f"{fam}__pre", [f"{fam}__{t}" for t in TWINS]
    R = sc.score(base_root, base_block, "R", "linear", n)
    ap, at = sc.score(AUD, pre, "alone", "linear", n), Est.mean([sc.score(AUD, t, "alone", "linear", n) for t in tw])
    fp = sc.score(fused_root, pre, "fused", fused_probe, n)
    ft = Est.mean([sc.score(fused_root, t, "fused", fused_probe, n) for t in tw])
    return dict(acc_R=R, acc_E_pre=ap, acc_E_twin=at, acc_R_E_pre=fp, acc_R_E_twin=ft,
                G_alone=ap - at, G_cond=fp - ft, B_pre=fp - R, B_twin=ft - R)


def report_rows(ds, fam, q, **kw):
    r = dict(dataset=ds, encoder=fam, **kw)
    for k in ("acc_R", "acc_E_pre", "acc_E_twin", "acc_R_E_pre", "acc_R_E_twin"):
        r[k] = q[k].pt
    for k in ("G_alone", "G_cond", "B_pre", "B_twin"):
        e = q[k]
        lo, hi = e.pct(); lo9, hi9 = e.pct(0.90); blo, bhi = e.bca()
        r.update({k: e.pt, f"{k}_lo95": lo, f"{k}_hi95": hi, f"{k}_lo90": lo9, f"{k}_hi90": hi9,
                  f"{k}_bca_lo95": blo, f"{k}_bca_hi95": bhi})
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    summ = dict(manifest=dict(config_hash=config_hash(), git_commit=git_commit()), n_boot=NB)
    scs = {ds: Scorer(ds) for ds in NEW_DATASETS}
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"   # "a2b": skip the parts already written

    if stage == "a2b":
        return a2b_and_rest(scs, summ)
    # ---------------- controls (per dataset): B of reference blocks, planted curve, positive control
    ctrl, pc = [], {}
    for ds, sc in scs.items():
        R = sc.score(AUD, "R", "R")
        for b in ("hydra", "quant", "mr_hydra", "catch22"):
            e = sc.score(AUD, b, "fused") - R
            r = e.row(dataset=ds, quantity=f"B({b})", n=5, mean_w=mean_w(ds, b))
            if b == "hydra":
                pc[ds] = r["detected"] = bool(r["lo95"] > 0)
            ctrl.append(r)
        g0 = sc.score(AUD, "planted__g0", "fused")
        thr = None
        for g in PLANTED_GAMMA:
            blk = f"planted__g{g}"
            e = sc.score(AUD, blk, "fused") - g0
            r = e.row(dataset=ds, quantity=f"B(planted g{g}) - B(planted g0)", n=5,
                      alone=sc.score(AUD, blk, "alone").pt, mean_w=mean_w(ds, blk))
            if g > 0 and thr is None and r["lo95"] > 0:
                thr = g
            ctrl.append(r)
        ctrl.append(dict(dataset=ds, quantity="detection threshold gamma", n=5, mean=thr))
    ctrl = pd.DataFrame(ctrl)
    ctrl.to_csv(OUT / "controls.csv", index=False)
    summ["positive_control_detected"] = pc

    # ---------------- A5 report, n = 5 (primary setting), every encoder x dataset
    Q, rep = {}, []
    for ds, sc in scs.items():
        for fam in ALL_ENC:
            Q[ds, fam] = q = encoder_quantities(sc, fam)
            rep.append(report_rows(ds, fam, q, n="5", group="primary" if fam in ENCODERS else "new",
                                   mean_w_pre=mean_w(ds, f"{fam}__pre"),
                                   mean_w_twin=np.mean([mean_w(ds, f"{fam}__{t}") for t in TWINS])))
    rep = pd.DataFrame(rep)
    # G_cond verdicts (descriptive): two-sided bootstrap p, Holm within the primary and within the new group
    rep["p_boot_G_cond"] = [min(1.0, 2 * min((Q[r.dataset, r.encoder]["G_cond"].bs <= 0).mean(),
                                             (Q[r.dataset, r.encoder]["G_cond"].bs >= 0).mean()))
                            for r in rep.itertuples()]
    for grp in ("primary", "new"):
        m = rep.group == grp
        rep.loc[m, "p_holm_G_cond"] = M.holm(rep.loc[m, "p_boot_G_cond"].values)
    rep["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                       r.p_holm_G_cond, pc[r.dataset]) for r in rep.itertuples()]
    rep["signflip_or_boot_rejects"] = rep.p_holm_G_cond < 0.05
    rep["bca_rejects"] = (rep.G_cond_bca_lo95 > 0) | (rep.G_cond_bca_hi95 < 0)
    rep["verdict_A17_2"] = [v if (a == b or v not in ("adds beyond MiniRocket", "does not add"))
                            else "inconclusive (test-sensitive)"
                            for v, a, b in zip(rep.verdict_prereg, rep.signflip_or_boot_rejects, rep.bca_rejects)]
    rep.to_csv(OUT / "a5_report_n5.csv", index=False)

    # ---------------- W1 (preregistered)
    w1 = []
    for ds in NEW_DATASETS:
        for fam in MANTIS:
            e = Q[ds, fam]["B_pre"]
            p = (np.sum(e.bs <= 0) + 1) / (len(e.bs) + 1)
            w1.append(e.row(dataset=ds, encoder=fam, p_one_sided=p))
    w1 = pd.DataFrame(w1)
    w1["p_holm"] = M.holm(w1.p_one_sided.values)
    w1["significant"] = w1.p_holm < 0.05
    w1.to_csv(OUT / "w1.csv", index=False)
    sig = w1[w1.significant]
    n_ds_with_2enc = int((sig.groupby("dataset").size() >= 2).sum())
    if n_ds_with_2enc >= 2:
        reading = "W1 holds for >= 2 of 3 encoders on >= 2 of 3 datasets: the exception generalises to new wearable data"
    elif len(sig) == 0:
        reading = "no test significant: the exception does not generalise beyond HARTH, MHEALTH and WISDM"
    else:
        reading = "undecided"
    summ["W1_reading"] = reading
    (OUT / "summary_w1.json").write_text(json.dumps({k: summ[k] for k in ("positive_control_detected",)} |
                                                    {"W1_reading": reading}, default=float))
    summ["W1"] = w1[["dataset", "encoder", "mean", "lo95", "hi95", "bca_lo95", "bca_hi95", "p_one_sided", "p_holm",
                     "significant"]].to_dict("records")

    a2b_and_rest(scs, summ)


def a2b_and_rest(scs, summ):
    summ.update(json.loads((OUT / 'summary_w1.json').read_text())) if (OUT / 'summary_w1.json').exists() else None
    # ---------------- A2b (preregistered)
    def D(scorers):
        return Est.mean([encoder_quantities(s, fam)["B_pre"] for s in scorers.values() for fam in MANTIS])
    # independent resampling per dataset and per split: subject seeds 100 + i, window seeds 200 + i
    Dsub = D({ds: Scorer(ds, seed=100 + i) for i, ds in enumerate(NEW_DATASETS)})
    wscs = {ds: Scorer(f"{ds}_win", cluster="window", seed=200 + i) for i, ds in enumerate(NEW_DATASETS)}
    Dwin = D(wscs)
    ratio = Dwin.bs / Dsub.bs
    rlo, rhi = np.percentile(ratio, [2.5, 97.5])
    slo, shi = Dsub.pct()
    if slo <= 0 <= shi or rlo <= 0.5 <= rhi:
        rd = "undecided"
    elif rhi < 0.5:
        rd = "interval entirely below 0.5: unseen subjects carry the exception"
    else:
        rd = "interval entirely at or above 0.5: unseen subjects do not carry the exception"
    a2b = dict(D_subject=Dsub.pt, D_subject_lo95=slo, D_subject_hi95=shi, D_window=Dwin.pt,
               D_window_lo95=Dwin.pct()[0], D_window_hi95=Dwin.pct()[1], ratio=Dwin.pt / Dsub.pt,
               ratio_lo95=float(rlo), ratio_hi95=float(rhi),
               frac_boot_D_subject_le0=float((Dsub.bs <= 0).mean()), reading=rd)
    summ["A2b"] = a2b
    pd.DataFrame([a2b]).to_csv(OUT / "a2b.csv", index=False)
    a2b_cells = []
    for ds in NEW_DATASETS:
        for fam in MANTIS:
            a2b_cells.append(encoder_quantities(scs[ds], fam)["B_pre"].row(dataset=ds, encoder=fam, split="subject"))
            a2b_cells.append(encoder_quantities(wscs[ds], fam)["B_pre"].row(dataset=ds, encoder=fam, split="window"))
    pd.DataFrame(a2b_cells).to_csv(OUT / "a2b_cells.csv", index=False)

    # ---------------- descriptive: other budgets, w = 0.5, X3a
    other = []
    for ds, sc in scs.items():
        for n in ("1", "10", "20", "all"):
            for fam in ALL_ENC:
                try:
                    q = encoder_quantities(sc, fam, n=n)
                except KeyError:
                    continue
                other.append(report_rows(ds, fam, q, n=n, mean_w_pre=mean_w(ds, f"{fam}__pre", n=n)))
            try:
                other.append(dict(dataset=ds, encoder="-", n=n, quantity="B(hydra)",
                                  **(sc.score(AUD, "hydra", "fused", n=n) - sc.score(AUD, "R", "R", n=n)).row()))
            except KeyError:
                pass
    pd.DataFrame(other).to_csv(OUT / "a5_report_other_budgets.csv", index=False)
    w05 = []
    for ds, sc in scs.items():
        for fam in ALL_ENC:
            q = encoder_quantities(sc, fam, fused_probe="linear_w05")
            for k in ("B_pre", "B_twin", "G_cond"):
                w05.append(q[k].row(dataset=ds, encoder=fam, quantity=f"{k} at w=0.5"))
    pd.DataFrame(w05).to_csv(OUT / "w05_descriptive.csv", index=False)
    x3 = []
    for ds, sc in scs.items():
        for fam in ALL_ENC:
            try:
                q = encoder_quantities(sc, fam, base_root=X3A, fused_root=X3A, base_block="R_perchannel")
            except KeyError:
                continue
            x3.append(report_rows(ds, fam, q, n="5", baseline="MiniRocket per channel, concatenated"))
    pd.DataFrame(x3).to_csv(OUT / "x3a_perchannel_minirocket.csv", index=False)

    # ---------------- chance, classes dropped, sizes, embedding time
    ch = []
    for ds, sc in scs.items():
        sp = json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text())
        spw = json.loads((ROOT / "data" / "splits" / f"{ds}_win.json").read_text())
        cm, ck = sc.chance()
        ch.append(dict(dataset=ds, n_subjects=len(sp["subjects"]), n_folds=len(sp["folds"]),
                       n_probe_classes_union=len(sc.cls), chance_macro_f1_uniform=cm, chance_100_over_K=ck,
                       n_eval_windows_pooled=len(sc.y),
                       classes_dropped_per_fold=[len(f["dropped_classes"]) for f in sp["folds"]],
                       dropped=[d for f in sp["folds"] for d in f["dropped_classes"]],
                       window_split_classes_dropped_per_fold=[len(f["dropped_classes"]) for f in spw["folds"]]))
    pd.DataFrame(ch).to_csv(OUT / "chance_and_classes.csv", index=False)
    et = []
    for ds in NEW_DATASETS:
        for fam in ALL_ENC:
            for v in ["pre"] + TWINS:
                p = ROOT / "data" / "emb" / f"{ds}__all" / f"{fam}__{v}.json"
                if p.exists():
                    j = json.loads(p.read_text())
                    et.append(dict(dataset=ds, family=fam, variant=v, seconds=j.get("seconds", j.get("batch_seconds")),
                                   shape=j.get("shape")))
    et = pd.DataFrame(et)
    et.to_csv(OUT / "embedding_time.csv", index=False)
    if len(et):
        summ["embedding_seconds"] = et.groupby("family").seconds.sum().round(1).to_dict()

    cols = ["dataset", "encoder", "acc_R", "acc_E_pre", "acc_E_twin", "acc_R_E_pre", "acc_R_E_twin", "B_pre",
            "B_pre_lo95", "B_pre_hi95", "B_twin", "G_cond", "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95",
            "G_cond_bca_hi95", "p_holm_G_cond", "verdict_prereg", "verdict_A17_2", "mean_w_pre", "mean_w_twin"]
    w1 = pd.read_csv(OUT / "w1.csv")
    summ["W1"] = w1[["dataset", "encoder", "mean", "lo95", "hi95", "bca_lo95", "bca_hi95", "p_one_sided", "p_holm",
                     "significant"]].to_dict("records")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(pd.read_csv(OUT / "a5_report_n5.csv")[cols].round(2).to_string(index=False))
    print(w1.round(4).to_string(index=False))
    print(json.dumps(a2b, indent=1, default=float))


if __name__ == "__main__":
    main()
