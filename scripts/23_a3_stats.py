"""PREREG-ADDENDUM-2 A3 (question Q-S1): PTB-XL and Sleep-EDF (subject-split data that is not motion).

Reads stored per-record/epoch predictions results/audit/<unit>/<block>[~budgets].preds.npz (02_audit.py,
linear probe) and results/a3/r512_probe/<unit>/ (14_x3_channels.py a3r512). Writes results/a3/.
Score: macro-F1 x 100 over the pooled eval rows of the five folds of a dataset (accuracy as secondary).
Clusters: patient (PTB-XL) or subject (Sleep-EDF), pooled over folds, 2,000 resamples, seed 0 (scorer of
scripts/20_a2_stats.py, reused unchanged). BCa: bias from the bootstrap, acceleration from the
leave-one-cluster-out jackknife.

Preregistered (A3):
  Q-S1  mean B(E_pre) = acc(R + E_pre) - acc(R) = 0, two-sided, n = 5, learned w; family of 5 tests:
        Mantis-8M, Mantis+, MantisV2 on PTB-XL; Mantis+, MantisV2 on Sleep-EDF. Holm, alpha 0.05.
        p = min(1, 2 * min(#{B* <= 0} + 1, #{B* >= 0} + 1) / (2,000 + 1))   (DEVIATIONS X9)
        Mantis-8M on Sleep-EDF (exposed): reported with intervals, no test.
  Reading: B(E_pre) > 0 (Holm-significant, positive mean) for >= 2 Mantis encoders on PTB-XL and for both
        Mantis+ and MantisV2 on Sleep-EDF -> subject-split data in general, not motion, carry the exception;
        no test significant and every 95% interval (of the 5 tested) below +1 point -> motion signals are
        the more likely reason; otherwise undecided. (Percentile intervals; the BCa version is shown beside.)
Descriptive (A5, section 6.7/6.8): every encoder (5 primary + 3 new) x dataset; G_cond verdicts in both
columns (Holm within the 5 primary x 2 datasets and within the 3 new x 2 datasets, as in A2); controls;
S, RER, the fraction of folds where R + E_pre beats all 5 twins, the ratio G_cond / G_alone (only where
the G_alone interval excludes 0) beside the planted reference ratio; the residual G_perp and R^2;
other budgets; w = 0.5; accuracy; B(E_pre) against MiniRocket on the 512-sample resample.
Usage: python scripts/23_a3_stats.py
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import config_hash, git_commit  # noqa: E402
from freeze_or_rocket.data_a3 import A3_DATASETS  # noqa: E402
from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, PLANTED_GAMMA, TWIN_SEEDS  # noqa: E402
from freeze_or_rocket.units import trackb_unit_keys  # noqa: E402

_spec = importlib.util.spec_from_file_location("a2stats", ROOT / "scripts" / "20_a2_stats.py")
A2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A2)
Est, Scorer, encoder_quantities, report_rows, mean_w, load_pred = (
    A2.Est, A2.Scorer, A2.encoder_quantities, A2.report_rows, A2.mean_w, A2.load_pred)

AUD = ROOT / "results" / "audit"
R512 = ROOT / "results" / "a3" / "r512_probe"
OUT = ROOT / "results" / "a3"
MANTIS = ("mantis", "mantis_plus", "mantis_v2")
ALL_ENC = tuple(ENCODERS) + tuple(NEW_ENCODERS)
TWINS = [f"twin{s}" for s in TWIN_SEEDS]
QS1 = [("ptbxl", "mantis"), ("ptbxl", "mantis_plus"), ("ptbxl", "mantis_v2"),
       ("sleep_edf", "mantis_plus"), ("sleep_edf", "mantis_v2")]
EXPOSED = [("sleep_edf", "mantis")]
NB = A2.NB


class _ClusterW:
    """Row-weight matrix (B, n) stored as cluster weights: W @ v = Wc @ (per-cluster sums of v).
    Same draws as metrics.subject_weights (same rng calls). Used because the dense jackknife matrix is
    14.6k x 16.2k on PTB-XL (DEVIATIONS X9); numbers equal to the dense version up to float rounding."""

    def __init__(self, Wc, inv, k):
        self.Wc, self.inv, self.k = Wc, inv, k
        self.shape = (Wc.shape[0] if Wc is not None else k, len(inv))

    def __matmul__(self, v):
        return self.Wc @ np.bincount(self.inv, weights=np.asarray(v, float), minlength=self.k)

    def sum(self, axis):
        return self.Wc @ np.bincount(self.inv, minlength=self.k).astype(float)


class _LOO(_ClusterW):
    """Leave-one-cluster-out jackknife weights: J @ v = sum(v) - per-cluster sum."""

    def __matmul__(self, v):
        v = np.asarray(v, float)
        return v.sum() - np.bincount(self.inv, weights=v, minlength=self.k)

    def sum(self, axis):
        return len(self.inv) - np.bincount(self.inv, minlength=self.k).astype(float)


class FastScorer(Scorer):
    def __init__(self, ds, seed=0, n_boot=NB):
        from freeze_or_rocket.units import get_unit
        self.keys = [f"{d}__f{f}" for d, f in trackb_unit_keys((ds,))]
        ys, gs, cls = [], [], set()
        for i, k in enumerate(self.keys):
            u = get_unit(ds, i)
            ys.append(u.yE[u.probeE]); cls |= set(u.classes.tolist()); gs.append(u.gE[u.probeE])
        self.y, g, self.cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        ug, inv = np.unique(g, return_inverse=True)
        rng = np.random.default_rng(seed)
        Wc = rng.multinomial(len(ug), np.full(len(ug), 1.0 / len(ug)), size=n_boot).astype(float)
        self.W, self.J = _ClusterW(Wc, inv, len(ug)), _LOO(None, inv, len(ug))
        self.n_clusters, self._c = len(ug), {}


class AccScorer(FastScorer):
    """Same pooling and resampling, accuracy (x100) instead of macro-F1 (A3: accuracy as secondary)."""

    def score(self, root, block, arm, probe="linear", n="5"):
        ck = ("acc", str(root), block, arm, probe, n)
        if ck not in self._c:
            pts, bss, jks = [], [], []
            for d in (range(10) if n != "all" else [0]):
                pr = np.concatenate([load_pred(root, k, block, f"{probe}|{arm}|{n}|{d}") for k in self.keys])
                c = (pr == self.y).astype(float)
                pts.append(c.mean())
                bss.append((self.W @ c) / self.W.sum(1))
                jks.append((self.J @ c) / self.J.sum(1))
            self._c[ck] = Est(100 * np.mean(pts), 100 * np.mean(bss, 0), 100 * np.mean(jks, 0))
        return self._c[ck]


def p_two_sided(bs):
    return min(1.0, 2 * min(np.sum(bs <= 0) + 1, np.sum(bs >= 0) + 1) / (len(bs) + 1))


_FOLD_Y = {}


def fold_scores(ds, block, arm, probe="linear", n="5"):
    """Per-fold macro-F1 (x100), mean over draws."""
    from freeze_or_rocket.units import get_unit
    out = []
    for d_, f in trackb_unit_keys((ds,)):
        if (ds, f) not in _FOLD_Y:
            u = get_unit(ds, f)
            _FOLD_Y[ds, f] = (u.yE[u.probeE], u.classes)
        y, cl = _FOLD_Y[ds, f]
        out.append(100 * np.mean([M.macro_f1(y, load_pred(AUD, f"{ds}__f{f}", block, f"{probe}|{arm}|{n}|{d}"),
                                             cl) for d in range(10)]))
    return np.array(out)


def residual(sc, ds, fam):
    """Section 6.8: G_perp = acc(Z_perp pre alone) - mean over twins; cross-validated R^2 from R to Z."""
    try:
        gp = sc.score(AUD, f"{fam}__pre", "alone", "resid") - Est.mean(
            [sc.score(AUD, f"{fam}__{t}", "alone", "resid") for t in TWINS])
    except KeyError:
        return None
    r2 = {}
    for v in ["pre"] + TWINS:
        vals = []
        for _, f in trackb_unit_keys((ds,)):
            p = ROOT / "results" / "embedding_r2" / f"{ds}__f{f}__{fam}__{v}.json"
            if p.exists():
                j = json.loads(p.read_text())
                vals.append(j.get("cv_r2", j.get("r2", np.nan)))
        r2[v] = float(np.nanmean(vals)) if vals else np.nan
    return gp.row(dataset=ds, encoder=fam, quantity="G_perp", R2_pre=r2["pre"],
                  R2_twin_mean=float(np.nanmean([r2[t] for t in TWINS])))


def r512_only():
    """Rewrite results/a3/r512_baseline.csv only (usage: 23_a3_stats.py r512)."""
    r5 = []
    for ds in A3_DATASETS:
        sc = FastScorer(ds)
        for fam in ALL_ENC:
            q = encoder_quantities(sc, fam, base_root=R512, fused_root=R512, base_block="R512")
            r5.append(report_rows(ds, fam, q, n="5", baseline="MiniRocket on the 512-sample resample"))
    pd.DataFrame(r5).to_csv(OUT / "r512_baseline.csv", index=False)


def main():
    if sys.argv[1:] == ["r512"]:
        return r512_only()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    summ = dict(manifest=dict(config_hash=config_hash(), git_commit=git_commit()), n_boot=NB)
    scs = {ds: FastScorer(ds) for ds in A3_DATASETS}
    accs = {ds: AccScorer(ds) for ds in A3_DATASETS}

    # ---------------- controls: B of reference blocks, planted curve, positive control (n = 5)
    ctrl, pc, planted_ref = [], {}, []
    for ds, sc in scs.items():
        R = sc.score(AUD, "R", "R")
        for b in ("hydra", "quant", "mr_hydra", "catch22"):
            r = (sc.score(AUD, b, "fused") - R).row(dataset=ds, quantity=f"B({b})", n=5, mean_w=mean_w(ds, b),
                                                     alone=sc.score(AUD, b, "alone").pt)
            if b == "hydra":
                pc[ds] = r["detected"] = bool(r["lo95"] > 0)
            ctrl.append(r)
        g0 = sc.score(AUD, "planted__g0", "fused")
        thr = None
        for g in PLANTED_GAMMA:
            blk = f"planted__g{g}"
            r = (sc.score(AUD, blk, "fused") - g0).row(dataset=ds, quantity=f"B(planted g{g}) - B(planted g0)", n=5,
                                                        alone=sc.score(AUD, blk, "alone").pt, mean_w=mean_w(ds, blk))
            if g > 0 and thr is None and r["lo95"] > 0:
                thr = g
            ctrl.append(r)
            if g > 0:
                ga = sc.score(AUD, blk, "alone").pt - sc.score(AUD, "planted__g0", "alone").pt
                gc = r["mean"]
                planted_ref.append(dict(dataset=ds, gamma=g, G_alone=ga, G_cond=gc, ratio=gc / ga if ga else np.nan))
        ctrl.append(dict(dataset=ds, quantity="detection threshold gamma", n=5, mean=thr))
    pd.DataFrame(ctrl).to_csv(OUT / "controls.csv", index=False)
    pd.DataFrame(planted_ref).to_csv(OUT / "planted_ratio_reference.csv", index=False)
    summ["positive_control_detected"] = pc

    # ---------------- A5 report, n = 5, every encoder x dataset (macro-F1), with section 6.7 quantities
    Q, rep = {}, []
    for ds, sc in scs.items():
        for fam in ALL_ENC:
            Q[ds, fam] = q = encoder_quantities(sc, fam)
            S = q["acc_E_pre"] - q["acc_R"]
            r = report_rows(ds, fam, q, n="5", group="primary" if fam in ENCODERS else "new",
                            mean_w_pre=mean_w(ds, f"{fam}__pre"),
                            mean_w_twin=np.mean([mean_w(ds, f"{fam}__{t}") for t in TWINS]))
            lo, hi = S.pct()
            r.update(S=S.pt, S_lo95=lo, S_hi95=hi,
                     RER_pre=q["B_pre"].pt / (100 - q["acc_R"].pt) if q["acc_R"].pt < 99 else np.nan,
                     RER_twin=q["B_twin"].pt / (100 - q["acc_R"].pt) if q["acc_R"].pt < 99 else np.nan)
            fp = fold_scores(ds, f"{fam}__pre", "fused")
            ft = np.stack([fold_scores(ds, f"{fam}__{t}", "fused") for t in TWINS])
            r["frac_folds_pre_beats_all_twins"] = float(np.mean(fp > ft.max(0)))
            r["pooled_pre_beats_all_twins"] = bool(q["acc_R_E_pre"].pt > max(
                sc.score(AUD, f"{fam}__{t}", "fused").pt for t in TWINS))
            ga_lo, ga_hi = q["G_alone"].pct()
            if ga_lo > 0 or ga_hi < 0:
                ratio = q["G_cond"].bs / q["G_alone"].bs
                r.update(ratio_Gcond_Galone=q["G_cond"].pt / q["G_alone"].pt,
                         ratio_lo95=float(np.percentile(ratio, 2.5)), ratio_hi95=float(np.percentile(ratio, 97.5)))
            rep.append(r)
    rep = pd.DataFrame(rep)
    rep["p_boot_G_cond"] = [p_two_sided(Q[r.dataset, r.encoder]["G_cond"].bs) for r in rep.itertuples()]
    for grp in ("primary", "new"):
        m = rep.group == grp
        rep.loc[m, "p_holm_G_cond"] = M.holm(rep.loc[m, "p_boot_G_cond"].values)
    rep["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                       r.p_holm_G_cond, pc[r.dataset]) for r in rep.itertuples()]
    rep["boot_rejects"] = rep.p_holm_G_cond < 0.05
    rep["bca_rejects"] = (rep.G_cond_bca_lo95 > 0) | (rep.G_cond_bca_hi95 < 0)
    rep["verdict_A17_2"] = [v if (a == b or v not in ("adds beyond MiniRocket", "does not add"))
                            else "inconclusive (test-sensitive)"
                            for v, a, b in zip(rep.verdict_prereg, rep.boot_rejects, rep.bca_rejects)]
    rep.to_csv(OUT / "a5_report_n5.csv", index=False)

    # accuracy (secondary metric), same quantities
    acc_rows = []
    for ds, sc in accs.items():
        for fam in ALL_ENC:
            acc_rows.append(report_rows(ds, fam, encoder_quantities(sc, fam), n="5", metric="accuracy"))
    pd.DataFrame(acc_rows).to_csv(OUT / "a5_report_n5_accuracy.csv", index=False)

    # ---------------- Q-S1 (preregistered)
    qs = []
    for ds, fam in QS1 + EXPOSED:
        e = Q[ds, fam]["B_pre"]
        tested = (ds, fam) in QS1
        qs.append(e.row(dataset=ds, encoder=fam, tested=tested, p_two_sided=p_two_sided(e.bs) if tested else np.nan))
    qs = pd.DataFrame(qs)
    m = qs.tested
    qs.loc[m, "p_holm"] = M.holm(qs.loc[m, "p_two_sided"].values)
    qs["significant"] = (qs.p_holm < 0.05) & m
    qs["significant_positive"] = qs.significant & (qs["mean"] > 0)
    qs["verdict_prereg"] = np.where(~m, "exposed: reported, not tested",
                                    np.where(qs.significant_positive, "B(E_pre) > 0",
                                             np.where(qs.significant, "B(E_pre) < 0", "not significant")))
    qs["bca_excludes_0"] = (qs.bca_lo95 > 0) | (qs.bca_hi95 < 0)
    qs["verdict_A17_2"] = [v if (not t) or (s == b) else "test-sensitive (BCa disagrees)"
                           for v, t, s, b in zip(qs.verdict_prereg, qs.tested, qs.significant, qs.bca_excludes_0)]
    qs.to_csv(OUT / "qs1.csv", index=False)
    t = qs[qs.tested]
    pos = t[t.significant_positive]
    n_ptb, n_sleep = int((pos.dataset == "ptbxl").sum()), int((pos.dataset == "sleep_edf").sum())

    def reading(hi_col):
        if n_ptb >= 2 and n_sleep == 2:
            return "subject-split data in general, not motion signals, carry the exception"
        if not t.significant.any() and (t[hi_col] < 1).all():
            return "motion signals are the more likely reason"
        return "undecided"
    summ["QS1_reading"] = reading("hi95")
    summ["QS1_reading_with_BCa_intervals"] = reading("bca_hi95")
    summ["QS1"] = qs.to_dict("records")

    # ---------------- descriptive: other budgets, w = 0.5, R512 baseline, residual
    other = []
    for ds, sc in scs.items():
        for n in ("1", "10", "20", "all"):
            for fam in ALL_ENC:
                try:
                    q = encoder_quantities(sc, fam, n=n)
                except KeyError:
                    continue
                other.append(report_rows(ds, fam, q, n=n, mean_w_pre=mean_w(ds, f"{fam}__pre", n=n)))
            for b in ("hydra", "quant", "mr_hydra", "catch22"):
                try:
                    other.append(dict(dataset=ds, encoder="-", n=n, quantity=f"B({b})",
                                      **(sc.score(AUD, b, "fused", n=n) - sc.score(AUD, "R", "R", n=n)).row()))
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
    r5 = []
    for ds, sc in scs.items():
        for fam in ALL_ENC:
            try:
                q = encoder_quantities(sc, fam, base_root=R512, fused_root=R512, base_block="R512")
            except KeyError:
                continue
            r5.append(report_rows(ds, fam, q, n="5", baseline="MiniRocket on the 512-sample resample"))
    pd.DataFrame(r5).to_csv(OUT / "r512_baseline.csv", index=False)
    res = [r for ds, sc in scs.items() for fam in ENCODERS if (r := residual(sc, ds, fam)) is not None]
    pd.DataFrame(res).to_csv(OUT / "residual_6_8.csv", index=False)

    # ---------------- chance, classes, sizes, embedding time
    ch = []
    for ds, sc in scs.items():
        sp = json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text())
        cm, ck = sc.chance()
        ch.append(dict(dataset=ds, n_clusters_eval_pooled=sc.n_clusters, n_folds=len(sp["folds"]),
                       n_probe_classes_union=len(sc.cls), chance_macro_f1_uniform=cm, chance_100_over_K=ck,
                       chance_accuracy_majority=100 * max((sc.y == c).mean() for c in sc.cls),
                       n_eval_rows_pooled=len(sc.y),
                       n_fit_rows_per_fold=[len(f["fit_idx"]) if "fit_idx" in f else None for f in sp["folds"]],
                       classes_dropped_per_fold=[len(f["dropped_classes"]) for f in sp["folds"]]))
    pd.DataFrame(ch).to_csv(OUT / "chance_and_classes.csv", index=False)
    et = []
    for ds in A3_DATASETS:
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
        summ["embedding_seconds"] = et.groupby(["dataset", "family"]).seconds.sum().round(1).reset_index().to_dict("records")

    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    cols = ["dataset", "encoder", "acc_R", "acc_E_pre", "acc_E_twin", "acc_R_E_pre", "acc_R_E_twin", "B_pre",
            "B_pre_lo95", "B_pre_hi95", "B_twin", "G_alone", "G_cond", "G_cond_lo95", "G_cond_hi95",
            "p_holm_G_cond", "verdict_prereg", "verdict_A17_2", "mean_w_pre", "mean_w_twin"]
    print(rep[cols].round(2).to_string(index=False))
    print(qs.round(4).to_string(index=False))
    print(summ["QS1_reading"], "|", summ["QS1_reading_with_BCa_intervals"])


if __name__ == "__main__":
    main()
