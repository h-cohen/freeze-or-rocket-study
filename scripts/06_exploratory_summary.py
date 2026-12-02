"""Tables for E1-E3 (EXPLORATORY, DEVIATIONS X1). Reads results/audit (Stage 1) and
results/exploratory/{e1,e3}; writes results/exploratory/*.csv. Points everywhere (x 100).
Intervals: Track A bootstrap over datasets (10,000, seed 0, percentile); Track B subject-clustered
bootstrap of pooled macro-F1 (2,000, seed 0), as in the Stage 1 Track B analysis. No tests.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT  # noqa: E402

OUT = ROOT / "results" / "exploratory"
AUD = ROOT / "results" / "audit"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
TRACKB_E = ("uci_har", "mhealth", "harth")


def load(root, pattern):
    fs = [f for f in root.glob(pattern) if not f.name.endswith(".tmp.csv") and "~" not in f.name]
    df = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    df["n"] = df["n"].astype(str)
    df["score"] = np.where(df.track == "A", df.acc, df.macro_f1) * 100
    return df


def ci(x, **kw):
    r = M.mean_ci(np.asarray(x, float), 10000, 0)
    return dict(**kw, n_units=r["n"], mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"])


def fused_wide(df, arm="fused"):
    """Track A, n = 5, linear probe: mean over draws per (dataset, block) of the given arm."""
    d = df[(df.track == "A") & (df.probe == "linear") & (df.n == "5") & (df.arm == arm)]
    return d.groupby(["dataset", "block"]).score.mean().unstack()


# ------------------------------------------------------------------ Track B pooled helper
class Pooled:
    def __init__(self, ds, n_boot=2000):
        from freeze_or_rocket.units import get_unit, trackb_unit_keys
        self.keys = [k for k in trackb_unit_keys((ds,))]
        ys, gs, cls = [], [], set()
        for k in self.keys:
            u = get_unit(*k)
            ys.append(u.yE[u.probeE]); gs.append(u.gE[u.probeE]); cls |= set(u.classes.tolist())
        self.y, g, self.cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        self.W = M.subject_weights(g, n_boot, 0)

    def score(self, root, block, arm):
        """Mean over draws 0-9 of pooled macro-F1 at n = 5: (point, bootstrap samples), x 100."""
        pts, sams = [], []
        for d in range(10):
            pr = []
            for k in self.keys:
                z = np.load(root / f"{k[0]}__f{k[1]}" / f"{block}.preds.npz")
                pr.append(z[f"linear|{arm}|5|{d}"])
            pr = np.concatenate(pr)
            pts.append(M.macro_f1(self.y, pr, self.cls))
            sams.append(M.macro_f1_weighted_batch(self.y, pr, self.cls, self.W))
        return 100 * np.mean(pts), 100 * np.mean(sams, 0)


def diff_row(a, b, **kw):
    d, s = a[0] - b[0], a[1] - b[1]
    return dict(**kw, n_units=None, mean=d, lo95=np.percentile(s, 2.5), hi95=np.percentile(s, 97.5))


# ------------------------------------------------------------------ E1
def e1():
    rows = []
    st = load(AUD, "*/*.csv")
    ex = load(OUT / "e1", "*/*.csv")
    fR, fM = fused_wide(st), fused_wide(ex)
    for fam in ENC:
        pre, tw = f"{fam}__pre", [f"{fam}__{t}" for t in TWINS]
        ds = fM[[pre] + tw].dropna().index.intersection(fR[[pre] + tw].dropna().index)
        gR = fR.loc[ds, pre] - fR.loc[ds, tw].mean(1)
        gM = fM.loc[ds, pre] - fM.loc[ds, tw].mean(1)
        rows.append(ci(gR, track="A", dataset="all (audit set)", encoder=fam, baseline="MiniRocket", quantity="G_cond"))
        rows.append(ci(gM, track="A", dataset="all (audit set)", encoder=fam, baseline="MR-Hydra", quantity="G_cond"))
        rows.append(ci(gM - gR, track="A", dataset="all (audit set)", encoder=fam, baseline="MR-Hydra - MiniRocket",
                       quantity="G_cond difference"))
    for dsn in TRACKB_E:
        P = Pooled(dsn)
        for fam in ENC:
            pre, tw = f"{fam}__pre", [f"{fam}__{t}" for t in TWINS]
            for base, root in [("MiniRocket", AUD), ("MR-Hydra", OUT / "e1")]:
                fp = P.score(root, pre, "fused")
                ft = [P.score(root, t, "fused") for t in tw]
                ftm = (np.mean([x[0] for x in ft]), np.mean([x[1] for x in ft], 0))
                rows.append(diff_row(fp, ftm, track="B", dataset=dsn, encoder=fam, baseline=base, quantity="G_cond"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e1_gcond_mrhydra.csv", index=False)
    # B of the baseline itself relative to MiniRocket, for scale (Track A)
    return out


# ------------------------------------------------------------------ E2
def e2():
    rows = []
    st = load(AUD, "*/*.csv")
    f = fused_wide(st)
    for fam in ENC:
        pre = f"{fam}__pre"
        for ref in ("hydra", "quant"):
            ds = f[[pre, ref]].dropna().index
            rows.append(ci(f.loc[ds, pre] - f.loc[ds, ref], track="A", dataset="all (audit set)", encoder=fam,
                           quantity=f"B(E_pre) - B({ref})"))
    for dsn in TRACKB_E:
        P = Pooled(dsn)
        refs = {r: P.score(AUD, r, "fused") for r in ("hydra", "quant")}
        for fam in ENC:
            fp = P.score(AUD, f"{fam}__pre", "fused")
            for r, sr in refs.items():
                rows.append(diff_row(fp, sr, track="B", dataset=dsn, encoder=fam, quantity=f"B(E_pre) - B({r})"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e2_pre_vs_free_block.csv", index=False)
    return out


# ------------------------------------------------------------------ E3
def e3():
    l3 = pd.concat((pd.read_csv(f) for f in sorted((OUT / "e3").glob("*.csv"))), ignore_index=True)
    st = load(AUD, "*/*.csv")
    st = st[(st.probe == "linear") & (st.n == "5")]
    R = st[st.arm == "R"][["dataset", "fold", "draw", "score"]].rename(columns={"score": "test_R"})
    F = st[(st.arm == "fused") & st.block.isin([f"{e}__pre" for e in ENC])][
        ["dataset", "fold", "draw", "block", "score"]].rename(columns={"score": "test_fused"})
    lr = l3[l3.block == "R"][["dataset", "fold", "draw", "loo_acc", "loo_sq"]].rename(
        columns={"loo_acc": "loo_acc_R", "loo_sq": "loo_sq_R"})
    lf = l3[l3.block != "R"]
    d = lf.merge(lr, on=["dataset", "fold", "draw"]).merge(F, on=["dataset", "fold", "draw", "block"]) \
          .merge(R, on=["dataset", "fold", "draw"])
    d["B_test"] = d.test_fused - d.test_R
    d["loo_gain_acc"] = 100 * (d.loo_acc - d.loo_acc_R)        # support-set LOO accuracy gain, points
    d["loo_gain_sq"] = d.loo_sq_R - d.loo_sq                   # support-set LOO squared-error reduction
    d["add"] = d.loo_gain_acc > 0
    d["test_rule"] = np.where(d["add"], d.test_fused, d.test_R)
    d["test_oracle"] = np.maximum(d.test_fused, d.test_R)
    d["decision_correct"] = d["add"] == (d.B_test > 0)
    d["encoder"] = d.block.str.replace("__pre", "", regex=False)
    d["track"] = np.where(d.dataset.isin(TRACKB_E), "B", "A")
    d["unit"] = d.dataset + "__f" + d.fold.astype(str)
    d.to_csv(OUT / "e3_per_draw.csv", index=False)
    rows = []
    for (tr, enc), g in d.groupby(["track", "encoder"]):
        u = g.groupby("unit")[["w", "loo_gain_acc", "loo_gain_sq", "B_test", "test_rule", "test_fused",
                               "test_R", "test_oracle", "decision_correct", "add"]].mean()
        rng = np.random.default_rng(0)
        r = dict(track=tr, encoder=enc, n_units=len(u))
        for sig in ("w", "loo_gain_acc", "loo_gain_sq"):
            rho = spearmanr(u[sig], u.B_test).statistic
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(u), len(u))
                bs.append(spearmanr(u[sig].values[i], u.B_test.values[i]).statistic)
            r[f"rho_{sig}"] = rho
            r[f"rho_{sig}_lo95"], r[f"rho_{sig}_hi95"] = np.nanpercentile(bs, [2.5, 97.5])
        for k in ("test_rule", "test_fused", "test_R", "test_oracle"):
            r[k] = u[k].mean()
        for name, x in [("rule_minus_always", u.test_rule - u.test_fused), ("rule_minus_never", u.test_rule - u.test_R)]:
            c = M.mean_ci(x.values, 10000, 0)
            r[name], r[f"{name}_lo95"], r[f"{name}_hi95"] = c["mean"], c["lo95"], c["hi95"]
        r["decision_accuracy_rule"] = g.decision_correct.mean()
        r["decision_accuracy_always"] = (g.B_test > 0).mean()
        r["decision_accuracy_never"] = (g.B_test <= 0).mean()
        r["frac_added_rule"] = g["add"].mean()
        r["max_rel_loo_sq_mismatch"] = float((np.abs(g.loo_sq - g.loo_sq_stored) /
                                               np.abs(g.loo_sq_stored)).max())
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e3_support_signals.csv", index=False)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    for f in (e1, e2, e3):
        print(f.__name__, "\n", f().round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
