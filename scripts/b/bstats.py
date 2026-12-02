"""EXPLORATORY program B: shared Track A/U summary (dataset = unit) built on 03_stats / 17_uea_stats.

report(pdf, n, fams, pc) -> one row per encoder: acc(R), acc(E_pre), acc(E_twin), B(E_pre), B(E_twin), G_alone,
G_cond with percentile (10,000, seed 0) and BCa (10,000, seed 20261111) 95% intervals, two-sided sign-flip p
(100,000 flips) of G_cond, Holm over the given encoders, and both verdict columns of 03_stats.primary
(preregistered rule; A17.2 agreement column). `twins` overrides the twin variants (B4: perm/rescale).
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402

S = import_module("03_stats")
U = import_module("17_uea_stats")
TWINS0 = list(S.TWINS)
ENC0 = list(S.ENC)


def load_dir(d, pattern="*/*.csv"):
    import glob
    fs = [f for f in glob.glob(str(Path(d) / pattern)) if not f.endswith(".tmp.csv")]
    df = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    df["n"] = df["n"].astype(str)
    df["score"] = np.where(df.track == "A", df.acc, df.macro_f1) * 100
    return df


def report(pdf, n, fams, pc=True, twins=None, label=""):
    S.TWINS = list(twins) if twins else TWINS0
    S.ENC = list(fams)                       # Holm over exactly these encoders
    try:
        prim = S.primary(pdf, n, fams, pc)
        rows = []
        for fam in fams:
            q = S.quantities(pdf, n, fam)
            r = dict(encoder=fam, twins=label or "default", n_datasets=len(q), acc_R=q.R.mean(),
                     acc_E_pre=q.alone_pre.mean(), acc_E_twin=q.alone_rand.mean(),
                     acc_R_E_pre=q.fused_pre.mean(), acc_R_E_twin=q.fused_rand.mean(),
                     w_pre=q.w_pre.mean(), w_twin=q.w_rand.mean())
            for k, nm in (("alone_pre", "acc_E_pre"), ("alone_rand", "acc_E_twin"), ("B_pre", "B_pre"),
                          ("B_rand", "B_twin"), ("G_alone", "G_alone"), ("G_cond", "G_cond")):
                c = U.ci(q[k])
                r.update({nm: c["mean"], f"{nm}_lo95": c["lo95"], f"{nm}_hi95": c["hi95"],
                          f"{nm}_bca_lo95": c["bca_lo95"], f"{nm}_bca_hi95": c["bca_hi95"]})
            v = prim.set_index("encoder").loc[fam]
            r.update(p_G_cond=v.p_signflip, p_G_cond_holm=v.p_holm, verdict_prereg=v.verdict_prereg,
                     verdict_A17_2=v.verdict)
            rows.append(r)
        return pd.DataFrame(rows)
    finally:
        S.TWINS, S.ENC = TWINS0, ENC0


def block_B(pdf, n, block):
    """B(block) per dataset, mean, intervals and two-sided sign-flip p (detection check)."""
    b = S.block_B(pdf, n, block).B.dropna()
    c = U.ci(b)
    return dict(block=block, B=c["mean"], lo95=c["lo95"], hi95=c["hi95"], bca_lo95=c["bca_lo95"],
                bca_hi95=c["bca_hi95"], p=M.signflip_test(b.values, 100000, seed=0), n_datasets=len(b))


def fmt(df, cols):
    """Text table helper: mean [lo, hi] / BCa [lo, hi]."""
    out = df[["encoder"] + [c for c in ("twins",) if c in df]].copy()
    for c in cols:
        out[c] = [f"{m:+.2f} [{a:+.2f},{b:+.2f}] bca[{x:+.2f},{y:+.2f}]" for m, a, b, x, y in
                  zip(df[c], df[f"{c}_lo95"], df[f"{c}_hi95"], df[f"{c}_bca_lo95"], df[f"{c}_bca_hi95"])]
    return out


# ------------------------------------------------------------------------------- Track B (pooled macro-F1)
def tb_quantities(sc, root, fam, pre="pre", twins=None, probe="linear", n="5", R_root=None, R_probe="linear"):
    """As 20_a2_stats.encoder_quantities, but every arm read from ``root`` (exploratory outputs)."""
    A2 = import_module("20_a2_stats")
    tw = [f"{fam}__{t}" for t in (twins or [f"twin{s}" for s in (0, 7, 42, 123, 2026)])]
    pre = f"{fam}__{pre}"
    R = sc.score(R_root or root, "R", "R", R_probe, n)
    ap = sc.score(root, pre, "alone", probe, n)
    at = A2.Est.mean([sc.score(root, t, "alone", probe, n) for t in tw])
    fp = sc.score(root, pre, "fused", probe, n)
    ft = A2.Est.mean([sc.score(root, t, "fused", probe, n) for t in tw])
    return dict(acc_R=R, acc_E_pre=ap, acc_E_twin=at, acc_R_E_pre=fp, acc_R_E_twin=ft,
                G_alone=ap - at, G_cond=fp - ft, B_pre=fp - R, B_twin=ft - R)


def boot_p(e):
    """Two-sided bootstrap p of 0 (03_stats.trackB rule)."""
    b = e.bs
    return float(min(1.0, 2 * min((b <= 0).sum() + 1, (b >= 0).sum() + 1) / (len(b) + 1)))


def tb_verdicts(t, pc=True):
    """Holm over all rows of t (p of G_cond), both verdict columns."""
    t = t.copy()
    t["p_holm_G_cond"] = M.holm(t.p_G_cond.values)
    t["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                     r.p_holm_G_cond, pc) for r in t.itertuples()]
    ok = (t.p_holm_G_cond < .05) == ((t.G_cond_bca_lo95 > 0) | (t.G_cond_bca_hi95 < 0))
    t["verdict_A17_2"] = [v if (k or v not in ("adds beyond MiniRocket", "does not add"))
                          else "inconclusive (test-sensitive)" for v, k in zip(t.verdict_prereg, ok)]
    return t


def tb_row(ds, fam, q, **kw):
    A2 = import_module("20_a2_stats")
    r = A2.report_rows(ds, fam, q, **kw)
    r["p_G_cond"] = boot_p(q["G_cond"])
    r["p_B_pre"] = boot_p(q["B_pre"])
    return r
