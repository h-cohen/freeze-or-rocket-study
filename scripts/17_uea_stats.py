"""Track U (UEA replication, PREREG-ADDENDUM.md): H1-H4, Q6 and the section-6 report.

Reads results/audit/<UEA dataset>__f0/*.csv; writes results/uea/*.csv and results/uea/summary.json.
Score: accuracy x 100. Unit of inference: dataset (20). Sign-flip 100,000 flips; percentile and BCa
bootstrap, 10,000 resamples. Primary: n = 5, linear probe, learned w. EigenWorms is in every test (it is
one of the 20 admitted datasets) and is also shown alone, without a test (addendum section 6).
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import config_hash, git_commit  # noqa: E402
from freeze_or_rocket.units import uea_set  # noqa: E402

S = import_module("03_stats")
ENC, TWINS = S.ENC, S.TWINS
OUT = ROOT / "results" / "uea"
NF = 100000


def one_sided_p(d):
    """Sign-flip, H1: mean(d) > 0, Monte Carlo with +1 correction (same flips as metrics.signflip_test)."""
    d = np.asarray(d, np.float64)
    obs = d.mean()
    rng = np.random.default_rng(0)
    cnt, done = 0, 0
    while done < NF:
        k = min(10000, NF - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        cnt += int(((s * d).mean(1) >= obs - 1e-12).sum())
        done += k
    return float((cnt + 1) / (NF + 1))


def ci(x, **kw):
    r = M.mean_ci(np.asarray(x, float), n_boot=10000, seed=0)
    b = M.bca_ci(np.asarray(x, float), 10000, seed=20261111)
    return dict(mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"], lo90=r["lo90"], hi90=r["hi90"],
                bca_lo95=b[0], bca_hi95=b[1], n_datasets=len(x), **kw)


def load():
    names = uea_set()
    df = S.load_all("*")
    df = df[df.dataset.isin(names)].copy()
    assert (df.track == "U").all()
    df["score"] = df.acc * 100
    return df, names


def pdf_for(df, probe):
    """Per-dataset means for a probe. Arms R and alone do not depend on w: taken from the linear probe."""
    p = S.per_dataset(df, probe)
    if probe != "linear":
        L = S.per_dataset(df, "linear")
        p = pd.concat([p[p.arm == "fused"], L[L.arm.isin(["R", "alone"])]], ignore_index=True)
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, names = load()
    lin, w05 = pdf_for(df, "linear"), pdf_for(df, "linear_w05")
    n = "5"
    summ = dict(manifest=dict(config_hash=config_hash(), git_commit=git_commit()), n_datasets=len(names))

    # --- section 7.1 analogue: positive control and planted curve (every budget present)
    budgets = [b for b in ["1", "5", "10", "all"] if (lin.n == b).any()]
    val, pc = S.validity(lin, budgets)
    val.to_csv(OUT / "validity.csv", index=False)
    summ["positive_control_detected"] = {k: bool(v) for k, v in pc.items()}

    # --- H1 (and verdict columns), every budget; primary n = 5
    prim = pd.concat([S.primary(lin, b, ENC, pc[b]) for b in budgets], ignore_index=True)
    prim["primary_setting"] = prim.n == n
    prim.to_csv(OUT / "h1_verdicts.csv", index=False)
    p5 = prim[prim.n == n]
    summ["H1_holds"] = bool((p5.verdict_prereg != "adds beyond MiniRocket").all())

    # --- section-6 per-encoder report at n = 5 (learned w)
    rep = []
    for fam in ENC:
        q = S.quantities(lin, n, fam)
        r = dict(encoder=fam, acc_R=q.R.mean(), acc_E_pre=q.alone_pre.mean(), acc_E_twin=q.alone_rand.mean(),
                 acc_R_E_pre=q.fused_pre.mean(), acc_R_E_twin=q.fused_rand.mean(),
                 mean_w_pre=q.w_pre.mean(), mean_w_twin=q.w_rand.mean())
        for k in ("G_alone", "G_cond", "B_pre", "B_rand"):
            c = ci(q[k])
            r.update({k: c["mean"], f"{k}_lo95": c["lo95"], f"{k}_hi95": c["hi95"],
                      f"{k}_bca_lo95": c["bca_lo95"], f"{k}_bca_hi95": c["bca_hi95"]})
        v = p5.set_index("encoder").loc[fam]
        r.update(p_holm_H1=v.p_holm, verdict_prereg=v.verdict_prereg, verdict_A17_2=v.verdict)
        rep.append(r)
    rep = pd.DataFrame(rep).rename(columns={"B_rand": "B_twin", "B_rand_lo95": "B_twin_lo95",
                                            "B_rand_hi95": "B_twin_hi95", "B_rand_bca_lo95": "B_twin_bca_lo95",
                                            "B_rand_bca_hi95": "B_twin_bca_hi95"})
    rep.to_csv(OUT / "section6_n5.csv", index=False)

    # --- H2: B(Hydra) - B(E_pre) > 0, one-sided, Holm over 5
    # --- H3: acc(R + E_pre) - acc(E_pre) > 0, one-sided, Holm over 5
    # --- Q6: B(E_pre) = 0, two-sided, Holm over the three Mantis encoders
    Bh = S.block_B(lin, n, "hydra").B
    h2, h3, q6 = [], [], []
    for fam in ENC:
        q = S.quantities(lin, n, fam)
        d2 = (Bh[q.index] - q.B_pre).dropna()
        h2.append(ci(d2, encoder=fam, p=one_sided_p(d2)))
        d3 = q.fused_pre - q.alone_pre
        h3.append(ci(d3, encoder=fam, p=one_sided_p(d3)))
        if fam.startswith("mantis"):
            q6.append(ci(q.B_pre, encoder=fam, p=M.signflip_test(q.B_pre.values, NF, seed=0)))
    for name, rows in (("h2", h2), ("h3", h3), ("q6", q6)):
        t = pd.DataFrame(rows)
        t["p_holm"] = M.holm(t.p.values)
        t["reject"] = t.p_holm < 0.05
        t.to_csv(OUT / f"{name}.csv", index=False)
        summ[name] = t[["encoder", "mean", "lo95", "hi95", "p", "p_holm", "reject"]].to_dict("records")

    # --- H4a: G_cond(w=0.5) - G_cond(learned) > 0 for MOMENT and Chronos; Mantis family reported only
    h4a = []
    for fam in ENC:
        d = (S.quantities(w05, n, fam).G_cond - S.quantities(lin, n, fam).G_cond).dropna()
        h4a.append(ci(d, encoder=fam, p=one_sided_p(d), tested=fam in ("moment", "chronos")))
    t = pd.DataFrame(h4a)
    t.loc[t.tested, "p_holm"] = M.holm(t.loc[t.tested, "p"].values)
    t["reject"] = t.p_holm < 0.05
    t.to_csv(OUT / "h4a.csv", index=False)
    summ["h4a"] = t[["encoder", "mean", "lo95", "hi95", "p", "p_holm", "reject"]].to_dict("records")

    # --- H4b: B(E_twin) < 0 at w = 0.5; mantis and mantis_plus share twins -> one test; Holm over 4
    h4b = []
    for fam in ["moment", "mantis", "mantis_v2", "chronos"]:
        x = S.quantities(w05, n, fam).B_rand
        h4b.append(ci(x, encoder=fam if fam != "mantis" else "mantis+mantis_plus (shared twins)",
                      p=one_sided_p(-x)))
    t = pd.DataFrame(h4b)
    t["p_holm"] = M.holm(t.p.values)
    t["reject"] = t.p_holm < 0.05
    t.to_csv(OUT / "h4b.csv", index=False)
    summ["h4b"] = t[["encoder", "mean", "lo95", "hi95", "p", "p_holm", "reject"]].to_dict("records")

    # --- Q6 reading, fixed in advance
    q6t = pd.read_csv(OUT / "q6.csv")
    pos = ((q6t["reject"]) & (q6t["mean"] > 0)).sum()
    if pos >= 2:
        reading = "multichannel input is enough for Mantis encoders to add to MiniRocket"
    elif (~q6t["reject"]).all() and (q6t.hi95 < 2).all():
        reading = "multichannel input alone does not reproduce the wearable gains"
    else:
        reading = "undecided"
    summ["q6_reading"] = reading

    # --- EigenWorms alone, no test
    ew = []
    for fam in ENC:
        for probe, p in (("linear", lin), ("linear_w05", w05)):
            q = S.quantities(p, n, fam)
            if "EigenWorms" in q.index:
                ew.append(dict(encoder=fam, probe=probe, **q.loc["EigenWorms"].to_dict()))
    pd.DataFrame(ew).to_csv(OUT / "eigenworms_n5.csv", index=False)

    # --- per-dataset quantities for the record
    pd.concat([S.quantities(lin, n, f).assign(encoder=f) for f in ENC]).to_csv(OUT / "per_dataset_n5.csv")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(rep.round(2).to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "manifest"}, indent=1, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
