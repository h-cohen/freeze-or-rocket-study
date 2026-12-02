"""B1 (EXPLORATORY, DEVIATIONS X14) summaries. UCR (Track A, 96 datasets, accuracy x 100, dataset = unit) and the
four original wearables (Track B, pooled macro-F1, subject bootstrap; scorer of 20_a2_stats).

Per probe (kernel, stacked, mlp):
  validity: (i) acc(R alone, probe) - acc(R, Stage 1 linear probe), |mean| <= 0.5 required;
            (ii) Hydra detected: B(Hydra) > 0 (two-sided sign-flip p < 0.05 with positive mean, BCa excludes 0);
            (iii) planted gamma = 1 detected: same rule. A probe failing any check is flagged "not interpretable".
  encoders: bstats.report (G_cond, B(E_pre), B(E_twin), intervals, raw and Holm p, both verdict columns);
            Holm over the 5 primary encoders, separately over the 3 new encoders.
Stacked has no alone arm of its own (X14): acc(E) and G_alone for it are taken from the Stage 1 linear probe and
labelled so; G_cond and B do not use the alone arm.
Output: results/b1/b1_validity.csv, b1_trackA.csv, b1_trackB.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b"))
import bstats as BS  # noqa: E402

M, U, S = BS.M, BS.U, BS.S
OUT = ROOT / "results" / "b1"
PRIM = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
NEW = ["chronos2", "timesfm", "toto"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def detect(pdf, block):
    r = BS.block_B(pdf, "5", block)
    r["detected"] = bool(r["p"] < .05 and r["B"] > 0 and r["bca_lo95"] > 0)
    return r


def trackA():
    from freeze_or_rocket.units import all_unit_keys
    names = [k[0] for k in all_unit_keys("A")]
    allb = BS.load_dir(OUT, "*__f0/*.csv")
    allb = allb[(allb.track == "A") & allb.dataset.isin(names)]
    base = S.load_all("*__f0")
    base = base[(base.track == "A") & base.dataset.isin(names) & (base.n == "5") & (base.probe == "linear")]
    Rlin = base[base.arm == "R"].groupby("dataset").score.mean()
    val, tabs = [], []
    for p in ("kernel", "stacked", "mlp"):
        d = allb[allb.probe == p]
        if d.empty:
            continue
        if p == "stacked":   # alone arm from the Stage 1 linear probe (labelled)
            d = pd.concat([d, base[base.arm == "alone"].assign(probe="stacked")], ignore_index=True)
        pdf = S.per_dataset(d, p)
        Rp = pdf[pdf.arm == "R"].set_index("dataset").score
        diff = (Rp - Rlin[Rp.index]).dropna()
        c = U.ci(diff)
        v = dict(probe=p, n_datasets=len(diff), R_minus_linear=c["mean"], lo95=c["lo95"], hi95=c["hi95"],
                 R_check=bool(abs(c["mean"]) <= 0.5))
        h, g1 = detect(pdf, "hydra"), detect(pdf, "planted__g1")
        v.update(hydra_B=h["B"], hydra_lo95=h["lo95"], hydra_hi95=h["hi95"], hydra_bca_lo95=h["bca_lo95"],
                 hydra_p=h["p"], hydra_detected=h["detected"], planted1_B=g1["B"], planted1_lo95=g1["lo95"],
                 planted1_hi95=g1["hi95"], planted1_p=g1["p"], planted1_detected=g1["detected"])
        if "planted__g0" in pdf.block.values:
            g0 = BS.block_B(pdf, "5", "planted__g0")
            v.update(planted0_B=g0["B"], planted0_lo95=g0["lo95"], planted0_hi95=g0["hi95"])
        v["interpretable"] = v["R_check"] and v["hydra_detected"] and v["planted1_detected"]
        val.append(v)
        for fams, lab in ((PRIM, "primary (Holm 5)"), (NEW, "new (Holm 3)")):
            fams = [f for f in fams if f"{f}__pre" in pdf.block.values]
            if fams:
                t = BS.report(pdf, "5", fams, v["hydra_detected"] and v["planted1_detected"])
                t["probe"], t["family"], t["interpretable"] = p, lab, v["interpretable"]
                if p == "stacked":
                    t["alone_arm"] = "Stage 1 linear probe"
                tabs.append(t)
    val = pd.DataFrame(val); val["label"] = "EXPLORATORY B1"
    val.to_csv(OUT / "b1_validity.csv", index=False)
    tab = pd.concat(tabs, ignore_index=True); tab["label"] = "EXPLORATORY B1"
    tab.to_csv(OUT / "b1_trackA.csv", index=False)
    print(val.round(3).to_string(index=False))
    for p in tab.probe.unique():
        t = tab[tab.probe == p]
        print(f"--- {p}")
        print(BS.fmt(t, ["B_pre", "B_twin", "G_cond"]).to_string(index=False))
        print(t[["encoder", "acc_R", "acc_E_pre", "p_G_cond", "p_G_cond_holm", "verdict_prereg", "verdict_A17_2"]]
              .round(4).to_string(index=False))


def trackB():
    A2 = import_module("20_a2_stats")
    _lp = A2.load_pred

    def _load_pred(root, key, block, pkey):  # B1 writes <block>.<probe>.preds.npz
        f = root / key / f"{block}.{pkey.split('|')[0]}.preds.npz"
        if f.exists():
            z = np.load(f)
            if pkey in z:
                return z[pkey]
        return _lp(root, key, block, pkey)
    A2.load_pred = _load_pred
    rows, val = [], []
    for p in ("kernel", "stacked", "mlp"):
        for ds in ("uci_har", "mhealth", "harth", "wisdm"):
            if not list((OUT).glob(f"{ds}__f0/*.{p}.csv")):
                continue
            sc = A2.Scorer(ds)
            try:
                R = sc.score(OUT, "R", "R", p)
                Rl = sc.score(A2.AUD, "R", "R", "linear")
                h = sc.score(OUT, "hydra", "fused", p) - R
                g1 = sc.score(OUT, "planted__g1", "fused", p) - R
                val.append(dict(probe=p, dataset=ds, R_minus_linear=(R - Rl).pt, **{
                    f"hydra_{k}": v for k, v in h.row().items()}, **{f"planted1_{k}": v for k, v in g1.row().items()}))
            except KeyError as e:
                print("missing", p, ds, e)
                continue
            for fam in PRIM + NEW:
                try:
                    if p == "stacked":
                        A = A2.Est
                        tw = [f"{fam}__twin{s}" for s in (0, 7, 42, 123, 2026)]
                        fp = sc.score(OUT, f"{fam}__pre", "fused", p)
                        ft = A.mean([sc.score(OUT, t, "fused", p) for t in tw])
                        ap = sc.score(A2.AUD, f"{fam}__pre", "alone", "linear")
                        at = A.mean([sc.score(A2.AUD, t, "alone", "linear") for t in tw])
                        q = dict(acc_R=R, acc_E_pre=ap, acc_E_twin=at, acc_R_E_pre=fp, acc_R_E_twin=ft,
                                 G_alone=ap - at, G_cond=fp - ft, B_pre=fp - R, B_twin=ft - R)
                    else:
                        q = BS.tb_quantities(sc, OUT, fam, probe=p, R_probe=p)
                    rows.append(BS.tb_row(ds, fam, q, probe=p, family="primary" if fam in PRIM else "new"))
                except KeyError as e:
                    print("missing", p, ds, fam, e)
    if not rows:
        return
    t = pd.DataFrame(rows)
    out = []
    for (p, fam), g in t.groupby(["probe", "family"]):
        out.append(BS.tb_verdicts(g))
    t = pd.concat(out, ignore_index=True); t["label"] = "EXPLORATORY B1"
    t.to_csv(OUT / "b1_trackB.csv", index=False)
    v = pd.DataFrame(val); v.to_csv(OUT / "b1_validity_trackB.csv", index=False)
    print(v.round(2).to_string(index=False))
    print(t[["probe", "dataset", "encoder", "acc_R", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_twin", "G_cond",
             "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95", "G_cond_bca_hi95", "p_holm_G_cond", "verdict_prereg",
             "verdict_A17_2"]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"A": trackA, "B": trackB}[sys.argv[1]]()
