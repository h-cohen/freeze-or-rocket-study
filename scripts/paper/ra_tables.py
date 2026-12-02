"""EXPLORATORY R-A (DEVIATIONS X19): derived tables from committed results only (no new score).

ra_protocols.csv   UCR n = 5: standalone / fixed w = 0.5 / learned w, per encoder
ra_budget.csv      twin loss against label budget: UCR n = 1, 5, 10, 20, all; MONSTER n = 5, 20 (5 primary)
ra_wtl.csv         learned w, win / tie / loss of R + E_pre against R, every benchmark (wearables and A3: dataset x fold)
Tie: |difference| < 0.005 score points. Intervals: percentile 95%, 10,000 resamples over datasets, seed 0 (M.mean_ci).
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import all_unit_keys, trackb_unit_keys  # noqa: E402

S = import_module("03_stats")
P3 = import_module("p3_e3")
OUT = ROOT / "results" / "paper"
TIE = 0.005
PRIM = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
NEW = ["chronos2", "timesfm", "toto"]
NAME = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
        "chronos": "Chronos-T5", "chronos2": "Chronos-2", "timesfm": "TimesFM-2.5", "toto": "Toto"}
LN = {"mantis": ("Mantis-8M@L2", "L2pre"), "mantis_plus": ("Mantis+@L1", "L1pre"), "mantis_v2": ("MantisV2@L2", "L2pre")}


def wtl(x):
    x = np.asarray(x, float)
    return int((x >= TIE).sum()), int((np.abs(x) < TIE).sum()), int((x <= -TIE).sum())


def ci(x):
    c = M.mean_ci(np.asarray(x, float), 10000, 0)
    return c["mean"], c["lo95"], c["hi95"]


def ucr_raw():
    names = [k[0] for k in all_unit_keys("A")]
    df = S.load_all("*__f0")
    return df[(df.track == "A") & df.dataset.isin(names)]


def protocols(raw):
    lin = S.per_dataset(raw, "linear")
    w05 = S.per_dataset(raw, "linear_w05")
    w05 = pd.concat([w05[w05.arm == "fused"], lin[lin.arm.isin(["R", "alone"])]], ignore_index=True)
    se2 = pd.read_csv(ROOT / "results" / "sensitivity.csv")
    se2 = se2[se2.se.str.startswith("SE2")].set_index("encoder")
    a1w = pd.read_csv(ROOT / "results" / "a1" / "w05_descriptive.csv")
    rows = []
    for fam in PRIM + NEW:
        r = dict(encoder=NAME[fam])
        q = S.quantities(lin, "5", fam)
        r["n_datasets"] = len(q)
        if fam in PRIM:
            g = q.alone_pre - q.alone_rand
            r.update(i_pre_beats_twin=int((g >= TIE).sum()), i_tie=int((g.abs() < TIE).sum()),
                     i_pre_below_twin=int((g <= -TIE).sum()), i_mean_G_alone=g.mean())
        try:
            q5 = S.quantities(w05, "5", fam)
            r["ii_win"], r["ii_tie"], r["ii_loss"] = wtl(q5.B_pre)
            r["ii_mean_B_pre"], r["ii_mean_G_cond_derived"] = q5.B_pre.mean(), q5.G_cond.mean()
        except KeyError:
            pass
        if fam in PRIM:
            s = se2.loc[fam]
            r.update(ii_G_cond_SE2=s.G_cond, ii_G_cond_lo95=s.G_cond_lo95, ii_G_cond_hi95=s.G_cond_hi95,
                     ii_verdict_prereg=s.verdict_prereg, ii_verdict_A17_2=s.verdict, ii_source="results/sensitivity.csv (SE2)")
        else:
            g = a1w[(a1w.encoder == fam) & a1w.quantity.str.startswith("G_cond")]
            if len(g):
                r.update(ii_G_cond_SE2=g["mean"].iloc[0], ii_G_cond_lo95=g.lo95.iloc[0], ii_G_cond_hi95=g.hi95.iloc[0],
                         ii_verdict_prereg="none (descriptive)", ii_source="results/a1/w05_descriptive.csv")
        r["iii_win"], r["iii_tie"], r["iii_loss"] = wtl(q.B_pre)
        r["iii_mean_B_pre"], r["iii_mean_G_cond"] = q.B_pre.mean(), q.G_cond.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def budget(raw):
    lin = S.per_dataset(raw, "linear")
    rows = []
    for n in ["1", "5", "10", "20", "all"]:
        for fam in PRIM:
            q = S.quantities(lin, n, fam)
            r = dict(benchmark="UCR", n=n, encoder=NAME[fam], n_datasets=len(q), source="results/audit/<UCR>__f0/*.csv")
            for k, lab in (("B_rand", "B_twin"), ("B_pre", "B_pre"), ("G_cond", "G_cond")):
                r[lab], r[f"{lab}_lo95"], r[f"{lab}_hi95"] = ci(q[k])
            rows.append(r)
    a4 = pd.read_csv(ROOT / "results" / "a4" / "per_dataset.csv")
    for n in (5, 20):
        for fam in PRIM:
            q = a4[(a4.encoder == fam) & (a4.n == n)]
            r = dict(benchmark="MONSTER", n=str(n), encoder=NAME[fam], n_datasets=len(q), source="results/a4/per_dataset.csv")
            for k, lab in (("B_rand", "B_twin"), ("B_pre", "B_pre"), ("G_cond", "G_cond")):
                r[lab], r[f"{lab}_lo95"], r[f"{lab}_hi95"] = ci(q[k])
            rows.append(r)
    return pd.DataFrame(rows)


def fold_B(ds, block, root):
    out = []
    for d, f in trackb_unit_keys((ds,)):
        key = f"{d}__f{f}"
        R = P3.stored(P3.AUD, key, "R")
        Fu = P3.stored(root, key, block)
        out.append(100 * (Fu[Fu.arm == "fused"].macro_f1.mean() - R[R.arm == "R"].macro_f1.mean()))
    return out


def all_wtl():
    t = pd.read_csv(OUT / "per_dataset_all.csv")
    t = t[(t.row_type == "encoder") & t.benchmark.isin(["UCR", "UEA", "MONSTER"])]
    rows = []
    for (b, e), g in t.groupby(["benchmark", "encoder"]):
        w, ti, lo = wtl(g.B_pre)
        rows.append(dict(benchmark=b, encoder=e, unit="dataset", n_units=len(g), win=w, tie=ti, loss=lo,
                         mean_B_pre=g.B_pre.mean(), source="results/paper/per_dataset_all.csv"))
    for bname, dss in (("wearables (7)", ("uci_har", "mhealth", "harth", "wisdm", "capture24", "hhar", "pamap2")),
                       ("A3", ("ptbxl", "sleep_edf"))):
        encs = [(NAME[f], f"{f}__pre", P3.AUD) for f in PRIM + NEW]
        encs += [(LN[f][0], f"{f}__{LN[f][1]}", P3.B5) for f in LN]
        for e, block, root in encs:
            xs = []
            for ds in dss:
                if root is P3.B5 and ds not in ("uci_har", "mhealth", "harth", "wisdm"):
                    continue
                if root is P3.B5 and bname == "A3":
                    continue
                xs += fold_B(ds, block, root)
            if not xs:
                continue
            w, ti, lo = wtl(xs)
            rows.append(dict(benchmark=bname, encoder=e, unit="dataset x fold (per-fold macro-F1, mean over draws)",
                             n_units=len(xs), win=w, tie=ti, loss=lo, mean_B_pre=float(np.mean(xs)),
                             source=f"{root.relative_to(ROOT)}/<ds>__f<k>/*.csv"))
    return pd.DataFrame(rows)


def main():
    raw = ucr_raw()
    for name, t in (("ra_protocols.csv", protocols(raw)), ("ra_budget.csv", budget(raw)), ("ra_wtl.csv", all_wtl())):
        t.to_csv(OUT / name, index=False)
        print(name); print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
