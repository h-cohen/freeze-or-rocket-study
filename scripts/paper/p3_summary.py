"""EXPLORATORY P3 summary: exactly 06_exploratory_summary.e3, per benchmark and encoder.

Inputs: results/p3/e3/*.csv, plus the stored results/exploratory/e3/ rows of the primary encoders on UCI HAR, MHEALTH,
HARTH (so that the wearable benchmark has all seven datasets). Test scores from the stored probe rows (same files as
the LOO inputs): accuracy x 100 for UCR, UEA, MONSTER; per-fold macro-F1 x 100 for the wearables (as e3 Track B).
Unit = dataset (wearables: dataset x fold). -> results/p3/e3_per_draw.csv, results/p3/e3_support_signals.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import monster_set, uea_set  # noqa: E402

P = import_module("p3_e3")
OUT = ROOT / "results" / "p3"
WEAR = ("uci_har", "mhealth", "harth", "wisdm", "capture24", "hhar", "pamap2")
NAME = {"moment__pre": "MOMENT", "mantis__pre": "Mantis-8M", "mantis_plus__pre": "Mantis+", "mantis_v2__pre": "MantisV2",
        "chronos__pre": "Chronos-T5", "mantis__L2pre": "Mantis-8M@L2", "mantis_plus__L1pre": "Mantis+@L1",
        "mantis_v2__L2pre": "MantisV2@L2"}


def bench(ds):
    if ds in WEAR:
        return "wearables (7)"
    if ds in set(uea_set()):
        return "UEA"
    if ds in set(monster_set()):
        return "MONSTER"
    return "UCR"


def root_of(ds, block):
    if "__L" not in block:
        return P.AUD
    return P.R3 if bench(ds) in ("UEA", "MONSTER") else P.B5


def test_scores(ds, fold, block):
    key = f"{ds}__f{fold}"
    col = "macro_f1" if ds in WEAR else "acc"
    R = P.stored(P.AUD, key, "R")
    R = R[R.arm == "R"].set_index("draw")[col] * 100
    F = P.stored(root_of(ds, block), key, block)
    F = F[F.arm == "fused"].set_index("draw")[col] * 100
    return R, F


def main():
    l3 = pd.concat([pd.read_csv(f) for f in sorted((OUT / "e3").glob("*.csv")) if not f.name.endswith(".tmp.csv")],
                   ignore_index=True)
    old = pd.concat([pd.read_csv(ROOT / "results" / "exploratory" / "e3" / f"{d}__f{k}.csv")
                     for d in ("uci_har", "mhealth", "harth") for k in range(5)
                     if (ROOT / "results" / "exploratory" / "e3" / f"{d}__f{k}.csv").exists()], ignore_index=True)
    l3["src"], old["src"] = "results/p3/e3", "results/exploratory/e3"
    l3 = pd.concat([l3, old], ignore_index=True)
    rows = []
    for (ds, fold, src), g in l3.groupby(["dataset", "fold", "src"]):
        r = g[g.block == "R"].set_index("draw")
        for b, gb in g[g.block != "R"].groupby("block"):
            Rt, Ft = test_scores(ds, fold, b)
            for _, x in gb.iterrows():
                d = x.draw
                rows.append(dict(benchmark=bench(ds), dataset=ds, fold=fold, unit=f"{ds}__f{fold}", block=b,
                                 encoder=NAME[b], draw=d, w=x.w, loo_acc=x.loo_acc, loo_sq=x.loo_sq,
                                 loo_sq_stored=x.loo_sq_stored, loo_acc_R=r.loc[d, "loo_acc"], loo_sq_R=r.loc[d, "loo_sq"],
                                 R_loo_sq=r.loc[d, "loo_sq"], R_loo_sq_stored=r.loc[d, "loo_sq_stored"],
                                 test_R=Rt.loc[d], test_fused=Ft.loc[d], src=src))
    d = pd.DataFrame(rows)
    d["B_test"] = d.test_fused - d.test_R
    d["loo_gain_acc"] = 100 * (d.loo_acc - d.loo_acc_R)
    d["loo_gain_sq"] = d.loo_sq_R - d.loo_sq
    d["add"] = d.loo_gain_acc > 0
    d["test_rule"] = np.where(d["add"], d.test_fused, d.test_R)
    d["test_oracle"] = np.maximum(d.test_fused, d.test_R)
    d["decision_correct"] = d["add"] == (d.B_test > 0)
    d.to_csv(OUT / "e3_per_draw.csv", index=False)
    out = []
    for (bn, enc), g in d.groupby(["benchmark", "encoder"]):
        u = g.groupby("unit")[["w", "loo_gain_acc", "loo_gain_sq", "B_test", "test_rule", "test_fused", "test_R",
                               "test_oracle", "decision_correct", "add"]].mean()
        rng = np.random.default_rng(0)
        r = dict(benchmark=bn, encoder=enc, n_units=len(u))
        for sig in ("w", "loo_gain_acc", "loo_gain_sq"):
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(u), len(u))
                bs.append(spearmanr(u[sig].values[i], u.B_test.values[i]).statistic)
            r[f"rho_{sig}"] = spearmanr(u[sig], u.B_test).statistic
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
        r["max_rel_loo_sq_mismatch"] = float(np.nanmax(np.abs(g.loo_sq - g.loo_sq_stored) / np.abs(g.loo_sq_stored)))
        r["max_rel_R_loo_sq_mismatch"] = float(np.nanmax(np.abs(g.R_loo_sq - g.R_loo_sq_stored) / np.abs(g.R_loo_sq_stored)))
        out.append(r)
    o = pd.DataFrame(out)
    o.to_csv(OUT / "e3_support_signals.csv", index=False)
    print(o[["benchmark", "encoder", "n_units", "rho_loo_gain_acc", "rho_loo_gain_acc_lo95", "rho_loo_gain_acc_hi95",
             "decision_accuracy_rule", "decision_accuracy_always", "decision_accuracy_never", "rule_minus_always",
             "rule_minus_always_lo95", "rule_minus_always_hi95", "rule_minus_never", "rule_minus_never_lo95",
             "rule_minus_never_hi95", "max_rel_loo_sq_mismatch", "max_rel_R_loo_sq_mismatch"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
