"""Summaries of the classifier-fairness arm (s2_native_heads.py) and the published-number reproduction.

Own head per model (authors' recipe; Chronos-T5-large, Chronos-2, TimesFM-2.5 and Toto report no frozen
classification, so they get the better of RF and SVM by mean accuracy over datasets, which favours them):
  Mantis-8M        RF on the default output (last layer, CLS)
  Mantis+          RF on layer 1, "combined" (CLS + token mean)     [authors' recommended readout]
  MantisV2         RF on layer 2, "combined"                         [authors' recommended readout]
  MOMENT-1-large   SVM (MOMENT fit_svm) on the default embedding
  MiniRocket       its own ridge head = the shared probe of the main study (existing per-dataset files)

Outputs (results/native_heads/):
  per_dataset.csv   dataset, n, method, acc  (draw-averaged; methods = MiniRocket and the eight own-head encoders)
  all_heads.csv     mean accuracy of every block x head x budget (incl. MiniRocket under RF/SVM at n = 5)
  standalone_native.csv  S = acc(encoder, own head) - acc(MiniRocket, ridge): BCa, sign-flip, Holm, wins
  same_head.csv     S_h = acc(encoder, head h) - acc(MiniRocket, head h) for h in {ridge, rf, svm}: MiniRocket
                    is given each encoder's head ("their field"); n = 5 for all heads, full labels for rf/svm
  reproduction.csv  full-label own-head accuracy vs the published per-dataset numbers on the shared datasets
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.metrics import bca_ci, holm, signflip_test  # noqa: E402

D = ROOT / "results/native_heads"
OWN = {"Mantis-8M": ("Mantis-8M", "rf"), "Mantis+": ("Mantis+ (L1 combined)", "rf"),
       "MantisV2": ("MantisV2 (L2 combined)", "rf"), "MOMENT-1-large": ("MOMENT-1-large", "svm")}
NO_AUTHOR_HEAD = ["Chronos-T5-large", "Chronos-2", "TimesFM-2.5-200M", "Toto-Open-Base-1.0"]
PUB = {  # model -> (csv, substring of the 'model' column, our block name, head)
    "Mantis-8M + RF (Feofanov et al. 2025)": ("mantis8m_v1paper_ucr128_frozen_rf.csv", "Mantis-8M (paris", "Mantis-8M", "rf"),
    "MOMENT + SVM (Goswami et al. 2024)": ("moment0_ucr91_svm_goswami2024.csv", "MOMENT_0", "MOMENT-1-large", "svm"),
    "Mantis+ + RF (MantisV2 report)": ("mantisv2_paper_ucr128_frozen_rf_lr.csv", "Mantis+ (paris", "Mantis+ (L1 combined)", "rf"),
    "MantisV2 + RF (MantisV2 report)": ("mantisv2_paper_ucr128_frozen_rf_lr.csv", "MantisV2 (paris", "MantisV2 (L2 combined)", "rf"),
    "MOMENT + RF (Feofanov et al. 2025)": ("mantis8m_v1paper_ucr128_frozen_rf.csv", "MOMENT-1-large frozen", "MOMENT-1-large", "rf"),
}


def ridge_R():
    a1 = pd.read_csv(ROOT / "results/a1/per_dataset.csv")
    r = a1[a1.encoder == "chronos2"][["dataset", "n", "R"]].rename(columns={"R": "acc"})
    r["n"] = r.n.astype(str)
    return r[r.n.isin(["5", "all"])].assign(method="MiniRocket")


def main():
    raw = pd.concat([pd.read_csv(f) for f in (D / "per_dataset_raw.csv", D / "per_dataset_raw_R_full.csv")
                     if f.exists()], ignore_index=True)
    raw["n"] = raw.n.astype(str)
    m = raw.groupby(["dataset", "encoder", "head", "n"], as_index=False).acc.mean()
    allh = m.groupby(["encoder", "head", "n"]).agg(mean_acc=("acc", "mean"), n_datasets=("dataset", "nunique"))
    allh.to_csv(D / "all_heads.csv")

    parts = [ridge_R()]
    choice = {}
    for enc, (blk, head) in OWN.items():
        parts.append(m[(m.encoder == blk) & (m["head"] == head)].assign(method=enc)[["dataset", "n", "acc", "method"]])
        choice[enc] = f"{head} on {blk}"
    for enc in NO_AUTHOR_HEAD:   # better head by mean over datasets at n = 5, used at both budgets
        g = m[(m.encoder == enc) & (m.n == "5")].groupby("head").acc.mean()
        head = g.idxmax()
        parts.append(m[(m.encoder == enc) & (m["head"] == head)].assign(method=enc)[["dataset", "n", "acc", "method"]])
        choice[enc] = f"{head} (better of rf/svm)"
    pdat = pd.concat(parts, ignore_index=True)
    pdat.to_csv(D / "per_dataset.csv", index=False)

    rows = []
    for n in ("5", "all"):
        W = pdat[pdat.n == n].pivot(index="dataset", columns="method", values="acc")
        res = []
        for enc in [c for c in W.columns if c != "MiniRocket"]:
            x = W[[enc, "MiniRocket"]].dropna()
            s = (x[enc] - x.MiniRocket).to_numpy()
            if len(s) < 5:
                continue
            lo, hi = bca_ci(s)
            res.append(dict(n=n, encoder=enc, head=choice[enc], n_datasets=len(s), acc_R=x.MiniRocket.mean(),
                            acc_E=x[enc].mean(), S=s.mean(), S_bca_lo95=lo, S_bca_hi95=hi, p_signflip=signflip_test(s),
                            R_better=int((s < 0).sum()), E_better=int((s > 0).sum())))
        if not res:
            continue
        r = pd.DataFrame(res)
        r["p_holm"] = holm(r.p_signflip.to_numpy())
        rows.append(r)
    st = pd.concat(rows).sort_values(["n", "S"], ascending=[True, False])
    st.to_csv(D / "standalone_native.csv", index=False)
    pd.set_option("display.width", 220)
    print(st.round(3).to_string(index=False))
    print(allh.unstack(["head", "n"]).round(2).to_string())

    # Same-head comparison ("play on their field"): S_h = acc(encoder, head h) - acc(MiniRocket, head h).
    # ridge: the shared probe (existing per-dataset files, n = 5); rf / svm: this arm.
    ridge = pd.concat([pd.read_csv(ROOT / "results/stats/per_dataset_trackA_n5.csv").assign(n="5"),
                       pd.read_csv(ROOT / "results/a1/per_dataset.csv")])
    ridge["n"] = ridge.n.astype(str)
    NM = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
          "chronos": "Chronos-T5-large", "chronos2": "Chronos-2", "timesfm": "TimesFM-2.5-200M",
          "toto": "Toto-Open-Base-1.0"}
    rr = ridge[ridge.n == "5"]
    same = [rr.assign(encoder=rr.encoder.map(NM), head="ridge", acc=rr.alone_pre)[["dataset", "encoder", "head", "n", "acc"]],
            rr.groupby("dataset", as_index=False).R.first().assign(encoder="MiniRocket", head="ridge", n="5")
              .rename(columns={"R": "acc"})]
    same = pd.concat(same + [m], ignore_index=True)
    rows = []
    for (n, h), g in same.groupby(["n", "head"]):
        W = g.pivot(index="dataset", columns="encoder", values="acc")
        if "MiniRocket" not in W:
            continue
        res = []
        for enc in [c for c in W.columns if c != "MiniRocket"]:
            x = W[[enc, "MiniRocket"]].dropna()
            s = (x[enc] - x.MiniRocket).to_numpy()
            if len(s) < 5:
                continue
            lo, hi = bca_ci(s)
            res.append(dict(n=n, head=h, encoder=enc, n_datasets=len(s), acc_R=x.MiniRocket.mean(),
                            acc_E=x[enc].mean(), S=s.mean(), S_bca_lo95=lo, S_bca_hi95=hi,
                            p_signflip=signflip_test(s), R_better=int((s < 0).sum()), E_better=int((s > 0).sum())))
        if not res:
            continue
        r = pd.DataFrame(res)
        r["p_holm"] = holm(r.p_signflip.to_numpy())
        rows.append(r)
    sh = pd.concat(rows).sort_values(["n", "head", "S"], ascending=[True, True, False])
    sh.to_csv(D / "same_head.csv", index=False)
    print(sh.round(3).to_string(index=False))

    rep = []
    full = m[m.n == "all"]
    for label, (f, key, blk, head) in PUB.items():
        p = pd.read_csv(D / "published" / f)
        p = p[p.model.str.contains(key, regex=False) & ~p.model.str.contains("LogisticRegression", regex=False)].set_index("dataset").accuracy * 100
        ours = full[(full.encoder == blk) & (full["head"] == head)].set_index("dataset").acc
        j = pd.concat([ours.rename("ours"), p.rename("published")], axis=1, join="inner").dropna()
        dlt = j.ours - j.published
        lo, hi = bca_ci(dlt.to_numpy())
        rep.append(dict(model=label, n_shared=len(j), ours=j.ours.mean(), published=j.published.mean(),
                        diff=dlt.mean(), diff_bca_lo95=lo, diff_bca_hi95=hi, median_abs_diff=dlt.abs().median(),
                        within_2pts=(dlt.abs() <= 2).mean(), pearson=j.corr().iloc[0, 1],
                        published_mean_all=p.mean(), published_n_all=len(p)))
        j.assign(diff=dlt).to_csv(D / f"reproduction_{blk.split()[0].replace('+', 'plus')}_{head}.csv")
    rep = pd.DataFrame(rep)
    rep.to_csv(D / "reproduction.csv", index=False)
    print(rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
