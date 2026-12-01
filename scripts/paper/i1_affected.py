"""EXPLORATORY I1 (X20): affected units/blocks from results/paper/i1_pca_scan.csv with their stored B(E_pre), B(E_twin).
Stored values: UEA results/uea/per_dataset_n5.csv and results/uea_new/per_dataset_n5.csv (n = 5); UCR SE3 from
results/stage2/se3/<unit>/ fused rows minus Stage 1 R (results/audit/<unit>/R*.csv), n = 5 [derived here]."""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
s = pd.read_csv(ROOT / "results/paper/i1_pca_scan.csv")
s = s[(s.status == "ok") & s.block.str.contains("__pre|__twin")]
s["family"] = s.block.str.split("__").str[0]
aff = s[s.n_tiny_survive > 0].groupby(["dataset", "track", "pca", "family"]).agg(
    blocks=("block", lambda b: ",".join(x.split("__")[1] for x in b)), n_tiny=("n_tiny", "max"),
    n_tiny_survive=("n_tiny_survive", "max")).reset_index()
rows = []
for r in aff.itertuples():
    B_pre = B_twin = None; src = ""
    if r.track == "U":
        for f in ("results/uea/per_dataset_n5.csv", "results/uea_new/per_dataset_n5.csv"):
            d = pd.read_csv(ROOT / f)
            d = d[(d.dataset == r.dataset) & (d.encoder == r.family)]
            if len(d):
                B_pre, B_twin, src = d.B_pre.iloc[0], d.B_rand.iloc[0], f
    else:   # SE3
        u = f"{r.dataset}__f0"
        R = pd.concat(pd.read_csv(p) for p in glob.glob(str(ROOT / f"results/audit/{u}/R*.csv")))
        R = R[(R.arm == "R") & (R.n.astype(str) == "5") & (R.probe == "linear")].acc.mean() * 100
        fu = pd.concat(pd.read_csv(p) for p in glob.glob(str(ROOT / f"results/stage2/se3/{u}/{r.family}__*.csv")))
        fu = fu[(fu.arm == "fused") & (fu.n.astype(str) == "5")]
        fu["v"] = fu.block.str.split("__").str[1]
        B_pre = fu[fu.v == "pre"].acc.mean() * 100 - R
        B_twin = fu[fu.v.str.startswith("twin")].groupby("v").acc.mean().mean() * 100 - R
        src = f"results/stage2/se3/{u}/ minus results/audit/{u}/R [derived here]"
    rows.append(dict(r._asdict(), B_pre_stored=B_pre, B_twin_stored=B_twin, source=src))
out = pd.DataFrame(rows).drop(columns="Index")
out.to_csv(ROOT / "results/paper/i1_affected.csv", index=False)
print(out.round(2).to_string(index=False))
