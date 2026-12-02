"""K2 summary (EXPLORATORY, X21): oracle-w bounds from results/k2/<unit>.csv. Upper bounds (w chosen on test)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402

ENC = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
       "chronos": "Chronos-T5"}
pda = pd.read_csv(ROOT / "results/paper/per_dataset_all.csv")
pda = pda[(pda.benchmark == "UCR") & (pda.budget.astype(str) == "5")]
ds96 = sorted(pda.dataset.unique())
d = pd.concat(pd.read_csv(f) for f in (ROOT / "results/k2").glob("*.csv"))
d = d[d.dataset.isin(ds96) & (d.n.astype(str) == "5")]
d["acc"] *= 100
R = d[d.block == "R"].set_index(["dataset", "draw"]).acc
# check R arm against Stage 1
st = []
for ds in ds96:
    r = pd.read_csv(ROOT / f"results/audit/{ds}__f0/R.csv")
    r = r[(r.n.astype(str) == "5") & (r.probe == "linear")]
    st.append(r[["dataset", "draw", "acc"]])
st = pd.concat(st).set_index(["dataset", "draw"]).acc * 100
chk = (R - st.reindex(R.index)).abs()
F = d[d.block != "R"].copy()
F["fam"] = F.block.str.split("__").str[0]
F["var"] = F.block.str.split("__").str[1]
F["R"] = R.reindex(pd.MultiIndex.from_frame(F[["dataset", "draw"]])).to_numpy()
w1 = F[F.fixed_w == 1.0]
print(f"datasets {d.dataset.nunique()}/96; R vs results/audit R.csv max|diff| {chk.max():.2e}; "
      f"fused(w=1) vs R max|diff| {(w1.acc - w1.R).abs().max():.2e}")
orc = F.groupby(["fam", "var", "dataset", "draw"]).apply(lambda g: g.acc.max() - g.R.iloc[0]).rename("orc").reset_index()
rows = []
for fam, name in ENC.items():
    o = orc[orc.fam == fam]
    pre = o[o["var"] == "pre"].groupby("dataset").orc.mean()
    tw = o[o["var"] != "pre"].groupby(["dataset"]).orc.mean()
    g = (pre - tw).dropna()
    P = F[(F.fam == fam) & (F["var"] == "pre")]
    mw = P.groupby("fixed_w").apply(lambda x: (x.acc - x.R).mean())   # mean over datasets x draws
    wstar = float(mw.idxmax())
    bw = P[P.fixed_w == wstar].assign(b=lambda x: x.acc - x.R).groupby("dataset").b.mean()
    learned = pda[pda.encoder == name].set_index("dataset").B_pre
    for q, x in [("a_oracle_B_pre", pre), ("b_oracle_B_twin", tw), ("oracle_G_cond", g),
                 ("c_B_pre_at_best_fixed_w", bw), ("learned_w_B_pre", learned.reindex(pre.index))]:
        r = M.mean_ci(x.to_numpy(float), n_boot=10000, seed=0)
        rows.append(dict(encoder=name, quantity=q, n_datasets=len(x), mean=r["mean"], lo95=r["lo95"],
                         hi95=r["hi95"], median=float(x.median()), best_fixed_w=wstar if q.startswith("c_") else np.nan))
    for w, v in mw.items():
        rows.append(dict(encoder=name, quantity=f"mean_B_pre_at_w={w}", n_datasets=P.dataset.nunique(), mean=v))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/paper/k2_oracle_w_summary.csv", index=False)
print(out[~out.quantity.str.startswith("mean_B")].round(3).to_string(index=False))
print(out[out.quantity.str.startswith("mean_B")].pivot(index="quantity", columns="encoder", values="mean").round(2))
