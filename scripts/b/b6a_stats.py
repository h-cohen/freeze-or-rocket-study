"""B6a (EXPLORATORY, DEVIATIONS X16): MiniRocket random states 0-4 on the 96 UCR datasets, n = 5, linear probe.
alone: acc(R_s) (R_s = MiniRocket(random_state=s), s = 0 is R itself); fused: R (state 0) + R_s with learned w,
B(R_s) = acc(R + R_s) - acc(R). Percentile/BCa intervals, two-sided sign-flip p, Holm over s = 1..4.
Seed spread: per dataset SD of acc(R_s) over s = 0..4, averaged.  -> results/b6/b6a_table.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b"))
import bstats as BS  # noqa: E402

M, U, S = BS.M, BS.U, BS.S
df = BS.load_dir(ROOT / "results" / "b6a")
pdf = S.per_dataset(df[df.n == "5"])
R, a, f, w = S.wide(pdf, "5")
rows = []
for s in range(5):
    b = f"Rrs{s}"
    A = a[b].dropna(); B = (f[b] - R).dropna()
    ca, cb = U.ci(A), U.ci(B)
    rows.append(dict(state=s, n_datasets=len(B), acc_alone=ca["mean"], acc_alone_lo95=ca["lo95"],
                     acc_alone_hi95=ca["hi95"], acc_alone_minus_R=(A - R[A.index]).mean(),
                     B=cb["mean"], B_lo95=cb["lo95"], B_hi95=cb["hi95"], B_bca_lo95=cb["bca_lo95"],
                     B_bca_hi95=cb["bca_hi95"], p=M.signflip_test(B.values, 100000, seed=0), w=w[b].mean()))
t = pd.DataFrame(rows)
t.loc[t.state > 0, "p_holm"] = M.holm(t.loc[t.state > 0, "p"].values)
sd = a[[f"Rrs{s}" for s in range(5)]].dropna().std(1, ddof=1)
t["seed_sd_mean"] = sd.mean()
t["label"] = "EXPLORATORY B6a"
(ROOT / "results" / "b6").mkdir(exist_ok=True)
t.to_csv(ROOT / "results" / "b6" / "b6a_table.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(3).to_string(index=False))
print("acc(R) mean", R.mean(), "mean per-dataset SD of acc over states", sd.mean())
