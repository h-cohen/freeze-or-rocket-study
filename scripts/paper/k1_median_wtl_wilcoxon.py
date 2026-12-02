"""K1 (2026-11-24c, read-only): median, W/T/L and Wilcoxon signed-rank of B(E_pre) per encoder.

No new score. Per-dataset accuracies only.
- R = MiniRocket: results/paper/per_dataset_all.csv (UCR, UEA, MONSTER; n = 5; learned w), 5 primary + 3 @L.
- R = MR-Hydra, UCR: SE1 frame (07_stage2.se_frames, results/exploratory/e1), 03_stats.per_dataset, 5 primary.
- R = MR-Hydra, MONSTER: results/i3/i3_monster_n5_per_dataset_B.csv (columns <enc>__pre = B(E_pre)), 5 primary.
W/T/L: sign of B(E_pre) per dataset (tie = |B| < 1e-9). Wilcoxon: scipy.stats.wilcoxon, two-sided,
zero_method='wilcox' (ties dropped). Holm over the encoders of one (benchmark, R) family.
Output: results/k/k1_median_wtl_wilcoxon.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402

NAMES = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
         "chronos": "Chronos-T5"}
PRIMARY = list(NAMES.values())
ATL = ["Mantis-8M@L2", "Mantis+@L1", "MantisV2@L2"]


def row(bench, R, enc, b, src):
    b = np.asarray(b, float)
    nz = b[np.abs(b) >= 1e-9]
    p = wilcoxon(nz, alternative="two-sided").pvalue if len(nz) else np.nan
    return dict(benchmark=bench, R=R, encoder=enc, n_datasets=len(b), mean_B=b.mean(), median_B=np.median(b),
                W=int((b >= 1e-9).sum()), T=int((np.abs(b) < 1e-9).sum()), L=int((b <= -1e-9).sum()),
                wilcoxon_p=p, source=src)


rows = []
pda = pd.read_csv(ROOT / "results/paper/per_dataset_all.csv")
pda = pda[pda.budget.astype(str) == "5"]
for bench in ["UCR", "UEA", "MONSTER"]:
    for enc in PRIMARY + ATL:
        d = pda[(pda.benchmark == bench) & (pda.encoder == enc)]
        b = d.acc_R_E_pre - d.acc_R
        rows.append(row(bench, "MiniRocket", enc, b, "results/paper/per_dataset_all.csv"))

S2 = import_module("07_stage2")
S3 = import_module("03_stats")
se1 = [d for lab, d, _ in S2.se_frames() if lab.startswith("SE1")][0]
pdf = S3.per_dataset(se1, "linear")
for fam, enc in NAMES.items():
    q = S3.quantities(pdf, "5", fam)
    rows.append(row("UCR", "MR-Hydra", enc, q["B_pre"], "SE1: results/exploratory/e1 + results/audit (07_stage2.se_frames)"))

i3 = pd.read_csv(ROOT / "results/i3/i3_monster_n5_per_dataset_B.csv")
for fam, enc in NAMES.items():
    rows.append(row("MONSTER", "MR-Hydra", enc, i3[f"{fam}__pre"], "results/i3/i3_monster_n5_per_dataset_B.csv"))

out = pd.DataFrame(rows)
out["wilcoxon_p_holm"] = np.nan
for _, g in out.groupby(["benchmark", "R"]):
    out.loc[g.index, "wilcoxon_p_holm"] = M.holm(g.wilcoxon_p.fillna(1))
out.to_csv(ROOT / "results/k/k1_median_wtl_wilcoxon.csv", index=False)
print(out.drop(columns="source").round(4).to_string(index=False))
