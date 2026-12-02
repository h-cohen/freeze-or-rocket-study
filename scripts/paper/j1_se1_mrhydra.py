"""J1 (2026-11-24, read-only): UCR SE1 (MR-Hydra as R), B(E_pre) and B(E_twin) per encoder.

Pure arithmetic over committed files: Stage-1 linear rows (03_stats.load_all) and the E1 MR-Hydra
files under results/exploratory/e1 (frame built by 07_stage2.se_frames, label "SE1"). No probe.
Output: results/paper/j1_se1_mrhydra.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402

S2 = import_module("07_stage2")
S3 = import_module("03_stats")
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]

se1 = [d for lab, d, _ in S2.se_frames() if lab.startswith("SE1")][0]
pdf = S3.per_dataset(se1, "linear")
rows = []
for fam in ENC:
    q = S3.quantities(pdf, "5", fam)
    for qty in ("B_pre", "B_rand"):
        x = q[qty].to_numpy(float)
        r = M.mean_ci(x, n_boot=10000, seed=0)
        b = M.bca_ci(x, 10000, seed=20261111)
        rows.append(dict(encoder=fam, quantity=qty, n_datasets=len(x), mean=r["mean"], lo95=r["lo95"],
                         hi95=r["hi95"], bca_lo95=b[0], bca_hi95=b[1], median=float(np.median(x)),
                         n_pos=int((x > 0).sum())))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "paper" / "j1_se1_mrhydra.csv", index=False)
print(out.round(3).to_string(index=False))
