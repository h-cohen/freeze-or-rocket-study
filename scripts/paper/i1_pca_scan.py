"""EXPLORATORY I1 (steering 2026-11-23b): integrity scan of PCA-reduced encoder blocks. Read-only, CPU, 1 thread.

For every cached unit and encoder block (pretrained, twin, @L) that goes through prepare.pca_reduce
(pipeline.raw_block: tracks B/U/M, width > 4096 -> 1024 PCs; and SE3 on UCR: 64 PCs), recompute only the PCA
(same function, same random_state) and the fit-set (u.cap) column variances before BlockPrep. No probe, no score.
Reports per unit and block: k components, number with var < 1e-10 * max var, and how many of those have
std >= COL_STD_FLOOR (survive the constant-column drop). Output: results/paper/i1_pca_scan.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, raw_block  # noqa: E402
from freeze_or_rocket.prepare import COL_STD_FLOOR, pca_reduce  # noqa: E402
from freeze_or_rocket.units import get_unit  # noqa: E402

FAMS = set(ENCODERS + NEW_ENCODERS + ("moment_small",))
SE3_FAMS = set(ENCODERS)   # 07_stage2.blocks_for("se3") = encoder_blocks()
EMB = ROOT / "data" / "emb"


def jobs():
    out = []
    for d in sorted(EMB.iterdir()):
        if "__f" not in d.name:
            continue
        ds, f = d.name.rsplit("__f", 1)
        blocks = sorted(p.stem for p in d.glob("*.npy") if p.stem.split("__")[0] in FAMS)
        out.append((ds, int(f), blocks))
    return out


def scan(job):
    ds, f, blocks = job
    rows = []
    try:
        u = get_unit(ds, f)
    except Exception as e:
        return [dict(dataset=ds, fold=f, block="-", status=f"unit error {e!r}")]
    for b in blocks:
        try:
            if u.track == "A":
                if b.split("__")[0] not in SE3_FAMS or "__L" in b:
                    continue
                Z, meta = raw_block(u, b)
                Z = pca_reduce(Z, u.cap, 64); where = "SE3 (64 PCs)"
            else:
                Z, meta = raw_block(u, b)
                if "pca" not in meta:
                    continue
                where = "raw_block (1024 PCs)"
            Zf = np.asarray(Z[u.cap], np.float64)
            var = Zf.var(0)
            tiny = var < 1e-10 * var.max()
            rows.append(dict(dataset=ds, fold=f, track=u.track, block=b, pca=where, k=Z.shape[1],
                             n_fit=len(u.cap), n_tiny=int(tiny.sum()),
                             n_tiny_survive=int((tiny & (np.sqrt(var) >= COL_STD_FLOOR)).sum()),
                             min_var_ratio=float(var.min() / var.max()), status="ok"))
        except Exception as e:
            rows.append(dict(dataset=ds, fold=f, block=b, status=f"error {e!r}"))
    print(ds, f, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    J = jobs()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p:
        res = [r for rs in p.imap_unordered(scan, J) for r in rs]
    df = pd.DataFrame(res).sort_values(["dataset", "fold", "block"])
    (ROOT / "results" / "paper").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "paper" / "i1_pca_scan.csv", index=False)
    print(df.groupby(["track", "pca"])[["n_tiny", "n_tiny_survive"]].agg(["count", "sum"]))
