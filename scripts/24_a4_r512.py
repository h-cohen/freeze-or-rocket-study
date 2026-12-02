"""PREREG-ADDENDUM-2 A4, descriptive (DEVIATIONS X10): for the six MONSTER datasets longer than 2,048
samples, baseline R512 = MiniRocket on the 512-sample linear resample that the encoders receive
(pipeline.resample512 of the unit's z-normalised series, fitted on the cap rows; not cached).
Arms: R512 alone and R512 + X fused for every encoder block (5 primary + 3 new, pre + twins), n = 5,
draws 0-9, linear probe with learned w, Grams over support rows. Output results/a4/r512_probe/<unit>/.

Usage: python scripts/24_a4_r512.py <dataset> [--gpu 7]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import argparse
import os
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket.common import ROOT, config_hash, git_commit, gpu_visible  # noqa: E402

LOG = ROOT / "results" / "logs" / "a4" / "r512_failures.log"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    dev = None
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
        dev = "cuda"
    from freeze_or_rocket.blocks.minirocket import minirocket
    from freeze_or_rocket.blocks.reference import impute_nan
    from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, GramSet, UnitProbe, encoder_blocks, prepared_block, resample512
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.units import get_unit

    u = get_unit(a.dataset, 0)
    d = ROOT / "results" / "a4" / "r512_probe" / u.key
    d.mkdir(parents=True, exist_ok=True)
    blocks = encoder_blocks(ENCODERS + NEW_ENCODERS)
    if all((d / f"{b}.csv").exists() for b in ["R512"] + blocks):
        return
    Xz = import_module("02_embed").Xz_of(u)
    t0 = time.time()
    Z, _ = impute_nan(np.asarray(minirocket(resample512(Xz), u.cap), np.float32), u.cap)
    Bp = BlockPrep.fit(Z[u.cap]).transform(Z).astype(np.float32)
    del Z, Xz
    up = UnitProbe(u, Bp, device=dev, budgets=(5,), support_pool=True)
    wb = Bp.shape[1]
    del Bp
    print(u.key, "R512 ready", wb, f"{time.time() - t0:.0f}s", flush=True)

    def save(name, rows, width):
        df = pd.DataFrame(rows)
        for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("block", name)][::-1]:
            df.insert(0, c, v)
        df["baseline"], df["baseline_width"], df["width"] = "R512", wb, width
        df["config_hash"], df["git_commit"] = config_hash(), git_commit()
        df.to_csv(d / f"{name}.tmp.csv", index=False)
        os.replace(d / f"{name}.tmp.csv", d / f"{name}.csv")

    if not (d / "R512.csv").exists():
        rows, _ = up.run(None)
        save("R512", rows, wb)
    for b in blocks:
        if (d / f"{b}.csv").exists():
            continue
        try:
            t1 = time.time()
            Xp, _ = prepared_block(u, b)
            G = GramSet(Xp, up.P, up.Erows, dev)
            rows, _ = up.run(G, arms=("fused",))
            save(b, rows, Xp.shape[1])
            print(u.key, "R512", b, f"{time.time() - t1:.0f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{u.key}\t{b}\t{e!r}\n")


if __name__ == "__main__":
    main()
