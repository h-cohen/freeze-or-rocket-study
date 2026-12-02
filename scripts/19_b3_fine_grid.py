"""B3 (EXPLORATORY, DEVIATIONS X6): finer block-weight grid for the linear probe.

Reruns the fused arm of the linear probe at n = 5, draws 0-9, with w in W_GRID_FINE =
{0, .1, .25, .5, .75, .9, .95, .98, .99, 1} (preregistered grid lacks .95-.99). Everything else is
Stage 1: same alpha grid, LOO rule and tie-break, support draws, block preparation (incl. Track B/U PCA
rule) and cached raw blocks (no re-embedding). Arms R and alone do not depend on w and are not rerun;
the stats take them from results/audit (probe "linear").
Blocks: 5 encoders x (pre + 5 twins), hydra, catch22, quant, mr_hydra, planted. Units: Track A (96 UCR),
Track U (20 UEA), Track B (all folds). Grams and eigh on CPU.
Output (never results/audit): results/b3/<unit>/<block>.csv (Stage 1 schema, probe "linear_fine",
arm "fused") and, for Track B, <block>.preds.npz (keys "linear_fine|fused|5|<draw>").
Usage: python scripts/19_b3_fine_grid.py {A,UEA,B} [--shard i/k]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")

import argparse
import os
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket.common import ROOT  # noqa: E402

OUT = ROOT / "results" / "b3"
LOG = ROOT / "results" / "logs" / "b3_failures.log"
TAG = "linear_fine"


def blocks():
    from freeze_or_rocket.pipeline import REFERENCE, encoder_blocks, planted_blocks
    return encoder_blocks() + list(REFERENCE) + planted_blocks()


def run_unit(key):
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit
    A = import_module("02_audit")
    u = get_unit(*key)
    d = OUT / u.key
    todo = [b for b in blocks() if not (d / f"{b}.csv").exists()]
    if not todo:
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(5,))
    del Rp
    keepB = u.track == "B"
    for b in todo:
        try:
            t1 = time.time()
            Xp, meta = prepared_block(u, b)
            G = GramSet(Xp, up.P, up.Erows, None)
            del Xp
            rows, preds = up.run(G, arms=("fused",), tag=TAG, keep_pred=keepB, w_grid=PL.W_GRID_FINE)
            df = A.frame(rows, u, b, meta)
            df["experiment"] = "B3 exploratory (X6)"
            if preds:
                np.savez_compressed(d / f"{b}.preds.npz", **{f"{TAG}|{k}": v for k, v in preds.items()})
            df.to_csv(d / f"{b}.tmp.csv", index=False)
            os.replace(d / f"{b}.tmp.csv", d / f"{b}.csv")
            print(u.key, b, f"{time.time() - t1:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{u.key}\t{b}\t{e!r}\n")
    print(u.key, "done", f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units", choices=["A", "UEA", "B"])
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    keys = import_module("02_embed").unit_keys(a.units)
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{key}\t-\t{e!r}\n")


if __name__ == "__main__":
    main()
