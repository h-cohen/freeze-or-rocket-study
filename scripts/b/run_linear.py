"""EXPLORATORY program B (DEVIATIONS X11+): linear probe (section 6.4, learned w, preregistered grids) for new
blocks, through the Stage 1 pipeline unchanged: prepared_block (impute, Track B/U PCA rule, standardise on
the cap rows, / sqrt(width)), UnitProbe, arms R / alone / fused, n = 5, draws 0-9. CPU only.

Extra blocks not in the cache:
  Rrs<s>   B6a: MiniRocket(n_kernels=10000, random_state=s) fitted on the cap rows of the unit's z-normalised
           series (audit.blocks.minirocket, same settings as R). Not cached (computed in the run).
Output: results/<item>/<unit>/<block>.csv (Stage 1 schema + column "experiment"); R alone -> R.csv.
Track B also writes <block>.preds.npz (keys "linear|<arm>|5|<draw>").
Usage: python scripts/b/run_linear.py --item b4 --units A --blocks mantis__perm0 ... [--shard i/k]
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))


def prepared(u, name):
    from freeze_or_rocket.pipeline import prepared_block
    from freeze_or_rocket.prepare import BlockPrep
    if name.startswith("Rrs"):
        from freeze_or_rocket.blocks.minirocket import minirocket
        from freeze_or_rocket.blocks.reference import impute_nan
        Xz = np.load(ROOT / "data" / "emb" / u.key / "series.npy")
        Z, _ = impute_nan(minirocket(Xz, u.cap, random_state=int(name[3:])), u.cap)
        bp = BlockPrep.fit(Z[u.cap])
        return bp.transform(Z), dict(width=bp.width)
    return prepared_block(u, name)


def run_unit(key, item, blocks, budgets):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit
    A = import_module("02_audit")
    u = get_unit(*key)
    d = ROOT / "results" / item / u.key
    todo = [b for b in blocks if not (d / f"{b}.csv").exists()]
    if not todo and (d / "R.csv").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    Rp, Rmeta = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=budgets, support_pool=True)
    del Rp
    keepB = u.track == "B"

    def save(b, rows, preds, meta):
        df = A.frame(rows, u, b, meta)
        df["experiment"] = f"{item} exploratory"
        if preds:
            np.savez_compressed(d / f"{b}.preds.npz", **{f"linear|{k}": v for k, v in preds.items()})
        df.to_csv(d / f"{b}.tmp.csv", index=False)
        os.replace(d / f"{b}.tmp.csv", d / f"{b}.csv")

    if not (d / "R.csv").exists():
        rows, preds = up.run(None, keep_pred=keepB)
        save("R", rows, preds, Rmeta)
    for b in todo:
        try:
            t1 = time.time()
            Xp, meta = prepared(u, b)
            G = GramSet(Xp, up.P, up.Erows, None)
            del Xp
            rows, preds = up.run(G, keep_pred=keepB)
            save(b, rows, preds, meta)
            print(u.key, b, f"{time.time() - t1:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            (ROOT / "results" / "logs" / "b").mkdir(parents=True, exist_ok=True)
            with open(ROOT / "results" / "logs" / "b" / f"{item}_failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{u.key}\t{b}\t{e!r}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--units", default="A")
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--budgets", nargs="*", type=int, default=[5])
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    keys = import_module("02_embed").unit_keys(a.units)
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key, a.item, a.blocks, tuple(a.budgets))
        except Exception as e:
            traceback.print_exc()
            with open(ROOT / "results" / "logs" / "b" / f"{a.item}_failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{key}\t*\t{e!r}\n")


if __name__ == "__main__":
    main()
