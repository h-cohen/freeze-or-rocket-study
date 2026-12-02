"""X3a / X3b (EXPLORATORY, DEVIATIONS X3): is the Track B gain explained by channel handling?

  X3a  R' = MiniRocket fitted per channel and concatenated (same input, settings as R) as the
       baseline. Arms: R' alone; R' + X fused for X in {E_pre, 5 twins} of each encoder (Stage 1
       Track B blocks). X alone is the Stage 1 arm (it does not depend on the baseline).
  X3b  One channel (first accelerometer axis of the first sensor, fixed in X3 before any score):
       R1 = MiniRocket on that channel; X1 = first d columns of the cached raw encoder block
       (channel-major concatenation, d = width / number of channels). Arms: R1 alone, X1 alone,
       R1 + X1 fused.
Track B units, n = 5, draws 0-9, linear probe with learned w (section 6.4). Grams on CPU (the GPUs
run TabPFN). Output: results/x3/{x3a,x3b}/<unit>/<block>.csv and .preds.npz (keys
"linear|<arm>|5|<draw>"), same layout as Stage 1, so the pooled Track B bootstrap reads them.

  a3r512  PREREG-ADDENDUM-2 A3 descriptive check (DEVIATIONS X9): baseline R512 = MiniRocket on the
       512-sample linear resample that the encoders receive (computed in memory, not cached); fused arm
       with every encoder block (5 primary + 3 new, pre + twins); Grams over support rows only.
       Output results/a3/r512_probe/<unit>/.

Usage: python scripts/14_x3_channels.py {x3a,x3b,a3r512} [--shard i/k]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "16")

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
from freeze_or_rocket.common import ROOT, config_hash, git_commit  # noqa: E402

OUT = ROOT / "results" / "x3"
LOG = ROOT / "results" / "logs" / "x3_failures.log"
CHANNEL0 = {"uci_har": "body_acc_x", "mhealth": "chest_acc_x", "harth": "back_x", "wisdm": "phone_acc_x"}


def baseline(u, Xz, kind):
    """Cached raw baseline block: 'R_perchannel' (X3a) or 'R_ch0' (X3b)."""
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.blocks.minirocket import minirocket
    if kind == "R512":
        from freeze_or_rocket.pipeline import _load
        return _load(u, "R512")
    if cache.exists(u.key, kind):
        return cache.load(u.key, kind)
    t0 = time.time()
    if kind == "R_perchannel":
        Z = np.concatenate([minirocket(Xz[:, [c], :], u.cap) for c in range(Xz.shape[1])], 1)
    else:
        Z = minirocket(Xz[:, [0], :], u.cap)
    cache.save(u.key, kind, Z, {"what": kind, "channels": int(Xz.shape[1]), "sec": time.time() - t0})
    return Z


def prep(u, Z):
    from freeze_or_rocket.blocks.reference import impute_nan
    from freeze_or_rocket.prepare import BlockPrep
    Z, _ = impute_nan(np.asarray(Z, np.float32), u.cap)
    return BlockPrep.fit(Z[u.cap]).transform(Z).astype(np.float32)


def run_unit(key, exp):
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, encoder_blocks
    from freeze_or_rocket.units import get_unit
    u = get_unit(*key)
    d = (ROOT / "results" / "a3" / "r512_probe" / u.key) if exp == "a3r512" else (OUT / exp / u.key)
    d.mkdir(parents=True, exist_ok=True)
    from freeze_or_rocket.data_new import NEW_DATASETS
    from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS
    # PREREG-ADDENDUM-2 A2 (descriptive): on the new datasets X3a also covers the three new encoders
    from freeze_or_rocket.data_a3 import A3_DATASETS
    blocks = encoder_blocks(ENCODERS + NEW_ENCODERS) if u.dataset in NEW_DATASETS + A3_DATASETS else encoder_blocks()
    base = {"x3a": "R_perchannel", "x3b": "R_ch0", "a3r512": "R512"}[exp]
    if all((d / f"{b}.csv").exists() for b in [base] + blocks):
        return
    Xz = import_module("02_embed").Xz_of(u)
    C = Xz.shape[1]
    from freeze_or_rocket.data_har import load as har_load  # channel names, to record the channel used
    ch = list(har_load(u.dataset, ROOT)["channels"])
    if exp == "x3b":
        assert ch[0] == CHANNEL0[u.dataset], (u.dataset, ch[0])
    t0 = time.time()
    Bp = prep(u, baseline(u, Xz, base))
    up = UnitProbe(u, Bp, device=None, budgets=(5,), support_pool=exp == "a3r512")
    width_base = Bp.shape[1]
    del Bp
    print(u.key, exp, "baseline ready", width_base, f"{time.time() - t0:.0f}s", flush=True)

    def save(name, rows, preds, width):
        df = pd.DataFrame(rows)
        for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("block", name)][::-1]:
            df.insert(0, c, v)
        df["experiment"], df["baseline"], df["baseline_width"], df["width"] = exp, base, width_base, width
        df["channel"] = CHANNEL0.get(u.dataset) if exp == "x3b" else f"all {C}"
        df["config_hash"], df["git_commit"] = config_hash(), git_commit()
        np.savez_compressed(d / f"{name}.preds.npz", **{f"linear|{k}": v for k, v in preds.items()})
        df.to_csv(d / f"{name}.tmp.csv", index=False)
        os.replace(d / f"{name}.tmp.csv", d / f"{name}.csv")

    if not (d / f"{base}.csv").exists():
        rows, preds = up.run(None, keep_pred=True)
        save(base, rows, preds, width_base)
    arms = ("fused",) if exp in ("x3a", "a3r512") else ("alone", "fused")
    for b in blocks:
        if (d / f"{b}.csv").exists():
            continue
        try:
            t1 = time.time()
            Z = cache.load(u.key, b)
            if exp in ("x3a", "a3r512"):
                from freeze_or_rocket.pipeline import prepared_block
                Xp, _ = prepared_block(u, b)            # Stage 1 Track B block (PCA rule included)
            else:
                assert Z.shape[1] % C == 0, (b, Z.shape, C)
                Xp = prep(u, Z[:, : Z.shape[1] // C])
            G = GramSet(Xp, up.P, up.Erows, None)
            rows, preds = up.run(G, arms=arms, keep_pred=True)
            save(b, rows, preds, Xp.shape[1])
            print(u.key, exp, b, f"{time.time() - t1:.0f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{exp}\t{u.key}\t{b}\t{e!r}\n")


def main():
    from freeze_or_rocket.units import trackb_unit_keys
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["x3a", "x3b", "a3r512"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--datasets", nargs="*", default=None, help="Track B datasets (default: the four of Stage 1)")
    a = ap.parse_args()
    keys = trackb_unit_keys(tuple(a.datasets)) if a.datasets else trackb_unit_keys()
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key, a.exp)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{a.exp}\t{key}\t-\t{e!r}\n")


if __name__ == "__main__":
    main()
