"""K2 (2026-11-24c, EXPLORATORY, DEVIATIONS X21): fixed-w refits on UCR, n = 5, R = MiniRocket, CPU only.

Per unit: rows for R arm and, for each primary encoder block (pre + 5 twins), the fused arm at every fixed w of
PL.W_GRID (alpha by LOO at that w). Output results/k2/<unit>.csv (+ CPU seconds). Summary: --summarize.
Cap: 6 CPU-h summed process CPU time; no new unit starts once reached.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import time
from importlib import import_module
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "k2"
CAP_S = 6 * 3600
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]


def used():
    return sum(float(p.read_text()) for p in OUT.glob("*.cpusec"))


def unit(key):
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, encoder_blocks, prepared_block
    from freeze_or_rocket.units import get_unit
    if used() > CAP_S:
        return key, "skipped (cap)"
    u = get_unit(*key)
    if (OUT / f"{u.key}.csv").exists():
        return key, "exists"
    t0 = time.process_time()
    Rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(5,), support_pool=True)
    rows, _ = up.run(None)
    out = [dict(r, block="R") for r in rows]
    for b in encoder_blocks(ENC):
        Xp, _ = prepared_block(u, b)
        G = GramSet(Xp, up.P, up.Erows, None)
        for w in PL.W_GRID:
            rows, _ = up.run(G, arms=("fused",), fixed_w=w)
            out += [dict(r, block=b, fixed_w=w) for r in rows]
    df = pd.DataFrame(out)
    df.insert(0, "dataset", u.dataset)
    df.to_csv(OUT / f"{u.key}.csv", index=False)
    (OUT / f"{u.key}.cpusec").write_text(str(time.process_time() - t0))
    return key, "done"


def main():
    E = import_module("05_exploratory")
    keys = E.unit_keys("A")
    with Pool(16) as p:
        for k, s in p.imap_unordered(unit, keys):
            print(k, s, f"CPU-h used {used() / 3600:.2f}", flush=True)


if __name__ == "__main__":
    main()
