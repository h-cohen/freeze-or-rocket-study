"""X2 part B2(b) (EXPLORATORY): TabPFN with the least-compressed R that fits (full standardised R,
9,996 columns; feasibility on Crop, results/x2/b2b_feasibility.json), X at 64 PCs as in section 6.5.
24 Track A datasets (results/x2/b2b_datasets.txt, rng 20261111), n = 5, draws 0-2.
Arms: R alone; R + X (fused) for X in {E_pre, 5 twins} of each encoder.
Output: results/x2/b2b/<dataset>.csv
--controls (steering item 3a, EXPLORATORY): fused arms for the reference blocks (Hydra, Catch22, QUANT,
MR-Hydra) and the planted blocks at every preregistered gamma, same datasets and draws, same X
preparation (64 PCs, standardised); output results/x2/b2b_controls/<dataset>.csv.
Usage: python scripts/11_b2b_tabpfn_fullR.py --gpu 5 [--shard i/k] [--controls]"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT, config_hash, gpu_visible  # noqa: E402

OUT = ROOT / "results" / "x2" / "b2b"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]


def run(name, controls=False):
    from freeze_or_rocket import probe_nonlinear as PN
    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.pipeline import REFERENCE, planted_blocks, raw_block
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.units import draw_support, get_unit
    u = get_unit(name, 0)
    out = (OUT.parent / "b2b_controls" if controls else OUT) / f"{u.key}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["arm", "block", "draw"])
    have = set(zip(done.arm, done.block, done.draw))
    R = raw_block(u, "R")[0]
    bp = BlockPrep.fit(R[u.cap])
    Rs = ((R - bp.mean) / bp.std)[:, bp.keep].astype(np.float32)
    nF = len(u.yF)
    E = nF + np.flatnonzero(u.probeE)
    yE = u.yE[u.probeE]
    rows = done.to_dict("records")
    jobs = [("R", "R")] + [("fused", f"{f}__{v}") for f in ENC for v in ["pre"] + TWINS]
    if controls:
        jobs = [("fused", b) for b in list(REFERENCE) + planted_blocks()]
    for arm, block in jobs:
        X = None if arm == "R" else PN.reduce_std(raw_block(u, block)[0], u.cap, 64)
        M = Rs if X is None else np.hstack([Rs, X])
        for d in range(3):
            if (arm, block, d) in have:
                continue
            s = draw_support(u.yF, u.classes, 5, d)
            t0 = time.time()
            pred, _ = PN.fit_predict(M[s], u.yF[s], M[E], backend="tabpfn", device="cuda")
            rows.append(dict(dataset=u.dataset, arm=arm, block=block, draw=d, n="5", R_form="full",
                             width=M.shape[1], acc=accuracy(yE, pred), sec=time.time() - t0,
                             config_hash=config_hash()))
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out.with_suffix(".tmp.csv"), index=False)
            os.replace(out.with_suffix(".tmp.csv"), out)
    print(name, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--controls", action="store_true")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    names = (ROOT / "results" / "x2" / "b2b_datasets.txt").read_text().split()
    i, k = map(int, a.shard.split("/"))
    for n in names[i::k]:
        try:
            run(n, a.controls)
        except Exception as e:
            traceback.print_exc()
            with open(ROOT / "results" / "logs" / "b2b_failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{n}\t{e!r}\n")


if __name__ == "__main__":
    main()
