"""EXPLORATORY R-C (DEVIATIONS X19): bounded full fine-tuning of Mantis-8M and MantisV2 on UCR support sets.

Recipe: mantis-tsfm 1.1.0 README "Fine-tuning": MantisTrainer(device, network).fit(X, y) with every default
(fine_tuning_type='full', head = BatchNorm1d + Linear, num_epochs=500, batch_size=256, AdamW lr 2e-4, weight decay 0.05,
learning-rate schedule on). Network = the frozen-analysis checkpoint (audit.blocks.mantis.load: last layer, CLS token).
Input as the frozen analysis: z-normalised series, linear interpolation to 512 (encoders_common.resize_linear).
Training rows: the support set only (draw_support(yF, classes, n, draw); n = 5 draws 0-9, n = "all" draw 0).
Seed: set_determinism(draw) before building the network (one fine-tuning seed per draw). No validation split.
Per (unit, encoder, budget, draw):
  acc_FT        the fine-tuned model's own head (trainer.predict) on the probe-labelled evaluation rows
  E_ft          mantis.embed(fine-tuned network) on all rows (F then E), same output as the frozen analysis
  alone / fused the Stage 1 linear probe (UnitProbe, learned w, preregistered grids) for this (n, draw) only
Usage:
  python scripts/paper/rc_finetune.py time --gpu 5                 # pilot units, timing only (no evaluation)
  python scripts/paper/rc_finetune.py run --enc mantis --budget 5 --gpu 5 [--draws 0-9] [--shard i/k]
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "rc"
LOG = ROOT / "results" / "logs" / "rc"


def x512(Xz):
    import torch
    from freeze_or_rocket.blocks.encoders_common import resize_linear
    out = []
    for i in range(0, len(Xz), 4096):
        out.append(resize_linear(torch.as_tensor(np.ascontiguousarray(Xz[i:i + 4096]), dtype=torch.float32), 512).numpy())
    return np.concatenate(out, 0)


def finetune(u, enc, n, d, device="cuda"):
    from mantis.trainer import MantisTrainer
    from freeze_or_rocket.blocks import mantis as MB
    from freeze_or_rocket.blocks.encoders_common import set_determinism
    from freeze_or_rocket.units import draw_support
    Xz = np.load(ROOT / "data" / "emb" / u.key / "series.npy")
    nF = len(u.yF)
    sF = draw_support(u.yF, u.classes, n, d)
    yS = u.yF[sF]
    cls = np.unique(yS)
    net = MB.load(enc, device)
    set_determinism(d)   # after load (load seeds 0): the head init and batch order follow the draw's seed
    tr = MantisTrainer(device=device, network=net)
    t0 = time.time()
    tr.fit(x512(Xz[sF]), np.searchsorted(cls, yS))
    secs = time.time() - t0
    return tr, Xz, nF, secs


def time_pilots(gpu):
    from freeze_or_rocket.common import gpu_visible
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(gpu)
    from importlib import import_module
    from freeze_or_rocket.units import get_unit
    keys = import_module("02_embed").unit_keys("pilot")
    rows = []
    for k in keys:
        u = get_unit(*k)
        for enc in ("mantis", "mantis_v2"):
            for n in (5, "all"):
                _, _, _, s = finetune(u, enc, n, 0)
                from freeze_or_rocket.units import draw_support
                rows.append(dict(unit=u.key, encoder=enc, budget=str(n), n_support=len(draw_support(u.yF, u.classes, n, 0)),
                                 seconds=s))
                print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "pilot_timing.csv", index=False)


def run_one(u, enc, n, d, device="cuda"):
    from freeze_or_rocket import pipeline as PP
    from freeze_or_rocket.blocks import mantis as MB
    from freeze_or_rocket.blocks.reference import impute_nan
    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.prepare import BlockPrep
    A = __import__("importlib").import_module("02_audit")
    p = OUT / u.key / f"{enc}__ft{n}_d{d}.csv"
    if p.exists():
        return 0.0
    t0 = time.time()
    tr, Xz, nF, secs = finetune(u, enc, n, d, device)
    from freeze_or_rocket.units import draw_support
    cls = np.unique(u.yF[draw_support(u.yF, u.classes, n, d)])
    XE = Xz[nF:][u.probeE]
    pred = cls[tr.predict(x512(XE))]
    acc_ft = accuracy(u.yE[u.probeE], pred)
    net = tr.network.eval()
    Z = MB.embed(net, Xz, device)
    Z, _ = impute_nan(Z, u.cap)
    bp = BlockPrep.fit(Z[u.cap])
    Xp = bp.transform(Z)
    Rp, Rmeta = PP.prepared_block(u, "R")
    up = PP.UnitProbe(u, Rp, device=device, budgets=(n,), draws=(d,))
    G = PP.GramSet(Xp, up.P, up.Erows, device)
    rows, _ = up.run(G)
    Rrows, _ = up.run(None)
    df = pd.concat([A.frame(Rrows, u, "R", Rmeta), A.frame(rows, u, f"{enc}__ft", dict(width=bp.width))], ignore_index=True)
    df["acc_FT"] = acc_ft
    df["ft_seconds"] = secs
    df["total_seconds"] = time.time() - t0
    df["experiment"] = "rc exploratory"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p.with_suffix(".tmp.csv"), index=False)
    os.replace(p.with_suffix(".tmp.csv"), p)
    return time.time() - t0


def run(enc, budget, gpu, draws, shard, cap_s):
    from freeze_or_rocket.common import gpu_visible
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(gpu)
    from freeze_or_rocket.units import all_unit_keys, get_unit
    n = budget if budget == "all" else int(budget)
    keys = all_unit_keys("A")
    i, k = map(int, shard.split("/"))
    LOG.mkdir(parents=True, exist_ok=True)
    acct = LOG / "gpu_seconds.jsonl"
    for key in keys[i::k]:
        u = get_unit(*key)
        for d in ([0] if n == "all" else draws):
            used = sum(json.loads(l)["s"] for l in acct.read_text().splitlines()) if acct.exists() else 0.0
            if used > cap_s:
                print(f"STOP cap reached: {used / 3600:.2f} h", flush=True)
                return
            try:
                s = run_one(u, enc, n, d)
                if s:
                    with open(acct, "a") as f:
                        f.write(json.dumps(dict(unit=u.key, enc=enc, n=str(n), d=d, s=s)) + "\n")
                    print(u.key, enc, n, d, f"{s:.0f}s", flush=True)
            except Exception as e:
                traceback.print_exc()
                with open(LOG / "failures.log", "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{u.key}\t{enc}\t{n}\t{d}\t{e!r}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["time", "run"])
    ap.add_argument("--enc", default="mantis")
    ap.add_argument("--budget", default="5")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--draws", default="0-9")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--cap-hours", type=float, default=30.0)
    a = ap.parse_args()
    if a.what == "time":
        time_pilots(a.gpu)
    else:
        lo, hi = map(int, a.draws.split("-"))
        run(a.enc, a.budget, a.gpu, list(range(lo, hi + 1)), a.shard, a.cap_hours * 3600)
