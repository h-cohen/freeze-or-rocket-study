"""EXPLORATORY program B (DEVIATIONS X11+): orchestrate scripts/b/variant_worker.py (B4 twin controls, B5 layer).

Writes data/emb/<unit>/<family>__<variant>.npy (float32) + JSON sidecar, as the block cache; Track B datasets
are embedded once (<ds>__all) and sliced per fold with 02_embed.slice_folds, as the existing encoders.
Usage: PYTHONPATH=src .venv/bin/python scripts/b/embed_variants.py --units A --families mantis,moment
           --variants perm0,perm7 --gpu 7
"""
import argparse
import json
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
LOG = ROOT / "results" / "logs" / "b"
PY = {"mantis": ".venv", "mantis_plus": ".venv", "mantis_v2": ".venv", "moment": ".venv-moment",
      "chronos": ".venv-chronos"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="A")
    ap.add_argument("--families", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--gpu", required=True)
    a = ap.parse_args()
    from freeze_or_rocket._secrets import HF_TOKEN
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.common import gpu_visible
    from freeze_or_rocket.units import TRACK_B, get_unit
    E = import_module("02_embed")
    keys = E.unit_keys(a.units)
    trackb = [k for k in keys if k[0] in TRACK_B]
    targets = [k for k in keys if k[0] not in TRACK_B] + E.embed_targets(trackb)
    for k in targets:
        E.ds_series(k[0]) if k[1] == "all" else E.Xz_of(get_unit(*k))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_visible(a.gpu), HF_TOKEN=HF_TOKEN, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    LOG.mkdir(parents=True, exist_ok=True)
    for fam in a.families.split(","):
        for var in a.variants.split(","):
            name = f"{fam}__{var}"
            jobs = [[str(ROOT / "data" / "emb" / f"{k[0]}__{E.tkey(k)}" / "series.npy"),
                     str(cache.path(f"{k[0]}__{E.tkey(k)}", name))]
                    for k in targets if not cache.exists(f"{k[0]}__{E.tkey(k)}", name)]
            if jobs:
                jf = LOG / f"jobs_{name}_{os.getpid()}.json"
                jf.write_text(json.dumps(jobs))
                t0 = time.time()
                r = subprocess.run([str(ROOT / PY[fam] / "bin" / "python"), str(ROOT / "scripts/b/variant_worker.py"),
                                    "--family", fam, "--variant", var, "--jobs", str(jf)], env=env)
                for inp, outp in jobs:
                    if os.path.exists(outp):
                        Path(outp).with_suffix(".json").write_text(json.dumps(dict(
                            family=fam, variant=var, worker="scripts/b/variant_worker.py", label="EXPLORATORY B",
                            batch_seconds=time.time() - t0, shape=list(np.load(outp, mmap_mode="r").shape))))
                    else:
                        E.log_fail(name, inp, f"variant worker exit {r.returncode}")
                jf.unlink()
            if trackb:
                E.slice_folds(trackb, name)


if __name__ == "__main__":
    main()
