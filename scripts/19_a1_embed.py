"""PREREG-ADDENDUM-2 A1: embed the new encoders (Chronos-2, TimesFM-2.5, Toto), pretrained + 5 twins.

Reuses the wrappers of scripts/18_new_encoders_pilot.py unchanged (embedding definitions, input rule,
twin construction through its _seed mechanism). Inputs are the cached z-normalised series
(scripts/02_embed.py Xz_of -> data/emb/<unit>/series.npy). Outputs go to the block cache
(audit.blocks.cache: data/emb/<unit>/<family>__<variant>.npy + JSON sidecar), block names
chronos2__pre, chronos2__twin0, ..., timesfm__*, toto__*. Resumable: cached blocks are skipped.

Usage (orchestrator, .venv):
  PYTHONPATH=src .venv/bin/python scripts/19_a1_embed.py --units A --models chronos2 --gpu 5
Each model runs as a worker in its own environment envs/<name>:
  envs/<name>/bin/python scripts/19_a1_embed.py --worker <model> --variant pre --jobs jobs.json
Timing per block -> results/logs/a1_embed_times.csv (unit, block, seconds, n_series, n_channels).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "logs"
TIMES = LOG / "a1_embed_times.csv"
NEW_MODELS = ("chronos2", "timesfm", "toto")


def _pilot():
    spec = importlib.util.spec_from_file_location("pilot18", ROOT / "scripts" / "18_new_encoders_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def worker(model, variant, jobs):
    import torch

    P = _pilot()
    _, repo, rev = P.MODELS[model]
    t0 = time.time()
    f = P.WRAP[model](variant, repo, rev, "cuda")
    print(f"[{model}] {variant} built in {time.time() - t0:.1f}s", flush=True)
    for inp, outp, timep in jobs:
        X = np.load(inp)
        torch.cuda.synchronize()
        t0 = time.time()
        Z = P.embed(f, X, P.BATCH[model])
        torch.cuda.synchronize()
        dt = time.time() - t0
        if not np.isfinite(Z).all():
            print(f"[{model}] {variant} {inp}: {int((~np.isfinite(Z)).sum())} non-finite values", flush=True)
        tmp = outp[:-4] + f".{os.getpid()}.tmp.npy"
        np.save(tmp, Z.astype(np.float32))
        os.replace(tmp, outp)
        Path(timep).write_text(json.dumps(dict(seconds=dt, shape=list(Z.shape), in_shape=list(X.shape))))
        print(f"[{model}] {variant} {Path(inp).parent.name} {X.shape}->{Z.shape} {dt:.1f}s", flush=True)


def orchestrate(units, models, gpu):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module

    from freeze_or_rocket._secrets import HF_TOKEN
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.common import gpu_visible, manifest
    from freeze_or_rocket.pipeline import TWIN_SEEDS
    from freeze_or_rocket.units import get_unit

    E = import_module("02_embed")
    P = _pilot()
    keys = E.unit_keys(units)
    # Track B (PREREG-ADDENDUM-2 A2): frozen encoders embed each dataset once ("<ds>__all", cache order),
    # and per-fold files are row slices (02_embed.slice_folds), as for the existing encoders.
    from freeze_or_rocket.units import TRACK_B
    trackb = [k for k in keys if k[0] in TRACK_B]
    targets = [k for k in keys if k[0] not in TRACK_B] + E.embed_targets(trackb)
    for k in targets:
        E.ds_series(k[0]) if k[1] == "all" else E.Xz_of(get_unit(*k))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_visible(gpu), HF_TOKEN=HF_TOKEN, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    LOG.mkdir(parents=True, exist_ok=True)
    if not TIMES.exists():
        TIMES.write_text("unit,block,seconds,n_series,n_channels,T\n")
    for m in models:
        _, repo, rev = P.MODELS[m]
        for var in ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]:
            name = f"{m}__{var}"
            jobs = []
            for ds, fold in targets:
                key = f"{ds}__{E.tkey((ds, fold))}"
                if not cache.exists(key, name):
                    out = cache.path(key, name)
                    jobs.append([str(ROOT / "data" / "emb" / key / "series.npy"), str(out),
                                 str(LOG / f"a1_time_{key}__{name}.json")])
            if not jobs:
                E.slice_folds(trackb, name)
                continue
            jf = LOG / f"a1_jobs_{name}_{os.getpid()}.json"
            jf.write_text(json.dumps(jobs))
            py = ROOT / "envs" / P.MODELS[m][0] / "bin" / "python"
            r = subprocess.run([str(py), __file__, "--worker", m, "--variant", var, "--jobs", str(jf)], env=env)
            for inp, outp, timep in jobs:
                if os.path.exists(outp) and os.path.exists(timep):
                    t = json.loads(Path(timep).read_text())
                    Path(outp).with_suffix(".json").write_text(json.dumps(manifest(dict(
                        checkpoint=repo, revision=rev, variant=var, seconds=t["seconds"], shape=t["shape"],
                        wrapper="scripts/18_new_encoders_pilot.py")), indent=1))
                    with open(TIMES, "a") as fh:
                        fh.write(f"{Path(outp).parent.name},{name},{t['seconds']:.3f},{t['in_shape'][0]},"
                                 f"{t['in_shape'][1]},{t['in_shape'][2]}\n")
                    os.unlink(timep)
                else:
                    E.log_fail(name, inp, f"worker exit {r.returncode}")
            jf.unlink()
            E.slice_folds(trackb, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--variant")
    ap.add_argument("--jobs")
    ap.add_argument("--units", default="A")
    ap.add_argument("--models", default=",".join(NEW_MODELS))
    ap.add_argument("--gpu", default="5")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.variant, json.loads(Path(a.jobs).read_text()))
    orchestrate(a.units, a.models.split(","), a.gpu)


if __name__ == "__main__":
    main()
