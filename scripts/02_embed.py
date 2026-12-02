"""Compute and cache raw feature blocks per unit (resumable; skips cached blocks; logs failures).

Usage:
  python scripts/02_embed.py --units pilot --what cpu            # R, hydra, catch22, quant, multirocket
  python scripts/02_embed.py --units pilot --what mantis --gpu 5
  python scripts/02_embed.py --units pilot --what ts2vec --gpu 6  # large-fit subset and Track B only
  python scripts/02_embed.py --units pilot --what moment --gpu 7 [--moment-ckpt small]
Unit sets: pilot | A | B | all | comma-separated dataset names (Track B datasets expand to all folds).
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")  # 40 BLAS threads make eigh ~100x slower here

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT, gpu_visible, load_config  # noqa: E402
from freeze_or_rocket.units import LAZY_DATASETS, TRACK_B, all_unit_keys, base_dataset, get_unit, is_large_fit  # noqa: E402

LOG = ROOT / "results" / "logs"


def unit_keys(spec):
    cfg = load_config()
    if spec == "pilot":
        return [(n, 0) for n in cfg["track_a"]["pilots"]] + [("uci_har", 0)]
    if spec in ("A", "B"):
        return all_unit_keys(spec)
    if spec == "UEA":   # part D (X2): embeddings only, no probe before the user's reply
        from freeze_or_rocket.units import uea_set
        return [(n, 0) for n in uea_set()]
    if spec == "MONSTER":   # PREREG-ADDENDUM-2 A4 (DEVIATIONS X10)
        from freeze_or_rocket.units import monster_set
        return [(n, 0) for n in monster_set()]
    if spec == "all":
        return all_unit_keys("A") + all_unit_keys("B")
    out = []
    for n in spec.split(","):
        if n in TRACK_B:
            from freeze_or_rocket.units import trackb_unit_keys
            out += trackb_unit_keys((n,))
        else:
            out.append((n, 0))
    return out


def log_fail(what, key, e):
    LOG.mkdir(parents=True, exist_ok=True)
    with open(LOG / "embed_failures.log", "a") as f:
        f.write(f"{time.strftime('%F %T')}\t{what}\t{key}\t{e!r}\n")


def series_path(u):
    return ROOT / "data" / "emb" / u.key / "series.npy"


def Xz_of(u):
    from freeze_or_rocket.prepare import znorm

    p = series_path(u)
    if p.exists():
        return np.load(p)
    Xz = znorm(np.concatenate([u.XF, u.XE], 0))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"series.{os.getpid()}.tmp.npy")
    np.save(tmp, Xz)
    os.replace(tmp, p)
    return Xz


# ---- Track B: encoder embeddings do not depend on the fold (no fitting), so each dataset's windows are
# embedded once ("<ds>__all", rows in cache order) and every fold's file is a row slice of it.
def ds_series(ds):
    from freeze_or_rocket import data_har
    from freeze_or_rocket.prepare import znorm

    p = ROOT / "data" / "emb" / f"{ds}__all" / "series.npy"
    if not p.exists():
        X = znorm(data_har.load(base_dataset(ds), ROOT)["X"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"series.{os.getpid()}.tmp.npy")
        np.save(tmp, X)
        os.replace(tmp, p)
    return p


def fold_rows(ds, fold):
    from freeze_or_rocket.units import fold_rows as fr
    return fr(ds, fold)


# Only frozen pretrained encoders and their random twins may be shared across folds: nothing in them is
# fitted on data. Fitted blocks (MiniRocket R, Hydra, Catch22, QUANT, MultiRocket, TS2Vec) and all
# feature preparation stay per fold, fitted on that fold's cap rows (training subjects only).
FROZEN_FAMILIES = ("moment", "moment_small", "mantis", "mantis_plus", "mantis_v2", "chronos",
                   "chronos2", "timesfm", "toto")   # PREREG-ADDENDUM-2 A1 encoders (frozen as well)


def slice_folds(keys, name):
    """Write per-fold files of Track B encoder block ``name`` from the dataset-level file."""
    from freeze_or_rocket.blocks import cache

    if name.split("__")[0] not in FROZEN_FAMILIES:
        raise ValueError(f"{name}: only frozen encoder blocks may be shared across folds")

    for ds, fold in keys:
        if ds not in TRACK_B or ds in LAZY_DATASETS or cache.exists(f"{ds}__f{fold}", name):
            continue   # A3 (X9): no per-fold copy; blocks.cache.load slices "<ds>__all"
        src = cache.path(f"{base_dataset(ds)}__all", name)
        if not src.exists():
            continue
        Z = np.load(src)[fold_rows(ds, fold)]
        cache.save(f"{ds}__f{fold}", name, Z, dict(sliced_from=str(src.relative_to(ROOT))))


def embed_targets(keys):
    """Unit keys for Track A, dataset-level pseudo-keys for Track B (deduplicated)."""
    out, seen = [], set()
    for ds, fold in keys:
        k = (base_dataset(ds), "all") if ds in TRACK_B else (ds, fold)
        if k not in seen:
            seen.add(k); out.append(k)
    return out


def target_series(k):
    if k[1] == "all":
        return np.load(ds_series(k[0]))
    return Xz_of(get_unit(*k))


def do_cpu(u):
    from freeze_or_rocket.blocks import cache, reference
    from freeze_or_rocket.blocks.minirocket import minirocket

    jobs = {"R": minirocket, "hydra": reference.hydra, "catch22": reference.catch22,
            "quant": reference.quant, "multirocket": reference.multirocket}
    if u.dataset in LAZY_DATASETS:   # A3 (X9, disk): QUANT and MultiRocket computed in the probe run
        jobs = {k: v for k, v in jobs.items() if k in ("R", "hydra", "catch22")}
    Xz = None
    for name, fn in jobs.items():
        if cache.exists(u.key, name):
            continue
        Xz = Xz_of(u) if Xz is None else Xz
        t0 = time.time()
        Z = fn(Xz, u.cap)
        cache.save(u.key, name, Z, dict(seconds=time.time() - t0))
        print(u.key, name, Z.shape, f"{time.time() - t0:.0f}s", flush=True)


def tkey(k):
    return "all" if k[1] == "all" else f"f{k[1]}"


def do_mantis(keys, device):
    from freeze_or_rocket.blocks import cache, mantis
    from freeze_or_rocket.pipeline import TWIN_SEEDS

    for fam in mantis.CHECKPOINTS:
        for var in ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]:
            name = f"{fam}__{var}"
            todo = [k for k in embed_targets(keys) if not cache.exists(f"{k[0]}__{tkey(k)}", name)]
            if todo:
                net = mantis.load(fam, device) if var == "pre" else mantis.twin(fam, int(var[4:]), device)
                for k in todo:
                    try:
                        t0 = time.time()
                        Z = mantis.embed(net, target_series(k), device)
                        cache.save(f"{k[0]}__{tkey(k)}", name, Z, dict(seconds=time.time() - t0))
                        print(k, name, Z.shape, f"{time.time() - t0:.1f}s", flush=True)
                    except Exception as e:
                        traceback.print_exc(); log_fail(name, k, e)
                del net
            slice_folds(keys, name)


def do_ts2vec(keys, device):
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.blocks.ts2vec_block import train_embed
    from freeze_or_rocket.pipeline import TS2VEC_SEEDS, TWIN_SEEDS

    variants = [(f"s{s}", s, True) for s in TS2VEC_SEEDS] + [(f"twin{s}", s, False) for s in TWIN_SEEDS]
    for k in keys:
        if not is_large_fit(k[0]):
            continue
        key = f"{k[0]}__f{k[1]}"
        todo = [v for v in variants if not cache.exists(key, f"ts2vec__{v[0]}")]
        if not todo:
            continue
        u = get_unit(*k)
        Xz = Xz_of(u)
        for var, seed, trained in todo:
            try:
                t0 = time.time()
                Z, meta = train_embed(Xz, u.cap, seed, trained, device)
                meta["seconds"] = time.time() - t0
                cache.save(key, f"ts2vec__{var}", Z, meta)
                print(key, var, Z.shape, f"{meta['seconds']:.0f}s", flush=True)
            except Exception as e:
                traceback.print_exc(); log_fail(f"ts2vec__{var}", k, e)


def do_moment(keys, gpu, size="large"):
    from freeze_or_rocket._secrets import HF_TOKEN
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.pipeline import TWIN_SEEDS

    ckpt = {"large": "AutonLab/MOMENT-1-large", "small": "AutonLab/MOMENT-1-small"}[size]
    fam = "moment" if size == "large" else "moment_small"
    targets = embed_targets(keys)
    for k in targets:  # make sure the series files exist
        if k[1] == "all":
            ds_series(k[0])
        else:
            Xz_of(get_unit(*k))
    for var in _variants():
        name = f"{fam}__{var}"
        jobs = []
        for k in targets:
            key = f"{k[0]}__{tkey(k)}"
            if not cache.exists(key, name):
                jobs.append([str(ROOT / "data" / "emb" / key / "series.npy"), str(cache.path(key, name))])
        if not jobs:
            continue
        jf = LOG / f"moment_jobs_{fam}_{var}_{os.getpid()}.json"
        LOG.mkdir(parents=True, exist_ok=True)
        jf.write_text(json.dumps(jobs))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_visible(gpu),
                   HF_TOKEN=HF_TOKEN)
        t0 = time.time()
        r = subprocess.run([str(ROOT / ".venv-moment" / "bin" / "python"),
                            str(ROOT / "src" / "audit" / "blocks" / "moment_worker.py"),
                            "--checkpoint", ckpt, "--variant", var, "--jobs", str(jf)], env=env)
        for inp, outp in jobs:
            if os.path.exists(outp):
                key = Path(outp).parent.name
                Path(outp).with_suffix(".json").write_text(json.dumps(
                    dict(checkpoint=ckpt, variant=var, batch_seconds=time.time() - t0,
                         shape=list(np.load(outp, mmap_mode="r").shape))))
            else:
                log_fail(name, inp, f"worker exit {r.returncode}")
        jf.unlink()
    for var in ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]:
        slice_folds(keys, f"{fam}__{var}")


CHRONOS = ("amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a")  # DEVIATIONS A13


VARIANTS = None   # --variants: restrict the chronos / moment variants of this process (parallel runs)


def _variants():
    from freeze_or_rocket.pipeline import TWIN_SEEDS
    v = ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]
    return [x for x in v if VARIANTS is None or x in VARIANTS]


def do_chronos(keys, gpu):
    """Chronos-T5-large, pretrained + twins, in .venv-chronos (frozen: Track B shared across folds)."""
    from freeze_or_rocket._secrets import HF_TOKEN
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.pipeline import TWIN_SEEDS

    ckpt, rev = CHRONOS
    targets = embed_targets(keys)
    for k in targets:
        ds_series(k[0]) if k[1] == "all" else Xz_of(get_unit(*k))
    for var in _variants():
        name = f"chronos__{var}"
        jobs = [[str(ROOT / "data" / "emb" / f"{k[0]}__{tkey(k)}" / "series.npy"),
                 str(cache.path(f"{k[0]}__{tkey(k)}", name))]
                for k in targets if not cache.exists(f"{k[0]}__{tkey(k)}", name)]
        if jobs:
            LOG.mkdir(parents=True, exist_ok=True)
            jf = LOG / f"chronos_jobs_{var}_{os.getpid()}.json"
            jf.write_text(json.dumps(jobs))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_visible(gpu), HF_TOKEN=HF_TOKEN)
            t0 = time.time()
            r = subprocess.run([str(ROOT / ".venv-chronos" / "bin" / "python"),
                                str(ROOT / "src" / "audit" / "blocks" / "chronos_worker.py"),
                                "--checkpoint", ckpt, "--revision", rev, "--variant", var, "--jobs", str(jf)],
                               env=env)
            for inp, outp in jobs:
                if os.path.exists(outp):
                    Path(outp).with_suffix(".json").write_text(json.dumps(
                        dict(checkpoint=ckpt, revision=rev, variant=var, batch_seconds=time.time() - t0,
                             shape=list(np.load(outp, mmap_mode="r").shape))))
                else:
                    log_fail(name, inp, f"worker exit {r.returncode}")
            jf.unlink()
        slice_folds(keys, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="pilot")
    ap.add_argument("--what", required=True, choices=["cpu", "mantis", "ts2vec", "moment", "chronos"])
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--moment-ckpt", default="large", choices=["large", "small"])
    ap.add_argument("--variants", nargs="*", default=None, help="chronos/moment: only these variants")
    a = ap.parse_args()
    global VARIANTS
    VARIANTS = a.variants
    keys = unit_keys(a.units)
    if a.what == "moment":
        return do_moment(keys, a.gpu, a.moment_ckpt)
    if a.what == "chronos":
        return do_chronos(keys, a.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    if a.what == "cpu":
        for k in keys:
            try:
                do_cpu(get_unit(*k))
            except Exception as e:
                traceback.print_exc(); log_fail("cpu", k, e)
    elif a.what == "mantis":
        do_mantis(keys, "cuda")
    else:
        do_ts2vec(keys, "cuda")


if __name__ == "__main__":
    main()
