"""PREREG-ADDENDUM-2 A4: MONSTER units (DEVIATIONS X10).

One unit per dataset = official fold 0 (`test_indices_fold_0.txt`). Evaluation set E = the fold-0 test
indices (sorted), capped at 10,000 by `units.draw_cap(n, 10000, 0)`; fit set F = the complement of the
fold-0 test indices (sorted), capped at 5,000 by `units.draw_cap(n, 5000, 0)`. Only the selected rows
of `<ds>_X.npy` are fetched from the public HF repo (HTTP range requests on the .npy body), so no full
X array is stored. Written to data/monster/<ds>/: X_fit.npy, X_eval.npy (float32, (n, C, T)),
y_fit.npy, y_eval.npy (raw int64 labels), idx_fit.npy, idx_eval.npy (row ids in the HF array), info.json.

Labels (fixed before any score): classes = sorted labels present in F; a class with fewer than 5 F
series or no E series is dropped (the Track B minimum-count rule, data_har.MIN_PURE_FIT); E series of a
class absent from F or dropped -> -1 (not probed).

Label variants sharing one series set (S2Agri-17/-34, S2Agri-10pc-17/-34, DREAMERA/V: identical X
arrays by LFS oid and identical fold-0 files) select identical rows; their unit caches share one
directory (data/emb/<second>__f0 is a symlink to the first's), since every cached block is label-free.

Usage: python -m freeze_or_rocket.data_monster <ds> [<ds> ...]
"""
from __future__ import annotations

import ast
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import ROOT

HF = "https://huggingface.co/datasets/monster-monash/{ds}/resolve/main/{f}"
META = ROOT / "data" / "new" / "monster"
OUT = ROOT / "data" / "monster"
RAW = ROOT / "data" / "monster_raw"   # temporary downloads (deleted after preparation)
EVAL_CAP, FIT_CAP, SEED = 10000, 5000, 0
MIN_FIT = 5

# Addendum 2, A4 "Included" (22 datasets, 20 distinct series sets)
DATASETS = ("AudioMNIST", "AudioMNIST-DS", "CornellWhaleChallenge", "CrowdSourced", "DREAMERA", "DREAMERV",
            "FruitFlies", "InsectSound", "LakeIce", "LenDB", "MosquitoSound", "S2Agri-17", "S2Agri-34",
            "S2Agri-10pc-17", "S2Agri-10pc-34", "STEW", "TimeSen2Crop", "Tiselac", "Traffic", "USCActivity",
            "WhaleSounds", "WISDM2")
# second member -> first member (same X array by LFS oid, same fold-0 file)
SHARED = {"S2Agri-34": "S2Agri-17", "S2Agri-10pc-34": "S2Agri-10pc-17", "DREAMERV": "DREAMERA"}
LONG = ("AudioMNIST", "AudioMNIST-DS", "CornellWhaleChallenge", "FruitFlies", "MosquitoSound", "WhaleSounds")


def _hdr():
    from ._secrets import HF_TOKEN
    return {"Authorization": "Bearer " + HF_TOKEN}


def _get(url, rng=None, tries=8):
    import requests
    h = _hdr()
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for t in range(tries):
        try:
            r = requests.get(url, headers=h, timeout=120)
            if r.status_code in (200, 206):
                if rng is not None:
                    assert r.status_code == 206 and len(r.content) == rng[1] - rng[0] + 1
                return r.content
            err = r.status_code
        except Exception as e:  # network hiccup
            err = e
        time.sleep(2 ** min(t, 6))
    raise RuntimeError(f"{url} {rng}: {err}")


def npy_header(url):
    b = _get(url, (0, 4095))
    assert b[:6] == b"\x93NUMPY"
    major = b[6]
    if major == 1:
        hl, off = int.from_bytes(b[8:10], "little"), 10
    else:
        hl, off = int.from_bytes(b[8:12], "little"), 12
    d = ast.literal_eval(b[off:off + hl].decode("latin1"))
    assert not d["fortran_order"]
    return np.dtype(d["descr"]), tuple(d["shape"]), off + hl


def fetch_rows(url, rows, workers=16, merge_gap=1 << 16):
    """Rows (sorted unique) of a remote C-order .npy as an array, via HTTP range requests."""
    dt, shape, off = npy_header(url)
    rowb = int(np.prod(shape[1:])) * dt.itemsize
    rows = np.asarray(rows, np.int64)
    assert np.all(np.diff(rows) > 0) and rows[-1] < shape[0]
    runs, s = [], 0   # group rows whose byte gap is small into one request
    for i in range(1, len(rows) + 1):
        if i == len(rows) or (rows[i] - rows[i - 1] - 1) * rowb > merge_gap or rows[i] - rows[s] > 4096:
            runs.append((s, i)); s = i
    out = np.empty((len(rows),) + shape[1:], dt)

    def job(r):
        a, b = r
        lo, hi = rows[a], rows[b - 1]
        buf = np.frombuffer(_get(url, (off + lo * rowb, off + (hi + 1) * rowb - 1)), dt).reshape((-1,) + shape[1:])
        out[a:b] = buf[rows[a:b] - lo]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, runs))
    return out, shape, str(dt)


def fold0_test(ds):
    p = META / ds / "test_indices_fold_0.txt"
    if not p.exists():   # S2Agri-17/-34: not in the metadata download (105 MB each)
        p = RAW / ds / "test_indices_fold_0.txt"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_get(HF.format(ds=ds, f="test_indices_fold_0.txt")))
    return np.unique(np.loadtxt(p, dtype=np.int64).ravel())


def labels(ds, n):
    p = RAW / ds / f"{ds}_y.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_get(HF.format(ds=ds, f=f"{ds}_y.npy")))
    y = np.load(p).ravel()
    assert len(y) == n, (ds, len(y), n)
    return y


def select(n, test):
    from .units import draw_cap
    iE = test[draw_cap(len(test), EVAL_CAP, SEED)]
    pool = np.setdiff1d(np.arange(n), test, assume_unique=True)
    iF = pool[draw_cap(len(pool), FIT_CAP, SEED)]
    return iF, iE


def prepare(ds):
    d = OUT / ds
    if (d / "info.json").exists():
        return json.loads((d / "info.json").read_text())
    t0 = time.time()
    url = HF.format(ds=ds, f=f"{ds}_X.npy")
    dt, shape, _ = npy_header(url)
    test = fold0_test(ds)
    iF, iE = select(shape[0], test)
    y = labels(ds, shape[0])
    src = SHARED.get(ds)
    if src is not None:   # same X array: copy the selected rows of the first member, after checking them
        s = OUT / src
        assert np.array_equal(np.load(s / "idx_fit.npy"), iF) and np.array_equal(np.load(s / "idx_eval.npy"), iE)
        XF, XE = np.load(s / "X_fit.npy", mmap_mode="r"), np.load(s / "X_eval.npy", mmap_mode="r")
    else:
        allr = np.sort(np.concatenate([iF, iE]))
        X = fetch_rows(url, allr)[0].astype(np.float32)
        XF, XE = X[np.searchsorted(allr, iF)], X[np.searchsorted(allr, iE)]
    yF, yE = y[iF].astype(np.int64), y[iE].astype(np.int64)
    d.mkdir(parents=True, exist_ok=True)
    if src is None:
        np.save(d / "X_fit.npy", XF); np.save(d / "X_eval.npy", XE)
    else:
        for f in ("X_fit.npy", "X_eval.npy"):
            (d / f).unlink(missing_ok=True)
            (d / f).symlink_to(f"../{src}/{f}")
    np.save(d / "y_fit.npy", yF); np.save(d / "y_eval.npy", yE)
    np.save(d / "idx_fit.npy", iF); np.save(d / "idx_eval.npy", iE)
    nonfinite = int((~np.isfinite(XF)).sum() + (~np.isfinite(XE)).sum())
    info = dict(dataset=ds, n=shape[0], channels=shape[1], length=shape[2], src_dtype=str(dt),
                n_test_fold0=int(len(test)), n_fit=int(len(iF)), n_eval=int(len(iE)),
                shares_series_with=src, nonfinite_values=nonfinite, seconds=time.time() - t0,
                classes_dataset=int(len(np.unique(y))))
    info.update(class_rule(yF, yE))
    (d / "info.json").write_text(json.dumps(info, indent=1))
    return info


def class_rule(yF, yE):
    keep, dropped = [], []
    for c in np.unique(yF):
        nf, ne = int((yF == c).sum()), int((yE == c).sum())
        if nf < MIN_FIT or ne == 0:
            dropped.append(dict(label=int(c), n_fit=nf, n_eval=ne, reason="fit<5" if nf < MIN_FIT else "eval==0"))
        else:
            keep.append(int(c))
    unseen = sorted(set(np.unique(yE).tolist()) - set(np.unique(yF).tolist()))
    return dict(fit_labels=[int(c) for c in np.unique(yF)], probe_labels=keep, dropped=dropped,
                eval_labels_absent_from_fit=[int(c) for c in unseen],
                n_eval_unprobed=int((~np.isin(yE, keep)).sum()))


def link_cache(ds):
    """data/emb/<second>__f0 -> data/emb/<first>__f0 (label-free blocks shared by label variants)."""
    if ds not in SHARED:
        return
    emb = ROOT / "data" / "emb"
    p, q = emb / f"{ds}__f0", emb / f"{SHARED[ds]}__f0"
    q.mkdir(parents=True, exist_ok=True)
    if not p.exists() and not p.is_symlink():
        p.symlink_to(q.name)


def cleanup_raw(ds):
    import shutil
    if (RAW / ds).exists():
        shutil.rmtree(RAW / ds)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        info = prepare(ds)
        link_cache(ds)
        cleanup_raw(ds)
        print(json.dumps({k: v for k, v in info.items() if k not in ("fit_labels", "probe_labels")}), flush=True)
