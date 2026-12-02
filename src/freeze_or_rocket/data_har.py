"""Copied unchanged from decomp/src/decomp/data_har.py (commit 1bdb429).

Track B wearable data (plan section 4.2): parsers, windows, cap, labels, folds.

Datasets: ``uci_har``, ``mhealth``, ``harth``, ``wisdm``. Raw archives live in
``<root>/data/raw/<name>/x/`` (extracted, untrusted data: only read, never executed).

Public API
----------
build_cache(name, root) -> Path   parse raw files, cut windows, cap, write data/cache/<name>.npz
load(name, root) -> dict          load the cache (built if missing)
make_splits(name, root) -> Path   fold assignment, inner validation, probe classes -> data/splits/<name>.json

Cache arrays
------------
X        float32 (n, C, 128) raw, unnormalised signal
subject  int64 (n,)
label    int64 (n,)  original activity code if the window is pure, else -1
                     (UCI HAR: the supplied window label, always; WISDM: index into
                     ``class_names`` = letter codes in sorted order)
pure     bool (n,)
source   int64 (n,)  file / recording id (see ``source_names``)
start    int64 (n,)  start sample index within that source (row index of the parsed
                     rows of the file; UCI HAR: the window's row index in its file)
classes, class_names, channels, source_names: name / code arrays
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import numpy as np

WIN = 128
CAP = 600
CAP_SEED = 0
FOLD_SEED = 20261111
INNER_SEED = 0
INNER_FRAC = 0.2
MIN_PURE_FIT = 5
WISDM_GAP_S = 1.0
HARTH_GAP_FACTOR = 1.5  # D-entry: HARTH new run when dt > 1.5 x file median period

FOLD_SIZES = {
    "mhealth": [2, 2, 2, 2, 2],
    "harth": [5, 5, 4, 4, 4],
    "wisdm": [11, 10, 10, 10, 10],
}
DATASETS = ("uci_har", "mhealth", "harth", "wisdm")

MHEALTH_COLS = [0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 19]  # 0-based
MHEALTH_CH = ["chest_acc_x", "chest_acc_y", "chest_acc_z",
              "lankle_acc_x", "lankle_acc_y", "lankle_acc_z",
              "lankle_gyro_x", "lankle_gyro_y", "lankle_gyro_z",
              "rarm_acc_x", "rarm_acc_y", "rarm_acc_z",
              "rarm_gyro_x", "rarm_gyro_y", "rarm_gyro_z"]
HARTH_CH = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]
UCI_CH = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
WISDM_CH = ["phone_acc_x", "phone_acc_y", "phone_acc_z"]
WISDM_RE = re.compile(r"^\s*(\d+),([A-Za-z]),(-?\d+),([-+0-9.eE]+),([-+0-9.eE]+),([-+0-9.eE]+);?\s*$")


def _raw(root, name):
    return Path(root) / "data" / "raw" / name / "x"


def _log(log, msg):
    if log is not None:
        log.append(msg)


# --------------------------------------------------------------------------- windows

def cut_windows(n, breaks, win=WIN):
    """Start indices of non-overlapping windows of ``win`` samples in ``range(n)``.

    ``breaks`` is a bool array (n,): True at index i means a new run starts at i
    (index 0 always starts a run). Windows are cut in sample order from each run
    start; trailing partial windows are dropped; no window contains a break
    except at its first sample.
    """
    b = np.zeros(n, bool) if breaks is None else np.asarray(breaks, bool).copy()
    if n == 0:
        return np.zeros(0, np.int64)
    b[0] = True
    starts = np.flatnonzero(b)
    ends = np.append(starts[1:], n)
    out = [np.arange(s, s + ((e - s) // win) * win, win) for s, e in zip(starts, ends)]
    return np.concatenate(out).astype(np.int64)


def time_breaks(t_seconds, max_gap):
    """Run breaks from timestamps: new run at a gap > max_gap or a non-increasing step."""
    t = np.asarray(t_seconds, float)
    b = np.zeros(len(t), bool)
    if len(t) > 1:
        dt = np.diff(t)
        b[1:] = (dt > max_gap) | (dt <= 0)
    return b


def window_recording(sig, lab, breaks, win=WIN):
    """sig (T, C), lab (T,) -> (X (n, C, win), label (n,), pure (n,), start (n,))."""
    st = cut_windows(len(sig), breaks, win)
    idx = st[:, None] + np.arange(win)[None, :]
    X = np.ascontiguousarray(sig[idx].transpose(0, 2, 1), dtype=np.float32)
    L = lab[idx]
    pure = (L == L[:, :1]).all(1)
    label = np.where(pure, L[:, 0], -1).astype(np.int64)
    return X, label, pure, st


def apply_cap(subject, cap=CAP, seed=CAP_SEED):
    """Indices kept by the per-subject cap. Label-free by construction.

    Procedure: windows are assumed ordered by (subject, source, start). One generator
    ``rng = numpy.random.default_rng(seed)`` is created. For each subject in sorted
    subject-id order, let n be its window count: if n > cap, draw
    ``rng.choice(n, cap, replace=False)`` and keep those positions (sorted); if
    n <= cap, keep all and draw nothing. Only ``subject`` is an input, so labels
    cannot influence the selection.
    """
    subject = np.asarray(subject)
    rng = np.random.default_rng(seed)
    keep = []
    for s in np.unique(subject):  # sorted
        pos = np.flatnonzero(subject == s)
        if len(pos) > cap:
            pos = pos[np.sort(rng.choice(len(pos), cap, replace=False))]
        keep.append(pos)
    return np.concatenate(keep) if keep else np.zeros(0, np.int64)


# --------------------------------------------------------------------------- parsers
# Each parser yields (subject, source_name, sig (T,C) float32, lab (T,) int64, breaks (T,) bool)

def _parse_mhealth(raw, log):
    files = glob.glob(str(raw / "MHEALTHDATASET" / "mHealth_subject*.log"))
    files.sort(key=lambda f: int(re.search(r"subject(\d+)", f).group(1)))
    for f in files:
        a = np.loadtxt(f, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 24:
            raise ValueError(f"{f}: expected 24 columns, got {a.shape}")
        subj = int(re.search(r"subject(\d+)", f).group(1))
        lab = a[:, 23].astype(np.int64)
        _log(log, f"mhealth {os.path.basename(f)}: rows={len(a)}")
        yield subj, os.path.basename(f), a[:, MHEALTH_COLS].astype(np.float32), lab, None


def _parse_harth(raw, log):
    import pandas as pd
    for f in sorted(glob.glob(str(raw / "harth" / "S*.csv"))):
        d = pd.read_csv(f)
        missing = [c for c in ["timestamp", *HARTH_CH, "label"] if c not in d.columns]
        if missing:
            raise ValueError(f"{f}: missing columns {missing}")
        extra = [c for c in d.columns if c not in ["timestamp", *HARTH_CH, "label"]]
        t = pd.to_datetime(d["timestamp"]).values.astype("datetime64[ns]").astype(np.int64) / 1e9
        dt = np.diff(t)
        med = float(np.median(dt))
        br = time_breaks(t, HARTH_GAP_FACTOR * med)
        subj = int(re.search(r"S(\d+)", os.path.basename(f)).group(1))
        _log(log, f"harth {os.path.basename(f)}: rows={len(d)} extra_cols={extra} "
                  f"median_dt={med:.4f}s run_breaks={int(br[1:].sum())} "
                  f"(nonincreasing={int((dt <= 0).sum())})")
        sig = d[HARTH_CH].to_numpy(np.float32)
        yield subj, os.path.basename(f), sig, d["label"].to_numpy(np.int64), br


def _parse_wisdm_file(path, codes, log=None):
    """Parse one WISDM raw file. Returns subj, sig, lab, breaks. Unparseable rows dropped
    (counted); a dropped row also starts a new run."""
    rows, bad, after_bad = [], 0, []
    flag = False
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            m = WISDM_RE.match(ln)
            if m is None:
                bad += 1
                flag = True
                continue
            rows.append((int(m.group(1)), m.group(2).upper(), int(m.group(3)),
                         float(m.group(4)), float(m.group(5)), float(m.group(6))))
            after_bad.append(flag)
            flag = False
    subs = {r[0] for r in rows}
    if len(subs) != 1:
        raise ValueError(f"{path}: subject ids {subs}")
    t = np.array([r[2] for r in rows], np.float64) / 1e9
    br = time_breaks(t, WISDM_GAP_S) | np.array(after_bad, bool)
    sig = np.array([r[3:] for r in rows], np.float32)
    lab = np.array([codes[r[1]] for r in rows], np.int64)
    dt = np.diff(t)
    _log(log, f"wisdm {os.path.basename(path)}: rows={len(rows)} dropped_unparseable={bad} "
              f"median_dt={np.median(dt):.4f}s gaps>1s={int((dt > WISDM_GAP_S).sum())} "
              f"nonincreasing={int((dt <= 0).sum())} run_breaks={int(br[1:].sum())}")
    return subs.pop(), sig, lab, br


def _parse_wisdm(raw, log):
    files = sorted(glob.glob(str(raw / "wisdm-dataset" / "raw" / "phone" / "accel" / "data_*_accel_phone.txt")))
    letters = set()
    for f in files:
        with open(f, "r", errors="replace") as fh:
            for ln in fh:
                m = WISDM_RE.match(ln)
                if m:
                    letters.add(m.group(2).upper())
    names = sorted(letters)
    codes = {c: i for i, c in enumerate(names)}
    _parse_wisdm.names = names
    for f in files:
        subj, sig, lab, br = _parse_wisdm_file(f, codes, log)
        yield subj, os.path.basename(f), sig, lab, br


def _build_uci_har(raw, log):
    base = raw / "UCI HAR Dataset"
    Xs, subs, labs, srcs, starts = [], [], [], [], []
    for si, part in enumerate(["train", "test"]):
        chans = [np.loadtxt(base / part / "Inertial Signals" / f"{c}_{part}.txt", dtype=np.float32)
                 for c in UCI_CH]
        for c in chans:
            if c.shape[1] != WIN:
                raise ValueError("UCI HAR window length != 128")
        X = np.stack(chans, 1)
        s = np.loadtxt(base / part / f"subject_{part}.txt", dtype=np.int64)
        y = np.loadtxt(base / part / f"y_{part}.txt", dtype=np.int64)
        assert len(s) == len(y) == len(X)
        Xs.append(X); subs.append(s); labs.append(y)
        srcs.append(np.full(len(s), si, np.int64)); starts.append(np.arange(len(s), dtype=np.int64))
        _log(log, f"uci_har {part}: windows={len(s)} subjects={sorted(set(s.tolist()))}")
    return (np.concatenate(Xs), np.concatenate(subs), np.concatenate(labs),
            np.concatenate(srcs), np.concatenate(starts), ["train", "test"],
            np.array([1, 2, 3, 4, 5, 6]),
            ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"])


HARTH_NAMES = {1: "walking", 2: "running", 3: "shuffling", 4: "stairs_up", 5: "stairs_down",
               6: "standing", 7: "sitting", 8: "lying", 13: "cycling_sit", 14: "cycling_stand",
               130: "cycling_sit_inactive", 140: "cycling_stand_inactive"}
MHEALTH_NAMES = {0: "null", 1: "standing", 2: "sitting", 3: "lying", 4: "walking", 5: "climbing_stairs",
                 6: "waist_bends", 7: "arm_elevation", 8: "knees_bending", 9: "cycling",
                 10: "jogging", 11: "running", 12: "jump_front_back"}


# --------------------------------------------------------------------------- cache

def cache_path(name, root):
    return Path(root) / "data" / "cache" / f"{name}.npz"


def build_cache(name, root, log=None):
    """Parse raw files of ``name``, cut windows (section 4.2), cap, write the cache.

    Windows: UCI HAR uses the supplied 128-sample windows unchanged. Others: within each
    subject recording (one file), non-overlapping 128-sample windows in sample order
    from the start of each run; a run never crosses a file boundary. WISDM: new run at
    a timestamp gap > 1 s, a non-increasing timestamp, or a dropped unparseable row.
    HARTH: new run at a step > 1.5 x the file's median period or non-increasing
    (DEVIATIONS). Trailing partial windows dropped; no interpolation.

    Cap: see :func:`apply_cap` (one ``default_rng(0)``, subjects in sorted order,
    ``rng.choice(n, 600, replace=False)`` only for subjects with n > 600). Windows are
    ordered by (subject, source, start) before the cap.
    """
    raw = _raw(root, name)
    if name == "uci_har":
        X, subj, label, src, start, src_names, classes, cnames = _build_uci_har(raw, log)
        pure = np.ones(len(subj), bool)
        order = np.lexsort((start, src, subj))
    else:
        parser = {"mhealth": _parse_mhealth, "harth": _parse_harth, "wisdm": _parse_wisdm}[name]
        Xs, S, L, P, SR, ST, src_names = [], [], [], [], [], [], []
        for subj_id, sname, sig, lab, br in parser(raw, log):
            Xw, lw, pw, stw = window_recording(sig, lab, br)
            sid = len(src_names); src_names.append(sname)
            Xs.append(Xw); L.append(lw); P.append(pw); ST.append(stw)
            S.append(np.full(len(lw), subj_id, np.int64)); SR.append(np.full(len(lw), sid, np.int64))
            del sig, lab
        X = np.concatenate(Xs); subj = np.concatenate(S); label = np.concatenate(L)
        pure = np.concatenate(P); src = np.concatenate(SR); start = np.concatenate(ST)
        del Xs
        order = np.lexsort((start, src, subj))
        if name == "wisdm":
            cnames = list(_parse_wisdm.names); classes = np.arange(len(cnames))
        else:
            nm = MHEALTH_NAMES if name == "mhealth" else HARTH_NAMES
            classes = np.array(sorted(nm)); cnames = [nm[c] for c in classes]
    X, subj, label, pure, src, start = (a[order] for a in (X, subj, label, pure, src, start))
    n_before = {int(s): int((subj == s).sum()) for s in np.unique(subj)}
    keep = apply_cap(subj)
    X, subj, label, pure, src, start = (a[keep] for a in (X, subj, label, pure, src, start))
    _log(log, f"{name}: windows before cap per subject {n_before}; after cap total {len(subj)}")
    channels = {"uci_har": UCI_CH, "mhealth": MHEALTH_CH, "harth": HARTH_CH, "wisdm": WISDM_CH}[name]
    out = cache_path(name, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X.astype(np.float32), subject=subj.astype(np.int64), label=label.astype(np.int64),
             pure=pure.astype(bool), source=src.astype(np.int64), start=start.astype(np.int64),
             classes=np.asarray(classes, np.int64), class_names=np.array(cnames),
             channels=np.array(channels), source_names=np.array(src_names),
             windows_before_cap=np.array([[k, v] for k, v in n_before.items()], np.int64))
    return out


def load(name, root):
    p = cache_path(name, root)
    if not p.exists():
        build_cache(name, root)
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- splits

def assign_folds(subject_ids, fold_sizes, seed=FOLD_SEED):
    ids = sorted(int(s) for s in subject_ids)
    if sum(fold_sizes) != len(ids):
        raise ValueError(f"fold sizes {fold_sizes} do not sum to {len(ids)} subjects")
    perm = np.random.default_rng(seed).permutation(ids)
    out, i = [], 0
    for k in fold_sizes:
        out.append(sorted(int(x) for x in perm[i:i + k])); i += k
    return out


def inner_val(fit_subjects, frac=INNER_FRAC, seed=INNER_SEED):
    fit = sorted(int(s) for s in fit_subjects)
    size = max(1, int(round(frac * len(fit))))
    return sorted(int(x) for x in np.random.default_rng(seed).choice(fit, size, replace=False))


def probe_classes(name, label, pure, subject, fit_subjects, eval_subjects):
    """Probe classes for one fold: pure windows only, MHEALTH excludes 0; drop a class
    with < 5 pure fit windows or 0 pure eval windows."""
    ok = pure & (label >= 0)
    if name == "mhealth":
        ok &= label != 0
    fit_m = ok & np.isin(subject, fit_subjects)
    ev_m = ok & np.isin(subject, eval_subjects)
    keep, dropped = [], []
    for c in np.unique(label[ok]):
        nf, ne = int((label[fit_m] == c).sum()), int((label[ev_m] == c).sum())
        if nf < MIN_PURE_FIT or ne == 0:
            dropped.append({"class": int(c), "n_fit": nf, "n_eval": ne,
                            "reason": "fit<5" if nf < MIN_PURE_FIT else "eval==0"})
        else:
            keep.append(int(c))
    return keep, dropped


def make_splits(name, root):
    d = load(name, root)
    subj = d["subject"]
    ids = sorted(int(s) for s in np.unique(subj))
    if name == "uci_har":
        fit = sorted(set(subj[d["source"] == 0].tolist()))
        ev = sorted(set(subj[d["source"] == 1].tolist()))
        folds = [(fit, ev)]
        sizes = [len(ev)]
    else:
        sizes = FOLD_SIZES[name]
        chunks = assign_folds(ids, sizes)
        folds = [([s for s in ids if s not in ch], ch) for ch in chunks]
    out = {"dataset": name, "subjects": ids, "fold_seed": FOLD_SEED,
           "fold_sizes": sizes if name != "uci_har" else "official",
           "inner_val_seed": INNER_SEED, "inner_val_frac": INNER_FRAC, "folds": []}
    for i, (fit, ev) in enumerate(folds):
        assert not set(fit) & set(ev)
        keep, dropped = probe_classes(name, d["label"], d["pure"], subj, fit, ev)
        out["folds"].append({"fold": i, "fit_subjects": [int(s) for s in fit],
                             "eval_subjects": [int(s) for s in ev],
                             "inner_val_subjects": inner_val(fit),
                             "probe_classes": keep, "dropped_classes": dropped})
    p = Path(root) / "data" / "splits" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return p
