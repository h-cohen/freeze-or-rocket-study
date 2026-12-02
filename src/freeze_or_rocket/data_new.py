"""PREREG-ADDENDUM-2 A2: new wearable datasets (Capture-24, HHAR, PAMAP2) in the Track B cache format.

Reuses the Track B rules of ``data_har`` unchanged (128-sample non-overlapping windows inside runs,
label-free per-subject cap 600 with default_rng(0), seeded subject folds with fold seed 20261111,
probe classes = pure windows, drop a class with < 5 pure fit windows or no eval window). Only the
parsers and the resampling to 50 Hz are new. Raw files are read only (never executed).

Cache: data/cache/<name>.npz with the same arrays as data_har (so data_har.load works).
Splits: data/splits/<name>.json (subject folds) and data/splits/<name>_win.json (A2b window folds).

Rows without a usable label (PAMAP2 0 = transient, HHAR null, Capture-24 unannotated) get label -1;
windows containing them are kept for the label-free cap and the unsupervised fits but never probed.
"""
from __future__ import annotations

import glob
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from . import data_har as H

NEW_DATASETS = ("capture24", "hhar", "pamap2")
FOLD_SIZES = {"capture24": [10, 10, 10, 10, 10], "hhar": [3, 3, 3], "pamap2": [2, 2, 2, 2]}
WIN_FOLDS = 5             # A2b: five seeded folds by window
WIN_SEED = 20261111       # A2b: same seed as the subject folds

PAMAP2_SUBJECTS = list(range(101, 109))   # 109 excluded (addendum A2: one activity, 24 windows)
PAMAP2_KEEP = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PAMAP2_NAMES = {1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling",
                7: "nordic_walking", 12: "ascending_stairs", 13: "descending_stairs", 16: "vacuum_cleaning",
                17: "ironing", 24: "rope_jumping"}
# 0-based columns of the .dat files: IMU blocks start at 3 (hand), 20 (chest), 37 (ankle);
# within a block: +1..+3 acc +-16 g, +7..+9 gyro.
PAMAP2_COLS, PAMAP2_CH = [], []
for _imu, _b in (("hand", 3), ("chest", 20), ("ankle", 37)):
    PAMAP2_COLS += [_b + 1, _b + 2, _b + 3, _b + 7, _b + 8, _b + 9]
    PAMAP2_CH += [f"{_imu}_acc16_{a}" for a in "xyz"] + [f"{_imu}_gyro_{a}" for a in "xyz"]

HHAR_CLASSES = ["bike", "sit", "stairsdown", "stairsup", "stand", "walk"]
HHAR_CH = ["phone_acc_x", "phone_acc_y", "phone_acc_z"]
HHAR_GAP_S = 1.0
CAP24_SUBJECTS = [f"P{i:03d}" for i in range(102, 152)]
CAP24_CLASSES = ["bicycling", "mixed", "sit-stand", "sleep", "vehicle", "walking"]   # Willetts2018
CAP24_CH = ["wrist_acc_x", "wrist_acc_y", "wrist_acc_z"]
CAP24_GAP_S = 1.0
GAP_FACTOR = 1.5


def raw_dir(root, name):
    return Path(root) / "data" / "new" / name


def _half_rate(sig, lab, breaks):
    """100 -> 50 Hz per run: scipy.signal.resample_poly(up=1, down=2) on the signal (anti-aliased),
    label of output sample k = label of input sample 2k. Returns (sig, lab, breaks) at 50 Hz."""
    from scipy.signal import resample_poly

    b = np.asarray(breaks, bool).copy()
    b[0] = True
    starts = np.flatnonzero(b)
    ends = np.append(starts[1:], len(sig))
    S, L, B = [], [], []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        x = resample_poly(sig[s:e].astype(np.float64), 1, 2, axis=0)
        lab2 = lab[s:e:2][: len(x)]
        x = x[: len(lab2)]
        br = np.zeros(len(x), bool)
        br[0] = True
        S.append(x.astype(np.float32)); L.append(lab2); B.append(br)
    if not S:
        return np.zeros((0, sig.shape[1]), np.float32), np.zeros(0, np.int64), np.zeros(0, bool)
    return np.concatenate(S), np.concatenate(L), np.concatenate(B)


def _nan_runs(sig, t, max_gap):
    """Drop rows with a NaN in a kept channel; new run after a dropped row or a time gap > max_gap."""
    ok = np.isfinite(sig).all(1)
    idx = np.flatnonzero(ok)
    br = np.zeros(len(idx), bool)
    if len(idx):
        br[0] = True
        br[1:] = (np.diff(idx) > 1) | (np.diff(t[idx]) > max_gap) | (np.diff(t[idx]) <= 0)
    return idx, br


# --------------------------------------------------------------------------- parsers
def _parse_pamap2(raw, log):
    for s in PAMAP2_SUBJECTS:
        f = raw / "x" / "PAMAP2_Dataset" / "Protocol" / f"subject{s}.dat"
        a = np.loadtxt(f, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 54:
            raise ValueError(f"{f}: expected 54 columns, got {a.shape}")
        t, act = a[:, 0], a[:, 1].astype(np.int64)
        sig = a[:, PAMAP2_COLS]
        med = float(np.median(np.diff(t)))
        idx, br = _nan_runs(sig, t, GAP_FACTOR * med)
        lab = np.where(np.isin(act, PAMAP2_KEEP), act, -1)[idx]
        x, l2, b2 = _half_rate(sig[idx], lab, br)
        H._log(log, f"pamap2 subject{s}: rows={len(a)} nan_rows_dropped={len(a) - len(idx)} "
                    f"median_dt={med:.4f}s runs={int(br.sum())} rows50={len(x)}")
        yield s, f.name, x, l2, b2


def _parse_hhar(raw, log):
    """Phone accelerometers (8 phones). Subject = User (a..i -> 0..8); source = (user, device).
    Per stream: sort by Creation_Time (ns); new run at a gap > 1 s or a non-increasing step; inside a
    run, samples are averaged in 20 ms bins (box filter, 50 Hz grid); empty bins are filled by linear
    interpolation of the bin means; a bin's label is its samples' label if they agree, else -1."""
    import pandas as pd

    f = raw / "x" / "Activity recognition exp" / "Phones_accelerometer.csv"
    d = pd.read_csv(f, usecols=["Creation_Time", "x", "y", "z", "User", "Device", "gt"])
    users = sorted(d.User.unique())
    code = {c: i for i, c in enumerate(HHAR_CLASSES)}
    d["lab"] = d["gt"].map(code).fillna(-1).astype(np.int64)
    for ui, user in enumerate(users):
        du = d[d.User == user]
        for dev in sorted(du.Device.unique()):
            s = du[du.Device == dev].sort_values("Creation_Time", kind="stable")
            t = s.Creation_Time.to_numpy(np.int64).astype(np.float64) / 1e9
            sig = s[["x", "y", "z"]].to_numpy(np.float64)
            lab = s.lab.to_numpy(np.int64)
            br = H.time_breaks(t, HHAR_GAP_S)
            br[0] = True
            starts = np.flatnonzero(br)
            ends = np.append(starts[1:], len(t))
            S, L, B = [], [], []
            for a, e in zip(starts, ends):
                if e - a < 2:
                    continue
                bins = np.floor((t[a:e] - t[a]) / 0.02).astype(np.int64)
                nb = int(bins[-1]) + 1
                cnt = np.bincount(bins, minlength=nb)
                mean = np.stack([np.bincount(bins, sig[a:e, c], nb) for c in range(3)], 1)
                has = cnt > 0
                mean[has] /= cnt[has, None]
                grid = np.arange(nb)
                for c in range(3):
                    mean[~has, c] = np.interp(grid[~has], grid[has], mean[has, c])
                lmin = np.full(nb, np.iinfo(np.int64).max); lmax = np.full(nb, np.iinfo(np.int64).min)
                np.minimum.at(lmin, bins, lab[a:e]); np.maximum.at(lmax, bins, lab[a:e])
                lb = np.where(has & (lmin == lmax), lmin, -1)
                # an empty bin takes a label only if both neighbouring filled bins agree
                if (~has).any():
                    hi = np.flatnonzero(has)
                    prv = hi[np.clip(np.searchsorted(hi, grid, "right") - 1, 0, len(hi) - 1)]
                    nxt = hi[np.clip(np.searchsorted(hi, grid, "left"), 0, len(hi) - 1)]
                    fill = np.where(lb[prv] == lb[nxt], lb[prv], -1)
                    lb = np.where(has, lb, fill)
                b2 = np.zeros(nb, bool); b2[0] = True
                S.append(mean.astype(np.float32)); L.append(lb.astype(np.int64)); B.append(b2)
            if not S:
                continue
            x, l2, b2 = np.concatenate(S), np.concatenate(L), np.concatenate(B)
            H._log(log, f"hhar {user}/{dev}: rows={len(t)} median_dt={np.median(np.diff(t)):.4f}s "
                        f"runs={int(br.sum())} rows50={len(x)}")
            yield ui, f"{user}/{dev}", x, l2, b2
    _parse_hhar.users = users


def _parse_capture24(raw, log):
    import pandas as pd

    dic = pd.read_csv(raw / "capture24" / "annotation-label-dictionary.csv", index_col="annotation",
                      dtype="string")["label:Willetts2018"]
    code = {c: i for i, c in enumerate(CAP24_CLASSES)}
    zf = zipfile.ZipFile(raw / "capture24.zip")
    for pid in CAP24_SUBJECTS:
        with zf.open(f"capture24/{pid}.csv.gz") as fh:
            d = pd.read_csv(io.BytesIO(fh.read()), compression="gzip", dtype={"annotation": "string"})
        t = pd.to_datetime(d["time"], format="%Y-%m-%d %H:%M:%S.%f").values.astype("datetime64[ns]")
        t = t.astype(np.int64) / 1e9
        sig = d[["x", "y", "z"]].to_numpy(np.float64)
        w = d["annotation"].map(dic)
        lab = w.map(code).fillna(-1).astype(np.int64).to_numpy()
        idx, br = _nan_runs(sig, t, CAP24_GAP_S)
        x, l2, b2 = _half_rate(sig[idx], lab[idx], br)
        H._log(log, f"capture24 {pid}: rows={len(d)} unannotated={int(d['annotation'].isna().sum())} "
                    f"unmapped={int((w.isna() & d['annotation'].notna()).sum())} runs={int(br.sum())} rows50={len(x)}")
        yield int(pid[1:]), f"{pid}.csv.gz", x, l2, b2


# --------------------------------------------------------------------------- cache and splits
def build_cache(name, root, log=None):
    raw = raw_dir(root, name)
    parser = {"pamap2": _parse_pamap2, "hhar": _parse_hhar, "capture24": _parse_capture24}[name]
    Xs, S, L, P, SR, ST, src_names = [], [], [], [], [], [], []
    for subj_id, sname, sig, lab, br in parser(raw, log):
        Xw, lw, pw, stw = H.window_recording(sig, lab, br)
        sid = len(src_names); src_names.append(sname)
        Xs.append(Xw); L.append(lw); P.append(pw); ST.append(stw)
        S.append(np.full(len(lw), subj_id, np.int64)); SR.append(np.full(len(lw), sid, np.int64))
    X = np.concatenate(Xs); subj = np.concatenate(S); label = np.concatenate(L)
    pure = np.concatenate(P); src = np.concatenate(SR); start = np.concatenate(ST)
    del Xs
    order = np.lexsort((start, src, subj))
    X, subj, label, pure, src, start = (a[order] for a in (X, subj, label, pure, src, start))
    n_before = {int(s): int((subj == s).sum()) for s in np.unique(subj)}
    keep = H.apply_cap(subj)
    X, subj, label, pure, src, start = (a[keep] for a in (X, subj, label, pure, src, start))
    H._log(log, f"{name}: windows before cap per subject {n_before}; after cap total {len(subj)}")
    if name == "pamap2":
        classes, cnames, channels = np.array(PAMAP2_KEEP), [PAMAP2_NAMES[c] for c in PAMAP2_KEEP], PAMAP2_CH
    elif name == "hhar":
        classes, cnames, channels = np.arange(len(HHAR_CLASSES)), HHAR_CLASSES, HHAR_CH
    else:
        classes, cnames, channels = np.arange(len(CAP24_CLASSES)), CAP24_CLASSES, CAP24_CH
    out = H.cache_path(name, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X.astype(np.float32), subject=subj, label=label, pure=pure.astype(bool), source=src,
             start=start, classes=np.asarray(classes, np.int64), class_names=np.array(cnames),
             channels=np.array(channels), source_names=np.array(src_names),
             windows_before_cap=np.array([[k, v] for k, v in n_before.items()], np.int64))
    return out


def make_splits(name, root):
    """Subject folds: data_har.assign_folds with FOLD_SIZES[name] and fold seed 20261111."""
    d = H.load(name, root)
    subj = d["subject"]
    ids = sorted(int(s) for s in np.unique(subj))
    sizes = FOLD_SIZES[name]
    chunks = H.assign_folds(ids, sizes)
    out = {"dataset": name, "subjects": ids, "fold_seed": H.FOLD_SEED, "fold_sizes": sizes, "folds": []}
    for i, ch in enumerate(chunks):
        fit = [s for s in ids if s not in ch]
        keep, dropped = H.probe_classes(name, d["label"], d["pure"], subj, fit, ch)
        out["folds"].append({"fold": i, "fit_subjects": fit, "eval_subjects": ch,
                             "probe_classes": keep, "dropped_classes": dropped})
    p = Path(root) / "data" / "splits" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return p


def make_window_splits(name, root):
    """A2b: the same windows re-split by window into five seeded folds, sizes matched to the subject split.

    Window fold j (j = 0..4) takes the eval size of subject fold (j mod K) (K = number of subject folds;
    fit = all other windows, as in the subject split); its eval windows are the first n_E(j) of
    default_rng(20261111 + j).permutation(n_windows), drawn without labels. Probe classes: the same
    rule as the subject split (pure windows, >= 5 fit windows, >= 1 eval window)."""
    d = H.load(name, root)
    sj = json.loads((Path(root) / "data" / "splits" / f"{name}.json").read_text())
    subj, lab, pure = d["subject"], d["label"], d["pure"]
    n = len(subj)
    out = {"dataset": f"{name}_win", "base": name, "seed": WIN_SEED, "folds": []}
    for j in range(WIN_FOLDS):
        sf = sj["folds"][j % len(sj["folds"])]
        nE = int(np.isin(subj, sf["eval_subjects"]).sum())
        perm = np.random.default_rng(WIN_SEED + j).permutation(n)
        ev, fit = np.sort(perm[:nE]), np.sort(perm[nE:])
        ok = pure & (lab >= 0)
        keep, dropped = [], []
        for c in np.unique(lab[ok]):
            nf, ne = int((lab[fit][ok[fit]] == c).sum()), int((lab[ev][ok[ev]] == c).sum())
            if nf < H.MIN_PURE_FIT or ne == 0:
                dropped.append({"class": int(c), "n_fit": nf, "n_eval": ne,
                                "reason": "fit<5" if nf < H.MIN_PURE_FIT else "eval==0"})
            else:
                keep.append(int(c))
        out["folds"].append({"fold": j, "matched_subject_fold": sf["fold"], "fit_idx": fit.tolist(),
                             "eval_idx": ev.tolist(), "probe_classes": keep, "dropped_classes": dropped})
    p = Path(root) / "data" / "splits" / f"{name}_win.json"
    p.write_text(json.dumps(out))
    return p
