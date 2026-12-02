"""PREREG-ADDENDUM-2 A3: subject-split data that is not motion (PTB-XL, Sleep-EDF sleep cassette).

Writes caches in the ``data_har`` format (data/cache/<name>.npz: X, subject, label, pure, source, start, ...)
and split files data/splits/<name>.json, so ``units.har_units`` and the Track B pipeline run unchanged.
Raw files are only read (never executed). Implementation choices are listed in DEVIATIONS X9.

PTB-XL (records100, 12 leads, 100 Hz, 1,000 samples):
  label    diagnostic superclass from ``scp_codes``: every code with scp_statements.diagnostic == 1, any
           likelihood value, mapped to ``diagnostic_class``; a record is kept only if exactly one
           superclass results (16,244 records, 14,627 patients; classes CD, HYP, MI, NORM, STTC -> 0..4)
  subject  patient_id; folds: strat_fold pairs {1,2},{3,4},{5,6},{7,8},{9,10} as eval sets, fit = the
           other eight strat_folds capped at 10,000 records by default_rng(0).choice (no per-patient cap)
  signal   format-16 .dat, (adc - baseline) / gain [mV]
Sleep-EDF SC (EEG Fpz-Cz, 100 Hz, 30-s epochs of 3,000 samples):
  epochs   from the hypnogram (EDF+ TAL): an annotation of duration d starting at t gives d/30 epochs at
           t + 30k; stages W, 1, 2, 3+4, R -> 0..4; "Movement time" and "?" epochs dropped (not kept as
           unlabelled); epochs not fully inside the PSG signal dropped
  trim     per night, epochs from 60 epochs (30 min) before the first to 60 after the last sleep epoch
           (sleep = stage 1, 2, 3, 4, R), inclusive
  subject  the two digits after "SC4"; both nights in one fold; cap 600 epochs per subject (both nights
           together, data_har.apply_cap: label-free, default_rng(0)); folds data_har.assign_folds with
           sizes [16, 16, 16, 15, 15] and fold seed 20261111
Probe classes per fold: data_har.probe_classes rule (>= 5 fit, >= 1 eval).
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np

from . import data_har as H

A3_DATASETS = ("ptbxl", "sleep_edf")
PTB_DIR = Path("data/new/ptbxl/x/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
PTB_CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
PTB_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
PTB_FIT_CAP = 10_000
PTB_FIT_SEED = 0
SLEEP_DIR = Path("data/new/sleep_edf/sleep-cassette")
SLEEP_CLASSES = ["W", "N1", "N2", "N3", "R"]
SLEEP_MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
             "Sleep stage 4": 3, "Sleep stage R": 4}
SLEEP_DROP = {"Movement time", "Sleep stage ?"}
SLEEP_FOLDS = [16, 16, 16, 15, 15]
SLEEP_TRIM = 60          # epochs = 30 min
EPOCH = 3000             # samples (30 s at 100 Hz)
CAP = 600


# --------------------------------------------------------------------------- PTB-XL
def _ptb_read(path_base):
    hea = Path(str(path_base) + ".hea").read_text().splitlines()
    nsig, fs, nsamp = (int(float(v)) for v in hea[0].split()[1:4])
    gains, bases, names = [], [], []
    for ln in hea[1:1 + nsig]:
        p = ln.split()
        assert p[1] == "16", p
        g = re.match(r"([0-9.]+)(\(([-0-9]+)\))?", p[2])
        gains.append(float(g.group(1))); bases.append(int(g.group(3) or 0)); names.append(p[-1])
    a = np.fromfile(str(path_base) + ".dat", dtype="<i2").reshape(nsamp, nsig)
    return ((a - np.array(bases)) / np.array(gains)).T.astype(np.float32), fs, names


def build_ptbxl(root, log=None):
    import pandas as pd

    P = Path(root) / PTB_DIR
    d = pd.read_csv(P / "ptbxl_database.csv", index_col="ecg_id")
    s = pd.read_csv(P / "scp_statements.csv", index_col=0)
    s = s[s.diagnostic == 1]
    sup = d.scp_codes.apply(lambda c: sorted({s.loc[k, "diagnostic_class"]
                                              for k in ast.literal_eval(c) if k in s.index}))
    d = d[sup.apply(len) == 1].copy()
    d["lab"] = sup[d.index].apply(lambda l: PTB_CLASSES.index(l[0]))
    d = d.sort_index()
    X = np.empty((len(d), 12, 1000), np.float32)
    names = None
    for i, (eid, r) in enumerate(d.iterrows()):
        x, fs, nm = _ptb_read(P / r.filename_lr)
        assert fs == 100 and x.shape == (12, 1000), (eid, fs, x.shape)
        names = names or nm
        X[i] = x
    subj = d.patient_id.astype(np.int64).to_numpy()
    H._log(log, f"ptbxl: records {len(d)}, patients {len(np.unique(subj))}, classes "
                f"{d.lab.value_counts().sort_index().to_dict()}")
    out = H.cache_path("ptbxl", root)
    np.savez(out, X=X, subject=subj, label=d.lab.to_numpy(np.int64), pure=np.ones(len(d), bool),
             source=d.index.to_numpy(np.int64), start=np.zeros(len(d), np.int64),
             strat_fold=d.strat_fold.to_numpy(np.int64), classes=np.arange(5), class_names=np.array(PTB_CLASSES),
             channels=np.array(names), source_names=np.array([str(v) for v in d.filename_lr]))
    return out


def splits_ptbxl(root):
    z = H.load("ptbxl", root)
    sf, subj, lab, pure = z["strat_fold"], z["subject"], z["label"], z["pure"]
    out = {"dataset": "ptbxl", "pairs": PTB_PAIRS, "fit_cap": PTB_FIT_CAP, "fit_cap_seed": PTB_FIT_SEED,
           "folds": []}
    for i, pr in enumerate(PTB_PAIRS):
        ev = np.flatnonzero(np.isin(sf, pr))
        fit_all = np.flatnonzero(~np.isin(sf, pr))
        assert not set(subj[ev].tolist()) & set(subj[fit_all].tolist()), "strat_fold not patient-disjoint"
        fit = fit_all
        if len(fit) > PTB_FIT_CAP:
            fit = np.sort(fit_all[np.random.default_rng(PTB_FIT_SEED).choice(len(fit_all), PTB_FIT_CAP,
                                                                              replace=False)])
        keep, dropped = [], []
        for c in np.unique(lab[pure]):
            nf, ne = int((lab[fit] == c).sum()), int((lab[ev] == c).sum())
            if nf < H.MIN_PURE_FIT or ne == 0:
                dropped.append({"class": int(c), "n_fit": nf, "n_eval": ne})
            else:
                keep.append(int(c))
        out["folds"].append({"fold": i, "eval_strat_folds": list(pr), "n_fit_before_cap": int(len(fit_all)),
                             "fit_idx": fit.tolist(), "eval_idx": ev.tolist(),
                             "fit_subjects": sorted(set(subj[fit].tolist())),
                             "eval_subjects": sorted(set(subj[ev].tolist())),
                             "probe_classes": keep, "dropped_classes": dropped})
    p = Path(root) / "data" / "splits" / "ptbxl.json"
    p.write_text(json.dumps(out))
    return p


# --------------------------------------------------------------------------- Sleep-EDF
def _edf_header(b):
    ns = int(b[252:256])
    o = 256
    def f(w):
        nonlocal o
        v = [b[o + i * w: o + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]
        o += ns * w
        return v
    lab = f(16); f(80); f(8); pmin = f(8); pmax = f(8); dmin = f(8); dmax = f(8); f(80); spr = f(8)
    return dict(start=b[168:184].decode(), hdr=int(b[184:192]), nrec=int(b[236:244]), dur=float(b[244:252]),
                ns=ns, label=lab, spr=[int(v) for v in spr], pmin=[float(v) for v in pmin],
                pmax=[float(v) for v in pmax], dmin=[int(v) for v in dmin], dmax=[int(v) for v in dmax])


def _edf_signal(path, name):
    b = Path(path).read_bytes()
    h = _edf_header(b)
    i = h["label"].index(name)
    spr = h["spr"]
    a = np.frombuffer(b[h["hdr"]:h["hdr"] + 2 * sum(spr) * h["nrec"]], "<i2").reshape(h["nrec"], sum(spr))
    off = sum(spr[:i])
    dig = a[:, off:off + spr[i]].reshape(-1).astype(np.float64)
    g = (h["pmax"][i] - h["pmin"][i]) / (h["dmax"][i] - h["dmin"][i])
    return (h["pmin"][i] + (dig - h["dmin"][i]) * g).astype(np.float32), spr[i] / h["dur"], h


def _edf_annotations(path):
    b = Path(path).read_bytes()
    h = _edf_header(b)
    raw = b[h["hdr"]:].decode("latin-1")
    out = []
    for tal in raw.split("\x00"):
        if "\x14" not in tal:
            continue
        parts = tal.split("\x14")
        head = parts[0]
        if "\x15" not in head:
            continue
        on, du = head.split("\x15")
        for txt in parts[1:]:
            if txt:
                out.append((float(on), float(du), txt))
    return out, h


def build_sleep_edf(root, log=None):
    D = Path(root) / SLEEP_DIR
    psgs = sorted(D.glob("SC4*-PSG.edf"))
    hyps = {p.name[:6]: p for p in D.glob("SC4*-Hypnogram.edf")}
    Xs, S, L, SR, ST, names = [], [], [], [], [], []
    for p in psgs:
        sig, fs, h = _edf_signal(p, "EEG Fpz-Cz")
        assert fs == 100, (p, fs)
        ann, hh = _edf_annotations(hyps[p.name[:6]])
        assert hh["start"] == h["start"], (p, hh["start"], h["start"])
        st, lb = [], []
        n_drop = 0
        for on, du, txt in ann:
            if txt not in SLEEP_MAP and txt not in SLEEP_DROP:
                continue
            for k in range(int(round(du / 30))):
                s0 = int(round((on + 30 * k) * 100))
                if s0 + EPOCH > len(sig):
                    continue
                if txt in SLEEP_DROP:
                    st.append(s0); lb.append(-2); continue
                st.append(s0); lb.append(SLEEP_MAP[txt])
        st, lb = np.array(st), np.array(lb)
        o = np.argsort(st, kind="stable"); st, lb = st[o], lb[o]
        sl = np.flatnonzero(np.isin(lb, [1, 2, 3, 4]))
        lo, hi = sl[0] - SLEEP_TRIM, sl[-1] + SLEEP_TRIM
        keep = (np.arange(len(st)) >= lo) & (np.arange(len(st)) <= hi) & (lb >= 0)
        n_drop = int(((np.arange(len(st)) >= lo) & (np.arange(len(st)) <= hi) & (lb == -2)).sum())
        st, lb = st[keep], lb[keep]
        X = np.stack([sig[s:s + EPOCH] for s in st])[:, None, :]
        sid = len(names); names.append(p.name)
        subj = int(p.name[3:5])
        Xs.append(X); L.append(lb); ST.append(st)
        S.append(np.full(len(lb), subj, np.int64)); SR.append(np.full(len(lb), sid, np.int64))
        H._log(log, f"sleep_edf {p.name}: epochs kept {len(lb)} (M/? dropped {n_drop}) "
                    f"classes {np.bincount(lb, minlength=5).tolist()}")
    X = np.concatenate(Xs); subj = np.concatenate(S); label = np.concatenate(L)
    src = np.concatenate(SR); start = np.concatenate(ST)
    order = np.lexsort((start, src, subj))
    X, subj, label, src, start = (a[order] for a in (X, subj, label, src, start))
    n_before = {int(s): int((subj == s).sum()) for s in np.unique(subj)}
    keep = H.apply_cap(subj, CAP)
    X, subj, label, src, start = (a[keep] for a in (X, subj, label, src, start))
    H._log(log, f"sleep_edf: subjects {len(n_before)}, epochs before cap {sum(n_before.values())}, after {len(subj)}")
    out = H.cache_path("sleep_edf", root)
    np.savez(out, X=X.astype(np.float32), subject=subj, label=label, pure=np.ones(len(subj), bool), source=src,
             start=start, classes=np.arange(5), class_names=np.array(SLEEP_CLASSES), channels=np.array(["EEG Fpz-Cz"]),
             source_names=np.array(names),
             windows_before_cap=np.array([[k, v] for k, v in n_before.items()], np.int64))
    return out


def splits_sleep_edf(root):
    d = H.load("sleep_edf", root)
    subj = d["subject"]
    ids = sorted(int(s) for s in np.unique(subj))
    chunks = H.assign_folds(ids, SLEEP_FOLDS)
    out = {"dataset": "sleep_edf", "subjects": ids, "fold_seed": H.FOLD_SEED, "fold_sizes": SLEEP_FOLDS, "folds": []}
    for i, ch in enumerate(chunks):
        fit = [s for s in ids if s not in ch]
        keep, dropped = H.probe_classes("sleep_edf", d["label"], d["pure"], subj, fit, ch)
        out["folds"].append({"fold": i, "fit_subjects": fit, "eval_subjects": ch,
                             "probe_classes": keep, "dropped_classes": dropped})
    p = Path(root) / "data" / "splits" / "sleep_edf.json"
    p.write_text(json.dumps(out, indent=1))
    return p


if __name__ == "__main__":
    import sys
    from .common import ROOT

    log = []
    for name in sys.argv[1:] or A3_DATASETS:
        {"ptbxl": build_ptbxl, "sleep_edf": build_sleep_edf}[name](ROOT, log)
        {"ptbxl": splits_ptbxl, "sleep_edf": splits_sleep_edf}[name](ROOT)
    (ROOT / "results" / "logs" / "a3_data.log").write_text("\n".join(log) + "\n")
    print("\n".join(log[-5:]))
