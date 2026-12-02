"""T3 acceptance tests for Track B data (plan section 4.2)."""
import json
from pathlib import Path

import numpy as np
import pytest

from freeze_or_rocket import data_har as H

ROOT = Path(__file__).resolve().parents[1]


def _cache(name):
    p = H.cache_path(name, ROOT)
    if not p.exists():
        pytest.skip(f"cache {name} not built")
    return H.load(name, ROOT)


def _split(name):
    p = ROOT / "data" / "splits" / f"{name}.json"
    if not p.exists():
        pytest.skip(f"split {name} not built")
    return json.loads(p.read_text())


# ---------------------------------------------------------------- subjects disjoint

def test_subjects_disjoint_synthetic():
    ids = list(range(100, 122))
    chunks = H.assign_folds(ids, [5, 5, 4, 4, 4])
    flat = [s for c in chunks for s in c]
    assert sorted(flat) == ids and len(set(flat)) == len(flat)
    for c in chunks:
        fit = [s for s in ids if s not in c]
        iv = H.inner_val(fit)
        assert set(iv) <= set(fit) and len(iv) == max(1, round(0.2 * len(fit)))


@pytest.mark.parametrize("name", H.DATASETS)
def test_subjects_disjoint(name):
    sj = _split(name)
    held = []
    for f in sj["folds"]:
        fit, ev = set(f["fit_subjects"]), set(f["eval_subjects"])
        assert not fit & ev
        assert fit | ev == set(sj["subjects"])
        assert set(f["inner_val_subjects"]) <= fit
        held += f["eval_subjects"]
    if name != "uci_har":
        assert sorted(held) == sorted(sj["subjects"])  # each subject held out exactly once


# ---------------------------------------------------------------- windows vs files / gaps

def _wisdm_file(tmp_path):
    """Synthetic WISDM-like file: 500 rows at 20 Hz, a 2 s gap before row 200, a bad row before row 400."""
    t0 = 252207666810782
    lines, t = [], t0
    for i in range(500):
        if i == 200:
            t += 2_000_000_000
        elif i:
            t += 50_000_000
        lines.append(f"1600,A,{t},{i}.0,0.5,-1.0;")
    lines.insert(400, "1600,A,garbage")
    p = tmp_path / "data_1600_accel_phone.txt"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_windows_do_not_cross_files_or_gaps(tmp_path):
    p = _wisdm_file(tmp_path)
    subj, sig, lab, br = H._parse_wisdm_file(p, {"A": 0})
    assert subj == 1600 and len(sig) == 500
    X, label, pure, st = H.window_recording(sig, lab, br)
    # x channel holds the original row index -> check spans
    first = X[:, 0, 0].astype(int)
    assert list(first) == list(st)
    for w in X[:, 0, :].astype(int):
        assert np.all(np.diff(w) == 1)
        assert not (w[0] < 200 <= w[-1])          # 2 s gap not spanned
        assert not (w[0] < 400 <= w[-1])          # dropped row starts a new run
    assert list(st) == [0, 200]  # without breaks it would be [0, 128, 256]
    assert H.cut_windows(500, None).tolist() == [0, 128, 256]
    # non-monotonic timestamp breaks
    t = np.arange(400) * 0.05
    t[200] = t[199] - 0.01
    b = H.time_breaks(t, 1.0)
    assert np.flatnonzero(b).tolist() == [200]
    assert H.cut_windows(400, b).tolist() == [0, 200]


@pytest.mark.parametrize("name", ["mhealth", "harth", "wisdm"])
def test_windows_do_not_cross_files_real(name):
    d = _cache(name)
    # windows of one source never overlap (non-overlapping cut), start within source
    for s in np.unique(d["source"]):
        st = np.sort(d["start"][d["source"] == s])
        assert np.all(np.diff(st) >= H.WIN)
    # every source belongs to exactly one subject
    for s in np.unique(d["source"]):
        assert len(np.unique(d["subject"][d["source"] == s])) == 1


# ---------------------------------------------------------------- cap is label-free

def test_window_cap_is_label_free():
    rng = np.random.default_rng(1)
    subject = np.repeat([3, 1, 7, 2], [900, 100, 650, 601])
    subject = np.sort(subject)
    label = rng.integers(0, 5, len(subject))
    k1 = H.apply_cap(subject)
    k2 = H.apply_cap(subject)  # labels are not an input; permuting them cannot matter
    assert np.array_equal(k1, k2)
    # end-to-end via window_recording: permute labels, same windows kept
    sig = np.arange(6000, dtype=np.float32)[:, None]
    lab1 = rng.integers(0, 3, 6000)
    lab2 = rng.permutation(lab1)
    for lab in (lab1, lab2):
        X, l, p, st = H.window_recording(sig, lab, None)
        keep = H.apply_cap(np.zeros(len(st), np.int64))
        if lab is lab1:
            ref = st[keep]
        else:
            assert np.array_equal(st[keep], ref)
    counts = np.bincount(np.searchsorted([1, 2, 3, 7], subject[k1]))
    assert counts.tolist() == [100, 600, 600, 600]


@pytest.mark.parametrize("name", H.DATASETS)
def test_cap_respected_real(name):
    d = _cache(name)
    _, c = np.unique(d["subject"], return_counts=True)
    assert c.max() <= H.CAP
    assert d["X"].dtype == np.float32 and d["X"].shape[2] == H.WIN
    assert np.all(d["label"][~d["pure"]] == -1)


# ---------------------------------------------------------------- UCI HAR split

def test_uci_har_official_split_preserved():
    sj = _split("uci_har")
    raw = ROOT / "data" / "raw" / "uci_har" / "x" / "UCI HAR Dataset"
    if not raw.exists():
        pytest.skip("raw UCI HAR not present")
    tr = sorted(set(np.loadtxt(raw / "train" / "subject_train.txt", dtype=int).tolist()))
    te = sorted(set(np.loadtxt(raw / "test" / "subject_test.txt", dtype=int).tolist()))
    assert len(sj["folds"]) == 1
    f = sj["folds"][0]
    assert f["fit_subjects"] == tr and len(tr) == 21
    assert f["eval_subjects"] == te and len(te) == 9


def test_window_cap_is_label_free_build_cache(tmp_path):
    """End-to-end: two fake MHEALTH trees, same signals, permuted labels -> same kept windows."""
    rng = np.random.default_rng(5)
    n = 700 * H.WIN + 17
    kept = []
    for k, root in enumerate([tmp_path / "a", tmp_path / "b"]):
        d = root / "data" / "raw" / "mhealth" / "x" / "MHEALTHDATASET"
        d.mkdir(parents=True)
        for s in (1, 2):
            a = np.zeros((n, 24))
            a[:, 0] = np.arange(n)
            lab = np.random.default_rng(s).integers(0, 13, n)
            a[:, 23] = lab if k == 0 else rng.permutation(lab)
            np.savetxt(d / f"mHealth_subject{s}.log", a, fmt="%d", delimiter="\t")
        z = H.load("mhealth", root)
        kept.append((z["subject"], z["start"], z["X"][:, 0, 0]))
    for x, y in zip(*kept):
        assert np.array_equal(x, y)
    assert len(kept[0][0]) == 1200


@pytest.mark.parametrize("name", H.DATASETS)
def test_splits_and_cache_identical_to_decomp(name):
    """Plan section 0.1: Track B splits (and caches) must come out identical to decomp's."""
    dsp = ROOT.parent / "decomp" / "data" / "splits" / f"{name}.json"
    dca = ROOT.parent / "decomp" / "data" / "cache" / f"{name}.npz"
    if not dsp.exists() or not dca.exists():
        pytest.skip("decomp outputs not present")
    assert _split(name) == json.loads(dsp.read_text())
    a, b = _cache(name), np.load(dca)
    assert set(a) == set(b.files)
    for k in b.files:
        assert np.array_equal(a[k], b[k]), k
