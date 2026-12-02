"""Track B: fitted blocks and preparation are per fold and use training subjects only; only frozen
encoder blocks may be shared across folds (user comment 4, 2026-11-13)."""
import importlib.util
import json

import numpy as np
import pytest

from freeze_or_rocket.common import ROOT
from freeze_or_rocket.units import har_units

spec = importlib.util.spec_from_file_location("embed", ROOT / "scripts" / "02_embed.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def test_slice_guard_rejects_fitted_blocks():
    for name in ["R", "hydra", "catch22", "quant", "multirocket", "ts2vec__s0", "ts2vec__twin0"]:
        with pytest.raises(ValueError):
            E.slice_folds([("uci_har", 0)], name)


@pytest.mark.parametrize("name", ["uci_har", "mhealth", "harth", "wisdm"])
def test_cap_rows_are_training_subjects_only(name):
    p = ROOT / "data" / "splits" / f"{name}.json"
    if not p.exists():
        pytest.skip("no split")
    folds = json.loads(p.read_text())["folds"]
    for u in har_units(name):
        f = folds[u.fold]
        assert u.cap.max() < len(u.yF)                         # cap indexes F only
        assert set(np.unique(u.gF[u.cap])) <= set(f["fit_subjects"])
        assert not set(np.unique(u.gF)) & set(f["eval_subjects"])
        assert set(np.unique(u.gE)) <= set(f["eval_subjects"])


@pytest.mark.parametrize("name", ["uci_har", "mhealth"])
def test_fold_rows_match_unit_order(name):
    from freeze_or_rocket import data_har
    from freeze_or_rocket.prepare import znorm

    X = data_har.load(name, ROOT)["X"]
    for u in har_units(name):
        idx = E.fold_rows(name, u.fold)
        np.testing.assert_array_equal(X[idx], np.concatenate([u.XF, u.XE]))
        np.testing.assert_array_equal(znorm(X)[idx], znorm(np.concatenate([u.XF, u.XE])))


def test_fitted_block_and_preparation_ignore_eval_rows():
    """A fitted block (MiniRocket) and the preparation step give identical F rows whatever E holds."""
    from freeze_or_rocket.blocks.minirocket import minirocket
    from freeze_or_rocket.prepare import BlockPrep, znorm

    r = np.random.default_rng(0)
    XF = r.normal(size=(80, 3, 128)).astype(np.float32)
    cap = np.arange(80)
    outs = []
    for XE in (r.normal(size=(30, 3, 128)), 5 * r.normal(size=(30, 3, 128)) + 2):
        Xz = znorm(np.concatenate([XF, XE.astype(np.float32)]))
        Z = minirocket(Xz, cap, n_kernels=840)
        outs.append(BlockPrep.fit(Z[cap]).transform(Z)[:80])
    np.testing.assert_array_equal(*outs)


def test_shared_slice_equals_per_fold_embedding():
    """Existing per-fold uci_har__f0 encoder files equal the slice of the dataset-level file."""
    from freeze_or_rocket.blocks import cache

    hits = 0
    for name in ["mantis__pre", "mantis_v2__twin7", "moment__pre"]:
        if cache.exists("uci_har__f0", name) and cache.exists("uci_har__all", name):
            a = cache.load("uci_har__f0", name)
            b = cache.load("uci_har__all", name)[E.fold_rows("uci_har", 0)]
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
            hits += 1
    if not hits:
        pytest.skip("dataset-level files not built yet")
