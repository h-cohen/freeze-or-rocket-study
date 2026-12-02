"""T4-style acceptance for the Chronos wrapper (DEVIATIONS A13). Run with the Chronos env:
.venv-chronos/bin/python -m pytest tests_chronos -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "audit" / "blocks"))
import chronos_worker as W  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
SEEDS = (0, 7, 42, 123, 2026)
CKPT = "amazon/chronos-t5-large"


def _token():
    sys.path.insert(0, str(ROOT / "src"))
    from freeze_or_rocket._secrets import HF_TOKEN
    return HF_TOKEN


def _params(p):
    return {k: v.detach().cpu() for k, v in p.model.model.named_parameters()}


@cuda
def test_chronos_twins_and_determinism():
    tok = _token()
    pre = W.build(CKPT, "pre", "cuda", tok)
    psd = _params(pre)
    buffers = sorted(k for k, _ in pre.model.model.named_buffers())
    tw_sds = []
    for s in SEEDS:
        t = W.build(CKPT, f"twin{s}", "cuda", tok)
        tw_sds.append(_params(t))
        del t
    assert all(set(sd) == set(psd) for sd in tw_sds)
    assert all(sd[k].shape == psd[k].shape for sd in tw_sds for k in psd)
    bad_pre, const, bad_tw = [], set(), []
    for k, v in psd.items():
        tws = [sd[k] for sd in tw_sds]
        if any(torch.equal(t, v) for t in tws):
            bad_pre.append(k)
        if any(torch.equal(tws[i], tws[j]) for i in range(5) for j in range(i + 1, 5)):
            f = tws[0].flatten()
            (const.add(k) if torch.all(f == f[0]) else bad_tw.append(k))
    assert not bad_pre, bad_pre
    assert not bad_tw, bad_tw
    # input rule: T > 512 interpolated, T <= 512 unchanged; deterministic; finite
    X = np.random.default_rng(0).standard_normal((4, 2, 100)).astype(np.float32)
    z1, z2 = W.embed(pre, X, 4), W.embed(pre, X, 4)
    np.testing.assert_array_equal(z1, z2)
    assert np.isfinite(z1).all()
    d = z1.shape[1] // 2
    Xl = np.random.default_rng(1).standard_normal((2, 1, 900)).astype(np.float32)
    assert W.embed(pre, Xl, 2).shape == (2, d)
    out = ROOT / "results" / "models" / "twins_chronos-t5-large.json"
    out.write_text(json.dumps({"n_params": sum(v.numel() for v in psd.values()),
                               "embedding_width_per_channel": d, "constant_init_tensors": sorted(const),
                               "n_tensors": len(psd), "fixed_buffers_not_weights": buffers}, indent=1))
