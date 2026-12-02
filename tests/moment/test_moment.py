"""T4 acceptance for the MOMENT wrapper. Run with the MOMENT env:
.venv-moment/bin/python -m pytest tests_moment -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "audit" / "blocks"))
import moment_worker as W  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
SEEDS = (0, 7, 42, 123, 2026)


def _token():
    sys.path.insert(0, str(ROOT / "src"))
    from freeze_or_rocket._secrets import HF_TOKEN
    return HF_TOKEN


def test_mask_rule():
    x, m = W.prepare(torch.zeros(2, 1, 100))
    assert x.shape == (2, 1, 512) and m[:, :412].sum() == 0 and m[:, 412:].all()
    x, m = W.prepare(torch.zeros(2, 1, 512))
    assert m.all()
    x, m = W.prepare(torch.zeros(2, 1, 900))
    assert x.shape == (2, 1, 512) and m.all()


@cuda
@pytest.mark.parametrize("ckpt", ["AutonLab/MOMENT-1-large", "AutonLab/MOMENT-1-small"])
def test_moment_twins_and_determinism(ckpt):
    tok = _token()
    pre = W.build(ckpt, "pre", "cuda", tok)
    psd = {k: v.detach().cpu() for k, v in pre.named_parameters()}
    buffers = sorted(k for k, _ in pre.named_buffers())
    bad_pre, const, bad_tw = [], set(), []
    tw_sds = []
    for s in SEEDS:
        t = W.build(ckpt, f"twin{s}", "cuda", tok)
        tw_sds.append({k: v.detach().cpu() for k, v in t.named_parameters()})
        del t
    assert all(set(sd) == set(psd) for sd in tw_sds)
    for k, v in psd.items():
        if not torch.is_floating_point(v):
            continue
        tws = [sd[k] for sd in tw_sds]
        if any(torch.equal(t, v) for t in tws):
            bad_pre.append(k)
        if any(torch.equal(tws[i], tws[j]) for i in range(5) for j in range(i + 1, 5)):
            f = tws[0].flatten()
            (const.add(k) if torch.all(f == f[0]) else bad_tw.append(k))
    assert not bad_pre, bad_pre
    assert not bad_tw, bad_tw
    X = np.random.default_rng(0).standard_normal((4, 2, 100)).astype(np.float32)
    z1, z2 = W.embed(pre, X, "cuda", 4), W.embed(pre, X, "cuda", 4)
    np.testing.assert_array_equal(z1, z2)
    d = z1.shape[1] // 2
    name = ckpt.split("/")[1]
    out = ROOT / "results" / "models" / f"twins_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_params": sum(p.numel() for p in pre.parameters()),
                               "embedding_width_per_channel": d, "constant_init_tensors": sorted(const),
                               "n_tensors": len(psd), "fixed_buffers_not_weights": buffers}, indent=1))
