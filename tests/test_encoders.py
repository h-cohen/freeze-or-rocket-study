"""T4 acceptance for Mantis-family wrappers, TS2Vec, planted and reference blocks (core env, GPU)."""
import inspect
import json

import numpy as np
import pytest

from freeze_or_rocket.common import ROOT

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
SEEDS = (0, 7, 42, 123, 2026)


def twin_report(pre_sd, twin_sds):
    """Return (differ_from_pre_violations, constant_tensors_equal_across_twins, other_equal_violations)."""
    bad_pre, const, bad_tw = [], [], []
    for k, v in pre_sd.items():
        if not torch.is_floating_point(v):
            continue
        tws = [sd[k] for sd in twin_sds]
        if any(torch.equal(t.cpu(), v.cpu()) for t in tws):
            bad_pre.append(k)
        for i in range(len(tws)):
            for j in range(i + 1, len(tws)):
                if torch.equal(tws[i].cpu(), tws[j].cpu()):
                    flat = tws[i].flatten()
                    if torch.all(flat == flat[0]):
                        const.append(k)
                    else:
                        bad_tw.append(k)
                    break
            else:
                continue
            break
    return bad_pre, sorted(set(const)), bad_tw


@cuda
@pytest.mark.parametrize("name", ["mantis", "mantis_plus", "mantis_v2"])
def test_mantis_twins_and_determinism(name):
    from freeze_or_rocket.blocks import mantis as M

    pre = M.load(name, "cuda")
    twins = [M.twin(name, s, "cuda") for s in SEEDS]
    # weights = parameters; buffers (e.g. Mantis' fixed scalar-encoder `scales`) are config constants
    psd = dict(pre.named_parameters())
    tsds = [dict(t.named_parameters()) for t in twins]
    buffers = sorted(k for k, _ in pre.named_buffers())
    assert all(set(sd) == set(psd) for sd in tsds)
    assert all(sd[k].shape == psd[k].shape for sd in tsds for k in psd)
    bad_pre, const, bad_tw = twin_report(psd, tsds)
    assert not bad_pre, f"tensors equal to checkpoint: {bad_pre}"
    assert not bad_tw, f"non-constant tensors equal across twins: {bad_tw}"
    out = ROOT / "results" / "models" / f"twins_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    nparam = sum(p.numel() for p in pre.parameters())
    X = np.random.default_rng(0).standard_normal((6, 2, 100)).astype(np.float32)
    z1, z2 = M.embed(pre, X), M.embed(pre, X)
    np.testing.assert_array_equal(z1, z2)
    zt = M.embed(twins[0], X)
    out.write_text(json.dumps({"n_params": nparam, "embedding_width_per_channel": z1.shape[1] // 2,
                               "constant_init_tensors": const, "n_tensors": len(psd),
                               "fixed_buffers_not_weights": buffers}, indent=1))
    assert z1.shape == zt.shape == (6, 2 * (z1.shape[1] // 2))
    # channel-separate: encoding channel 1 alone equals the second half
    np.testing.assert_allclose(M.embed(pre, X[:, 1:2]), z1[:, z1.shape[1] // 2:], rtol=1e-5, atol=1e-5)


def test_wrappers_take_no_labels():
    from freeze_or_rocket.blocks import mantis, ts2vec_block, minirocket, reference

    for f in [mantis.embed, mantis.load, mantis.twin, ts2vec_block.train_embed, minirocket.minirocket,
              reference.hydra, reference.catch22, reference.quant, reference.multirocket]:
        params = set(inspect.signature(f).parameters)
        assert not params & {"y", "labels", "y_all", "yF", "target"}, f.__name__
    src = (ROOT / "src" / "audit" / "blocks" / "moment_worker.py").read_text()
    assert "label" not in src.lower()


def test_planted_gamma0_independent_of_labels():
    """AMENDMENT 4: planted block with gamma = 0 is independent of labels."""
    from freeze_or_rocket.blocks.planted import planted

    y = np.random.default_rng(1).integers(0, 4, 300)
    a = planted(y, 4, 0)
    b = planted(np.random.default_rng(2).permutation(y), 4, 0)
    np.testing.assert_array_equal(a, b)
    c = planted(y, 4, 8)
    assert a.shape == c.shape == (300, 128)
    # same eps for every gamma; signal term = gamma * M[y] with row norm about 1
    d = (c - a) / 8
    assert np.allclose(np.linalg.norm(d, axis=1), np.linalg.norm(d[0]), atol=0.5)
    for k in range(4):
        rows = d[y == k]
        assert np.allclose(rows, rows[0], atol=1e-5)


@cuda
def test_ts2vec_twin_and_trained_deterministic_shapes():
    from freeze_or_rocket.blocks.ts2vec_block import train_embed

    X = np.random.default_rng(0).standard_normal((30, 2, 40)).astype(np.float32)
    z0, m = train_embed(X, np.arange(20), seed=0, trained=False)
    z0b, _ = train_embed(X, np.arange(20), seed=0, trained=False)
    z7, _ = train_embed(X, np.arange(20), seed=7, trained=False)
    assert z0.shape == (30, 320)
    np.testing.assert_allclose(z0, z0b, rtol=1e-5, atol=1e-6)
    assert not np.allclose(z0, z7)
