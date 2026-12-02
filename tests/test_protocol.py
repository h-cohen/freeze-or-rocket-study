"""T5 acceptance: preparation, E-invariance, identical supports, permutation test, residual, metrics."""
import numpy as np
import pytest

from freeze_or_rocket import metrics as M
from freeze_or_rocket import probe_linear as PL
from freeze_or_rocket.blocks.minirocket import minirocket
from freeze_or_rocket.prepare import BlockPrep, pca_reduce, znorm
from freeze_or_rocket.units import Unit, draw_support


def _unit(seed=0, nF=60, nE=40, C=3, T=64):
    r = np.random.default_rng(seed)
    XF, XE = r.normal(size=(nF, 1, T)).astype(np.float32), r.normal(size=(nE, 1, T)).astype(np.float32)
    yF, yE = r.integers(0, C, nF), r.integers(0, C, nE)
    return Unit("toy", 0, "A", XF, yF, XE, yE, None, None, np.arange(nF), np.arange(C))


def test_znorm_constant_series():
    X = np.ones((2, 1, 10), np.float32)
    assert np.allclose(znorm(X), 0)
    Z = znorm(np.random.default_rng(0).normal(3, 5, (4, 2, 50)))
    assert np.allclose(Z.mean(-1), 0, atol=1e-5) and np.allclose(Z.std(-1), 1, atol=1e-4)


def test_block_total_variance_is_one_on_F():
    r = np.random.default_rng(0)
    Z = r.normal(size=(100, 30)) * r.uniform(0.1, 10, 30)
    Z[:, 5] = 3.0  # constant column -> dropped
    bp = BlockPrep.fit(Z[:70])
    Zp = bp.transform(Z)
    assert bp.width == 29
    assert np.isclose(Zp[:70].astype(np.float64).var(0).sum(), 1.0, atol=1e-5)


def test_nothing_fitted_changes_when_E_transformed():
    u = _unit()
    rows_F = np.arange(len(u.yF))
    out = []
    for XE in (u.XE, u.XE[::-1] * 7 + 3):
        Xz = znorm(np.concatenate([u.XF, XE]))
        Z = minirocket(Xz, u.cap, n_kernels=840)
        Zp = BlockPrep.fit(Z[u.cap]).transform(Z)
        P = pca_reduce(Z, u.cap, 8)
        s = draw_support(u.yF, u.classes, 5, 0)
        K = Zp @ Zp[s].T
        r = PL.fit_predict(K[s], K[len(u.yF):], u.yF[s], u.classes)
        out.append((Zp[rows_F], P[rows_F], r.w, r.alpha, r.loo))
    a, b = out
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=1e-5, atol=1e-5)
    assert a[2:] == b[2:]


def test_support_sets_identical_across_arms_and_blocks():
    u = _unit()
    s1 = [draw_support(u.yF, u.classes, n, d) for n in (1, 5, 10) for d in range(10)]
    s2 = [draw_support(u.yF.copy(), u.classes, n, d) for n in (1, 5, 10) for d in range(10)]
    assert all(np.array_equal(a, b) for a, b in zip(s1, s2))
    s = draw_support(u.yF, u.classes, 5, 3)
    assert all((u.yF[s] == c).sum() == 5 for c in u.classes)
    assert not np.array_equal(draw_support(u.yF, u.classes, 5, 0), draw_support(u.yF, u.classes, 5, 1))
    # pipeline builds supports from labels only: blocks/arms cannot change them
    from freeze_or_rocket.pipeline import UnitProbe
    Rp = np.random.default_rng(0).normal(size=(100, 20)).astype(np.float32)
    up1, up2 = UnitProbe(u, Rp, budgets=(5,)), UnitProbe(u, Rp * 2, budgets=(5,))
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(up1.settings, up2.settings))


def test_permutation_test():
    r = np.random.default_rng(0)
    x = r.normal(size=25)
    sym = np.concatenate([x, -x])
    assert M.signflip_test(sym, 20000) > 0.99
    assert M.signflip_test(r.normal(0.8, 1, 40), 20000) < 0.01


def test_holm_and_verdict():
    np.testing.assert_allclose(M.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert M.verdict((-0.5, 2), 0.1, (-0.3, 0.4), 1, True) == "no pretraining gain to explain"
    assert M.verdict((1, 3), 1.5, (0.8, 2.2), 0.01, True) == "adds beyond MiniRocket"
    assert M.verdict((1, 3), 0.1, (-0.5, 0.6), 0.5, True) == "does not add"
    assert M.verdict((1, 3), 0.1, (-0.5, 0.6), 0.5, False) == "inconclusive"
    assert M.verdict((1, 3), 0.5, (-0.5, 1.3), 0.03, True) == "inconclusive"


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    r = np.random.default_rng(0)
    y, p = r.integers(0, 4, 200), r.integers(0, 4, 200)
    assert np.isclose(M.macro_f1(y, p, np.arange(4)), f1_score(y, p, average="macro"))
    W = np.ones((2, 200))
    assert np.allclose(M.macro_f1_weighted_batch(y, p, np.arange(4), W), M.macro_f1(y, p, np.arange(4)))


def test_residual_removes_linear_part():
    from freeze_or_rocket.residual import fit_residual
    r = np.random.default_rng(0)
    R = r.normal(size=(300, 40)).astype(np.float32)
    Z = R[:, :5] @ r.normal(size=(5, 6)) + 0.1 * r.normal(size=(300, 6))
    Zp, info = fit_residual(R, Z, np.arange(200))
    assert info["cv_r2"] > 0.9
    assert Zp[200:].var() < 0.1 * Z[200:].var()


def test_tabpfn_batched_prediction_equals_full():
    """Batching TabPFN test rows does not change predictions (CPU, small case)."""
    pytest.importorskip("tabpfn")
    from freeze_or_rocket import probe_nonlinear as PN
    from tabpfn import TabPFNClassifier

    PN._env()
    rng = np.random.default_rng(0)
    XS = rng.standard_normal((40, 20)).astype(np.float32); yS = np.repeat(np.arange(4), 10)
    XS[:, 0] += yS
    XE = rng.standard_normal((300, 20)).astype(np.float32); XE[:, 0] += rng.integers(0, 4, 300)
    clf = TabPFNClassifier(device="cpu", random_state=0).fit(XS, yS)
    full = clf.predict(XE)
    np.testing.assert_array_equal(PN._predict_batched(clf, XE, "cpu", batch=64), full)
    np.testing.assert_array_equal(clf.predict_proba(XE[:64]), clf.predict_proba(XE)[:64])


def test_gram_feature_chunked_matches_cpu():
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from freeze_or_rocket import probe_linear as PL
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((300, 5000)), rng.standard_normal((200, 5000))
    ref = A @ B.T
    np.testing.assert_allclose(PL.gram(A, B, "cuda", chunk=64), ref, rtol=1e-10, atol=1e-9)
    # max_bytes forces 1,250-feature chunks (4 chunks, last partial when width not divisible)
    np.testing.assert_allclose(PL.gram(A, B, "cuda", chunk=64, max_bytes=8 * 200 * 1250), ref,
                               rtol=1e-10, atol=1e-9)
    A2, B2 = A[:, :4999], B[:, :4999]   # last feature chunk partial
    np.testing.assert_allclose(PL.gram(A2, B2, "cuda", max_bytes=8 * 200 * 1250), A2 @ B2.T,
                               rtol=1e-10, atol=1e-9)


def test_bca_ci_matches_scipy():
    from scipy.stats import bootstrap
    from freeze_or_rocket import metrics as M
    rng = np.random.default_rng(3)
    for x in (rng.normal(1, 2, 96), rng.lognormal(0, 1, 96) - np.exp(0.5)):
        lo, hi = M.bca_ci(x, 20000, seed=1)
        r = bootstrap((x,), np.mean, n_resamples=20000, method="BCa", random_state=2).confidence_interval
        assert abs(lo - r.low) < 0.05 * x.std() and abs(hi - r.high) < 0.05 * x.std()
        assert lo < x.mean() < hi
    # deterministic for a fixed seed
    x = rng.normal(size=50)
    assert M.bca_ci(x, 1000, 20261111) == M.bca_ci(x, 1000, 20261111)
