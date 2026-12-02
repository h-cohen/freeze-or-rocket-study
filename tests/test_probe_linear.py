"""T5 acceptance: equivalence with RidgeClassifier, LOO vs brute force, E-invariance."""
import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifier

from freeze_or_rocket import probe_linear as P


def _data(seed=0, nS=40, nE=30, d1=50, d2=20, C=3):
    r = np.random.default_rng(seed)
    X1S, X1E = r.normal(size=(nS, d1)), r.normal(size=(nE, d1))
    X2S, X2E = r.normal(size=(nS, d2)), r.normal(size=(nE, d2))
    y = np.repeat(np.arange(C), nS // C + 1)[:nS]
    X1S[:, 0] += y
    X1E[:, 0] += r.integers(0, C, nE)
    return X1S, X1E, X2S, X2E, y


@pytest.mark.parametrize("w", [0.0, 0.25, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("alpha", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("C", [2, 4])
def test_equivalence_with_ridgeclassifier(w, alpha, C):
    X1S, X1E, X2S, X2E, y = _data(C=C)
    r = P.fit_predict(X1S @ X1S.T, X1E @ X1S.T, y, np.arange(C), X2S @ X2S.T, X2E @ X2S.T,
                      fixed_w=w, fixed_alpha=alpha)
    Z = lambda a, b: np.hstack([np.sqrt(w) * a, np.sqrt(1 - w) * b])
    rc = RidgeClassifier(alpha=alpha, fit_intercept=True, solver="svd").fit(Z(X1S, X2S), y)
    assert np.array_equal(r.pred, rc.predict(Z(X1E, X2E)))
    # also the decision values agree up to the +-1 target coding (multi-class: scale 2)
    if C > 2:
        Y = (y[:, None] == np.arange(C)).astype(float)
        Kc, KcE = P.center_grams(*[w * a + (1 - w) * b for a, b in
                                   [(X1S @ X1S.T, X2S @ X2S.T), (X1E @ X1S.T, X2E @ X2S.T)]])
        f = P._predict(Kc, KcE, Y - Y.mean(0), Y.mean(0, keepdims=True), alpha)
        np.testing.assert_allclose(2 * f - 1, rc.decision_function(Z(X1E, X2E)), atol=1e-8)


def test_loo_matches_brute_force():
    X1S, _, X2S, _, y = _data(nS=25, C=3)
    w = 0.4
    X = np.hstack([np.sqrt(w) * X1S, np.sqrt(1 - w) * X2S])
    K = X @ X.T
    Y = (y[:, None] == np.arange(3)).astype(float)
    Kc, _ = P.center_grams(K, K)
    alphas = [1e-3, 0.1, 1.0, 10.0, 1e3]
    loo = P.loo_errors(Kc, Y - Y.mean(0), alphas)
    for a, l in zip(alphas, loo):
        err = 0.0
        for i in range(len(y)):
            m = np.ones(len(y), bool); m[i] = False
            Ym = Y[m]; mu = Ym.mean(0, keepdims=True)
            Kc_m, Kc_e = P.center_grams(K[np.ix_(m, m)], K[np.ix_([i], m)])
            f = P._predict(Kc_m, Kc_e, Ym - mu, mu, a)
            err += ((Y[i] - f[0]) ** 2).sum()
        np.testing.assert_allclose(l, err, rtol=1e-6)


def test_fit_independent_of_E():
    X1S, X1E, X2S, X2E, y = _data(C=3)
    r1 = P.fit_predict(X1S @ X1S.T, X1E @ X1S.T, y, np.arange(3), X2S @ X2S.T, X2E @ X2S.T)
    X1E2, X2E2 = X1E * 3 + 1, X2E[::-1]
    r2 = P.fit_predict(X1S @ X1S.T, X1E2 @ X1S.T, y, np.arange(3), X2S @ X2S.T, X2E2 @ X2S.T)
    assert (r1.w, r1.alpha, r1.loo) == (r2.w, r2.alpha, r2.loo)


def test_tie_break_prefers_larger_w_then_alpha():
    loo = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]])
    i, j = P._select(loo, [0.0, 0.5, 1.0], [0.1, 10.0])
    assert (i, j) == (2, 1)


def test_n1_fixed():
    X1S, X1E, X2S, X2E, _ = _data(nS=3, C=3)
    y = np.arange(3)
    r = P.fit_predict(X1S @ X1S.T, X1E @ X1S.T, y, np.arange(3), X2S @ X2S.T, X2E @ X2S.T, n1=True)
    assert (r.w, r.alpha) == (0.5, 1.0)


def test_gram_gpu_matches_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no cuda")
    A = np.random.default_rng(0).normal(size=(50, 30)).astype(np.float32)
    np.testing.assert_allclose(P.gram(A, A[:7], "cuda"), P.gram(A, A[:7]), rtol=1e-10)
