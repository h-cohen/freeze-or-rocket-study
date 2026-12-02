"""Quantities, bootstraps, permutation test and verdict rules (plan sections 6.7, 7)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- scores
def accuracy(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float((y == yhat).mean())


def macro_f1(y, yhat, classes=None, weights=None) -> float:
    """Macro-F1 over ``classes`` (default: classes present in y). Optional per-row weights."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    classes = np.unique(y) if classes is None else np.asarray(classes)
    f = []
    for c in classes:
        tp = w[(y == c) & (yhat == c)].sum()
        fp = w[(y != c) & (yhat == c)].sum()
        fn = w[(y == c) & (yhat != c)].sum()
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f))


def macro_f1_weighted_batch(y, yhat, classes, W) -> np.ndarray:
    """Macro-F1 for each row of row-weight matrix W (B, n). Vectorised over resamples."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    out = np.zeros(W.shape[0])
    for c in classes:
        tp = W @ ((y == c) & (yhat == c)).astype(float)
        fp = W @ ((y != c) & (yhat == c)).astype(float)
        fn = W @ ((y == c) & (yhat != c)).astype(float)
        d = 2 * tp + fp + fn
        out += np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)
    return out / len(classes)


# ---------------------------------------------------------------- intervals and tests (over datasets)
def bootstrap_means(x, n_boot=10000, seed=0) -> np.ndarray:
    x = np.asarray(x, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    return x[idx].mean(1)


def ci(samples, level=0.95):
    a = (1 - level) / 2
    return float(np.percentile(samples, 100 * a)), float(np.percentile(samples, 100 * (1 - a)))


def mean_ci(x, n_boot=10000, seed=0, levels=(0.95, 0.90)) -> dict:
    s = bootstrap_means(x, n_boot, seed)
    out = {"mean": float(np.mean(x)), "n": int(len(x))}
    for lv in levels:
        lo, hi = ci(s, lv)
        out[f"lo{int(lv * 100)}"], out[f"hi{int(lv * 100)}"] = lo, hi
    return out


def bca_ci(x, n_boot=10000, seed=20261111, level=0.95) -> tuple:
    """BCa bootstrap interval for the mean (A17.2): bias correction from the share of bootstrap
    means below the sample mean, acceleration from the jackknife."""
    from scipy.stats import norm

    x = np.asarray(x, np.float64)
    n = len(x)
    s = bootstrap_means(x, n_boot, seed)
    th = x.mean()
    prop = ((s < th).sum() + 0.5 * (s == th).sum()) / n_boot
    z0 = norm.ppf(np.clip(prop, 1e-12, 1 - 1e-12))
    jack = (x.sum() - x) / (n - 1)
    dj = jack.mean() - jack
    den = 6.0 * (dj ** 2).sum() ** 1.5
    acc = (dj ** 3).sum() / den if den > 0 else 0.0
    a = (1 - level) / 2
    out = []
    for q in (a, 1 - a):
        zq = norm.ppf(q)
        adj = norm.cdf(z0 + (z0 + zq) / (1 - acc * (z0 + zq)))
        out.append(float(np.percentile(s, 100 * adj)))
    return out[0], out[1]


def signflip_test(d, n_flips=100000, seed=0) -> float:
    """Paired sign-flip permutation test of mean(d) = 0, two-sided, Monte Carlo with +1 correction."""
    d = np.asarray(d, np.float64)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    cnt, done, chunk = 0, 0, 10000
    while done < n_flips:
        k = min(chunk, n_flips - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        cnt += int((np.abs((s * d).mean(1)) >= obs - 1e-12).sum())
        done += k
    return float((cnt + 1) / (n_flips + 1))


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- verdicts (section 7.2)
def verdict(g_alone_ci95: tuple, g_cond_mean: float, g_cond_ci90: tuple, p_holm: float,
            positive_control: bool, margin: float = 1.0, alpha: float = 0.05) -> str:
    """Values in accuracy points. Checked in the plan's order."""
    lo, hi = g_alone_ci95
    if lo <= 0 <= hi:
        return "no pretraining gain to explain"
    if p_holm < alpha and g_cond_mean > 0 and g_cond_mean >= margin:
        return "adds beyond MiniRocket"
    if -margin < g_cond_ci90[0] and g_cond_ci90[1] < margin and positive_control:
        return "does not add"
    return "inconclusive"


# ---------------------------------------------------------------- Track B subject-clustered bootstrap
def subject_weights(groups, n_boot=2000, seed=0):
    """Multinomial subject resampling weights per row: (n_boot, n_rows)."""
    g = np.asarray(groups)
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(seed)
    Wg = rng.multinomial(len(ug), np.full(len(ug), 1.0 / len(ug)), size=n_boot).astype(float)
    return Wg[:, inv]
