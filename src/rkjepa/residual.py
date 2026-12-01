"""Low-rank ROCKET residual (plan section 6.8; secondary; large-fit subset and Track B only).

For an embedding Z standardised on F: PCA of R (first 256 components, rank p uses the leading p;
decomp D17) and ridge to Z, (p, alpha) chosen by 5-fold cross-validated R^2 on F (folds by subject in
Track B), no labels. Residuals on F are cross-fitted over those folds; residuals on E (and on F rows
outside the fitting cap) use the map fitted on all F cap rows.
R^2 = 1 - sum ||Z - Zhat||^2 / sum ||Z - mean_train(Z)||^2 pooled over held-out folds and columns.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .prepare import n_pcs

P_GRID = (16, 64, 256)
ALPHA_GRID = (1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)


def cv_folds(n_rows: int, groups=None, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per row: random (Track A) or by subject, subjects shuffled then round robin (Track B)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        f = np.arange(n_rows) % k
        return f[rng.permutation(n_rows)]
    ug = np.unique(groups)
    perm = rng.permutation(ug)
    fid = {g: i % k for i, g in enumerate(perm)}
    return np.array([fid[g] for g in groups])


def _pca(R_rows, p_max, seed=0):
    k = min(n_pcs(p_max, len(R_rows)), R_rows.shape[1])
    return PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(R_rows)


def _ridge_paths(A, Y, alphas):
    """Ridge with intercept for several alphas via SVD of centred A. Returns list of (coef, a_mean, y_mean)."""
    am, ym = A.mean(0), Y.mean(0)
    U, s, Vt = np.linalg.svd(A - am, full_matrices=False)
    UtY = U.T @ (Y - ym)
    return [(Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY), am, ym) for a in alphas]


def prepare_R(R_all, cap_rows, groups_cap=None, p_grid=P_GRID, k=5, seed=0):
    """R-side objects of the residual map (folds, per-fold PCA scores, all-cap PCA scores). They depend
    only on R and the folds, so they are computed once per unit and reused for every embedding."""
    R = np.asarray(R_all, np.float32)
    folds = cv_folds(len(cap_rows), groups_cap, k, seed)
    fold_fits = []
    for f in range(k):
        tr, te = cap_rows[folds != f], cap_rows[folds == f]
        pca = _pca(R[tr], max(p_grid), seed)
        fold_fits.append((tr, te, pca.transform(R[tr]), pca.transform(R[te])))
    pca = _pca(R[cap_rows], max(p_grid), seed)
    return dict(fold_fits=fold_fits, S_all=pca.transform(R), cap_rows=cap_rows, k=k)


def fit_residual(R_all, Z_all, cap_rows, groups_cap=None, p_grid=P_GRID, alphas=ALPHA_GRID, k=5, seed=0,
                 prep=None):
    """Returns (Zperp_all, info). R_all/Z_all rows = F then E; cap_rows index F rows used for fitting.

    Z is standardised on the cap rows first. ``prep`` = prepare_R(...) output (computed if None).
    """
    Z = np.asarray(Z_all, np.float64)
    mu, sd = Z[cap_rows].mean(0), Z[cap_rows].std(0)
    keep = sd >= 1e-8
    Z = ((Z - mu) / np.where(keep, sd, 1))[:, keep]
    if prep is None:
        prep = prepare_R(R_all, cap_rows, groups_cap, p_grid, k, seed)
    fold_fits = prep["fold_fits"]
    sse = np.zeros((len(p_grid), len(alphas)))
    sst = 0.0
    for tr, te, Str, Ste in fold_fits:
        sst += ((Z[te] - Z[tr].mean(0)) ** 2).sum()
        for i, p in enumerate(p_grid):
            pp = min(p, Str.shape[1])
            for j, (W, am, ym) in enumerate(_ridge_paths(Str[:, :pp], Z[tr], alphas)):
                sse[i, j] += ((Z[te] - ((Ste[:, :pp] - am) @ W + ym)) ** 2).sum()
    r2 = 1 - sse / sst
    i, j = np.unravel_index(np.argmax(r2), r2.shape)
    p, a = p_grid[i], alphas[j]
    Zp = np.empty_like(Z)
    # map on all cap rows for E and non-cap F rows
    S_all = prep["S_all"]
    pp = min(p, S_all.shape[1])
    W, am, ym = _ridge_paths(S_all[cap_rows, :pp], Z[cap_rows], [a])[0]
    Zp[:] = Z - ((S_all[:, :pp] - am) @ W + ym)
    # cross-fitted residuals on F cap rows
    for tr, te, Str, Ste in fold_fits:
        pf = min(p, Str.shape[1])
        W, am, ym = _ridge_paths(Str[:, :pf], Z[tr], [a])[0]
        Zp[te] = Z[te] - ((Ste[:, :pf] - am) @ W + ym)
    return Zp.astype(np.float32), {"p": int(p), "alpha": float(a), "cv_r2": float(r2[i, j]),
                                   "r2_grid": r2.tolist()}
