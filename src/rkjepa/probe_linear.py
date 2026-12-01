"""Linear probe with learned block weight (plan section 6.4).

Kernel ridge regression on linear Gram matrices of prepared blocks, K_w = w K1 + (1 - w) K2, fitted to
one-hot targets centred on the support set, with an unpenalised intercept (equivalently: features
centred on the support set). (w, alpha) chosen by closed-form leave-one-out squared error on the
support set; ties go to the larger w, then the larger alpha. For n = 1 (one label per class) w = 0.5
and alpha = 1 are fixed.

With w and alpha fixed, predictions equal sklearn RidgeClassifier(alpha, fit_intercept=True) on
[sqrt(w) X1, sqrt(1 - w) X2] (tests/test_probe_linear.py).

All Gram inputs are raw (uncentred) linear Grams; centring is done here from them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

W_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
# EXPLORATORY (DEVIATIONS X6, B3): finer grid near w = 1, opt-in via probe tag "linear_fine" only
W_GRID_FINE = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 1.0)
ALPHA_GRID = tuple(np.logspace(-3, 3, 10).tolist())
TIE_RTOL = 1e-9


def gram(A: np.ndarray, B: np.ndarray, device: str | None = None, chunk: int = 4096,
         max_bytes: float = 2e9) -> np.ndarray:
    """Linear Gram A @ B.T in float64 (GPU if ``device`` is a CUDA device), returned as numpy float64."""
    if device is None or device == "cpu":
        return np.asarray(A, np.float64) @ np.asarray(B, np.float64).T
    import torch

    out = np.empty((A.shape[0], B.shape[0]), np.float64)
    # Feature chunks keep the float64 copy of B on the GPU under ~2 GB (A16: WISDM mr_hydra,
    # 22.6k x 50k features); partial products are summed in float64. One chunk when B is small.
    fstep = max(1, int(max_bytes // (8 * max(1, B.shape[0]))))
    for j in range(0, B.shape[1], fstep):
        Bt = torch.as_tensor(np.asarray(B[:, j:j + fstep]), device=device).to(torch.float64)
        for i in range(0, A.shape[0], chunk):
            a = torch.as_tensor(np.asarray(A[i:i + chunk, j:j + fstep]), device=device).to(torch.float64)
            blk = (a @ Bt.T).cpu().numpy()
            if j == 0:
                out[i:i + chunk] = blk
            else:
                out[i:i + chunk] += blk
            del a
        del Bt
    return out


def center_grams(K_SS: np.ndarray, K_ES: np.ndarray):
    """Centre on the support set: returns (Kc_SS, Kc_ES)."""
    cm = K_SS.mean(0)                     # mean over support rows, per support column
    tot = cm.mean()
    Kc_SS = K_SS - K_SS.mean(1, keepdims=True) - cm[None, :] + tot
    Kc_ES = K_ES - K_ES.mean(1, keepdims=True) - cm[None, :] + tot
    return Kc_SS, Kc_ES


def _onehot(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return (np.asarray(y)[:, None] == np.asarray(classes)[None, :]).astype(np.float64)


def _eigh(K: np.ndarray, device: str | None):
    K = 0.5 * (K + K.T)
    # GPU float64 eigh needs ~30 n^2 bytes; above ~12k rows it exceeds the 11 GB GPUs -> CPU LAPACK
    if device is not None and device != "cpu" and 1500 < K.shape[0] <= 12000:
        import torch

        t = torch.as_tensor(K, device=device, dtype=torch.float64)
        lam, U = torch.linalg.eigh(t)
        return lam.cpu().numpy(), U.cpu().numpy()
    return np.linalg.eigh(K)


def loo_errors(Kc: np.ndarray, Yc: np.ndarray, alphas, device=None, eig=None) -> np.ndarray:
    """Closed-form LOO sum of squared errors for each alpha (kernel ridge with intercept).

    Smoother S = 11'/n + Kc (Kc + a I)^-1; LOO residual_i = (Y_i - (S Y)_i) / (1 - S_ii).
    """
    n = Kc.shape[0]
    lam, U = eig if eig is not None else _eigh(Kc, device)
    lam = np.clip(lam, 0.0, None)
    UtY = U.T @ Yc
    U2 = U * U
    out = np.empty(len(alphas))
    for j, a in enumerate(alphas):
        g = lam / (lam + a)
        resid = Yc - U @ (g[:, None] * UtY)                # Y - S Y  (mean part cancels on centred Y)
        one_minus = U2 @ (a / (lam + a)) - 1.0 / n         # 1 - S_ii
        one_minus = np.maximum(one_minus, 1e-15)
        out[j] = float(((resid / one_minus[:, None]) ** 2).sum())
    return out


def _predict(Kc_SS, Kc_ES, Yc, ymean, alpha, eig=None):
    lam, U = eig if eig is not None else np.linalg.eigh(0.5 * (Kc_SS + Kc_SS.T))
    lam = np.clip(lam, 0.0, None)
    coef = U @ ((U.T @ Yc) / (lam + alpha)[:, None])
    return Kc_ES @ coef + ymean


@dataclass
class ProbeResult:
    pred: np.ndarray        # predicted class labels for E rows
    w: float
    alpha: float
    loo: float              # LOO error at the chosen point (nan for fixed n = 1)


def _select(loo: np.ndarray, ws, alphas, rtol=TIE_RTOL):
    m = np.nanmin(loo)
    cand = np.argwhere(loo <= m + rtol * abs(m) + 1e-300)
    # largest w, then largest alpha
    best = max(cand.tolist(), key=lambda ij: (ws[ij[0]], alphas[ij[1]]))
    return best[0], best[1]


def fit_predict(K1_SS, K1_ES, y_S, classes, K2_SS=None, K2_ES=None, *, w_grid=W_GRID,
                alpha_grid=ALPHA_GRID, fixed_w=None, fixed_alpha=None, n1=False, device=None,
                rtol=TIE_RTOL) -> ProbeResult:
    """Fit on the support set and predict E.

    Single block: pass only K1 (w is reported as 1.0). Two blocks: K = w K1 + (1 - w) K2.
    n1=True: one label per class -> w = 0.5 (two blocks) and alpha = 1, no LOO.
    fixed_w: w fixed (sensitivity SE2 or the equivalence test), alpha still chosen by LOO unless
    fixed_alpha is given.
    """
    classes = np.asarray(classes)
    Y = _onehot(y_S, classes)
    ymean = Y.mean(0, keepdims=True)
    Yc = Y - ymean
    K1c_SS, K1c_ES = center_grams(K1_SS, K1_ES)
    two = K2_SS is not None
    if two:
        K2c_SS, K2c_ES = center_grams(K2_SS, K2_ES)

    def combo(w):
        if not two:
            return K1c_SS, K1c_ES
        return w * K1c_SS + (1 - w) * K2c_SS, w * K1c_ES + (1 - w) * K2c_ES

    if n1:
        w = 0.5 if two else 1.0
        a = 1.0
        KS, KE = combo(w)
        f = _predict(KS, KE, Yc, ymean, a)
        return ProbeResult(classes[f.argmax(1)], w, a, float("nan"))

    ws = [fixed_w] if fixed_w is not None else (list(w_grid) if two else [1.0])
    alphas = [fixed_alpha] if fixed_alpha is not None else list(alpha_grid)
    loo = np.full((len(ws), len(alphas)), np.nan)
    eigs = {}
    for i, w in enumerate(ws):
        KS, _ = combo(w)
        e = _eigh(KS, device)
        loo[i] = loo_errors(KS, Yc, alphas, device, eig=e)
        bi, _ = _select(loo[: i + 1], ws[: i + 1], alphas, rtol)
        eigs = {bi: eigs[bi]} if bi in eigs else {}     # keep only the current best (RAM); same result
        if bi == i:
            eigs = {i: e}
    i, j = _select(loo, ws, alphas, rtol)
    KS, KE = combo(ws[i])
    f = _predict(KS, KE, Yc, ymean, alphas[j], eig=eigs[i])
    return ProbeResult(classes[f.argmax(1)], float(ws[i]), float(alphas[j]), float(loo[i, j]))
