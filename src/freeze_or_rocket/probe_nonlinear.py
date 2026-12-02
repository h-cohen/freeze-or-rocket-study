"""Nonlinear probe (plan section 6.5).

Inputs: R reduced to its first 256 PCs (fitted on F cap rows), the other block to its first 64; both
then standardised per column on F. Arms: R alone (256), X alone (64), R+X (320, concatenated).
Backend: TabPFN (tabpfn==10.0.0, default model TabPFN-3.5, random_state=0) fitted on the support set;
fallback RBF SVM (gamma="scale", C in {0.1, 1, 10} by 3-fold stratified CV on the support set).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .prepare import BlockPrep, pca_reduce

_TABPFN = {}


def reduce_std(Z_all, fit_rows, p):
    S = pca_reduce(Z_all, fit_rows, p)
    bp = BlockPrep.fit(S[fit_rows])
    out = ((S - bp.mean) / bp.std)[:, bp.keep]          # standardised, no width scaling
    return out.astype(np.float32)


def _env():
    try:
        from ._secrets import HF_TOKEN, TABPFN_TOKEN
        os.environ.setdefault("HF_TOKEN", HF_TOKEN)
        os.environ.setdefault("TABPFN_TOKEN", TABPFN_TOKEN)
    except Exception:
        pass
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(Path.home() / ".cache" / "tabpfn"))


def tabpfn_fit_predict(XS, yS, XE, device="cuda", random_state=0):
    _env()
    from tabpfn import TabPFNClassifier

    clf = TabPFNClassifier(device=device, random_state=random_state)
    clf.fit(XS, yS)
    return _predict_batched(clf, XE, device)


def _predict_batched(clf, XE, device, batch=512):
    """Predict in test-row batches (TabPFN test rows attend only to the support set, so the result does
    not depend on batching; tests/test_protocol.py checks this). Halves the batch on CUDA OOM: the
    11 GB GPUs ran out of memory on test sets of 362-2,850 rows (results/logs/audit_failures.log)."""
    import torch

    while True:
        try:
            out = [clf.predict(XE[i:i + batch]) for i in range(0, len(XE), batch)]
            return np.concatenate(out)
        except Exception as e:
            if "out of memory" not in repr(e).lower() or batch <= 16:
                raise
            batch //= 2
            if device == "cuda":
                torch.cuda.empty_cache()


def svm_fit_predict(XS, yS, XE, C_grid=(0.1, 1.0, 10.0), folds=3, seed=0):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel="rbf", gamma="scale"), {"C": list(C_grid)}, cv=cv)
    gs.fit(XS, yS)
    return gs.predict(XE), float(gs.best_params_["C"])


def fit_predict(XS, yS, XE, backend="tabpfn", device="cuda"):
    if backend == "tabpfn":
        return tabpfn_fit_predict(XS, yS, XE, device), {}
    pred, C = svm_fit_predict(XS, yS, XE)
    return pred, {"C": C}
