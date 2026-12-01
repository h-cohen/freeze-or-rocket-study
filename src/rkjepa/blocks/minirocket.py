"""Conditioning set R (plan section 5.1): aeon MiniRocket(n_kernels=10000, random_state=0) fitted on F."""
from __future__ import annotations

import warnings

import numpy as np

N_JOBS = 16


def transform_batched(tr, X, batch=1000):
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(0, len(X), batch):
            out.append(np.asarray(tr.transform(np.ascontiguousarray(X[i:i + batch])), np.float32))
    return np.concatenate(out, 0)


def minirocket(Xz_all: np.ndarray, fit_rows: np.ndarray, n_kernels=10000, random_state=0) -> np.ndarray:
    from aeon.transformations.collection.convolution_based import MiniRocket

    tr = MiniRocket(n_kernels=n_kernels, random_state=random_state, n_jobs=N_JOBS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr.fit(np.ascontiguousarray(Xz_all[fit_rows], dtype=np.float32))
    return transform_batched(tr, np.asarray(Xz_all, np.float32))
