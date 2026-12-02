"""Reference blocks (plan section 5.4): Hydra, Catch22, QUANT, MR-Hydra (MultiRocket + Hydra).

aeon 1.6.0, default settings, fitted on F (cap rows). random_state=0 where the default is None
(Hydra, MultiRocket) so blocks are reproducible (DEVIATIONS A7). Catch22 is given float64 input
(its numba kernel rejects float32); NaN outputs are imputed with the F-column mean before preparation
(A7), and the count is returned in the metadata.
"""
from __future__ import annotations

import warnings

import numpy as np

from .minirocket import N_JOBS, transform_batched


def _fit_tr(tr, Xz_all, fit_rows, dtype=np.float32):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr.fit(np.ascontiguousarray(Xz_all[fit_rows], dtype=dtype))
    return transform_batched(tr, np.asarray(Xz_all, dtype))


def hydra(Xz_all, fit_rows):
    from aeon.transformations.collection.convolution_based import HydraTransformer

    return _fit_tr(HydraTransformer(random_state=0, n_jobs=N_JOBS), Xz_all, fit_rows)


def multirocket(Xz_all, fit_rows):
    from aeon.transformations.collection.convolution_based import MultiRocket

    return _fit_tr(MultiRocket(random_state=0, n_jobs=N_JOBS), Xz_all, fit_rows)


def catch22(Xz_all, fit_rows):
    from aeon.transformations.collection.feature_based import Catch22

    return _fit_tr(Catch22(n_jobs=N_JOBS), Xz_all, fit_rows, dtype=np.float64)


def quant(Xz_all, fit_rows):
    from aeon.transformations.collection.interval_based import QUANTTransformer

    return _fit_tr(QUANTTransformer(), Xz_all, fit_rows)


def impute_nan(Z: np.ndarray, fit_rows: np.ndarray):
    """Replace NaN/inf by the F-column mean (0 if the whole F column is NaN). Returns (Z, n_replaced)."""
    Z = np.asarray(Z, np.float32)
    bad = ~np.isfinite(Z)
    n = int(bad.sum())
    if n:
        ZF = np.where(bad[fit_rows], np.nan, Z[fit_rows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nan_to_num(np.nanmean(ZF, 0), nan=0.0)
        Z = np.where(bad, m[None, :], Z)
    return Z, n


REFERENCE = {"hydra": hydra, "catch22": catch22, "quant": quant}
