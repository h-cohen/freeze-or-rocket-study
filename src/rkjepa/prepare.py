"""Normalisation, block preparation and the PCA rule (plan section 6.2).

Every statistic "of F" is computed on the unit's cap rows (section 6.1 fitting caps; DEVIATIONS A6).
When F is under the cap this is all of F.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

SERIES_STD_FLOOR = 1e-6
COL_STD_FLOOR = 1e-8
NUMERIC_GUARD_REL = 1e-10


def znorm(X: np.ndarray, floor: float = SERIES_STD_FLOOR) -> np.ndarray:
    """Per series and channel z-normalisation over the full length; std < floor -> divide by 1."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True)
    sd = np.where(sd < floor, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def n_pcs(p: int, n_fit: int) -> int:
    """PCA rule: min(p, n_fit - 1)."""
    return int(max(1, min(p, n_fit - 1)))


@dataclass
class BlockPrep:
    """Column standardisation on F, constant-column drop, division by sqrt(width)."""
    mean: np.ndarray
    std: np.ndarray
    keep: np.ndarray

    @property
    def width(self) -> int:
        return int(self.keep.sum())

    @classmethod
    def fit(cls, Z_fit: np.ndarray, floor: float = COL_STD_FLOOR) -> "BlockPrep":
        Z = np.asarray(Z_fit, np.float64)
        m, s = Z.mean(0), Z.std(0)
        keep = s >= floor
        return cls(m, np.where(keep, s, 1.0), keep)

    @classmethod
    def fit_guarded(cls, Z_fit: np.ndarray, rel_floor: float = NUMERIC_GUARD_REL,
                    floor: float = COL_STD_FLOOR) -> tuple["BlockPrep", int]:
        """fit() plus the Phase 0 numerical guard (spec phase0_2026-11-25c, addendum 3 section 8):
        drop components whose fit-set variance is below ``rel_floor`` times the largest variance.
        Returns (prep, number dropped by the relative guard only). The absolute floor is unchanged, so
        this is never more permissive than fit().
        """
        Z = np.asarray(Z_fit, np.float64)
        m, s = Z.mean(0), Z.std(0)
        v = s ** 2
        keep_abs = s >= floor
        vmax = float(v.max()) if v.size else 0.0
        keep_rel = v >= rel_floor * vmax if vmax > 0.0 else np.zeros_like(keep_abs)
        keep = keep_abs & keep_rel
        dropped = int((keep_abs & ~keep_rel).sum())
        return cls(m, np.where(keep, s, 1.0), keep), dropped

    def transform(self, Z: np.ndarray, dtype=np.float32) -> np.ndarray:
        Z = np.asarray(Z, np.float64)
        out = ((Z - self.mean) / self.std)[:, self.keep] / np.sqrt(max(self.width, 1))
        return out.astype(dtype)


def prepare_block(Z_all: np.ndarray, fit_rows: np.ndarray, dtype=np.float32):
    """Fit BlockPrep on Z_all[fit_rows]; return (prepared Z_all, BlockPrep)."""
    bp = BlockPrep.fit(Z_all[fit_rows])
    return bp.transform(Z_all, dtype), bp


def pca_reduce(Z_all: np.ndarray, fit_rows: np.ndarray, p: int, random_state: int = 0) -> np.ndarray:
    """PCA to min(p, n_fit - 1) components fitted on Z_all[fit_rows]; returns scores for all rows."""
    k = n_pcs(p, len(fit_rows))
    Z = np.asarray(Z_all, np.float32)
    k = min(k, Z.shape[1])
    pca = PCA(n_components=k, svd_solver="randomized" if k < min(Z.shape) // 2 else "full",
              random_state=random_state)
    pca.fit(Z[fit_rows])
    return pca.transform(Z).astype(np.float32)
