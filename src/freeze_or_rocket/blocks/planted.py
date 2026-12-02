"""Planted-signal blocks (plan section 5.5 as replaced by user AMENDMENT 1, 2026-11-13).

For strength gamma in {0, 2, 4, 8}:  block = gamma * M[y] + eps
y = the series' true class (class index); M: (n_classes, 128), entries N(0, 1) divided by sqrt(128)
(row norm about 1); eps: (n, 128) independent N(0, 1). One generator rng = default_rng(seed=0), drawn
in the order M then eps, so M and eps are the same for every gamma. gamma = 0 is the pure-noise block
(the twin). No labels are corrupted.

Rows without a usable label (y = -1: unlabelled synthetic pool rows, Track B windows outside the fold's
probe classes) get M-term 0 (eps only); such rows never enter a support set or the evaluation, they
only contribute to the F statistics of the preparation step (DEVIATIONS A10).
"""
from __future__ import annotations

import numpy as np


def planted(y_all: np.ndarray, n_classes: int, gamma: float, dim: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0, 1.0, (n_classes, dim)) / np.sqrt(dim)
    eps = rng.normal(0.0, 1.0, (len(y_all), dim))
    y = np.asarray(y_all)
    sig = np.zeros((len(y), dim))
    ok = y >= 0
    sig[ok] = M[y[ok]]
    return (gamma * sig + eps).astype(np.float32)
