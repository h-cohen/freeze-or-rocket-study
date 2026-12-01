"""Synthetic generator (plan T6). Generator copied from decomp/src/decomp/synthetic.py (commit 1bdb429);
unspecified details as decomp D8: nuisance sinusoid frequency ~ U(0.01, 0.25) cycles/sample, random
phase; burst = 20 consecutive samples of N(0, a^2), a ~ U(2, 4), uniform position inside its half;
trend = slope * t with t from 0 to 1; class tone amplitude 1, in both halves."""
from __future__ import annotations

import numpy as np

from .units import Unit, draw_cap


def generate(n, T=512, n_classes=4, persistent=True, strength=1.0, rng=None):
    rng = rng or np.random.default_rng(0)
    y = rng.integers(0, n_classes, n)
    t = np.arange(T)
    X = np.zeros((n, T), np.float64)
    half = T // 2
    for i in range(n):
        f0 = 0.10 + 0.012 * y[i]
        tone = strength * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
        if not persistent:
            tone[half:] = 0
        x = tone.copy()
        for h in (0, 1):
            sl = slice(h * half, (h + 1) * half)
            th = t[sl]
            x[sl] += rng.uniform(0.5, 2) * np.sin(2 * np.pi * rng.uniform(0.01, 0.25) * th
                                                  + rng.uniform(0, 2 * np.pi))
            x[sl] += rng.normal(0, rng.uniform(0.5, 1.5), half)
            b0 = h * half + rng.integers(0, half - 20 + 1)
            x[b0:b0 + 20] += rng.normal(0, rng.uniform(2, 4), 20)
        x = x * rng.uniform(0.5, 2) + rng.uniform(-1, 1) * (t / (T - 1))
        X[i] = x
    return X[:, None, :].astype(np.float32), y.astype(np.int64)


def synthetic_unit(cfg_syn: dict) -> Unit:
    """F = 1,500 unlabelled + 400 labelled pool (labels only for the pool); E = 600 test."""
    rng = np.random.default_rng(cfg_syn["seed"])
    kw = dict(T=cfg_syn["T"], n_classes=cfg_syn["n_classes"], rng=rng)
    Xu, _ = generate(cfg_syn["n_unlabelled"], **kw)
    Xp, yp = generate(cfg_syn["n_pool"], **kw)
    Xe, ye = generate(cfg_syn["n_test"], **kw)
    XF = np.concatenate([Xu, Xp])
    yF = np.concatenate([np.full(len(Xu), -1), yp])
    return Unit("synthetic", 0, "A", XF, yF, Xe, ye, None, None, draw_cap(len(XF), 5000, 0),
                np.arange(cfg_syn["n_classes"]))
