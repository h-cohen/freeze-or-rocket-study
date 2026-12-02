"""TS2Vec in-domain reference encoder (plan section 5.3). Official code, vendored at commit
b0088e14a99706c05451316dc6db8d3da9351163 (third_party/ts2vec, MIT).

Defaults: output_dims 320, batch_size 8, lr 1e-3, the code's default iteration rule (200 iterations if
train_data.size <= 100000 else 600), native multichannel input, encode(..., encoding_window="full_series").
Trained on the unlabelled F cap rows (z-normalised), seeds 0, 1, 2. Twins: untrained TS2Vec built under
seeds 0, 7, 42, 123, 2026. Large-fit subset and Track B only.
"""
from __future__ import annotations

import random
import sys

import numpy as np

from ..common import ROOT
from .encoders_common import set_determinism

sys.path.insert(0, str(ROOT / "third_party" / "ts2vec"))


def _model(n_channels: int, seed: int, device: str):
    from ts2vec import TS2Vec

    random.seed(seed)
    set_determinism(seed)
    return TS2Vec(input_dims=n_channels, device=device, output_dims=320, batch_size=8, lr=1e-3)


def train_embed(Xz_all: np.ndarray, fit_rows: np.ndarray, seed: int, trained: bool = True,
                device: str = "cuda") -> tuple[np.ndarray, dict]:
    """Xz_all (n, C, T) z-normalised; returns (Z_all (n, 320), meta)."""
    X = np.ascontiguousarray(np.transpose(Xz_all, (0, 2, 1)), dtype=np.float32)  # (n, T, C)
    m = _model(X.shape[2], seed, device)
    meta = {"seed": seed, "trained": trained}
    if trained:
        Xf = X[fit_rows]
        meta["n_iters"] = 200 if Xf.size <= 100000 else 600
        loss = m.fit(Xf, verbose=False)
        meta["final_loss"] = float(loss[-1]) if len(loss) else None
    Z = m.encode(X, encoding_window="full_series", batch_size=256)
    return np.asarray(Z, np.float32), meta
