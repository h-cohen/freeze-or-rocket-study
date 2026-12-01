"""Per-(unit, block, seed) feature cache: data/emb/<unit_key>/<block>.npy, rows = F then E (raw block
output before preparation), plus a JSON sidecar with the manifest."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..common import ROOT, manifest

EMB = ROOT / "data" / "emb"


def path(unit_key: str, block: str) -> Path:
    return EMB / unit_key / f"{block}.npy"


def save(unit_key: str, block: str, Z: np.ndarray, meta: dict | None = None, dtype=np.float32):
    p = path(unit_key, block)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, np.asarray(Z, dtype=dtype))
    os.replace(tmp, p)
    p.with_suffix(".json").write_text(json.dumps(manifest(dict(meta or {}, shape=list(np.shape(Z)))), indent=1))


FROZEN = ("moment", "moment_small", "mantis", "mantis_plus", "mantis_v2", "chronos", "chronos2", "timesfm", "toto")


def _lazy_source(unit_key: str, block: str):
    """A3 datasets (DEVIATIONS X9): a frozen encoder block of unit "<ds>__f<i>" is the row slice of
    "<ds>__all" (no per-fold copy on disk). Returns (dataset, fold) or None."""
    from ..units import LAZY_DATASETS

    ds, _, f = unit_key.rpartition("__f")
    if ds in LAZY_DATASETS and f.isdigit() and block.split("__")[0] in FROZEN and exists(f"{ds}__all", block):
        return ds, int(f)
    return None


def exists(unit_key: str, block: str) -> bool:
    return path(unit_key, block).exists()


def load(unit_key: str, block: str, mmap: bool = False) -> np.ndarray:
    p = path(unit_key, block)
    if not p.exists():
        src = _lazy_source(unit_key, block)
        if src is not None:
            from ..units import fold_rows
            return np.asarray(np.load(path(f"{src[0]}__all", block), mmap_mode="r")[fold_rows(*src)])
    return np.load(p, mmap_mode="r" if mmap else None)
