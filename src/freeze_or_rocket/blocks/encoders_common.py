"""Shared input handling for the pretrained encoders (plan section 5.2). No labels ever enter."""
from __future__ import annotations

import numpy as np

TWIN_SEEDS = (0, 7, 42, 123, 2026)


def resize_linear(x, length: int = 512):
    """x: torch tensor (B, 1, T) -> (B, 1, length) by linear interpolation (align_corners=False)."""
    import torch.nn.functional as F

    if x.shape[-1] == length:
        return x
    return F.interpolate(x, size=length, mode="linear", align_corners=False)


def set_determinism(seed: int | None = None):
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
