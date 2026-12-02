"""Mantis family wrappers (plan section 5.2): Mantis-8M, MantisPlus (class MantisV1), MantisV2 (class MantisV2).

Input: series z-normalised per channel, linearly interpolated to 512; the model applies its own
internal scaling. Embedding: default output of mantis' MantisTrainer.transform (final layer, CLS token),
each channel encoded separately and concatenated (the package's own multichannel rule).

Twin(seed): the same class built from the checkpoint's config.json under torch.manual_seed(seed),
with the package's default initialisation; the checkpoint state is never loaded.
"""
from __future__ import annotations

import json

import numpy as np

from .encoders_common import resize_linear, set_determinism

CHECKPOINTS = {
    "mantis": ("paris-noah/Mantis-8M", "MantisV1"),
    "mantis_plus": ("paris-noah/MantisPlus", "MantisV1"),
    "mantis_v2": ("paris-noah/MantisV2", "MantisV2"),
}


def _cls(name):
    from mantis import architecture

    return getattr(architecture, CHECKPOINTS[name][1])


def _token():
    try:
        from .._secrets import HF_TOKEN
        return HF_TOKEN
    except Exception:
        return None


def load(name: str, device: str = "cuda"):
    set_determinism()
    repo, _ = CHECKPOINTS[name]
    # mantis' from_pretrained is an instance method (README usage): it keeps the instance's default
    # output settings (final layer, CLS token) and loads the checkpoint state.
    net = _cls(name)(device=device).from_pretrained(repo, token=_token())
    return net.to(device).eval()


def config(name: str) -> dict:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(CHECKPOINTS[name][0], "config.json", token=_token())
    return json.loads(open(p).read())


def twin(name: str, seed: int, device: str = "cuda"):
    set_determinism(seed)
    import inspect

    cls = _cls(name)
    cfg = config(name)
    cfg["device"] = "cpu"
    # same filtering as huggingface_hub's PyTorchModelHubMixin.from_pretrained: config keys that the
    # class constructor does not accept are ignored (e.g. Mantis-8M 'debugging'), so the twin has
    # exactly the architecture that from_pretrained builds (shapes asserted in tests).
    sig = inspect.signature(cls.__init__).parameters
    cfg = {k: v for k, v in cfg.items() if k in sig}
    net = cls(**cfg)
    return net.to(device).eval()


def embed(net, Xz: np.ndarray, device: str = "cuda", batch: int = 256, length: int = 512) -> np.ndarray:
    """Xz: (n, C, T) z-normalised. Returns (n, C * hidden_dim) float32."""
    import torch

    out = []
    with torch.no_grad():
        for c in range(Xz.shape[1]):
            zs = []
            for i in range(0, len(Xz), batch):
                x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c:c + 1, :]), dtype=torch.float32,
                                    device=device)
                zs.append(net(resize_linear(x, length)).float().cpu().numpy())
            out.append(np.concatenate(zs, 0))
    return np.concatenate(out, 1).astype(np.float32)
