"""Pilot-only run check for candidate new encoders (preregistration addendum). No probe, no score.

For each model: embed the pretrained checkpoint and one random twin (seed 0) on 2 pilot units, print
the embedding shape, seconds per 1000 series, and check that pretrained != twin. Nothing is cached;
nothing is written under results/audit. Log: results/logs/new_enc_pilot.log.

Usage (orchestrator, run with .venv):
  PYTHONPATH=src .venv/bin/python scripts/18_new_encoders_pilot.py --gpu 5 [--models chronos2,timesfm,utica,toto]
Each model runs in its own environment (envs/<name>) as a worker:
  envs/<name>/bin/python scripts/18_new_encoders_pilot.py --worker <model> --series a.npy,b.npy

Input rule (same as the existing encoders, DEVIATIONS A13): every channel embedded separately and the
per-channel vectors concatenated; inputs are the cached z-normalised series (data/emb/<unit>/series.npy).
  chronos2 / timesfm / toto: T > 512 -> linear interpolation to 512; T <= 512 unchanged; left padding
      to the patch size is masked by the model's own mask. Embedding: mean of the final encoder
      (or decoder-stack) states over the context patch tokens (special / future tokens excluded).
  utica: linear interpolation to 512 (the mantis input length); default MantisV1 output (final layer,
      CLS token), as for Mantis-8M / Mantis+ / MantisV2.
Twin(seed): same architecture built from config / constructor defaults under torch.manual_seed(seed)
with the package's default initialisation; no checkpoint state loaded.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = 512
SEED = 0

MODELS = {  # name: (env, repo, revision)
    "chronos2": ("chronos2", "amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
    "timesfm": ("timesfm", "google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
    "utica": ("utica", "fegounna/Utica", "3cff4f954191b5bf9839b7a41117e2b24e7693ab"),
    "toto": ("toto", "Datadog/Toto-Open-Base-1.0", "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5"),
}
PILOT_UNITS = ("Yoga", "uci_har")   # one long univariate UCR unit (T=426), one 6-channel wearable unit


# ----------------------------------------------------------------------------------------- worker
def _seed(seed):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resize(x, length=L, always=False):
    import torch.nn.functional as F

    if always or x.shape[-1] > length:
        if x.shape[-1] != length:
            x = F.interpolate(x[:, None], size=length, mode="linear", align_corners=False)[:, 0]
    return x


def _leftpad(x, p):
    """(B, T) -> (B, T'), mask (True = observed); T' a multiple of p."""
    import torch

    pad = (-x.shape[-1]) % p
    m = torch.ones_like(x, dtype=torch.bool)
    if pad:
        x = torch.cat([x.new_zeros(x.shape[0], pad), x], -1)
        m = torch.cat([m.new_zeros(m.shape[0], pad), m], -1)
    return x, m


class Chronos2:
    def __init__(self, variant, repo, rev, device):
        import torch
        from chronos import Chronos2Pipeline
        from chronos.chronos2 import Chronos2Model
        from transformers import AutoConfig

        if variant == "pre":
            self.p = Chronos2Pipeline.from_pretrained(repo, revision=rev, device_map=device, dtype=torch.float32)
        else:
            cfg = AutoConfig.from_pretrained(repo, revision=rev)
            _seed(int(variant[4:]))
            self.p = Chronos2Pipeline(model=Chronos2Model(cfg).to(device))
        self.p.model.eval()
        self.ps = self.p.model.chronos_config.input_patch_size

    def __call__(self, x):  # x (B, T) cpu float32
        x = _resize(x)
        n_patch = -(-x.shape[-1] // self.ps)
        e, _ = self.p.embed(x[:, None, :], batch_size=len(x))   # list of (1, n_patch + 2, d): patches, REG, future
        return np.stack([ei[0, :n_patch].float().mean(0).numpy() for ei in e])


class TimesFM:
    def __init__(self, variant, repo, rev, device):
        from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch, TimesFM_2p5_200M_torch_module

        if variant == "pre":
            self.m = TimesFM_2p5_200M_torch.from_pretrained(repo, revision=rev, torch_compile=False).model
        else:
            _seed(int(variant[4:]))
            self.m = TimesFM_2p5_200M_torch_module()
        self.m.to(device).eval()
        self.dev = device

    def __call__(self, x):
        import torch
        from timesfm.torch import util

        m = self.m
        x, obs = _leftpad(_resize(x), m.p)
        x, pad = x.to(self.dev), (~obs).to(self.dev)
        B, T = x.shape
        P = T // m.p
        px, pm = x.reshape(B, P, m.p), pad.reshape(B, P, m.p)
        n = mu = sg = torch.zeros(B, device=self.dev)
        mus, sgs = [], []
        for i in range(P):   # the package's own running per-patch normalisation (as in decode())
            (n, mu, sg), _ = util.update_running_stats(n, mu, sg, px[:, i], pm[:, i])
            mus.append(mu); sgs.append(sg)
        xin = util.revin(px, torch.stack(mus, 1), torch.stack(sgs, 1), reverse=False)
        xin = torch.where(pm, 0.0, xin)
        (_, h, _, _), _ = m(xin, pm)                          # h (B, P, 1280) final stacked-transformer states
        keep = (~pm.all(-1)).float()[..., None]               # drop fully padded patches
        return ((h * keep).sum(1) / keep.sum(1)).float().cpu().numpy()


class Utica:
    def __init__(self, variant, repo, rev, device):
        from mantis.architecture import MantisV1

        if variant == "pre":
            _seed(0)
            self.m = MantisV1(device=device).from_pretrained(repo, revision=rev)
        else:
            _seed(int(variant[4:]))
            self.m = MantisV1(device="cpu")   # repo has no config.json: weights load into MantisV1 defaults
        self.m.to(device).eval()
        self.dev = device

    def __call__(self, x):
        return self.m(_resize(x, always=True)[:, None].to(self.dev)).float().cpu().numpy()


class Toto:
    def __init__(self, variant, repo, rev, device):
        import json as _j

        from huggingface_hub import hf_hub_download
        from toto.model.toto import Toto as _T

        if variant == "pre":
            net = _T.from_pretrained(repo, revision=rev, use_memory_efficient_attention=False, strict=True)
        else:
            cfg = _j.load(open(hf_hub_download(repo, "config.json", revision=rev)))
            cfg["use_memory_efficient_attention"] = False
            _seed(int(variant[4:]))
            net = _T(**cfg)
        self.b = net.model.to(device).eval()
        self.dev = device
        self._h = None
        self.b.transformer.register_forward_hook(lambda mod, i, o: setattr(self, "_h", o))

    def __call__(self, x):
        import torch

        x, obs = _leftpad(_resize(x), self.b.patch_embed.stride)
        x, obs = x[:, None].to(self.dev), obs[:, None].to(self.dev)
        self.b(x, obs, torch.zeros_like(x))
        h = self._h[:, 0]                                      # (B, P, d) final transformer states
        P = h.shape[1]
        keep = obs[:, 0].reshape(len(x), P, -1).any(-1).float()[..., None]
        return ((h * keep).sum(1) / keep.sum(1)).float().cpu().numpy()


WRAP = {"chronos2": Chronos2, "timesfm": TimesFM, "utica": Utica, "toto": Toto}
BATCH = {"chronos2": 256, "timesfm": 256, "utica": 256, "toto": 128}


def embed(f, X, batch):
    import torch

    out = []
    with torch.no_grad():
        for c in range(X.shape[1]):
            out.append(np.concatenate([f(torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c]),
                                                          dtype=torch.float32))
                                       for i in range(0, len(X), batch)], 0))
    return np.concatenate(out, 1).astype(np.float32)


def worker(model, series):
    import torch

    _, repo, rev = MODELS[model]
    dev = "cuda"
    res = {}
    for var in ("pre", f"twin{SEED}"):
        t0 = time.time()
        f = WRAP[model](var, repo, rev, dev)
        n_par = sum(p.numel() for p in (getattr(f, "m", None) or getattr(f, "b", None) or f.p.model).parameters())
        print(f"[{model}] {var} built in {time.time() - t0:.1f}s, params={n_par / 1e6:.2f}M", flush=True)
        for s in series:
            X = np.load(s)
            embed(f, X[:8], BATCH[model])   # warm-up
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            Z = embed(f, X, BATCH[model])
            torch.cuda.synchronize()
            dt = time.time() - t0
            unit = Path(s).parent.name
            res[(var, unit)] = Z
            print(f"[{model}] {var} {unit} in={X.shape} out={Z.shape} finite={np.isfinite(Z).all()} "
                  f"{dt:.1f}s = {1000 * dt / len(X):.2f}s/1000 samples = {1000 * dt / (len(X) * X.shape[1]):.2f}"
                  f"s/1000 channel-series, peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
                  flush=True)
        del f; torch.cuda.empty_cache()
    for s in series:
        unit = Path(s).parent.name
        a, b = res[("pre", unit)], res[(f"twin{SEED}", unit)]
        same = a.shape == b.shape and np.allclose(a, b)
        print(f"[{model}] {unit} pre!=twin: {not same} (mean|pre-twin|={np.abs(a - b).mean():.4g}, "
              f"std pre={a.std():.4g}, std twin={b.std():.4g})", flush=True)
        if same:
            raise SystemExit(f"{model}: pretrained and twin embeddings are identical")


# ----------------------------------------------------------------------------------- orchestrator
def pilot_series():
    spec = importlib.util.spec_from_file_location("embed02", ROOT / "scripts" / "02_embed.py")
    e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
    keys = [k for k in e.unit_keys("pilot") if k[0] in PILOT_UNITS]
    paths = []
    for k in e.embed_targets(keys):
        paths.append(str(e.ds_series(k[0]) if k[1] == "all" else e.series_path(e.get_unit(*k))))
        if not Path(paths[-1]).exists():
            e.Xz_of(e.get_unit(*k))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--series")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--models", default="chronos2,timesfm,utica,toto")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.series.split(","))

    from freeze_or_rocket._secrets import HF_TOKEN
    from freeze_or_rocket.common import gpu_visible

    log = ROOT / "results" / "logs" / "new_enc_pilot.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    series = pilot_series()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_visible(a.gpu), HF_TOKEN=HF_TOKEN, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with open(log, "a") as fh:
        fh.write(f"\n==== {time.strftime('%F %T')} gpu={a.gpu} series={series}\n")
        for m in a.models.split(","):
            py = ROOT / "envs" / MODELS[m][0] / "bin" / "python"
            fh.write(f"---- {m} {MODELS[m][1]}@{MODELS[m][2]} python={py}\n"); fh.flush()
            r = subprocess.run([str(py), __file__, "--worker", m, "--series", ",".join(series)], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            sys.stdout.write(r.stdout); fh.write(r.stdout)
            fh.write(f"---- {m} exit {r.returncode}\n"); fh.flush()


if __name__ == "__main__":
    main()
