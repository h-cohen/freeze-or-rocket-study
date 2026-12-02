"""One-off timing (not from the main run), steering 2026-11-19 item 8.

1,000 StarLightCurves series (UCR, T=1024, cached z-normalised series of fold 0), linearly resampled to
T=96 and T=1024 and z-normalised again. Blocks and settings as in the main run (scripts/02_embed.py):
- MiniRocket (10,000 kernels, random_state=0) and Hydra (aeon default, random_state=0) on CPU, n_jobs=16,
  BLAS threads 8; fitted on all 1,000 series, then transform. A warm-up call on 50 series first
  (numba compile), reported as "load".
- Mantis-8M, Mantis+, MantisV2 pretrained, GPU (CUDA_VISIBLE_DEVICES set by the caller), batch 256,
  model input resized to 512 inside mantis.embed. Load (from_pretrained, local HF cache) timed separately;
  forward timed with torch.cuda.synchronize(); one warm-up batch before timing.
Output: results/logs/timing_oneoff_mantis_rocket.json
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
N = 1000


def resample(X, T):
    n, c, t0 = X.shape
    xs = np.linspace(0, t0 - 1, T)
    Y = np.stack([np.interp(xs, np.arange(t0), X[i, 0]) for i in range(n)])[:, None, :]
    Y = (Y - Y.mean(-1, keepdims=True)) / (Y.std(-1, keepdims=True) + 1e-8)
    return Y.astype(np.float32)


def main():
    which = sys.argv[1]  # cpu | gpu
    X0 = np.asarray(np.load(ROOT / "data/emb/StarLightCurves__f0/series.npy", mmap_mode="r")[:N])
    data = {T: resample(X0, T) for T in (96, 1024)}
    out = []
    if which == "cpu":
        from freeze_or_rocket.blocks.minirocket import minirocket
        from freeze_or_rocket.blocks.reference import hydra
        for name, fn in (("MiniRocket", minirocket), ("Hydra", hydra)):
            for T, X in data.items():
                t0 = time.time(); fn(X[:50], np.arange(50)); warm = time.time() - t0
                t0 = time.time(); Z = fn(X, np.arange(N)); dt = time.time() - t0
                out.append(dict(block=name, device="cpu", T=T, n_series=N, load_s=warm, run_s=dt,
                                ms_per_series=1000 * dt / N, dim=int(Z.shape[1])))
                print(out[-1], flush=True)
    else:
        import torch
        from freeze_or_rocket.blocks import mantis
        for fam in mantis.CHECKPOINTS:
            torch.cuda.synchronize(); t0 = time.time()
            net = mantis.load(fam, "cuda")
            torch.cuda.synchronize(); load = time.time() - t0
            for T, X in data.items():
                mantis.embed(net, X[:256], "cuda")
                torch.cuda.synchronize(); t0 = time.time()
                Z = mantis.embed(net, X, "cuda")
                torch.cuda.synchronize(); dt = time.time() - t0
                out.append(dict(block=fam, device="cuda", T=T, n_series=N, load_s=load, run_s=dt,
                                ms_per_series=1000 * dt / N, dim=int(Z.shape[1])))
                print(out[-1], flush=True)
            del net; torch.cuda.empty_cache()
    p = ROOT / "results/logs/timing_oneoff_mantis_rocket.json"
    prev = json.loads(p.read_text()) if p.exists() else []
    prev = [r for r in prev if r["device"] != ("cpu" if which == "cpu" else "cuda")]
    p.write_text(json.dumps(prev + out, indent=1))


if __name__ == "__main__":
    main()
