"""One-off GPU timing (not from the main run): MOMENT-1-large and Chronos-T5-large, pretrained + twin0,
on 5 UCR datasets of different sizes. Uses the existing worker paths (blocks/moment_worker.py,
blocks/chronos_worker.py: build + embed, batch 64 as in 02_embed). Model build (load) is timed separately;
the forward pass is timed with torch.cuda.synchronize() before and after. Nothing is cached.
Run inside the model env:  <env>/bin/python scripts/22_timing_moment_chronos.py {moment|chronos}
Output: results/logs/timing_oneoff_<model>.json
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UNITS = ("GunPoint", "Yoga", "Wafer", "StarLightCurves", "ElectricDevices")
CK = {"moment": ("moment_worker", "AutonLab/MOMENT-1-large", None),
      "chronos": ("chronos_worker", "amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a")}


def main():
    model = sys.argv[1]
    mod, ck, rev = CK[model]
    spec = importlib.util.spec_from_file_location(mod, ROOT / "src" / "freeze_or_rocket" / "blocks" / f"{mod}.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    import os
    tok = os.environ.get("HF_TOKEN")
    out = []
    for var in ("pre", "twin0"):
        torch.cuda.synchronize(); t0 = time.time()
        m = W.build(ck, var, "cuda", tok) if model == "moment" else W.build(ck, var, "cuda", tok, rev)
        torch.cuda.synchronize(); load = time.time() - t0
        for u in UNITS:
            X = np.load(ROOT / "data" / "emb" / f"{u}__f0" / "series.npy")
            torch.cuda.synchronize(); t0 = time.time()
            Z = W.embed(m, X, "cuda", 64) if model == "moment" else W.embed(m, X, 64)
            torch.cuda.synchronize(); dt = time.time() - t0
            out.append(dict(model=model, variant=var, unit=u, n_series=int(X.shape[0] * X.shape[1]), T=int(X.shape[2]),
                            load_s=load, forward_s=dt, ms_per_series=1000 * dt / (X.shape[0] * X.shape[1])))
            print(out[-1], flush=True)
        del m; torch.cuda.empty_cache()
    (ROOT / "results" / "logs" / f"timing_oneoff_{model}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
