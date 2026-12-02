"""Chronos worker, run with the Chronos environment (.venv-chronos; chronos-forecasting 2.3.2,
transformers 5.23). Self-contained: numpy, torch, chronos.

Usage: python chronos_worker.py --checkpoint amazon/chronos-t5-<size> --variant pre|twin<seed>
                                --jobs jobs.json [--batch 64]
jobs.json: list of [input_npy, output_npy]; input (n, C, T) float32 z-normalised series.
Existing outputs are skipped (resumable).

Input rule (same as the other encoders where the plan is silent; DEVIATIONS A13): each channel
separately; T > 512 -> linear interpolation to 512 (Chronos' context length); T <= 512 -> unchanged
(Chronos takes variable-length context natively); Chronos' own mean scaling and tokenisation applied.
Embedding: ChronosPipeline.embed encoder output, mean over the T context-token positions (EOS excluded).
Twin(seed): the same T5 encoder-decoder built from the checkpoint's config with
AutoModelForSeq2SeqLM.from_config under torch.manual_seed(seed); no checkpoint state loaded.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

L = 512


def build(checkpoint, variant, device, token=None, revision=None):
    from chronos import ChronosPipeline
    from chronos.chronos import ChronosConfig, ChronosModel
    from transformers import AutoConfig, AutoModelForSeq2SeqLM

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if variant == "pre":
        p = ChronosPipeline.from_pretrained(checkpoint, device_map=device, dtype=torch.float32, token=token,
                                           revision=revision)
    else:
        seed = int(variant.replace("twin", ""))
        cfg = AutoConfig.from_pretrained(checkpoint, token=token, revision=revision)
        torch.manual_seed(seed)
        np.random.seed(seed)
        inner = AutoModelForSeq2SeqLM.from_config(cfg)
        ccfg = ChronosConfig(**cfg.chronos_config)
        p = ChronosPipeline(tokenizer=ccfg.create_tokenizer(), model=ChronosModel(config=ccfg, model=inner))
        p.model.to(device)
    p.model.eval()
    return p


def embed(p, X, batch):
    out = []
    for c in range(X.shape[1]):
        zs = []
        for i in range(0, len(X), batch):
            x = torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c]), dtype=torch.float32)
            if x.shape[-1] > L:
                x = F.interpolate(x[:, None], size=L, mode="linear", align_corners=False)[:, 0]
            T = x.shape[-1]
            e, _ = p.embed(x)                        # (B, T + 1, d), EOS last
            zs.append(e[:, :T].float().mean(1).numpy())
        out.append(np.concatenate(zs, 0))
    return np.concatenate(out, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    jobs = [j for j in json.load(open(a.jobs)) if not os.path.exists(j[1])]
    if not jobs:
        return
    p = build(a.checkpoint, a.variant, a.device, a.token, a.revision)
    for inp, outp in jobs:
        try:
            Z = embed(p, np.load(inp), a.batch)
            tmp = outp + ".tmp.npy"
            np.save(tmp, Z)
            os.replace(tmp, outp)
            print("done", outp, Z.shape, flush=True)
        except Exception as e:  # log, continue
            print("FAILED", inp, repr(e), flush=True, file=sys.stderr)


if __name__ == "__main__":
    main()
