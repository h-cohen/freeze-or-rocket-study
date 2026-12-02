"""MOMENT worker, run with the MOMENT environment (.venv-moment). Self-contained: numpy, torch, momentfm.

Usage: python moment_worker.py --checkpoint AutonLab/MOMENT-1-large --variant pre|twin<seed>
                               --jobs jobs.json [--device cuda] [--batch 64]
                               [--cells --depths 5 11 17 23]
jobs.json: list of [input_npy, output_npy]; input (n, C, T) float32 z-normalised series.
Existing outputs are skipped (resumable). Default: output_npy is the default embedding (n, C*d).
--cells: output_npy is an .npz of per-block readouts, "L<depth>_mean" -> (n, C*d), the mask-weighted
mean over observed patches of block <depth>'s output (P2 readout grid; pre-final-norm by design).

Input rule (plan section 5.2): T < 512 -> left-pad with zeros and pass input_mask (0 on padding);
T > 512 -> linear interpolation to 512; embedding = output of the `embedding` task (mean over patches
with the mask). Each channel is encoded separately and concatenated.
Twin(seed): MOMENTPipeline built from the checkpoint's config.json under torch.manual_seed(seed)
(default initialisation of the package, T5 initialisation for the backbone); no state loaded.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

L = 512


def build(checkpoint, variant, device, token=None):
    from momentfm import MOMENTPipeline

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if variant == "pre":
        m = MOMENTPipeline.from_pretrained(checkpoint, model_kwargs={"task_name": "embedding"}, token=token)
    else:
        seed = int(variant.replace("twin", ""))
        from huggingface_hub import hf_hub_download

        cfg = json.load(open(hf_hub_download(checkpoint, "config.json", token=token)))
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = MOMENTPipeline(cfg, model_kwargs={"task_name": "embedding"})
    m.init()
    return m.to(device).float().eval()


def prepare(x):
    """x (B, 1, T) tensor -> (x512, mask (B, 512))."""
    B, _, T = x.shape
    if T > L:
        x = F.interpolate(x, size=L, mode="linear", align_corners=False)
        mask = torch.ones(B, L, device=x.device)
    elif T < L:
        pad = L - T
        x = F.pad(x, (pad, 0), value=0.0)
        mask = torch.cat([torch.zeros(B, pad, device=x.device), torch.ones(B, T, device=x.device)], 1)
    else:
        mask = torch.ones(B, L, device=x.device)
    return x, mask


def embed(m, X, device, batch):
    out = []
    with torch.no_grad():
        for c in range(X.shape[1]):
            zs = []
            for i in range(0, len(X), batch):
                x = torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c:c + 1]), dtype=torch.float32,
                                    device=device)
                x, mask = prepare(x)
                zs.append(m(x_enc=x, input_mask=mask).embeddings.float().cpu().numpy())
            out.append(np.concatenate(zs, 0))
    return np.concatenate(out, 1).astype(np.float32)


def embed_cells(m, X, device, batch, depths):
    """Per-block readouts (P2 cells): 'L<k>_mean' -> (n, C*d), k a 0-based encoder block index.

    Readout = the package's default embedding pooling (mask-weighted mean over observed patches)
    applied to block k's output, i.e. before the final norm. Channels are encoded separately and
    concatenated.
    """
    from momentfm.utils.masking import Masking

    blocks = m.encoder.block
    n_blocks = len(blocks)
    assert depths and all(0 <= k < n_blocks for k in depths), (depths, n_blocks)
    hooked = {}

    def hook_for(k):
        def h(_mod, _inp, out):
            hooked[k] = out[0]
        return h

    handles = [blocks[k].register_forward_hook(hook_for(k)) for k in depths]
    parts = {k: [] for k in depths}
    try:
        with torch.no_grad():
            for c in range(X.shape[1]):
                zs = {k: [] for k in depths}
                for i in range(0, len(X), batch):
                    x = torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c:c + 1]),
                                        dtype=torch.float32, device=device)
                    x, mask = prepare(x)
                    hooked.clear()
                    m(x_enc=x, input_mask=mask)
                    pm = Masking.convert_seq_to_patch_view(mask, m.patch_len)   # (B, n_patches)
                    denom = pm.sum(1).clamp(min=1.0)[:, None]
                    for k in depths:
                        h = hooked[k]
                        assert h.shape[0] == x.shape[0] and h.shape[1] == pm.shape[1], \
                            (k, h.shape, pm.shape)
                        zs[k].append(((h.float() * pm[:, :, None]).sum(1) / denom).cpu().numpy())
                for k in depths:
                    parts[k].append(np.concatenate(zs[k], 0))
    finally:
        for hd in handles:
            hd.remove()
    out = {}
    for k in depths:
        Z = np.concatenate(parts[k], 1).astype(np.float32)
        assert Z.shape[0] == len(X) and np.isfinite(Z).all(), (k, Z.shape, len(X))
        out[f"L{k}_mean"] = Z
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cells", action="store_true",
                    help="write per-block readouts to an .npz (needs --depths)")
    ap.add_argument("--depths", type=int, nargs="+", default=None,
                    help="0-based encoder block indices for --cells")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    a = ap.parse_args()
    if a.cells:
        assert a.depths, "--cells needs --depths"
    jobs = [j for j in json.load(open(a.jobs)) if not os.path.exists(j[1])]
    if not jobs:
        return
    m = build(a.checkpoint, a.variant, a.device, a.token)
    for inp, outp in jobs:
        try:
            X = np.load(inp)
            assert X.ndim == 3 and np.isfinite(X).all(), (inp, X.shape)
            if a.cells:
                cells = embed_cells(m, X, a.device, a.batch, a.depths)
                tmp = outp + ".tmp.npz"
                np.savez(tmp, **cells)
                os.replace(tmp, outp)
                print("done", outp, {k: v.shape for k, v in cells.items()}, flush=True)
            else:
                Z = embed(m, X, a.device, a.batch)
                tmp = outp + ".tmp.npy"
                np.save(tmp, Z)
                os.replace(tmp, outp)
                print("done", outp, Z.shape, flush=True)
        except Exception as e:  # log, continue
            print("FAILED", inp, repr(e), flush=True, file=sys.stderr)


if __name__ == "__main__":
    main()
