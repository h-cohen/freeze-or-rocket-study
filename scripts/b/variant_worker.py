"""EXPLORATORY program B (DEVIATIONS X11+): encoder variants for B4 (twin controls) and B5 (intermediate layer).

Runs inside the family's own environment (mantis: .venv, moment: .venv-moment, chronos: .venv-chronos) and
reuses the existing wrappers unchanged for building, input rule and embedding:
  src/audit/blocks/mantis.py, src/audit/blocks/moment_worker.py, src/audit/blocks/chronos_worker.py.

Variants (block name <family>__<variant>):
  perm<s>      B4a: pretrained model; every parameter tensor's entries shuffled by one random permutation
               (torch.Generator seeded with s, tensors in named_parameters order). Buffers unchanged.
  rescale<s>   B4b: the default twin (twin<s>, the package's own init under seed s); every parameter tensor
               standardised and set to the mean and std of the matching pretrained tensor. If the twin tensor
               is constant (std 0, e.g. LayerNorm init) or has one entry, standard-normal values from a
               Generator seeded with s are standardised instead. Buffers of the twin unchanged.
  L<k>pre      B5: pretrained, output of transformer block k (0-based), fixed in DEVIATIONS X13 before scoring.
  L<k>twin<s>  B5: the default twin<s>, same block k, same pooling.
Pooling for L<k>: Mantis: the package's return_transf_layer=k with output_token='combined' (README recipe).
MOMENT: masked mean over observed patches of block k's hidden states (as the package's embed()).
Chronos: mean over the T context-token positions of block k's hidden states (EOS excluded, as the worker).

Usage: <env python> variant_worker.py --family F --variant V --jobs jobs.json [--batch 64]
jobs.json: list of [input_series_npy, output_npy]. Existing outputs are skipped.
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CKPT = {"moment": "AutonLab/MOMENT-1-large",
        "chronos": ("amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a")}


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def transform_params(pre, twin, kind, seed):
    """Modify ``pre`` in place (perm) or ``twin`` in place (rescale); returns the modified module."""
    import torch

    g = torch.Generator().manual_seed(seed)
    if kind == "perm":
        with torch.no_grad():
            for _, p in pre.named_parameters():
                flat = p.data.detach().flatten().cpu()
                idx = torch.randperm(flat.numel(), generator=g)
                p.data.copy_(flat[idx].view_as(p).to(p.device, p.dtype))
        return pre
    P = dict(pre.named_parameters())
    n_fallback = 0
    with torch.no_grad():
        for name, q in twin.named_parameters():
            ref = P[name].detach().float().cpu()
            t = q.detach().float().cpu().flatten()
            if t.numel() < 2 or float(t.std()) == 0.0:
                t = torch.randn(t.numel(), generator=g)
                n_fallback += 1
            z = (t - t.mean()) / t.std() if t.numel() > 1 else t * 0
            mu = ref.mean()
            sd = ref.std() if ref.numel() > 1 else torch.tensor(0.0)
            q.data.copy_((z * sd + mu).view_as(q).to(q.device, q.dtype))
    print(f"rescale: {n_fallback} constant/scalar twin tensors replaced by seeded normals", flush=True)
    return twin


def build_mantis(fam, variant, device):
    sys.path.insert(0, str(ROOT / "src"))
    from freeze_or_rocket.blocks import mantis as MB

    m = re.fullmatch(r"L(\d+)(pre|twin(\d+))", variant)
    if m:
        k = int(m.group(1))
        cls = MB._cls(fam)
        if m.group(2) == "pre":
            MB.set_determinism()
            net = cls(device=device, return_transf_layer=k, output_token="combined").from_pretrained(
                MB.CHECKPOINTS[fam][0], token=MB._token())
        else:
            import inspect
            MB.set_determinism(int(m.group(3)))
            cfg = MB.config(fam)
            cfg.update(device="cpu", return_transf_layer=k, output_token="combined")
            sig = inspect.signature(cls.__init__).parameters
            net = cls(**{a: v for a, v in cfg.items() if a in sig})
        assert net.return_transf_layer == k and net.output_token == "combined"
        return net.to(device).eval()
    kind, s = re.fullmatch(r"(perm|rescale)(\d+)", variant).groups()
    s = int(s)
    pre = MB.load(fam, device)
    twin = MB.twin(fam, s, device) if kind == "rescale" else None
    return transform_params(pre, twin, kind, s).eval()


def run(family, variant, jobs, batch, device="cuda"):
    import torch

    jobs = [j for j in jobs if not os.path.exists(j[1])]
    if not jobs:
        return
    hook = {}
    if family in ("mantis", "mantis_plus", "mantis_v2"):
        sys.path.insert(0, str(ROOT / "src"))
        from freeze_or_rocket.blocks import mantis as MB
        net = build_mantis(family, variant, device)
        emb = lambda X: MB.embed(net, X, device)  # noqa: E731
    elif family == "moment":
        W = _mod(ROOT / "src/audit/blocks/moment_worker.py", "moment_worker")
        tok = os.environ.get("HF_TOKEN")
        m = re.fullmatch(r"L(\d+)(pre|twin\d+)", variant)
        if m:
            k, base = int(m.group(1)), m.group(2)
            mod = W.build(CKPT["moment"], base, device, tok)
            mod.encoder.block[k].register_forward_hook(lambda _m, _i, o: hook.__setitem__("h", o[0]))
        else:
            kind, s = re.fullmatch(r"(perm|rescale)(\d+)", variant).groups()
            pre = W.build(CKPT["moment"], "pre", device, tok)
            twin = W.build(CKPT["moment"], f"twin{s}", device, tok) if kind == "rescale" else None
            mod = transform_params(pre, twin, kind, int(s)).eval()

        def emb(X):
            if not m:
                return W.embed(mod, X, device, batch)
            from momentfm.utils.masking import Masking
            out = []
            with torch.no_grad():
                for c in range(X.shape[1]):
                    zs = []
                    for i in range(0, len(X), batch):
                        x = torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c:c + 1]), dtype=torch.float32,
                                            device=device)
                        x, mask = W.prepare(x)
                        mod(x_enc=x, input_mask=mask)
                        h = hook["h"].float()                                   # (B, n_patches, d)
                        pm = Masking.convert_seq_to_patch_view(mask, mod.patch_len).float()[..., None]
                        zs.append(((h * pm).sum(1) / pm.sum(1)).cpu().numpy())
                    out.append(np.concatenate(zs, 0))
            return np.concatenate(out, 1).astype(np.float32)
    elif family == "chronos":
        W = _mod(ROOT / "src/audit/blocks/chronos_worker.py", "chronos_worker")
        tok = os.environ.get("HF_TOKEN")
        ck, rev = CKPT["chronos"]
        m = re.fullmatch(r"L(\d+)(pre|twin\d+)", variant)
        if m:
            k, base = int(m.group(1)), m.group(2)
            p = W.build(ck, base, device, tok, rev)
            p.model.model.encoder.block[k].register_forward_hook(lambda _m, _i, o: hook.__setitem__("h", o[0]))

            def emb(X):
                import torch.nn.functional as F
                out = []
                for c in range(X.shape[1]):
                    zs = []
                    for i in range(0, len(X), batch):
                        x = torch.as_tensor(np.ascontiguousarray(X[i:i + batch, c]), dtype=torch.float32)
                        if x.shape[-1] > W.L:
                            x = F.interpolate(x[:, None], size=W.L, mode="linear", align_corners=False)[:, 0]
                        T = x.shape[-1]
                        e, _ = p.embed(x)
                        h = hook["h"]
                        assert h.shape[1] == e.shape[1]
                        zs.append(h[:, :T].float().mean(1).cpu().numpy())
                    out.append(np.concatenate(zs, 0))
                return np.concatenate(out, 1).astype(np.float32)
        else:
            kind, s = re.fullmatch(r"(perm|rescale)(\d+)", variant).groups()
            p = W.build(ck, "pre", device, tok, rev)
            if kind == "rescale":
                t = W.build(ck, f"twin{s}", device, tok, rev)
                transform_params(p.model, t.model, kind, int(s))
                p = t
            else:
                transform_params(p.model, None, kind, int(s))
            p.model.eval()
            emb = lambda X: W.embed(p, X, batch)  # noqa: E731
    else:
        raise ValueError(family)
    for inp, outp in jobs:
        try:
            Z = emb(np.load(inp))
            tmp = outp + f".{os.getpid()}.tmp.npy"
            np.save(tmp, np.asarray(Z, np.float32))
            os.replace(tmp, outp)
            print("done", outp, Z.shape, flush=True)
        except Exception as e:
            print("FAILED", inp, repr(e), flush=True, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    run(a.family, a.variant, json.load(open(a.jobs)), a.batch)


if __name__ == "__main__":
    main()
