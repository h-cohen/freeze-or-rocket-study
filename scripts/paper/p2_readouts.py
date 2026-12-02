"""P2 (spec phase0_2026-11-25c, DEVIATIONS X24): symmetric readout search on UCR (GPU embedding).

For each of the five primary encoders and each variant (default output "pre" + twins 0, 7, 42, 123,
2026), embed at the 4 depths closest to 25/50/75/100% of depth x 2 poolings:
  mean  - mean over the non-CLS tokens/patches (MOMENT: masked mean over observed patches);
  own   - the encoder's own summary: the CLS token (Mantis family; the last token for MantisV2, which
          packs it last) and the package's default pooled output for MOMENT and Chronos-T5. MOMENT's
          default pooled output is the masked mean over observed patches and Chronos-T5's is the mean
          over the T context-token positions (`chronos_worker.py`), so for both families own = mean:
          the cell is scored once and reported with `coincides` set, i.e. 4 distinct cells of 8 (X24;
          PI ruling 2026-11-25c for Chronos).
The committed default embeddings (data/emb/<family>__<variant>.npy) are also scored as an extra
"default" row next to the grid, because for MOMENT and Chronos the 100%-depth cell is a pre-final-norm
block output while the default output is post-final-norm.

B5 cache reuse (steering / PI ruling): where a P2 cell coincides with a committed B5 block it is read
from the cache instead of re-embedded:
  mantis__L2*, mantis_plus__L1*, mantis_v2__L2*  output_token='combined' = [CLS, mean] per channel,
                                                so both poolings at that layer come from its halves;
  moment__L11*                                  masked mean at block 11 (both poolings);
  chronos__L11*                                 mean over the T context tokens at block 11 (both
                                                poolings: Chronos's own pooling is that same mean).
Reuse is on by default; --no-reuse-b5 recomputes every cell.

Scoring: B(cell) = mean over the 10 draws of acc(R + cell) - acc(R) at n = 5, block weight fixed at the
P3 frozen weight for that family and variant (pre vs twin). Phase 0 numerical guard on every prepared
block (X24 addendum ruling 4: components whose fit-set variance is below 1e-10 x the largest are
dropped; the count is logged per cell and per default row). Choice per encoder: the cell with the
highest mean B(E_pre); ties go to the lower layer, then to "mean".

Stages and environments (as the repo's embedding workers):
  --stage embed    GPU; run in the family's environment: mantis* -> .venv, chronos -> .venv-chronos;
                   moment -> the main .venv: this stage only loads the unit series and hands the
                   arrays to the repo's MOMENT worker
                   (.venv-moment/bin/python src/audit/blocks/moment_worker.py --cells --depths ...,
                   the same interface scripts/02_embed.py uses for the committed MOMENT blocks)
  --stage score    CPU (.venv); reads scratch, writes results/phase0/p2/p2_cells_<family>.csv
  --stage collect  CPU (.venv); writes p2_grid.csv and p2_choice.csv
  --stage all      driver: embed + score per family in the right environments, then collect

Stop rules: X24 P2 scoring cap 0.3 CPU-h (checked before each dataset) and the steering's Phase 0
envelope of 40 GPU-h for the embed stage. No embedding cache is written: per-dataset scratch only,
deleted after its scores unless --keep-scratch.

Usage
  .venv/bin/python scripts/paper/p2_readouts.py --dry-run
  .venv/bin/python scripts/paper/p2_readouts.py --repro-check
  .venv/bin/python scripts/paper/p2_readouts.py --stage all --gpu-uuid GPU-... [--limit N]
  .venv/bin/python scripts/paper/p2_readouts.py --stage embed --family chronos --gpu-uuid GPU-...
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import phase0_common as C  # noqa: E402  (stdlib only at import time)

C.set_thread_env(C.threads_from_argv())  # must precede numpy

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

ITEM = "p2"
POOLINGS = ("mean", "own")
DISABLE_REUSE = False
# families whose own pooling IS the package default pooled output and equals "mean" (PI ruling for
# Chronos-T5; MOMENT as in X24): one array, reported once per distinct value with this marker.
COINCIDES = {"moment": "own=mean (package default = masked mean over patches)",
             "chronos": "own=mean (package default = mean over the T context tokens)"}
# layer counts (asserted against the built model in the embed stage; used by the CPU stages)
N_LAYERS = {"mantis": 6, "mantis_plus": 6, "mantis_v2": 6, "moment": 24, "chronos": 24}
# B5 reuse: family -> (layer, source kind, poolings covered by that block). Only used when the layer is
# one of the family's 4 depth layers (asserted in cells_of()).
B5_REUSE = {
    "mantis": (2, "combined", ("mean", "own")),
    "mantis_plus": (1, "combined", ("mean", "own")),
    "mantis_v2": (2, "combined", ("mean", "own")),
    "moment": (11, "masked_mean", ("mean", "own")),
    "chronos": (11, "mean", ("mean", "own")),
}
ENV_PYTHON = {"mantis": ROOT / ".venv" / "bin" / "python",
              "mantis_plus": ROOT / ".venv" / "bin" / "python",
              "mantis_v2": ROOT / ".venv" / "bin" / "python",
              "moment": ROOT / ".venv-moment" / "bin" / "python",
              "chronos": ROOT / ".venv-chronos" / "bin" / "python"}
MOMENT_CKPT = "AutonLab/MOMENT-1-large"
# scratch dir for the arrays handed to the MOMENT worker (set from --scratch in main; never results/)
WORK_TMP = Path("/tmp/freeze_or_rocket/phase0_p2/worker")


def embed_python(family: str) -> str:
    """Interpreter of a family's embed stage. MOMENT's model runs in .venv-moment through
    moment_worker.py and this stage only loads data and hands the arrays over, so it runs here."""
    return sys.executable if family == "moment" else str(ENV_PYTHON[family])


# ---------------------------------------------------------------------------------- cell bookkeeping
def cells_of(family: str) -> list[tuple[int, str]]:
    """(layer, pooling) grid cells for one family, depth order then pooling order."""
    return [(k, p) for k in C.depth_layers(N_LAYERS[family]) for p in POOLINGS]


def cell_key(family: str, layer: int, pooling: str) -> str:
    """Scratch key of a cell; where own = mean (MOMENT, Chronos-T5) the two poolings share one array."""
    if family in COINCIDES:
        return f"L{layer}_mean"
    return f"L{layer}_{pooling}"


def reused_cells(family: str) -> dict[tuple[int, str], str]:
    """Cells read from a committed B5 block: (layer, pooling) -> source kind."""
    if DISABLE_REUSE:
        return {}
    hit = B5_REUSE.get(family)
    if not hit:
        return {}
    layer, kind, pools = hit
    if layer not in C.depth_layers(N_LAYERS[family]):
        return {}
    assert kind in ("combined", "masked_mean", "mean"), kind
    return {(layer, p): kind for p in pools}


def cells_to_embed(family: str) -> list[tuple[int, str]]:
    reuse = reused_cells(family)
    out = [c for c in cells_of(family) if c not in reuse]
    assert out, family
    return out


def variant_block(family: str, variant: str) -> str:
    return f"{family}__{variant}"


def variant_seed(variant: str) -> int:
    return -1 if variant == "pre" else int(variant[4:])


# ---------------------------------------------------------------------------------- embed per family
def embed_family(family: str, variant: str, Xz: np.ndarray, device: str, batch: int,
                 need: set[tuple[int, str]] | None = None) -> dict[str, np.ndarray]:
    """Cells needed for scoring (reused ones skipped): dict key -> (n_rows, width) float32."""
    need = set(cells_to_embed(family)) if need is None else need
    depths = C.depth_layers(N_LAYERS[family])
    if family in ("mantis", "mantis_plus", "mantis_v2"):
        return _embed_mantis(family, variant, Xz, device, batch, depths, need)
    if family == "moment":
        return _embed_moment(variant, Xz, device, batch, depths, need)
    if family == "chronos":
        return _embed_chronos(variant, Xz, device, batch, depths, need)
    raise ValueError(family)


def _embed_mantis(family, variant, Xz, device, batch, depths, need):
    import torch

    from freeze_or_rocket.blocks import mantis as MB

    net = MB.load(family, device) if variant == "pre" else MB.twin(family, variant_seed(variant),
                                                                   device)
    net.output_token = "combined"          # affects only the final pooling, not the blocks
    layers = net.transf_unit.transformer.layers
    n = len(layers)
    assert n == N_LAYERS[family], (family, n, N_LAYERS[family])
    cls_last = family == "mantis_v2"       # version2 packs the CLS token last
    last = depths[-1]
    assert last == n - 1, (family, depths, n)
    hooked: dict[int, object] = {}

    def hook_for(k):
        def h(_m, inp):
            hooked[k] = inp[0]
        return h

    # the input of block k+1 is the output of block k. MantisV1 blocks are a ModuleList (PreNorm
    # attn, PreNorm ff) that Transformer.forward calls member by member, so the hook goes on its first
    # member; MantisV2 blocks are TransformerLayer modules called whole. The last block's output is not
    # received by any module, so it comes from the model's own combined output.
    def block_input(k):
        nxt = layers[k + 1]
        return nxt[0] if isinstance(nxt, torch.nn.ModuleList) else nxt

    handles = [block_input(k).register_forward_pre_hook(hook_for(k)) for k in depths[:-1]]
    parts = {k: {p: [] for p in POOLINGS if (k, p) in need} for k in depths}
    try:
        with torch.no_grad():
            for c in range(Xz.shape[1]):
                for i in range(0, len(Xz), batch):
                    x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c:c + 1]),
                                        dtype=torch.float32, device=device)
                    hooked.clear()
                    fin = net(MB.resize_linear(x, 512)).float().cpu().numpy()
                    assert fin.ndim == 2 and C.np_isfinite(fin), fin.shape
                    half = fin.shape[1] // 2
                    for k in depths:
                        if not parts[k]:
                            continue
                        if k == last:
                            cls, mean = fin[:, :half], fin[:, half:]
                        else:
                            h = hooked[k]
                            if h.ndim == 4:      # MantisV2 carries a leading singleton dim
                                h = h[:, 0]
                            assert h.shape[0] == fin.shape[0] and h.shape[1] >= 2, (k, h.shape)
                            if cls_last:
                                cls = h[:, -1].float().cpu().numpy()
                                mean = h[:, :-1].float().mean(1).cpu().numpy()
                            else:
                                cls = h[:, 0].float().cpu().numpy()
                                mean = h[:, 1:].float().mean(1).cpu().numpy()
                        for p, arr in (("own", cls), ("mean", mean)):
                            if p in parts[k]:
                                parts[k][p].append(np.asarray(arr))
    finally:
        for hd in handles:
            hd.remove()
    out = {}
    for k in depths:
        for p, chunks in parts[k].items():
            Z = np.concatenate(chunks, 0).astype(np.float32)
            assert Z.shape[0] == len(Xz) and C.np_isfinite(Z), (k, p, Z.shape, len(Xz))
            out[f"L{k}_{p}"] = Z
    assert set(out) == {f"L{k}_{p}" for (k, p) in need}, (sorted(out), sorted(need))
    return out


def _embed_moment(variant, Xz, device, batch, depths, need):
    """Cells for one MOMENT variant: the repo's MOMENT worker (.venv-moment) does the model work.

    The arrays are loaded here (main env) and handed over as an (n, C, T) float32 .npy through a
    jobs.json, exactly as scripts/02_embed.py does for the committed MOMENT blocks; the worker's
    --cells mode writes "L<k>_mean" (mask-weighted mean over observed patches of block k's output).
    """
    import shutil
    import tempfile

    from freeze_or_rocket._secrets import HF_TOKEN

    assert Xz.ndim == 3 and C.np_isfinite(Xz), Xz.shape
    want = sorted({k for (k, _) in need})
    assert want and min(want) >= 0 and max(want) < N_LAYERS["moment"], want
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f"{variant}_", dir=str(WORK_TMP)))
    try:
        inp, outp, jf = d / "series.npy", d / "cells.npz", d / "jobs.json"
        np.save(inp, np.ascontiguousarray(Xz, dtype=np.float32))
        jf.write_text(json.dumps([[str(inp), str(outp)]]))
        cmd = [str(ENV_PYTHON["moment"]),
               str(ROOT / "src" / "audit" / "blocks" / "moment_worker.py"),
               "--checkpoint", MOMENT_CKPT, "--variant", variant, "--cells",
               "--depths", *[str(k) for k in want], "--jobs", str(jf),
               "--device", device, "--batch", str(batch)]
        print("RUN " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=dict(os.environ, HF_TOKEN=HF_TOKEN))
        assert outp.exists(), f"MOMENT worker wrote no cells for {variant} ({d})"
        with np.load(outp) as npz:
            cells = {k: npz[k] for k in npz.files}
    finally:
        shutil.rmtree(d, ignore_errors=True)
    out = {}
    for k in want:
        Z = np.asarray(cells[f"L{k}_mean"], np.float32)
        assert Z.shape[0] == len(Xz) and Z.shape[1] > 0 and C.np_isfinite(Z), (k, Z.shape, len(Xz))
        out[f"L{k}_mean"] = Z              # both poolings coincide: cell_key maps own -> mean
    assert set(out) == {cell_key("moment", k, p) for (k, p) in need}, (sorted(out), sorted(need))
    return out


def _embed_chronos(variant, Xz, device, batch, depths, need):
    import importlib.util

    import torch
    import torch.nn.functional as F

    from freeze_or_rocket._secrets import HF_TOKEN

    spec = importlib.util.spec_from_file_location(
        "chronos_worker", ROOT / "src" / "audit" / "blocks" / "chronos_worker.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    ckpt, rev = "amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a"
    p = W.build(ckpt, variant, device, HF_TOKEN, rev)
    blocks = p.model.model.encoder.block
    n = len(blocks)
    assert n == N_LAYERS["chronos"], (n, N_LAYERS["chronos"])
    assert depths[-1] == n - 1
    hooked: dict[int, object] = {}

    def hook_for(k):
        def h(_mod, _inp, out):
            hooked[k] = out[0]
        return h

    handles = [blocks[k].register_forward_hook(hook_for(k)) for k in depths]
    # Chronos-T5's package default pooled output is the mean over the T context-token positions
    # (chronos_worker.py), so "own" and "mean" are the same array at every depth: embed it once.
    want = {k for (k, _) in need}
    parts = {k: [] for k in depths if k in want}
    try:
        with torch.no_grad():
            for c in range(Xz.shape[1]):
                for i in range(0, len(Xz), batch):
                    # CPU inputs, like chronos_worker.embed: the pipeline moves them to its device
                    # (passing CUDA tensors here fails in the package's own bucketize step)
                    x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c]),
                                        dtype=torch.float32)
                    if x.shape[-1] > 512:
                        x = F.interpolate(x[:, None], size=512, mode="linear",
                                          align_corners=False)[:, 0]
                    T = x.shape[-1]
                    hooked.clear()
                    p.embed(x)                     # one encoder pass; hooks hold the block outputs
                    for k in parts:
                        h = hooked[k]
                        assert h.shape[0] == x.shape[0] and h.shape[1] >= T, (k, h.shape, T)
                        parts[k].append(h[:, :T].float().mean(1).cpu().numpy())
    finally:
        for hd in handles:
            hd.remove()
    out = {}
    for k, chunks in parts.items():
        Z = np.concatenate(chunks, 0).astype(np.float32)
        assert Z.shape[0] == len(Xz) and C.np_isfinite(Z), (k, Z.shape)
        out[f"L{k}_mean"] = Z              # both poolings coincide: cell_key maps own -> mean
    assert set(out) == {cell_key("chronos", k, pl) for (k, pl) in need}, (sorted(out), sorted(need))
    return out


# ---------------------------------------------------------------------------------- stage: embed
def stage_embed(args):
    from freeze_or_rocket.units import get_unit

    assert args.family in C.ENCODERS
    if args.family == "moment":      # the model runs in .venv-moment through the repo's MOMENT worker
        assert ENV_PYTHON["moment"].exists(), ENV_PYTHON["moment"]
        assert (ROOT / "src" / "audit" / "blocks" / "moment_worker.py").exists()
    C.check_gpu_uuid(args.gpu_uuid)
    lock = C.acquire_gpu(args.gpu_uuid, allow_busy=args.allow_busy)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    datasets = args.datasets or C.audit_datasets()
    if args.limit:
        datasets = datasets[: args.limit]
    budget = C.Budget(0.0, label=f"{ITEM}-embed", gpu_cap_hours=args.gpu_cap_hours)
    scratch = args.scratch / args.family
    scratch.mkdir(parents=True, exist_ok=True)
    markers = args.scratch / "done" / args.family      # scratch, never results/
    markers.mkdir(parents=True, exist_ok=True)
    seen: list[float] = []
    try:
        import torch

        for ds in datasets:
            marker = markers / f"{ds}__f0.json"
            if marker.exists():
                continue
            est = max(args.first_unit_gpu_prior_s, float(np.median(seen)) if seen else 0.0)
            budget.check(est_gpu=est)
            u = get_unit(ds, 0)
            Xz = np.load(ROOT / "data" / "emb" / f"{ds}__f0" / "series.npy")
            assert Xz.ndim == 3 and C.np_isfinite(Xz), (ds, Xz.shape)
            gpu_ds = cpu_ds = 0.0
            for variant in args.variants:
                outp = scratch / f"{ds}__{variant}.npz"
                if outp.exists():
                    continue
                torch.cuda.synchronize()
                t_gpu = C.time.perf_counter()
                with C.Elapsed() as tc:
                    cells = embed_family(args.family, variant, Xz, "cuda", args.batch)
                torch.cuda.synchronize()
                gpu_s = C.time.perf_counter() - t_gpu
                np.savez(outp, **cells)
                gpu_ds += gpu_s
                cpu_ds += tc.cpu
                C.unit_line(f"{ITEM}-embed", f"{ds}__f0 {variant}", tc.wall, tc.cpu,
                            gpu_s=round(gpu_s, 3), cells=len(cells))
            marker.write_text(json.dumps(dict(dataset=ds, family=args.family,
                                              variants=list(args.variants))))
            budget.add(gpu=gpu_ds, cpu=cpu_ds)
            seen.append(gpu_ds)
            print("BUDGET " + json.dumps(budget.summary()), flush=True)
    finally:
        C.release_gpu(lock)


# ---------------------------------------------------------------------------------- stage: score
def b5_array(family: str, variant: str, layer: int, pooling: str, source: str, u) -> np.ndarray:
    """A cell read from a committed B5 block (no re-embedding)."""
    from freeze_or_rocket.blocks import cache

    block = f"{family}__L{layer}{variant}"
    assert cache.exists(u.key, block), f"{block} missing in the B5 cache"
    Z = np.asarray(np.load(cache.path(u.key, block)))
    assert Z.shape[0] == len(u.yF) + len(u.yE), (block, Z.shape)
    assert C.np_isfinite(Z), block
    if source == "combined":
        assert u.XF.shape[1] == 1, "combined B5 split assumes univariate Track A data"
        assert Z.shape[1] % 2 == 0, (block, Z.shape)
        half = Z.shape[1] // 2
        out = Z[:, :half] if pooling == "own" else Z[:, half:]
        assert out.shape[1] == half
        return np.asarray(out, np.float32)
    return Z.astype(np.float32, copy=False)


def probe_acc(up, Xp, w):
    from freeze_or_rocket.pipeline import GramSet

    G = GramSet(Xp, up.P, up.Erows, None)
    rows, _ = up.run(G, arms=("fused",), fixed_w=w)
    acc = np.array([r["acc"] for r in rows], float)
    assert len(acc) == len(up.settings) and C.np_isfinite(acc) and ((0 <= acc) & (acc <= 1)).all()
    assert all(np.isclose(r["w"], w) for r in rows), "fixed weight was not honoured"
    return float(acc.mean()), float(w)


def score_cells(u, up, family, variant, w, cells, arrays, acc_R, dropped_R, n, draws):
    """Rows for every grid cell of one variant (default output scored separately).

    Cells that share one array (own = mean for MOMENT and Chronos-T5) are prepared and probed once;
    each pooling label is still reported, with `coincides` naming the coincidence.
    """
    rows = []
    reuse = reused_cells(family)
    groups: dict[str, list[tuple[int, str]]] = {}
    for cell in cells:
        groups.setdefault(cell_key(family, cell[0], cell[1]), []).append(cell)
    for key, grp in groups.items():
        layer, pooling = grp[0]
        with C.Elapsed() as tc:
            if any(c in reuse for c in grp):
                assert all(c in reuse for c in grp), (key, grp)
                kinds = {reuse[c] for c in grp}
                assert len(kinds) == 1, (key, kinds)
                Z = b5_array(family, variant, layer, pooling, kinds.pop(), u)
                src = "b5_cache"
            else:
                assert key in arrays, (key, sorted(arrays))
                Z = arrays[key]
                src = "hook"
            assert Z.shape[0] == len(u.yF) + len(u.yE), (layer, pooling, Z.shape)
            Xp, bp, dropped = C.guarded_prepare(Z, u.cap)
            af, ww = probe_acc(up, Xp, w)
        for (ky, pl) in grp:
            rows.append(dict(dataset=u.dataset, family=family, variant=variant,
                             seed=variant_seed(variant), cell=f"L{ky}_{pl}",
                             layer=int(ky), pooling=pl, source=src, n=n,
                             n_draws=draws, acc_R=acc_R, acc_fused=af,
                             B_points=100.0 * (af - acc_R), w=ww, guard_dropped=int(dropped),
                             guard_dropped_R=int(dropped_R),
                             width=int(Xp.shape[1]), coincides=COINCIDES.get(family, ""),
                             sec=float(tc.cpu / len(grp))))
    assert len(rows) == len(cells), (len(rows), len(cells))
    return rows


def stage_score(args):
    from freeze_or_rocket.pipeline import UnitProbe
    from freeze_or_rocket.units import get_unit

    assert args.family in C.ENCODERS
    fw = C.frozen_weights(args.frozen_weights)
    datasets = args.datasets or C.audit_datasets()
    if args.limit:
        datasets = datasets[: args.limit]
    units_csv = args.out_dir / f"p2_cells_{args.family}.csv"
    scratch = args.scratch / args.family
    markers = args.scratch / "done" / args.family
    budget = C.Budget(args.cap_hours, label=f"{ITEM}-score")
    seen: list[float] = []
    stopped = None
    for ds in datasets:
        if ds in C.done_keys(units_csv, "dataset"):
            continue
        est = max(args.first_unit_prior_s, float(np.median(seen)) if seen else 0.0)
        try:
            budget.check(est_cpu=est)
        except C.CapReached as e:
            stopped = str(e)
            print(f"STOP {e}", flush=True)
            break
        u = get_unit(ds, 0)
        with C.Elapsed() as t:
            Rp, dropped_R, _ = C.guarded_block(u, "R")   # ruling 4: the probe's R block too
            up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
            base, _ = up.run(None)
            assert len(base) == args.draws
            acc_R = float(np.mean([r["acc"] for r in base]))
            assert C.np_isfinite(acc_R)
            rows = []
            for variant in args.variants:
                w = fw[(args.family, "pre" if variant == "pre" else "twin")]
                Xd, dropped_d, _ = C.guarded_block(u, variant_block(args.family, variant))
                ad, _ = probe_acc(up, Xd, w)
                rows.append(dict(dataset=ds, family=args.family, variant=variant,
                                 seed=variant_seed(variant), cell="default", layer=-1,
                                 pooling="default", source="committed_embedding", n=args.n,
                                 n_draws=args.draws, acc_R=acc_R, acc_fused=ad,
                                 B_points=100.0 * (ad - acc_R), w=float(w),
                                 guard_dropped=int(dropped_d), guard_dropped_R=int(dropped_R),
                                 width=int(Xd.shape[1]), coincides="", sec=0.0))
                npz_path = scratch / f"{ds}__{variant}.npz"
                if not npz_path.exists():
                    raise FileNotFoundError(f"{npz_path} missing: run --stage embed for "
                                            f"{args.family} first")
                with np.load(npz_path) as npz:
                    arrays = {k: npz[k] for k in npz.files}
                rows += score_cells(u, up, args.family, variant, w, cells_of(args.family),
                                    arrays, acc_R, dropped_R, args.n, args.draws)
        C.append_rows(units_csv, rows)
        budget.add(wall=t.wall, cpu=t.cpu)
        seen.append(t.cpu)
        if not args.keep_scratch:
            for variant in args.variants:
                (scratch / f"{ds}__{variant}.npz").unlink(missing_ok=True)
            (markers / f"{ds}__f0.json").unlink(missing_ok=True)
        C.unit_line(f"{ITEM}-score", f"{ds}__f0", t.wall, t.cpu, rows=len(rows),
                    guard_dropped_R=int(dropped_R),
                    datasets_done=len(C.done_keys(units_csv, "dataset")))
    print("BUDGET " + json.dumps(budget.summary()), flush=True)
    if stopped:
        print(f"STOPPED short of the full list: {stopped}", flush=True)


# ---------------------------------------------------------------------------------- stage: collect
def collect(families, expect_datasets: int, out_dir: Path, allow_partial: bool = False):
    import pandas as pd

    frames = []
    nfam = {}
    for fam in families:
        p = out_dir / f"p2_cells_{fam}.csv"
        assert p.exists(), p
        df = pd.read_csv(p)
        n = df.dataset.nunique()
        if allow_partial:
            assert n > 0, (fam, n)
        else:
            assert n == expect_datasets, (fam, n, expect_datasets)
        nfam[fam] = n
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if allow_partial:
        print(f"COLLECT partial: datasets per family {nfam} (expected {expect_datasets}); "
              f"every mean is over the datasets stored for that family", flush=True)
    grid = []
    for fam in families:
        n_ex = nfam[fam]
        sub = df[df.family == fam]
        for cell in ["default"] + [f"L{k}_{p}" for (k, p) in cells_of(fam)]:
            rows = sub[sub.cell == cell]
            assert len(rows), (fam, cell)
            pre = rows[rows.variant == "pre"].sort_values("dataset")
            assert len(pre) == n_ex, (fam, cell, len(pre))
            tw = rows[rows.variant != "pre"]
            assert len(tw) == n_ex * len(C.TWINS), (fam, cell, len(tw))
            twm = tw.groupby("dataset").B_points.mean().reindex(pre.dataset)
            assert C.np_isfinite(twm.to_numpy()) and C.np_isfinite(pre.B_points.to_numpy())
            layer, pooling = int(pre.layer.iloc[0]), str(pre.pooling.iloc[0])
            grid.append(dict(family=fam, cell=cell, layer=layer, pooling=pooling,
                             depth_frac=depth_frac_of(fam, layer), source=str(pre.source.iloc[0]),
                             coincides=str(pre.coincides.iloc[0]),
                             n_datasets=n_ex,
                             mean_B_pre_points=float(pre.B_points.mean()),
                             mean_B_twin_points=float(twm.mean()),
                             G_cond_points=float(pre.B_points.mean() - twm.mean()),
                             guard_dropped_max=int(pd.concat([pre, tw]).guard_dropped.max()),
                             source_file=f"results/phase0/p2/p2_cells_{fam}.csv [derived here]"))
    g = pd.DataFrame(grid)
    C.write_csv(out_dir / "p2_grid.csv", g.to_dict("records"))
    choices = []
    for fam in families:
        sub = g[(g.family == fam) & (g.cell != "default")].copy()
        sub["pool_rank"] = sub.pooling.map({"mean": 0, "own": 1})
        best = sub.sort_values(["mean_B_pre_points", "layer", "pool_rank"],
                               ascending=[False, True, True]).iloc[0]
        default = g[(g.family == fam) & (g.cell == "default")].iloc[0]
        choices.append(dict(family=fam, chosen_cell=best.cell, layer=int(best.layer),
                            pooling=best.pooling,
                            chosen_mean_B_pre_points=float(best.mean_B_pre_points),
                            default_mean_B_pre_points=float(default.mean_B_pre_points),
                            chosen_minus_default_points=float(best.mean_B_pre_points
                                                              - default.mean_B_pre_points),
                            n_datasets=int(nfam[fam]),
                            source="results/phase0/p2/p2_grid.csv [derived here]"))
    C.write_csv(out_dir / "p2_choice.csv", choices)
    print(g.round(3).to_string(index=False))
    print(pd.DataFrame(choices).round(3).to_string(index=False))
    return g, pd.DataFrame(choices)


def depth_frac_of(family: str, layer: int) -> float:
    if layer < 0:
        return float("nan")
    depths = C.depth_layers(N_LAYERS[family])
    assert layer in depths, (family, layer, depths)
    return float(C.DEPTH_FRACS[depths.index(layer)])


# ---------------------------------------------------------------------------------- stage all (driver)
def stage_all(args):
    base = [str(Path(__file__).resolve().resolve()), "--out-dir", str(args.out_dir),
            "--scratch", str(args.scratch), "--cap-hours", str(args.cap_hours),
            "--gpu-cap-hours", str(args.gpu_cap_hours),
            "--first-unit-prior-s", str(args.first_unit_prior_s),
            "--first-unit-gpu-prior-s", str(args.first_unit_gpu_prior_s),
            "--batch", str(args.batch), "--draws", str(args.draws), "--n", str(args.n),
            "--threads", str(args.threads), "--frozen-weights", str(args.frozen_weights)]
    if args.datasets:
        base += ["--datasets"] + list(args.datasets)
    if args.limit:
        base += ["--limit", str(args.limit)]
    if args.no_reuse_b5:
        base += ["--no-reuse-b5"]
    if args.keep_scratch:
        base += ["--keep-scratch"]
    for fam in args.families:
        embed = [embed_python(fam), *base, "--stage", "embed", "--family", fam,
                 "--gpu-uuid", args.gpu_uuid, "--variants", *args.variants]
        if args.allow_busy:
            embed.append("--allow-busy")
        print("RUN " + " ".join(embed), flush=True)
        subprocess.run(embed, check=True)
        score = [sys.executable, *base, "--stage", "score", "--family", fam,
                 "--variants", *args.variants]
        print("RUN " + " ".join(score), flush=True)
        subprocess.run(score, check=True)
    if args.limit or args.datasets:
        print("COLLECT skipped: partial run (--limit/--datasets); run --stage collect once complete",
              flush=True)
        return
    collect(args.families, args.expect_datasets, args.out_dir, allow_partial=args.allow_partial)


# ---------------------------------------------------------------------------------- repro / dry run
def repro_check(args):
    """The default-output scoring path must reproduce the committed K2 fixed-w rows for one unit."""
    import pandas as pd

    from freeze_or_rocket.pipeline import UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    fam = args.repro_family
    fw = C.frozen_weights(args.frozen_weights)
    ds = args.repro_dataset or C.audit_datasets()[0]
    u = get_unit(ds, 0)
    w = fw[(fam, "pre")]
    with C.Elapsed() as t:
        Rp, _ = prepared_block(u, "R")
        up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
        Xd, _ = prepared_block(u, variant_block(fam, "pre"))   # unguarded, as K2 stored it
        acc, _ = probe_acc(up, Xd, w)      # mean accuracy at the frozen weight
    k2 = pd.read_csv(ROOT / "results" / "k2" / f"{ds}__f0.csv")
    k2 = k2[(k2.probe == "linear") & (k2.n.astype(str) == str(args.n))
            & (k2.block == f"{fam}__pre") & (k2.arm == "fused")]
    k2 = k2[np.isclose(pd.to_numeric(k2.fixed_w, errors="coerce"), w)].sort_values("draw")
    assert len(k2) == args.draws, (ds, fam, w, len(k2))
    diff = abs(acc - float(k2.acc.to_numpy(float).mean()))
    print(f"P2 repro {ds} {fam}__pre default output fused@w={w} vs results/k2: "
          f"|diff|={diff:.12g} ({t.wall:.2f}s)")
    assert diff <= args.repro_tolerance, diff
    # the guarded default-output row the run stores (ruling 4); identical when nothing is dropped
    Xg, dropped_d, _ = C.guarded_block(u, variant_block(fam, "pre"))
    if dropped_d == 0:
        assert np.array_equal(Xg, Xd), "guarded default block differs although nothing was dropped"
        ag, _ = probe_acc(up, Xg, w)
        assert abs(ag - acc) <= args.repro_tolerance, (ag, acc)
    print(f"P2 repro {ds} {fam}__pre default row guard_dropped={dropped_d} "
          f"width={Xg.shape[1]} (K2 width {Xd.shape[1]})")
    for (layer, pooling) in sorted(reused_cells(fam)):
        Z = b5_array(fam, "pre", layer, pooling, reused_cells(fam)[(layer, pooling)], u)
        assert Z.shape[0] == len(u.yF) + len(u.yE) and Z.shape[1] > 0 and C.np_isfinite(Z)
    # the B5 block behind the reused cells must reproduce the committed B5 probe rows (learned w)
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.pipeline import GramSet

    layer = sorted(reused_cells(fam))[0][0]
    Zc = np.asarray(np.load(cache.path(u.key, f"{fam}__L{layer}pre")))
    Xc, _, dropped = C.guarded_prepare(Zc, u.cap)
    Gc = GramSet(Xc, up.P, up.Erows, None)
    alone, _ = up.run(Gc, arms=("alone",))
    fusedl, _ = up.run(Gc, arms=("fused",))
    b5 = pd.read_csv(ROOT / "results" / "b5" / f"{ds}__f0" / f"{fam}__L{layer}pre.csv")
    b5 = b5[(b5.probe == "linear") & (b5.n.astype(str) == str(args.n))]
    for arm, rows in (("alone", alone), ("fused", fusedl)):
        src = b5[b5.arm == arm].sort_values("draw")
        assert len(src) == args.draws, (arm, len(src))
        d = float(np.max(np.abs(np.array([r["acc"] for r in rows]) - src.acc.to_numpy(float))))
        print(f"P2 repro {ds} {fam}__L{layer}pre [{arm}] vs results/b5: max |diff|={d:.12g} "
              f"(guard_dropped={dropped})")
        assert d <= args.repro_tolerance, (arm, d)
    print(f"P2 repro {fam} B5 reuse cells {sorted(reused_cells(fam))} OK; grid {cells_of(fam)}")


def dry_run(args):
    """No model, no GPU: cell bookkeeping, guard, probe path, B5 split, collect/choice logic."""
    import pandas as pd

    from freeze_or_rocket.units import Unit

    assert C.depth_layers(6) == [1, 2, 3, 5] and C.depth_layers(24) == [5, 11, 17, 23]
    # MOMENT's embed stage loads the data here and delegates the model to .venv-moment's worker
    assert embed_python("moment") == sys.executable, "MOMENT's embed driver must run in the main env"
    assert Path(ENV_PYTHON["moment"]).exists(), ENV_PYTHON["moment"]
    assert (ROOT / "src" / "audit" / "blocks" / "moment_worker.py").exists()
    assert sorted({k for (k, _) in cells_to_embed("moment")}) == [5, 17, 23] or DISABLE_REUSE
    for fam in C.ENCODERS:
        cells = cells_of(fam)
        assert len(cells) == 8, (fam, len(cells))
        assert all(k in C.depth_layers(N_LAYERS[fam]) for k, _ in cells), (fam, cells)
        ru = reused_cells(fam)
        assert set(ru) <= set(cells), (fam, ru, cells)
        for (k, p) in cells_to_embed(fam):
            assert (k, p) not in ru
    assert set(reused_cells("chronos")) == {(11, "mean"), (11, "own")}
    assert cell_key("moment", 5, "own") == cell_key("moment", 5, "mean") == "L5_mean"
    assert cell_key("chronos", 5, "own") == cell_key("chronos", 5, "mean") == "L5_mean"
    assert set(COINCIDES) == {"moment", "chronos"}
    for fam in ("moment", "chronos"):
        assert len({cell_key(fam, k, p) for (k, p) in cells_of(fam)}) == 4, fam

    from freeze_or_rocket.pipeline import UnitProbe

    rng = np.random.default_rng(args.seed)
    yF = np.repeat(np.arange(2), 3).astype(np.int64)
    yE = np.array([0, 1, 0, 1], np.int64)
    u = Unit(args.dry_dataset, 0, "A", np.zeros((len(yF), 1, 16), np.float32), yF,
             np.zeros((len(yE), 1, 16), np.float32), yE, None, None, np.arange(len(yF)),
             np.arange(2))
    up = UnitProbe(u, rng.normal(size=(len(yF) + len(yE), 10)).astype(np.float32), device=None,
                   budgets=(2,), draws=(0, 1))
    Z = rng.normal(size=(len(yF) + len(yE), 64)).astype(np.float32)
    Z[:, 5] = (1e-7 * rng.normal(size=Z.shape[0])).astype(np.float32)   # relative-guard case
    Xp, bp, dropped = C.guarded_prepare(Z, u.cap)
    assert dropped >= 1, dropped
    acc, w = probe_acc(up, Xp, 0.75)
    assert 0.0 <= acc <= 1.0 and w == 0.75
    combo = rng.normal(size=(len(yF) + len(yE), 512)).astype(np.float32)
    assert np.array_equal(combo[:, :256][:, 0], combo[:, 0])
    assert np.array_equal(combo[:, 256:][:, 0], combo[:, 256])

    # score path on synthetic cell arrays (reuse disabled so no real cache is touched)
    orig = globals()["reused_cells"]
    globals()["reused_cells"] = lambda family: {}
    try:
        arrays = {cell_key("mantis", k, p): rng.normal(
            size=(len(yF) + len(yE), 32)).astype(np.float32) for (k, p) in cells_of("mantis")}
        srows = score_cells(u, up, "mantis", "pre", 0.75, cells_of("mantis"), arrays, 0.5, 0,
                            args.n, args.draws)
        # Chronos-T5: own = package default pooled output = mean -> one array per layer, 4 distinct
        carr = {cell_key("chronos", k, p): rng.normal(
            size=(len(yF) + len(yE), 32)).astype(np.float32) for (k, p) in cells_of("chronos")}
        crows = score_cells(u, up, "chronos", "pre", 0.75, cells_of("chronos"), carr, 0.5, 0,
                            args.n, args.draws)
    finally:
        globals()["reused_cells"] = orig
    assert len(srows) == 8 and all(0.0 <= r["acc_fused"] <= 1.0 for r in srows)
    assert all(np.isfinite(r["B_points"]) for r in srows)
    assert all(r["guard_dropped_R"] == 0 for r in srows), "R-guard count must be logged per row"
    assert len(crows) == 8 and {r["coincides"] for r in crows} == {COINCIDES["chronos"]}
    for lay in C.depth_layers(N_LAYERS["chronos"]):
        pair = [r for r in crows if r["layer"] == lay]
        assert len(pair) == 2 and pair[0]["B_points"] == pair[1]["B_points"], (lay, pair)

    rows = []
    for fam in C.ENCODERS:
        best_layer, best_pool = cells_of(fam)[3]
        best_key = cell_key(fam, best_layer, best_pool)
        for cell in ["default"] + [f"L{k}_{p}" for (k, p) in cells_of(fam)]:
            layer = -1 if cell == "default" else int(cell.split("_")[0][1:])
            pooling = "default" if cell == "default" else cell.split("_")[1]
            for ds_i in range(3):
                value = 1.0 if layer >= 0 and cell_key(fam, layer, pooling) == best_key else 0.5
                for v in ("pre",) + tuple(f"twin{t}" for t in C.TWINS):
                    rows.append(dict(dataset=f"d{ds_i}", family=fam, variant=v,
                                     seed=variant_seed(v), cell=cell, layer=layer,
                                     pooling=pooling, source="dry", n=2, n_draws=2, acc_R=0.5,
                                     acc_fused=0.5, B_points=value, w=0.75, guard_dropped=0,
                                     guard_dropped_R=0,
                                     width=64, coincides=COINCIDES.get(fam, ""), sec=0.0))
    tmp = args.scratch / "dry"
    tmp.mkdir(parents=True, exist_ok=True)
    for fam in C.ENCODERS:
        pd.DataFrame([r for r in rows if r["family"] == fam]).to_csv(
            tmp / f"p2_cells_{fam}.csv", index=False)
    g, ch = collect(list(C.ENCODERS), 3, tmp)
    assert len(g) == 9 * len(C.ENCODERS), len(g)
    for fam in C.ENCODERS:
        best_layer, best_pool = cells_of(fam)[3]
        want = f"L{best_layer}_{'mean' if fam in COINCIDES else best_pool}"
        assert str(ch[ch.family == fam].chosen_cell.iloc[0]) == want, (fam, want)
        if fam in COINCIDES:
            sub = g[(g.family == fam) & (g.layer == best_layer)]
            assert len(sub) == 2 and sub.mean_B_pre_points.nunique() == 1, (fam, sub)
    print(f"P2 dry-run PASS seed={args.seed} cells=8 "
          f"reused={ {f: sorted(reused_cells(f)) for f in C.ENCODERS} } "
          f"coincide={ {f: COINCIDES[f] for f in COINCIDES} }")


# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS / "p2")
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/freeze_or_rocket/phase0_p2"))
    ap.add_argument("--frozen-weights", type=Path, default=C.FROZEN_WEIGHTS)
    ap.add_argument("--families", nargs="+", default=list(C.ENCODERS))
    ap.add_argument("--family", default="mantis")
    ap.add_argument("--variants", nargs="+", default=["pre"] + [f"twin{t}" for t in C.TWINS])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gpu-uuid", default=C.ALLOWED_GPUS[1], help="approved GPU UUID (5, 6 or 7)")
    ap.add_argument("--allow-busy", action="store_true", help="skip the free-GPU check (opt-in)")
    ap.add_argument("--cap-hours", type=float, default=0.3, help="X24 P2 scoring CPU cap")
    ap.add_argument("--gpu-cap-hours", type=float, default=40.0,
                    help="steering Phase 0 GPU envelope (X24 sets no per-item GPU cap)")
    ap.add_argument("--first-unit-prior-s", type=float, default=0.43,
                    help="X24 P2 scoring unit (8 cells x 10 draws on 750 rows, 0.43 s CPU)")
    ap.add_argument("--first-unit-gpu-prior-s", type=float, default=77.1,
                    help="X24 measured Chronos embed unit (pre + twin0, 750 rows, 77.1 s)")
    ap.add_argument("--no-reuse-b5", action="store_true",
                    help="recompute every cell instead of reusing the coinciding B5 blocks")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--expect-datasets", type=int, default=96)
    ap.add_argument("--repro-family", default="mantis")
    ap.add_argument("--repro-dataset", default=None)
    ap.add_argument("--repro-tolerance", type=float, default=1e-9)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--dry-dataset", default="dry")
    ap.add_argument("--stage", choices=("embed", "score", "collect", "all"), default=None)
    ap.add_argument("--allow-partial", action="store_true",
                    help="collect over each family's stored datasets when families hold different counts")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    args = ap.parse_args()
    if not (args.dry_run or args.repro_check):
        args.out_dir.mkdir(parents=True, exist_ok=True)
    global DISABLE_REUSE, WORK_TMP
    DISABLE_REUSE = bool(args.no_reuse_b5)
    WORK_TMP = args.scratch / "worker"   # arrays handed to the MOMENT worker (scratch, not results/)
    if not (args.dry_run or args.repro_check or args.stage):
        ap.error("select --dry-run, --repro-check, or --stage embed|score|collect|all")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.stage == "embed":
        stage_embed(args)
    elif args.stage == "score":
        stage_score(args)
    elif args.stage == "collect":
        collect(args.families, args.expect_datasets, args.out_dir, allow_partial=args.allow_partial)
    elif args.stage == "all":
        stage_all(args)


if __name__ == "__main__":
    main()
