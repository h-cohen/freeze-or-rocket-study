"""Phase 2 item H: confirmatory held-out study on the 12 frozen datasets (addendum 3).

Spec: `experiments/specs/phase2_H.md`; governing document `PREREG-ADDENDUM-3.md` (frozen, tag
`prereg-addendum-3`, commit `acd09195`). One run only; no setting, weight, readout or dataset may be
changed, and no held-out score may be computed before the user confirms the OSF upload.

What it computes (only with `--run --confirm-heldout`):
  - collection H = the 12 datasets of addendum 3 section 2, official splits, n = 5 labels per class,
    draws 0-9, fit cap 5,000 rows (seed 0);
  - R = MiniRocket(10000, random_state=0); encoder blocks at the default output and at the P2 readout,
    five twins per architecture (seeds 0, 7, 42, 123, 2026); block weight fixed at the P3 value
    (twins with w = 1 are switched off: MOMENT and Chronos-T5);
  - primary probe: kernel ridge on the prepared blocks, w fixed, ridge strength by closed-form LOO over
    ALPHA_GRID with ties to the smaller ridge strength (addendum 3 section 3); secondary probe: the
    learned w over PL.W_GRID;
  - comparators: Hydra w = 0.50, QUANT w = 0.75, MR-Hydra w = 0.25 added to R; MiniRocket, MultiRocket
    and MR-Hydra alone with aeon's default RidgeClassifierCV; late fusion with the P5 frozen weight and
    P5 stacking;
  - C1/C2 (family of 10 = 5 encoders x 2 readouts, two-sided sign-flip 100,000, Holm, BCa 10,000 at the
    Holm level, Delta = 1.00), C3, and the two validity checks of addendum 3 section 6.

Stages
  --dry-run            synthetic unit through the whole path (no models, no GPU)
  --repro-check        UCR audit data only: reproduce committed Phase 0 rows (ACSF1__f0 by default)
  --measure-unit DS    one audit-set dataset, full unit, scratch cache (cost measurement, no H score)
  --run                the scored run (requires --confirm-heldout); resumable
  --stats              statistics only, from results/phase2/H/h_b.csv
  --validity           validity checks only (requires the scored rows and --confirm-heldout)
  --collect            rebuild h_b.csv from stored unit rows

Internal worker mode (launched by the script in the family's own environment):
  --stage embed-worker --family F --variant V --dataset DS --emb-dir DIR

Usage
  .venv/bin/python scripts/paper/phase2_h.py --dry-run
  .venv/bin/python scripts/paper/phase2_h.py --repro-check
  .venv/bin/python scripts/paper/phase2_h.py --measure-unit StarLightCurves
  CUDA_VISIBLE_DEVICES=<uuid> .venv/bin/python scripts/paper/phase2_h.py --run --confirm-heldout \
      --gpu-uuid <uuid> --cap-cpu-hours 10.0 --cap-gpu-hours 4.0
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
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

ITEM = "phase2_H"
OUT = ROOT / "results" / "phase2" / "H"
P6_DIR = ROOT / "data" / "new" / "p6_ucr"
P6_CSV = ROOT / "results" / "p6" / "heldout_ucr.csv"
P2_CHOICE = ROOT / "results" / "phase0" / "p2" / "p2_choice.csv"
P3_CSV = ROOT / "results" / "phase0" / "p3" / "p3_frozen_weights.csv"
P3_MRH_CSV = ROOT / "results" / "phase0" / "p3" / "p3_frozen_weights_mrhydra.csv"
P5_CHOICE = ROOT / "results" / "phase0" / "p5" / "p5_choices.csv"
P1_TRUE_B = ROOT / "results" / "phase0" / "p1" / "p1_true_b.csv"
P1_POWER_SUMMARY = ROOT / "results" / "phase0" / "p1" / "p1_power_summary.csv"

# addendum 3 section 2 (frozen names; asserted, never edited)
HELDOUT_H = ("AconityMINIPrinterLarge", "AconityMINIPrinterSmall", "Colposcopy", "Covid3Month_disc",
             "ElectricDeviceDetection", "FloodModeling1_disc", "FloodModeling2_disc",
             "FloodModeling3_disc", "KeplerLightCurves", "PhoneHeartbeatSound", "SharePriceIncrease",
             "Tools")
HELDOUT_H2 = ("AllGestureWiimoteX_eq", "AllGestureWiimoteY_eq", "AllGestureWiimoteZ_eq",
              "GestureMidAirD1_eq", "GestureMidAirD2_eq", "GestureMidAirD3_eq", "GesturePebbleZ1_eq",
              "GesturePebbleZ2_eq", "PLAID_eq", "PickupGestureWiimoteZ_eq", "ShakeGestureWiimoteZ_eq",
              "DodgerLoopDay_nmv", "DodgerLoopGame_nmv", "DodgerLoopWeekend_nmv",
              "MelbournePedestrian_nmv")
HELDOUT_W = ("DSADS", "KU-HAR", "HAR70+")

# addendum 3 section 3 / P2 choice (frozen; asserted against p2_choice.csv at run time)
READOUT = {"moment": ("L11", "mean"), "mantis": ("L1", "mean"), "mantis_plus": ("L1", "mean"),
           "mantis_v2": ("L1", "mean"), "chronos": ("L23", "mean")}
N_LAYERS = {"mantis": 6, "mantis_plus": 6, "mantis_v2": 6, "moment": 24, "chronos": 24}
POOLINGS = ("mean", "own")
DELTA = 1.00            # addendum 3 section 5 (user ruling 2026-12-01: w = 0.90, Delta = 1.00)
LEAD_W = 0.90
ALPHA = 0.05
N_FLIPS = 100000
FLIP_SEED = 0
N_BOOT = 10000
PERCENTILE_SEED = 0
BCA_SEED = 20261111
FAMILY_SIZE = 10
READOUTS = ("default", "chosen")
ENV_PYTHON = {f: ROOT / ".venv" / "bin" / "python"
              for f in ("mantis", "mantis_plus", "mantis_v2")}
ENV_PYTHON["moment"] = ROOT / ".venv-moment" / "bin" / "python"
ENV_PYTHON["chronos"] = ROOT / ".venv-chronos" / "bin" / "python"
MOMENT_CKPT = "AutonLab/MOMENT-1-large"
CHRONOS = ("amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a")

UNIT_COLS = ["dataset", "encoder", "readout", "cell", "variant", "twin_seed", "draw", "arm", "probe",
             "w", "alpha", "alpha_repo_tie", "tie_rule_diff", "acc", "acc_R", "n_support", "n_eval",
             "guard_dropped", "width", "twin_arm", "sec"]
BASE_COLS = ["dataset", "block", "arm", "draw", "w", "alpha", "acc", "guard_dropped", "width", "sec"]
FUSE_COLS = ["dataset", "encoder", "readout", "cell", "variant", "draw", "acc_R", "acc_enc",
             "lam_frozen", "acc_fuse", "acc_stack", "alpha_R", "alpha_enc", "sec"]
B_COLS = ["dataset", "encoder", "readout", "cell", "acc_R", "acc_pre", "acc_twin_mean",
          "B_pre_points", "B_twin_points", "G_cond_points", "acc_learned_pre",
          "B_learned_pre_points", "learned_probe", "w_pre", "w_twin", "twin_arm", "n_draws",
          "guard_dropped_pre", "width_default", "width_chosen"]
# the frozen ridge grid (src/audit/probe_linear.py line 23); asserted equal to PL.ALPHA_GRID in main
ALPHAS = tuple(float(a) for a in np.logspace(-3, 3, 10))
assert len(ALPHAS) == 10


def assert_alphagrid() -> None:
    from freeze_or_rocket import probe_linear as PL

    assert ALPHAS == tuple(float(x) for x in PL.ALPHA_GRID), (ALPHAS, PL.ALPHA_GRID)


# ================================================================================== guards
def heldout_names() -> set[str]:
    return set(HELDOUT_H) | set(HELDOUT_H2) | set(HELDOUT_W)


def guard_no_heldout(names) -> None:
    """Preparation and measurement stages never touch held-out data."""
    bad = sorted(set(names) & heldout_names())
    if bad:
        raise SystemExit(f"refusing held-out dataset(s) {bad} in a preparation/measurement stage; "
                         f"held-out scores need the authorised --run --confirm-heldout")


def guard_confirm(args, names) -> None:
    """The scored run requires --confirm-heldout and exactly the 12 frozen H names."""
    if not args.confirm_heldout:
        raise SystemExit("refusing to touch held-out data without --confirm-heldout (user authorisation "
                         "2026-12-01; the scored run waits for the OSF confirmation)")
    extra = sorted(set(names) - set(HELDOUT_H))
    missing = sorted(set(HELDOUT_H) - set(names))
    if extra or missing:
        raise SystemExit(f"H dataset list mismatch: extra {extra}, missing {missing}; the frozen list is "
                         f"exactly the 12 names of addendum 3 section 2")


# ================================================================================== units
def heldout_unit(name: str):
    """Track A unit for one collection-H dataset, official splits, the UCR analysis rules."""
    import warnings

    from aeon.datasets import load_classification

    from freeze_or_rocket.common import load_config
    from freeze_or_rocket.units import Unit, draw_cap

    assert name in HELDOUT_H, f"{name} is not in the frozen collection H"
    cfg = load_config()
    P6_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xtr, ytr = load_classification(name, split="train", extract_path=str(P6_DIR))
        Xte, yte = load_classification(name, split="test", extract_path=str(P6_DIR))
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    ytr, yte = np.asarray(ytr), np.asarray(yte)
    assert Xtr.ndim == 3 and Xte.ndim == 3, (name, Xtr.shape, Xte.shape)
    assert Xtr.shape[2] == Xte.shape[2] and Xtr.shape[2] >= 16, (name, Xtr.shape, Xte.shape)
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all(), f"{name}: non-finite raw values"
    cls = np.unique(ytr)
    counts = np.array([(ytr == c).sum() for c in cls])
    assert counts.min() >= 5, (name, cls, counts)
    m = {c: i for i, c in enumerate(cls)}
    yF = np.array([m[v] for v in ytr], np.int64)
    yE = np.array([m.get(v, -1) for v in yte], np.int64)
    assert yE.min() >= 0, f"{name}: test labels outside the fit classes"
    cap = draw_cap(len(yF), cfg["units"]["fit_cap_a"], cfg["units"]["fit_cap_seed"])
    u = Unit(name, 0, "A", Xtr, yF, Xte, yE, None, None, cap, np.arange(len(cls)))
    assert len(u.cap) == min(len(yF), cfg["units"]["fit_cap_a"])
    return u


def audit_unit(name: str):
    from freeze_or_rocket.units import get_unit

    assert name in C.audit_datasets(), f"{name} is not one of the 96 UCR audit-set datasets"
    return get_unit(name, 0)


# ================================================================================== frozen settings
def frozen_settings() -> dict:
    """All frozen numbers, read from the committed files and asserted against addendum 3."""
    import csv as _csv

    fw = C.frozen_weights(P3_CSV)
    assert fw[("moment", "pre")] == 0.90, fw
    assert fw[("mantis", "pre")] == 0.75 and fw[("mantis_plus", "pre")] == 0.90
    assert fw[("mantis_v2", "pre")] == 0.75 and fw[("chronos", "pre")] == 0.90
    assert fw[("mantis", "twin")] == 0.90 and fw[("mantis_plus", "twin")] == 0.90
    assert fw[("mantis_v2", "twin")] == 0.90
    assert fw[("moment", "twin")] == 1.00 and fw[("chronos", "twin")] == 1.00
    comp = {}
    with open(P3_CSV, newline="") as f:
        for row in _csv.DictReader(f):
            comp[row["family"]] = float(row["w_frozen"])
    assert comp["hydra"] == 0.50 and comp["quant"] == 0.75, comp
    with open(P3_MRH_CSV, newline="") as f:
        mrh = [row for row in _csv.DictReader(f)]
    assert len(mrh) == 1 and float(mrh[0]["w_frozen"]) == 0.25, mrh
    comp["mr_hydra"] = 0.25
    # P2 chosen readouts (addendum 3 section 3)
    import pandas as pd

    ch = pd.read_csv(P2_CHOICE)
    assert len(ch) == 5 and set(ch.family) == set(READOUT), ch
    for row in ch.itertuples():
        layer, pooling = READOUT[row.family]
        assert int(row.layer) == int(layer[1:]) and str(row.pooling) == pooling, (row.family, row.cell)
        assert str(row.chosen_cell) == f"{layer}_{pooling}", (row.family, row.chosen_cell)
        assert int(row.layer) in C.depth_layers(N_LAYERS[row.family]), (row.family, row.layer)
    # P5 late-fusion weight (addendum 3 section 3: "weight fixed in P5")
    p5 = pd.read_csv(P5_CHOICE)
    lam = {(r.encoder, r.variant): float(r.lam_frozen) for r in p5.itertuples()}
    assert set(lam) == {(e, v) for e in C.ENCODERS for v in ("pre",) +
                        tuple(f"twin{t}" for t in C.TWINS)}, sorted(lam)
    return dict(w=fw, comp=comp, lam=lam)


def variants_for(family: str, fw) -> list[str]:
    """pre + the five twins; twins are skipped only where the frozen twin weight is exactly 1.0."""
    if fw[(family, "twin")] == 1.0:
        return ["pre"]
    return ["pre"] + [f"twin{s}" for s in C.TWINS]


def cell_block(family: str, variant: str) -> str:
    layer, _ = READOUT[family]
    return f"{family}__{layer}{variant}"


def default_block(family: str, variant: str) -> str:
    return f"{family}__{variant}"


# ================================================================================== embeddings
def set_emb_dir(path: Path) -> None:
    from freeze_or_rocket.blocks import cache

    cache.EMB = Path(path)
    cache.EMB.mkdir(parents=True, exist_ok=True)


def series_path(ds: str) -> Path:
    return Path(_emb()) / f"{ds}__f0" / "series.npy"


def _emb() -> Path:
    from freeze_or_rocket.blocks import cache

    return cache.EMB


def ensure_series(u) -> None:
    from freeze_or_rocket.prepare import znorm

    p = series_path(u.dataset)
    if p.exists():
        Xz = np.load(p)
        assert Xz.shape == (len(u.yF) + len(u.yE),) + u.XF.shape[1:], (u.dataset, Xz.shape)
        assert np.isfinite(Xz).all()
        return
    Xz = znorm(np.concatenate([u.XF, u.XE], 0))
    assert Xz.shape[0] == len(u.yF) + len(u.yE) and np.isfinite(Xz).all()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"series.{os.getpid()}.tmp.npy")
    np.save(tmp, Xz)
    os.replace(tmp, p)


def cpu_blocks(u, args) -> dict:
    """R, Hydra, QUANT, MultiRocket fitted on the F cap rows (the 02_embed.py functions)."""
    from freeze_or_rocket.blocks import cache, reference
    from freeze_or_rocket.blocks.minirocket import minirocket

    Xz = np.load(series_path(u.dataset))
    assert Xz.shape[0] == len(u.yF) + len(u.yE)
    jobs = (("R", minirocket), ("hydra", reference.hydra), ("quant", reference.quant),
            ("multirocket", reference.multirocket))
    timing = {}
    for name, fn in jobs:
        if cache.exists(u.key, name):
            timing[name] = 0.0
            continue
        with C.Elapsed() as t:
            Z = fn(Xz, u.cap)
        assert Z.shape[0] == len(Xz) and np.isfinite(Z).all(), (name, Z.shape)
        cache.save(u.key, name, Z, dict(seconds=t.wall, source="phase2_h"))
        timing[name] = t.wall
        C.unit_line(ITEM, f"{u.key} {name}", t.wall, t.cpu, width=int(Z.shape[1]))
    return timing


def batch_for(family: str, override: int = 0) -> int:
    """Native batch of the family's committed embedding path (02_embed.py): mantis 256, others 64."""
    if override:
        return int(override)
    return 256 if family.startswith("mantis") else 64


def embed_family(u, family: str, variant: str, args, gpu_uuid: str) -> dict:
    """Run the family's embedding worker in its own environment; return sidecar timing."""
    assert family in C.ENCODERS and variant in ("pre",) + tuple(f"twin{s}" for s in C.TWINS)
    py = ENV_PYTHON[family]
    assert py.exists(), py
    side = _emb() / f"{u.dataset}__f0" / f"embed_{family}__{variant}.json"
    if side.exists():
        return json.loads(side.read_text())
    cmd = [str(py), str(Path(__file__).resolve()), "--stage", "embed-worker",
           "--family", family, "--variant", variant, "--dataset", u.dataset,
           "--emb-dir", str(_emb()), "--batch", str(batch_for(family, args.batch))]
    if getattr(args, "confirm_heldout", False):
        cmd.append("--confirm-heldout")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid)
    if family in ("moment", "chronos"):
        from freeze_or_rocket._secrets import HF_TOKEN

        env["HF_TOKEN"] = HF_TOKEN
    print("RUN " + " ".join(cmd), flush=True)
    with C.Elapsed() as t:
        r = subprocess.run(cmd, check=False, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"embed worker {family} {variant} failed rc={r.returncode}")
    assert side.exists(), f"worker wrote no sidecar {side}"
    info = json.loads(side.read_text())
    info["wall_parent"] = t.wall
    info["cpu_parent"] = t.cpu
    print(f"EMBED {u.dataset} {family} {variant} wall={t.wall:.1f}s gpu={info.get('gpu_s', 0):.1f}s",
          flush=True)
    return info


def _save_block(ds: str, block: str, Z: np.ndarray, meta: dict) -> None:
    from freeze_or_rocket.blocks import cache

    assert Z.ndim == 2 and Z.shape[0] > 0 and Z.shape[1] > 0, (block, Z.shape)
    assert np.isfinite(Z).all(), block
    cache.save(f"{ds}__f0", block, Z, dict(meta, source="phase2_h"))


def embed_worker(args) -> None:
    """Worker process (one family, one variant, one dataset) in the family's environment."""
    family, variant, ds = args.family, args.variant, args.dataset
    assert family in C.ENCODERS
    if ds in HELDOUT_H:
        if not args.confirm_heldout:
            raise SystemExit("refusing held-out data in an embedding worker without --confirm-heldout")
    elif ds in set(HELDOUT_H2) | set(HELDOUT_W):
        raise SystemExit(f"refusing {ds}: this script is item H only (H2/W are never read here)")
    set_emb_dir(Path(args.emb_dir))
    Xz = np.load(Path(args.emb_dir) / f"{ds}__f0" / "series.npy")
    assert Xz.ndim == 3 and np.isfinite(Xz).all(), (ds, Xz.shape)
    layer, _ = READOUT[family]
    with C.Elapsed() as t:
        if family in ("mantis", "mantis_plus", "mantis_v2"):
            default, cell, gpu_s = embed_mantis_both(family, variant, Xz, "cuda", args.batch)
        elif family == "moment":
            default, cell, gpu_s = embed_moment_both(variant, Xz, "cuda", args.batch)
        elif family == "chronos":
            default, cell, gpu_s = embed_chronos_both(variant, Xz, "cuda", args.batch)
        else:
            raise ValueError(family)
    assert default.shape[0] == len(Xz) and cell.shape[0] == len(Xz), (default.shape, cell.shape)
    _save_block(ds, f"{family}__{variant}", default, dict(readout="default", layer=-1))
    _save_block(ds, f"{family}__{layer}{variant}", cell, dict(readout="chosen", layer=int(layer[1:])))
    side = Path(args.emb_dir) / f"{ds}__f0" / f"embed_{family}__{variant}.json"
    side.write_text(json.dumps(dict(family=family, variant=variant, dataset=ds,
                                    wall_s=round(t.wall, 3), cpu_s=round(t.cpu, 3),
                                    gpu_s=round(float(gpu_s), 3),
                                    default_shape=list(default.shape),
                                    cell_shape=list(cell.shape), batch=int(args.batch))))
    print("DONE", family, variant, ds, default.shape, cell.shape, f"wall={t.wall:.1f}s",
          flush=True)


def embed_mantis_both(family, variant, Xz, device, batch):
    """Default output (final CLS) and the P2 chosen cell (mean over non-CLS tokens) in one pass."""
    import torch

    from freeze_or_rocket.blocks import mantis as MB

    if variant == "pre":
        net = MB.load(family, device)
    else:
        net = MB.twin(family, int(variant[4:]), device)
    net.output_token = "combined"
    layers = net.transf_unit.transformer.layers
    n = len(layers)
    assert n == N_LAYERS[family], (family, n)
    k0 = int(READOUT[family][0][1:])
    assert k0 in C.depth_layers(n), (family, k0)
    cls_last = family == "mantis_v2"
    hooked = {}

    def hook_for(k):
        def h(_m, inp):
            hooked[k] = inp[0]
        return h

    def block_input(k):
        nxt = layers[k + 1]
        return nxt[0] if isinstance(nxt, torch.nn.ModuleList) else nxt

    hd = block_input(k0).register_forward_pre_hook(hook_for(k0))
    cls_parts, mean_cell = [], []
    torch.cuda.synchronize()
    g0 = time.perf_counter()
    try:
        with torch.no_grad():
            for c in range(Xz.shape[1]):
                for i in range(0, len(Xz), batch):
                    x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c:c + 1]),
                                        dtype=torch.float32, device=device)
                    hooked.clear()
                    fin = net(MB.resize_linear(x, 512)).float().cpu().numpy()
                    assert fin.ndim == 2 and np.isfinite(fin).all(), fin.shape
                    half = fin.shape[1] // 2
                    cls_parts.append(fin[:, :half])
                    h = hooked[k0]
                    assert h.shape[0] == fin.shape[0], (k0, h.shape, fin.shape)
                    if h.ndim == 4:      # MantisV2 carries a leading singleton dim
                        h = h[:, 0]
                    assert h.shape[1] >= 2, (k0, h.shape)
                    if cls_last:
                        mean_cell.append(h[:, :-1].float().cpu().numpy().mean(1))
                    else:
                        mean_cell.append(h[:, 1:].float().cpu().numpy().mean(1))
    finally:
        hd.remove()
        torch.cuda.synchronize()
    gpu_s = time.perf_counter() - g0
    default = np.concatenate(cls_parts, 0).astype(np.float32)
    cell = np.concatenate(mean_cell, 0).astype(np.float32)
    return default, cell, gpu_s


def embed_moment_both(variant, Xz, device, batch):
    """MOMENT default output and the L11 masked-mean cell in one forward pass (moment_worker paths)."""
    import importlib.util

    import torch

    from freeze_or_rocket._secrets import HF_TOKEN

    spec = importlib.util.spec_from_file_location(
        "moment_worker", ROOT / "src" / "audit" / "blocks" / "moment_worker.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    from momentfm.utils.masking import Masking

    m = W.build(MOMENT_CKPT, variant, device, HF_TOKEN)
    k = int(READOUT["moment"][0][1:])
    blocks = m.encoder.block
    assert 0 <= k < len(blocks), (k, len(blocks))
    hooked = {}

    def h(_mod, _inp, out):
        hooked["x"] = out[0]

    hd = blocks[k].register_forward_hook(h)
    dep, cel = [], []
    torch.cuda.synchronize()
    g0 = time.perf_counter()
    try:
        with torch.no_grad():
            for c in range(Xz.shape[1]):
                for i in range(0, len(Xz), batch):
                    x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c:c + 1]),
                                        dtype=torch.float32, device=device)
                    x, mask = W.prepare(x)
                    hooked.clear()
                    out = m(x_enc=x, input_mask=mask)
                    dep.append(out.embeddings.float().cpu().numpy())
                    pm = Masking.convert_seq_to_patch_view(mask, m.patch_len)
                    denom = pm.sum(1).clamp(min=1.0)[:, None]
                    hh = hooked["x"]
                    assert hh.shape[0] == x.shape[0] and hh.shape[1] == pm.shape[1], (hh.shape, pm.shape)
                    cel.append(((hh.float() * pm[:, :, None]).sum(1) / denom).cpu().numpy())
    finally:
        hd.remove()
        torch.cuda.synchronize()
    gpu_s = time.perf_counter() - g0
    return (np.concatenate(dep, 0).astype(np.float32), np.concatenate(cel, 0).astype(np.float32),
            gpu_s)


def embed_chronos_both(variant, Xz, device, batch):
    """Chronos default output and the L23 pre-final-norm mean cell in one forward pass."""
    import importlib.util

    import torch

    from freeze_or_rocket._secrets import HF_TOKEN

    spec = importlib.util.spec_from_file_location(
        "chronos_worker", ROOT / "src" / "audit" / "blocks" / "chronos_worker.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    ckpt, rev = CHRONOS
    p = W.build(ckpt, variant, device, HF_TOKEN, rev)
    k = int(READOUT["chronos"][0][1:])
    blocks = p.model.model.encoder.block
    assert 0 <= k < len(blocks), (k, len(blocks))
    hooked = {}

    def h(_mod, _inp, out):
        hooked["x"] = out[0]

    hd = blocks[k].register_forward_hook(h)
    dep, cel = [], []
    torch.cuda.synchronize()
    g0 = time.perf_counter()
    try:
        with torch.no_grad():
            for c in range(Xz.shape[1]):
                for i in range(0, len(Xz), batch):
                    x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + batch, c]), dtype=torch.float32)
                    if x.shape[-1] > 512:
                        x = torch.nn.functional.interpolate(x[:, None], size=512, mode="linear",
                                                            align_corners=False)[:, 0]
                    T = x.shape[-1]
                    hooked.clear()
                    e, _ = p.embed(x)
                    assert e.shape[0] == x.shape[0] and e.shape[1] >= T, (e.shape, T)
                    dep.append(e[:, :T].float().mean(1).numpy())
                    cel.append(hooked["x"][:, :T].float().mean(1).cpu().numpy())
    finally:
        hd.remove()
        torch.cuda.synchronize()
    gpu_s = time.perf_counter() - g0
    return (np.concatenate(dep, 0).astype(np.float32), np.concatenate(cel, 0).astype(np.float32),
            gpu_s)


def embed_all(u, settings, args, gpu_uuid: str, variants_override=None) -> dict:
    """All encoder cells of one dataset; returns per-unit timing."""
    out = {}
    for fam in C.ENCODERS:
        vars_ = variants_for(fam, settings["w"]) if variants_override is None else list(variants_override)
        for var in vars_:
            out[f"{fam}__{var}"] = embed_family(u, fam, var, args, gpu_uuid)
    return out


# ================================================================================== probe
def _alpha_smallest_tie(K_SS, K_ES, yS, classes):
    """Ridge strength by closed-form LOO; ties go to the smaller ridge strength (addendum 3 s3)."""
    from freeze_or_rocket import probe_linear as PL

    classes = np.asarray(classes)
    Y = PL._onehot(yS, classes)
    ymean = Y.mean(0, keepdims=True)
    Yc = Y - ymean
    KS, _ = PL.center_grams(K_SS, K_ES)
    lam, U = np.linalg.eigh(0.5 * (KS + KS.T))
    lam = np.clip(lam, 0.0, None)
    loo = PL.loo_errors(KS, Yc, PL.ALPHA_GRID, eig=(lam, U))
    m = float(np.nanmin(loo))
    tol = PL.TIE_RTOL * abs(m) + 1e-300
    cand = np.flatnonzero(loo <= m + tol)
    assert cand.size, loo
    j = int(cand[0])                       # ALPHA_GRID is ascending: smallest alpha on a tie
    j_repo = int(PL._select(loo[None, :], [1.0], PL.ALPHA_GRID)[1])
    return float(PL.ALPHA_GRID[j]), float(PL.ALPHA_GRID[j_repo])


def predict_primary(up, G, w=None):
    """Primary probe rows (one per support draw) with the addendum tie rule; G None -> R alone."""
    from freeze_or_rocket import probe_linear as PL

    rows = []
    for n, d, s in up.settings:
        yS = up.yP[s]
        R_SS, R_ES = up.R.sub(s)
        with C.Elapsed() as t:
            if G is None:
                alpha, alpha_repo = _alpha_smallest_tie(R_SS, R_ES, yS, up.u.classes)
                r = PL.fit_predict(R_SS, R_ES, yS, up.u.classes, fixed_alpha=alpha)
            else:
                X_SS, X_ES = G.sub(s)
                assert w is not None and 0.0 <= float(w) <= 1.0
                KS = float(w) * R_SS + (1.0 - float(w)) * X_SS
                KE = float(w) * R_ES + (1.0 - float(w)) * X_ES
                alpha, alpha_repo = _alpha_smallest_tie(KS, KE, yS, up.u.classes)
                r = PL.fit_predict(R_SS, R_ES, yS, up.u.classes, X_SS, X_ES, fixed_w=float(w),
                                   fixed_alpha=alpha)
        acc, _ = up.score(r.pred)
        assert 0.0 <= acc <= 1.0 and np.isfinite(acc)
        rows.append(dict(draw=int(d), acc=acc, alpha=float(alpha), alpha_repo_tie=float(alpha_repo),
                         tie_rule_diff=int(not np.isclose(alpha, alpha_repo)),
                         w=float(r.w), sec=float(t.cpu)))
    assert len(rows) == len(up.settings)
    return rows


def alone_rows(u, preps, draws, n, alphas) -> list[dict]:
    """MiniRocket / MultiRocket / MR-Hydra alone with aeon's default RidgeClassifierCV (P4 path)."""
    from sklearn.linear_model import RidgeClassifierCV

    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.units import draw_support

    nF = len(u.yF)
    rows = []
    for name, key in (("minirocket", "R"), ("multirocket", "multirocket"), ("mr_hydra", "mr_hydra")):
        X = preps[key]
        for d in range(draws):
            s = draw_support(u.yF, u.classes, n, d)
            with C.Elapsed() as t:
                clf = RidgeClassifierCV(alphas=tuple(alphas)).fit(X[s], u.yF[s])
                pred = clf.predict(X[nF:][u.probeE])
            assert pred.shape == u.yE[u.probeE].shape, (name, pred.shape)
            acc = accuracy(u.yE[u.probeE], pred)
            rows.append(dict(baseline=name, draw=int(d), acc=acc,
                             alpha=float(getattr(clf, "alpha_", np.nan)), sec=float(t.wall)))
    return rows


# ================================================================================== one dataset
def _prep(u, name):
    Xp, d, meta = C.guarded_block(u, name)
    assert Xp.shape[0] == len(u.yF) + len(u.yE), (name, Xp.shape)
    return Xp, int(d), int(Xp.shape[1])


def _cell_label(fam: str, readout: str) -> str:
    return f"{READOUT[fam][0]}_{READOUT[fam][1]}" if readout == "chosen" else "-"


def _block(fam: str, readout: str, variant: str) -> str:
    return default_block(fam, variant) if readout == "default" else cell_block(fam, variant)


def unit_row(**kw) -> dict:
    assert set(kw) == set(UNIT_COLS), (set(UNIT_COLS) ^ set(kw))
    return {k: kw[k] for k in UNIT_COLS}


def score_dataset(u, settings, args, out_rows: dict) -> dict:
    """All scores of one dataset (never call on held-out data without --confirm-heldout)."""
    from freeze_or_rocket.pipeline import GramSet, UnitProbe

    preps, dropped, widths = {}, {}, {}
    for name in ("R", "hydra", "quant", "multirocket", "mr_hydra"):
        preps[name], dropped[name], widths[name] = _prep(u, name)
    up = UnitProbe(u, preps["R"], device=None, budgets=(args.n,), draws=tuple(range(args.draws)),
                   support_pool=True)
    base = predict_primary(up, None)
    acc_R = float(np.mean([r["acc"] for r in base]))
    n_sup = len(up.settings[0][2])

    unit_rows = []
    for r in base:
        unit_rows.append(unit_row(dataset=u.dataset, encoder="-", readout="R", cell="-", variant="-",
                                  twin_seed=-1, draw=r["draw"], arm="R", probe="primary", w=1.0,
                                  alpha=r["alpha"], alpha_repo_tie=r["alpha_repo_tie"],
                                  tie_rule_diff=r["tie_rule_diff"], acc=r["acc"], acc_R=acc_R,
                                  n_support=n_sup, n_eval=len(up.yE),
                                  guard_dropped=dropped["R"], width=widths["R"], twin_arm="on",
                                  sec=r["sec"]))
    b_rows, fuse_rows = [], []
    for fam in C.ENCODERS:
        w_pre = float(settings["w"][(fam, "pre")])
        w_twin = float(settings["w"][(fam, "twin")])
        vars_ = variants_for(fam, settings["w"])
        blocks = {r: _prep(u, _block(fam, r, "pre")) for r in READOUTS}
        twin_blocks = {v: {r: _prep(u, _block(fam, r, v)) for r in READOUTS} for v in vars_[1:]}
        for readout in READOUTS:
            cell = _cell_label(fam, readout)
            Xp_pre, drop_pre, width_pre = blocks[readout]
            G = GramSet(Xp_pre, up.P, up.Erows, None)
            pre = predict_primary(up, G, w_pre)
            for r in pre:
                unit_rows.append(unit_row(dataset=u.dataset, encoder=fam, readout=readout, cell=cell,
                                          variant="pre", twin_seed=-1, draw=r["draw"], arm="fused",
                                          probe="primary", w=w_pre, alpha=r["alpha"],
                                          alpha_repo_tie=r["alpha_repo_tie"],
                                          tie_rule_diff=r["tie_rule_diff"], acc=r["acc"],
                                          acc_R=acc_R, n_support=n_sup, n_eval=len(up.yE),
                                          guard_dropped=drop_pre, width=width_pre, twin_arm="on",
                                          sec=r["sec"]))
            learned, _ = up.run(G, arms=("fused",))
            assert len(learned) == args.draws
            learned_acc = []
            for r in learned:
                learned_acc.append(r["acc"])
                unit_rows.append(unit_row(dataset=u.dataset, encoder=fam, readout=readout, cell=cell,
                                          variant="pre", twin_seed=-1, draw=int(r["draw"]),
                                          arm="fused", probe="learned_exploratory", w=r["w"], alpha=r["alpha"],
                                          alpha_repo_tie=r["alpha"], tie_rule_diff=0, acc=r["acc"],
                                          acc_R=acc_R, n_support=int(r["n_support"]),
                                          n_eval=len(up.yE), guard_dropped=drop_pre,
                                          width=width_pre, twin_arm="on", sec=r["sec"]))
            twin_acc, twin_arm = [], "on"
            if w_twin == 1.0:
                assert fam in ("moment", "chronos"), (fam, w_twin)
                twin_arm = "off_w1"      # frozen w = 1 -> the fused arm is R alone by construction
                accR_by_draw = {r["draw"]: r["acc"] for r in base}
                for s in C.TWINS:
                    for d in range(args.draws):
                        unit_rows.append(unit_row(
                            dataset=u.dataset, encoder=fam, readout=readout, cell=cell,
                            variant=f"twin{s}", twin_seed=int(s), draw=d, arm="fused",
                            probe="primary", w=1.0, alpha=np.nan, alpha_repo_tie=np.nan,
                            tie_rule_diff=0, acc=accR_by_draw[d], acc_R=acc_R, n_support=n_sup,
                            n_eval=len(up.yE), guard_dropped=0, width=0, twin_arm="off_w1",
                            sec=0.0))
                        twin_acc.append(accR_by_draw[d])
            else:
                for s in C.TWINS:
                    var = f"twin{s}"
                    Xp_t, drop_t, width_t = twin_blocks[var][readout]
                    Gt = GramSet(Xp_t, up.P, up.Erows, None)
                    tw = predict_primary(up, Gt, w_twin)
                    for r in tw:
                        twin_acc.append(r["acc"])
                        unit_rows.append(unit_row(
                            dataset=u.dataset, encoder=fam, readout=readout, cell=cell, variant=var,
                            twin_seed=int(s), draw=r["draw"], arm="fused", probe="primary",
                            w=w_twin, alpha=r["alpha"], alpha_repo_tie=r["alpha_repo_tie"],
                            tie_rule_diff=r["tie_rule_diff"], acc=r["acc"], acc_R=acc_R,
                            n_support=n_sup, n_eval=len(up.yE), guard_dropped=drop_t,
                            width=width_t, twin_arm="on", sec=r["sec"]))
                    learned_t, _ = up.run(Gt, arms=("fused",))
                    assert len(learned_t) == args.draws
                    for r in learned_t:
                        unit_rows.append(unit_row(
                            dataset=u.dataset, encoder=fam, readout=readout, cell=cell, variant=var,
                            twin_seed=int(s), draw=int(r["draw"]), arm="fused", probe="learned_exploratory",
                            w=r["w"], alpha=r["alpha"], alpha_repo_tie=r["alpha"],
                            tie_rule_diff=0, acc=r["acc"], acc_R=acc_R,
                            n_support=int(r["n_support"]), n_eval=len(up.yE),
                            guard_dropped=drop_t, width=width_t, twin_arm="on", sec=r["sec"]))
            acc_pre = float(np.mean([r["acc"] for r in pre]))
            acc_twin = float(np.mean(twin_acc))
            acc_learned = float(np.mean(learned_acc))
            b_rows.append(dict(dataset=u.dataset, encoder=fam, readout=readout, cell=cell,
                               acc_R=acc_R, acc_pre=acc_pre, acc_twin_mean=acc_twin,
                               B_pre_points=100.0 * (acc_pre - acc_R),
                               B_twin_points=100.0 * (acc_twin - acc_R),
                               G_cond_points=100.0 * (acc_pre - acc_twin),
                               acc_learned_pre=acc_learned,
                               B_learned_pre_points=100.0 * (acc_learned - acc_R),
                               learned_probe="exploratory (addendum 3 section 7)",
                               w_pre=w_pre, w_twin=w_twin, twin_arm=twin_arm, n_draws=args.draws,
                               guard_dropped_pre=drop_pre,
                               width_default=blocks["default"][2],
                               width_chosen=blocks["chosen"][2]))
        # late fusion / stacking with the P5 frozen weight (P5's own functions)
        import p5_late_fusion as P5

        for readout in READOUTS:
            for var in vars_:
                Xp_f = blocks[readout][0] if var == "pre" else twin_blocks[var][readout][0]
                rows_fu, cpu = P5.run_unit(u, Xp_f, up)
                lam = float(settings["lam"][(fam, var)])
                col = f"acc_fuse_{lam:.2f}"
                for r in rows_fu:
                    fuse_rows.append(dict(dataset=u.dataset, encoder=fam, readout=readout,
                                          cell=_cell_label(fam, readout), variant=var,
                                          draw=int(r["draw"]), acc_R=r["acc_R"],
                                          acc_enc=r["acc_enc"], lam_frozen=lam,
                                          acc_fuse=r[col], acc_stack=r["acc_stack"],
                                          alpha_R=r["alpha_R"], alpha_enc=r["alpha_enc"],
                                          sec=float(cpu / max(len(rows_fu), 1))))
    # comparators added to R (fused arms) at the frozen weights
    base_rows = []
    for name in ("hydra", "quant", "mr_hydra"):
        G = GramSet(preps[name], up.P, up.Erows, None)
        rr = predict_primary(up, G, settings["comp"][name])
        for r in rr:
            base_rows.append(dict(dataset=u.dataset, block=name, arm="fused", draw=r["draw"],
                                  w=float(settings["comp"][name]), alpha=r["alpha"], acc=r["acc"],
                                  guard_dropped=dropped[name], width=widths[name], sec=r["sec"]))
    # alone baselines (the P4 path, on the same prepared blocks)
    block_of = {"minirocket": "R", "multirocket": "multirocket", "mr_hydra": "mr_hydra"}
    for r in alone_rows(u, preps, args.draws, args.n, ALPHAS):
        key = block_of[r["baseline"]]
        base_rows.append(dict(dataset=u.dataset, block=r["baseline"], arm="alone", draw=r["draw"],
                              w=np.nan, alpha=r["alpha"], acc=r["acc"],
                              guard_dropped=dropped[key], width=widths[key], sec=r["sec"]))
    out_rows["units"].extend(unit_rows)
    out_rows["baselines"].extend(base_rows)
    out_rows["fusion"].extend(fuse_rows)
    out_rows["b"].extend(b_rows)
    return dict(acc_R=acc_R, dropped=dropped, widths=widths)


# ================================================================================== run
def _check_stored_schema(path: Path, cols) -> None:
    import csv as _csv

    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, newline="") as f:
        header = next(_csv.reader(f))
    assert header == cols, f"{path}: stored header {header} != {cols}"


def _marker(ds: str, out_dir: Path | None = None) -> Path:
    return (Path(out_dir) if out_dir is not None else OUT) / "done" / f"{ds}.json"


def _repair_unmarked(datasets, out_dir: Path | None = None) -> list[str]:
    """Drop rows of datasets whose completion marker is absent (a crash between the four appends).

    The four per-dataset CSVs are appended in sequence and the marker is written last, so the marker is
    the authority. A dataset with rows but no marker is incomplete and its rows are removed before it is
    recomputed (our own partial output; logged, never silent).
    """
    import pandas as pd

    repaired = []
    od = Path(out_dir) if out_dir is not None else OUT
    for ds in datasets:
        if _marker(ds, od).exists():
            continue
        touched = False
        for name, key in (("h_units.csv", "dataset"), ("h_baselines.csv", "dataset"),
                          ("h_fusion.csv", "dataset"), ("h_b.csv", "dataset")):
            p = od / name
            if not p.exists() or p.stat().st_size == 0:
                continue
            df = pd.read_csv(p)
            if key not in df.columns or not (df[key].astype(str) == ds).any():
                continue
            df = df[df[key].astype(str) != ds]
            tmp = p.with_name(p.name + ".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, p)
            touched = True
        if touched:
            repaired.append(ds)
            print(f"REPAIR {ds}: removed partial rows (no completion marker), recomputing", flush=True)
    return repaired


def run(args) -> None:
    settings = frozen_settings()
    assert_alphagrid()
    assert args.n == 5 and args.draws == 10, (args.n, args.draws)
    assert abs(args.validity_tol - 0.15) < 1e-12, args.validity_tol
    assert DELTA == 1.00 and LEAD_W == 0.90, (DELTA, LEAD_W)
    guard_confirm(args, args.datasets or list(HELDOUT_H))
    datasets = list(args.datasets or HELDOUT_H)
    assert len(datasets) == 12 and len(set(datasets)) == 12
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "done").mkdir(parents=True, exist_ok=True)
    for name, cols in (("h_units.csv", UNIT_COLS), ("h_baselines.csv", BASE_COLS),
                       ("h_fusion.csv", FUSE_COLS), ("h_b.csv", B_COLS)):
        _check_stored_schema(OUT / name, cols)
    set_emb_dir(Path(args.emb_dir))
    _repair_unmarked(datasets)
    t_run = time.time()
    budget = C.Budget(args.cap_cpu_hours, label=ITEM, gpu_cap_hours=args.cap_gpu_hours)
    seen_cpu, seen_gpu = [], []
    stopped = None
    try:
        lock = acquire_gpu_lock(args.gpu_uuid)
        try:
            for ds in datasets:
                if _marker(ds).exists():
                    print(f"SKIP {ds} (stored)", flush=True)
                    continue
                est_cpu = max(args.first_unit_cpu_prior_s, max(seen_cpu) if seen_cpu else 0.0)
                est_gpu = max(args.first_unit_gpu_prior_s, max(seen_gpu) if seen_gpu else 0.0)
                try:
                    budget.check(est_cpu=est_cpu, est_gpu=est_gpu)
                except C.CapReached as e:
                    stopped = str(e)
                    print(f"STOP {e}", flush=True)
                    break
                u = heldout_unit(ds)
                out_rows = dict(units=[], baselines=[], fusion=[], b=[])
                with C.Elapsed() as t:
                    ensure_series(u)
                    cpu_blocks(u, args)
                    emb = embed_all(u, settings, args, args.gpu_uuid)
                    info = score_dataset(u, settings, args, out_rows)
                gpu_s = float(sum(v.get("gpu_s", 0.0) for v in emb.values()))
                worker_cpu = float(sum(v.get("cpu_s", 0.0) for v in emb.values()))
                C.append_rows(OUT / "h_units.csv", out_rows["units"])
                C.append_rows(OUT / "h_baselines.csv", out_rows["baselines"])
                C.append_rows(OUT / "h_fusion.csv", out_rows["fusion"])
                C.append_rows(OUT / "h_b.csv", out_rows["b"])
                _marker(ds).write_text(json.dumps(dict(dataset=ds, wall_s=round(t.wall, 3),
                                                       parent_cpu_s=round(t.cpu, 3),
                                                       worker_cpu_s=round(worker_cpu, 3),
                                                       gpu_s=round(gpu_s, 3),
                                                       rows={k: len(v) for k, v in out_rows.items()})))
                budget.add(wall=t.wall, cpu=t.cpu + worker_cpu, gpu=gpu_s)
                seen_cpu.append(t.cpu + worker_cpu)
                seen_gpu.append(gpu_s)
                C.unit_line(ITEM, f"{ds}__f0", t.wall, t.cpu + worker_cpu, gpu_s=round(gpu_s, 1),
                            worker_cpu_s=round(worker_cpu, 1), rows=len(out_rows["units"]),
                            guard_R=info["dropped"]["R"], guard_mrh=info["dropped"]["mr_hydra"],
                            datasets_done=sum(_marker(x).exists() for x in datasets))
        finally:
            release_gpu_lock(lock)
        print("BUDGET " + json.dumps(budget.summary()), flush=True)
        if stopped:
            print(f"STOPPED short of the full list: {stopped}", flush=True)
            _append_results_jsonl(dict(run_id="phase2_H", exp_id="phase2_H", status="cap_stop",
                                       duration_sec=int(time.time() - t_run),
                                       params=budget.summary(), notes=stopped))
            return
        if sum(_marker(x).exists() for x in datasets) < 12:
            print("STATS skipped: not all 12 datasets stored", flush=True)
            return
        collect_b(OUT)
        with C.Elapsed() as tv:
            v = validity(args)
        budget.add(wall=tv.wall, cpu=tv.cpu)
        print("BUDGET " + json.dumps(budget.summary()), flush=True)
        stats(args, c2_assessable=bool(v["passed"]))
    except Exception as e:
        _append_results_jsonl(dict(run_id="phase2_H", exp_id="phase2_H", status="error",
                                   duration_sec=int(time.time() - t_run),
                                   params=budget.summary(), notes=repr(e)[:500]))
        raise
    _append_results_jsonl(dict(
        run_id="phase2_H", exp_id="phase2_H", status="ok",
        duration_sec=int(time.time() - t_run), params=budget.summary(),
        notes="Collection H, one run per user authorisation 2026-12-01; addendum 3 frozen at "
              "acd09195. Source results/phase2/H/."))


def acquire_gpu_lock(uuid: str):
    """Approved UUID, free check BY INDEX (the host's UUID query errors), O_EXCL lock file."""
    from freeze_or_rocket.common import GPU_UUID

    assert uuid in C.ALLOWED_GPUS, f"unapproved GPU UUID {uuid}"
    idx = {v: k for k, v in GPU_UUID.items()}[uuid]
    r = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi -i {idx} rc={r.returncode}: {r.stderr.strip()[:200]}")
    used, util = (int(float(v)) for v in r.stdout.strip().splitlines()[0].split(","))
    if not (used < 1024 and util == 0):
        raise RuntimeError(f"GPU {idx} not free: memory.used={used} MiB utilization={util}%")
    lock_dir = ROOT / "results" / "logs" / "gpu_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_dir / f"{uuid}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}".encode())
    os.close(fd)
    print(f"GPU {idx} free ({used} MiB, {util}%); lock {lock}", flush=True)
    return lock


def release_gpu_lock(lock) -> None:
    Path(lock).unlink(missing_ok=True)


def _append_results_jsonl(rec: dict) -> None:
    import fcntl

    path = ROOT / "experiments" / "results.jsonl"
    rec = dict(run_id=rec["run_id"], exp_id=rec["exp_id"],
               timestamp=time.strftime("%Y-%m-%d"), gpu=rec.get("gpu"),
               params=rec.get("params", {}), metrics=rec.get("metrics", {}),
               duration_sec=int(rec.get("duration_sec", 0)), status=rec["status"],
               notes=rec.get("notes", ""))
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


# ================================================================================== collect + stats
def collect_b(out_dir: Path = OUT):
    import pandas as pd

    units = pd.read_csv(out_dir / "h_units.csv")
    rows = []
    for ds in HELDOUT_H:
        sub = units[units.dataset == ds]
        if not len(sub):
            continue
        r = sub[(sub.readout == "R")].sort_values("draw")
        assert len(r) == 10 and r.draw.nunique() == 10, (ds, len(r))
        acc_R = float(r.acc.mean())
        for fam in C.ENCODERS:
            widths = {}
            for readout in READOUTS:
                wd = sub[(sub.encoder == fam) & (sub.readout == readout) & (sub.variant == "pre")
                         & (sub.probe == "primary")]
                assert len(wd) == 10, (ds, fam, readout, len(wd))
                widths[readout] = int(wd.width.iloc[0])
            for readout in READOUTS:
                p = sub[(sub.encoder == fam) & (sub.readout == readout) & (sub.variant == "pre")
                        & (sub.probe == "primary")]
                assert p.draw.nunique() == 10, (ds, fam, readout, len(p))
                acc_pre = float(p.acc.mean())
                tw = sub[(sub.encoder == fam) & (sub.readout == readout) & (sub.variant != "pre")
                         & (sub.probe == "primary")]
                assert len(tw) == 50, (ds, fam, readout, len(tw))
                acc_twin = float(tw.acc.mean())
                lr = sub[(sub.encoder == fam) & (sub.readout == readout) & (sub.variant == "pre")
                         & (sub.probe == "learned_exploratory")]
                assert len(lr) == 10, (ds, fam, readout, len(lr))
                acc_learned = float(lr.acc.mean())
                twin_arm = str(tw.twin_arm.iloc[0])
                rows.append(dict(dataset=ds, encoder=fam, readout=readout,
                                 cell=str(p.cell.iloc[0]), acc_R=acc_R, acc_pre=acc_pre,
                                 acc_twin_mean=acc_twin,
                                 B_pre_points=100.0 * (acc_pre - acc_R),
                                 B_twin_points=100.0 * (acc_twin - acc_R),
                                 G_cond_points=100.0 * (acc_pre - acc_twin),
                                 acc_learned_pre=acc_learned,
                                 B_learned_pre_points=100.0 * (acc_learned - acc_R),
                                 learned_probe="exploratory (addendum 3 section 7)",
                                 w_pre=float(p.w.iloc[0]), w_twin=float(tw.w.iloc[0]),
                                 twin_arm=twin_arm, n_draws=10,
                                 guard_dropped_pre=int(p.guard_dropped.iloc[0]),
                                 width_default=int(widths["default"]),
                                 width_chosen=int(widths["chosen"])))
    C.write_csv(out_dir / "h_b.csv", rows)
    assert len(rows) == 12 * 10, len(rows)
    return rows


def _test_family(B, groups, deltas):
    """C1/C2 rule of addendum 3 section 5 (p1_power.test_family, unchanged)."""
    import p1_power as P1

    return P1.test_family(B, groups, ALPHA, N_FLIPS, FLIP_SEED, N_BOOT, BCA_SEED, tuple(deltas))


def stats(args, c2_assessable: bool | None = None, out_dir: Path | None = None,
          frozen_check: bool = True) -> None:
    import pandas as pd

    from freeze_or_rocket import metrics as M

    od = Path(out_dir) if out_dir is not None else OUT
    if frozen_check:
        assert args.n == 5 and args.draws == 10, (args.n, args.draws)
        assert_alphagrid()
    if c2_assessable is None:                 # --stats standalone: the gate comes from h_validity.csv
        c2_assessable = _validity_gate(od)
    rows = collect_b(od)
    df = pd.DataFrame(rows)
    tests = [(fam, readout) for fam in C.ENCODERS for readout in READOUTS]
    B = np.empty((len(tests), 12))
    for i, (fam, readout) in enumerate(tests):
        sub = df[(df.encoder == fam) & (df.readout == readout)].sort_values("dataset")
        assert len(sub) == 12, (fam, readout, len(sub))
        B[i] = sub.B_pre_points.to_numpy(float)
    assert np.isfinite(B).all()
    p, rejected, upper, lower = _test_family(B, [list(range(FAMILY_SIZE))], (DELTA,))
    padj = M.holm(p)
    rank = np.empty(len(p), int)
    rank[np.argsort(p)] = np.arange(1, len(p) + 1)
    c1 = (padj < ALPHA) & (lower > 0.0)
    c2 = (upper[DELTA] < DELTA) & bool(c2_assessable)   # addendum 3 section 6 gate: C2 not assessable
    out = []
    for i, (fam, readout) in enumerate(tests):
        if not c2_assessable:
            outcome = "not assessable (validity check failed)"
        elif c1[i] and c2[i]:
            outcome = "both"
        elif c1[i]:
            outcome = "gain shown"
        elif c2[i]:
            outcome = "gain below Delta shown"
        else:
            outcome = "undetermined"
        out.append(dict(encoder=fam, readout=readout, n_datasets=12, mean_B_pre_points=float(B[i].mean()),
                        mean_B_twin_points=float(df[(df.encoder == fam) & (df.readout == readout)]
                                                 .B_twin_points.mean()),
                        mean_G_cond_points=float(df[(df.encoder == fam) & (df.readout == readout)]
                                                 .G_cond_points.mean()),
                        p_signflip=float(p[i]), p_holm=float(padj[i]), holm_rank=int(rank[i]),
                        holm_level=float(1.0 - ALPHA / (FAMILY_SIZE - int(rank[i]) + 1)),
                        bca_lo=float(lower[i]), bca_hi=float(upper[DELTA][i]), delta=float(DELTA),
                        C1=bool(c1[i]), C2=bool(c2[i]), outcome=outcome,
                        c2_assessable=bool(c2_assessable),
                        source="results/phase2/H/h_b.csv [derived here]"))
    C.write_csv(od / "h_c1c2.csv", out)
    # per-encoder reporting (addendum 3 section 5 lists outcomes per encoder; the test family is
    # encoder x readout). Both readouts are reported; disagreement is stated, never resolved silently.
    enc_rows = []
    for fam in C.ENCODERS:
        sub = [r for r in out if r["encoder"] == fam]
        assert len(sub) == 2, (fam, len(sub))
        o = {r["readout"]: r["outcome"] for r in sub}
        if o["default"] == o["chosen"]:
            combined = o["default"]
        else:
            combined = "readout-dependent (see h_c1c2.csv)"
        enc_rows.append(dict(encoder=fam, outcome_default=o["default"],
                             outcome_chosen=o["chosen"], outcome_per_encoder=combined,
                             rule="identical labels -> that label; otherwise stated as readout-dependent",
                             source="results/phase2/H/h_c1c2.csv [derived here]"))
    C.write_csv(od / "h_c1c2_encoder.csv", enc_rows)
    # C3: best encoder-readout pair by mean B_pre; D = acc(MR-Hydra alone) - acc(R + E_pre)
    base = pd.read_csv(od / "h_baselines.csv")
    mrh = base[(base.block == "mr_hydra") & (base.arm == "alone")]
    assert mrh.dataset.nunique() == 12 and len(mrh) == 120, (mrh.dataset.nunique(), len(mrh))
    mrh_acc = mrh.groupby("dataset").acc.mean()
    best = int(np.argmax(B.mean(1)))
    fam, readout = tests[best]
    pre = df[(df.encoder == fam) & (df.readout == readout)].set_index("dataset")
    pre = pre.reindex(HELDOUT_H)
    D = np.array([100.0 * (float(mrh_acc[ds]) - float(pre.loc[ds, "acc_pre"])) for ds in HELDOUT_H])
    lo, hi = M.bca_ci(D, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
    ci = M.mean_ci(D, n_boot=N_BOOT, seed=PERCENTILE_SEED)
    pD = M.signflip_test(D, n_flips=N_FLIPS, seed=FLIP_SEED)
    c3_rows = [dict(encoder=fam, readout=readout, n_datasets=12, mean_D_points=float(D.mean()),
                    bca_lo95=float(lo), bca_hi95=float(hi), lo95=ci["lo95"], hi95=ci["hi95"],
                    p_signflip=float(pD), C3=bool(lo > 0.0), confirmatory=True,
                    selection="largest mean B_pre over the 10 tests; ties by encoder order then "
                              "default before chosen [derived here, fixed before any H score]",
                    source="results/phase2/H/h_b.csv, h_baselines.csv")]
    # the other nine pairs, reported for audit only (same interval rule; not confirmatory)
    for j, (f2, r2) in enumerate(tests):
        if j == best:
            continue
        pr = df[(df.encoder == f2) & (df.readout == r2)].set_index("dataset").reindex(HELDOUT_H)
        D2 = np.array([100.0 * (float(mrh_acc[ds]) - float(pr.loc[ds, "acc_pre"]))
                       for ds in HELDOUT_H])
        lo2, hi2 = M.bca_ci(D2, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
        ci2 = M.mean_ci(D2, n_boot=N_BOOT, seed=PERCENTILE_SEED)
        c3_rows.append(dict(encoder=f2, readout=r2, n_datasets=12, mean_D_points=float(D2.mean()),
                            bca_lo95=float(lo2), bca_hi95=float(hi2), lo95=ci2["lo95"],
                            hi95=ci2["hi95"],
                            p_signflip=float(M.signflip_test(D2, n_flips=N_FLIPS, seed=FLIP_SEED)),
                            C3=bool(lo2 > 0.0), confirmatory=False,
                            selection="not selected; reported for audit only",
                            source="results/phase2/H/h_b.csv, h_baselines.csv [derived here]"))
    C.write_csv(od / "h_c3.csv", c3_rows)
    # comparator summaries
    comp = []
    for (block, arm), g in base.groupby(["block", "arm"], sort=True):
        per_ds = g.groupby("dataset").acc.mean()
        r = np.array([100.0 * (per_ds[ds] - df[df.dataset == ds].acc_R.iloc[0]) for ds in per_ds.index])
        bca = M.bca_ci(r, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
        comp.append(dict(block=block, arm=arm, n_datasets=int(len(per_ds)),
                         mean_acc_points=float(100.0 * per_ds.mean()),
                         B_vs_R_points=float(r.mean()), bca_lo95=float(bca[0]), bca_hi95=float(bca[1]),
                         p_signflip=float(M.signflip_test(r, n_flips=N_FLIPS, seed=FLIP_SEED)),
                         source="results/phase2/H/h_baselines.csv [derived here]"))
    C.write_csv(od / "h_comparators.csv", comp)
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(comp).round(4).to_string(index=False), flush=True)


# ================================================================================== validity
def planted_level() -> dict:
    """gamma whose P1 12-dataset true B equals Delta, and P1's predicted detection rate there.

    Both numbers come from the same committed table (`p1_power_summary.csv`, rows
    `probe=fixed_w090`, `rho=0.8`, `set_size=12`), so the strength and the rate are read at the same
    family size; the interpolation is the repo's MDB convention (linear between grid cells).
    """
    import pandas as pd

    ps = pd.read_csv(P1_POWER_SUMMARY)
    ps = ps[(ps.probe == "fixed_w090") & (ps.rho == 0.8) & (ps.set_size == 12)].sort_values("gamma")
    tb = pd.read_csv(P1_TRUE_B)
    tb = tb[(tb.probe == "fixed_w090") & (tb.rho == 0.8)].sort_values("gamma")
    assert list(ps.gamma) == list(tb.gamma), (list(ps.gamma), list(tb.gamma))
    g = ps.gamma.to_numpy(float)
    b = ps.true_B_points.to_numpy(float)
    pw = ps.power_mean.to_numpy(float)
    j = int(np.flatnonzero((b[:-1] <= DELTA) & (DELTA <= b[1:]))[0])
    assert b[j + 1] > b[j], (b, DELTA)
    w = (DELTA - b[j]) / (b[j + 1] - b[j])
    gamma_star = float(g[j] + w * (g[j + 1] - g[j]))
    rate = float(pw[j] + w * (pw[j + 1] - pw[j]))
    return dict(gamma_star=gamma_star, rate=rate, bracketing=(float(g[j]), float(g[j + 1])),
                true_B=(float(b[j]), float(b[j + 1])), power=(float(pw[j]), float(pw[j + 1])),
                true_B_96=(float(tb.true_B_points.iloc[0]), float(tb.true_B_points.iloc[-1])))


def validity(args) -> dict:
    """Addendum 3 section 6: Hydra detected on H; planted block at true B = Delta detected as P1 predicts."""
    import pandas as pd

    import p1_power as P1
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.blocks.planted import planted
    from freeze_or_rocket.pipeline import GramSet, UnitProbe

    guard_confirm(args, list(HELDOUT_H))
    assert args.n == 5 and args.draws == 10, (args.n, args.draws)
    assert abs(args.validity_tol - 0.15) < 1e-12, args.validity_tol
    assert DELTA == 1.00 and LEAD_W == 0.90
    base = pd.read_csv(OUT / "h_baselines.csv")
    b = pd.read_csv(OUT / "h_b.csv")
    hyd = base[(base.block == "hydra") & (base.arm == "fused")]
    assert hyd.dataset.nunique() == 12 and len(hyd) == 120
    acc_R = b.groupby("dataset").acc_R.first()
    Bh = np.array([100.0 * (hyd[hyd.dataset == ds].acc.mean() - acc_R[ds]) for ds in HELDOUT_H])
    lo, hi = M.bca_ci(Bh, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
    ci = M.mean_ci(Bh, n_boot=N_BOOT, seed=PERCENTILE_SEED)
    ph = M.signflip_test(Bh, n_flips=N_FLIPS, seed=FLIP_SEED)
    lvl = planted_level()
    # planted blocks on H (P1 construction, block seeds 0, 7, 42, 123, 2026 x 10 replicates)
    set_emb_dir(Path(args.emb_dir))
    Bp = {}
    accR = {}
    for ds in HELDOUT_H:
        u = heldout_unit(ds)
        Rg, _, _ = C.guarded_block(u, "R")
        up = UnitProbe(u, Rg, device=None, budgets=(args.n,), draws=tuple(range(args.draws)),
                       support_pool=True)
        base_rows = predict_primary(up, None)
        accR[ds] = float(np.mean([r["acc"] for r in base_rows]))
        y_all = np.concatenate([u.yF, u.yE])
        for seed in P1_BLOCK_SEEDS:
            U = P1.projected_r(u, seed, 128, Rg)
            for rep in range(10):
                Z = P1.cell_block(U, y_all, len(u.classes), 0.8, lvl["gamma_star"],
                                  P1.planted_seed(seed, rep))
                Xp, _, _ = C.guarded_prepare(Z, u.cap)
                G = GramSet(Xp, up.P, up.Erows, None)
                rr = predict_primary(up, G, LEAD_W)
                Bp[(int(seed), int(rep), ds)] = 100.0 * (float(np.mean([r["acc"] for r in rr]))
                                                         - accR[ds])
        print(f"VALIDITY planted {ds} done", flush=True)
    observed = []
    for seed in P1_BLOCK_SEEDS:
        B = np.array([[Bp[(int(seed), rep, ds)] for ds in HELDOUT_H] for rep in range(10)])
        _, rej, _, _ = _test_family(B, [list(range(10))], (DELTA,))
        observed.append(float(rej.mean()))
    obs = float(np.mean(observed))
    tol = float(args.validity_tol)
    row_h = dict(check="hydra_added_to_R_detected", n_datasets=12, mean_B_points=float(Bh.mean()),
                 bca_lo95=float(lo), bca_hi95=float(hi), lo95=ci["lo95"], hi95=ci["hi95"],
                 p_signflip=float(ph), passed=bool(lo > 0.0),
                 source="results/phase2/H/h_baselines.csv [derived here]")
    row_p = dict(check="planted_rho0.8_true_B_equals_delta_detected", n_datasets=12,
                 gamma_star=lvl["gamma_star"], bracketing_gammas=list(lvl["bracketing"]),
                 bracketing_true_B=list(lvl["true_B"]), bracketing_power=list(lvl["power"]),
                 p1_predicted_rate=lvl["rate"], observed_rate=obs, per_block_seed=observed,
                 tolerance=tol, passed=bool(abs(obs - lvl["rate"]) <= tol),
                 source="results/phase0/p1/p1_true_b.csv, p1_power_summary.csv + "
                        "results/phase2/H/h_b.csv [derived here]")
    C.write_csv(OUT / "h_validity.csv", [row_h, row_p])
    gate = bool(row_h["passed"] and row_p["passed"])
    C.write_csv(OUT / "h_summary.csv", [dict(item=ITEM, delta=DELTA, lead_w=LEAD_W,
                                             validity_C2_assessable=gate,
                                             hydra_check=bool(row_h["passed"]),
                                             planted_check=bool(row_p["passed"]),
                                             source="results/phase2/H/h_validity.csv")])
    print(pd.DataFrame([row_h, row_p]).round(4).to_string(index=False), flush=True)
    return dict(passed=gate, hydra=bool(row_h["passed"]), planted=bool(row_p["passed"]),
                predicted_rate=lvl["rate"], observed_rate=obs)


def _validity_gate(out_dir: Path = OUT) -> bool:
    """C2 gate from a committed h_summary.csv (used by --stats standalone)."""
    import pandas as pd

    p = out_dir / "h_summary.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: run --validity (addendum 3 section 6) before --stats; C2 cannot "
                         f"be read without the validity checks")
    df = pd.read_csv(p)
    assert len(df) == 1 and "validity_C2_assessable" in df.columns
    return bool(df.validity_C2_assessable.iloc[0])


P1_BLOCK_SEEDS = (0, 7, 42, 123, 2026)


# ================================================================================== repro check
def repro_check(args) -> None:
    """UCR audit data only: reproduce committed Phase 0 rows through the run's own code."""
    import pandas as pd

    from freeze_or_rocket.pipeline import GramSet, UnitProbe

    ds = args.repro_dataset or "ACSF1"
    guard_no_heldout([ds])
    settings = frozen_settings()
    assert_alphagrid()
    assert args.n == 5 and args.draws == 10, (args.n, args.draws)
    scratch = Path(args.scratch) / "repro"
    set_emb_dir(scratch)
    u = audit_unit(ds)
    ensure_series(u)
    cpu_blocks(u, args)
    lock = acquire_gpu_lock(args.gpu_uuid)      # the repro embeds on the GPU: same discipline as --run
    try:
        emb = {f"{fam}__pre": embed_family(u, fam, "pre", args, args.gpu_uuid) for fam in C.ENCODERS}
        emb["mantis__twin0"] = embed_family(u, "mantis", "twin0", args, args.gpu_uuid)
    finally:
        release_gpu_lock(lock)
    print(f"REPRO embeddings computed: {sorted(emb)}", flush=True)
    # 1) default outputs vs the committed embeddings (exact), chosen cells vs B5 where it exists
    for fam in C.ENCODERS:
        default = np.load(scratch / f"{ds}__f0" / f"{fam}__pre.npy")
        comp = np.load(ROOT / "data" / "emb" / f"{ds}__f0" / f"{fam}__pre.npy")
        d = float(np.abs(default - comp).max())
        print(f"REPRO {ds} {fam} default output vs committed: max|diff|={d:.3g}")
        assert d == 0.0, (fam, d)
        cell = np.load(scratch / f"{ds}__f0" / f"{fam}__L{READOUT[fam][0][1:]}pre.npy")
        b5name = {"moment": "moment__L11pre", "mantis_plus": "mantis_plus__L1pre"}.get(fam)
        if b5name:
            b5 = np.load(ROOT / "data" / "emb" / f"{ds}__f0" / f"{b5name}.npy")
            if b5.shape == cell.shape:
                dc = float(np.abs(cell - b5).max())
            else:
                dc = float(np.abs(cell - b5[:, b5.shape[1] // 2:]).max())
            print(f"REPRO {ds} {fam} chosen cell vs committed B5: max|diff|={dc:.3g} "
                  f"(float32 mean ordering; reported, not asserted)")
    # 2) R alone vs the committed audit rows
    preps, dropped, widths = {}, {}, {}
    for name in ("R", "hydra", "quant", "multirocket", "mr_hydra"):
        Xp, d, meta = C.guarded_block(u, name)
        preps[name], dropped[name], widths[name] = Xp, int(d), int(Xp.shape[1])
    up = UnitProbe(u, preps["R"], device=None, budgets=(args.n,), draws=tuple(range(args.draws)),
                   support_pool=True)
    base = predict_primary(up, None)
    src = pd.read_csv(ROOT / "results" / "audit" / f"{ds}__f0" / "R.csv")
    src = src[(src.probe == "linear") & (src.arm == "R") & (src.n.astype(str) == str(args.n))]
    src = src.sort_values("draw")
    assert len(src) == args.draws
    diff = float(np.max(np.abs(np.array([r["acc"] for r in base]) - src.acc.to_numpy(float))))
    print(f"REPRO {ds} R alone vs results/audit R.csv: max|diff|={diff:.3g}")
    assert diff <= 1e-9, diff
    tie = sum(r["tie_rule_diff"] for r in base)
    print(f"REPRO {ds} R alone: addendum tie rule vs repo tie rule differing fits = {tie}")
    # 3) default + chosen fused rows vs the committed P2 rows
    for fam in C.ENCODERS:
        w = settings["w"][(fam, "pre")]
        for readout in READOUTS:
            if readout == "default":
                Xp = np.load(scratch / f"{ds}__f0" / f"{fam}__pre.npy")
                cellname = "default"
            else:
                b5name = {"moment": "moment__L11pre", "mantis_plus": "mantis_plus__L1pre"}.get(fam)
                if b5name:            # P2 scored these cells from the committed B5 block
                    src_arr = np.load(ROOT / "data" / "emb" / f"{ds}__f0" / f"{b5name}.npy")
                    if src_arr.shape != np.load(scratch / f"{ds}__f0" /
                                                f"{fam}__L{READOUT[fam][0][1:]}pre.npy").shape:
                        half = src_arr.shape[1] // 2
                        src_arr = src_arr[:, half:]
                    Xp = src_arr
                else:
                    Xp = np.load(scratch / f"{ds}__f0" / f"{fam}__L{READOUT[fam][0][1:]}pre.npy")
                cellname = f"{READOUT[fam][0]}_{READOUT[fam][1]}"
            Xg, bp, drop = C.guarded_prepare(np.asarray(Xp), u.cap)
            G = GramSet(Xg, up.P, up.Erows, None)
            rows = predict_primary(up, G, w)
            k2 = pd.read_csv(ROOT / "results" / "phase0" / "p2" / f"p2_cells_{fam}.csv")
            k2 = k2[(k2.dataset == ds) & (k2.variant == "pre") & (k2.cell == cellname)]
            assert len(k2) == 1, (ds, fam, cellname, len(k2))
            d = abs(float(np.mean([r["acc"] for r in rows])) - float(k2.acc_fused.iloc[0]))
            print(f"REPRO {ds} {fam} [{readout}] fused@w={w} vs P2 {cellname}: |diff|={d:.3g} "
                  f"(guard_dropped={drop})")
            assert d <= 1e-9, (fam, readout, d)
    # 4) comparator fused rows vs N1 (Hydra/QUANT) and X28 (MR-Hydra).
    #    N1 and X28 stored *unguarded* prepared blocks; this run uses the Phase 0 guard (addendum 3
    #    section 8). Both are checked: the unguarded path must reproduce the committed rows exactly,
    #    and the guarded-vs-unguarded difference is reported.
    from freeze_or_rocket.pipeline import prepared_block

    for name, ref in (("hydra", ROOT / "results" / "n" / "units" / f"{ds}__f0.csv"),
                      ("quant", ROOT / "results" / "n" / "units" / f"{ds}__f0.csv"),
                      ("mr_hydra", ROOT / "results" / "phase0" / "p3" / "mrh_units" / f"{ds}__f0.csv")):
        w = settings["comp"][name]
        ref_df = pd.read_csv(ref)
        col = "block" if "block" in ref_df.columns else "family"
        ref_df = ref_df[(ref_df[col] == name) & (ref_df.arm == "fused")
                        & np.isclose(pd.to_numeric(ref_df.fixed_w, errors="coerce"), w)]
        ref_df = ref_df[ref_df.n.astype(str) == str(args.n)].sort_values("draw")
        assert len(ref_df) == args.draws, (name, len(ref_df))
        ref_acc = ref_df.acc.to_numpy(float)
        Xraw, _ = prepared_block(u, name)          # unguarded, as N1 / X28 stored it
        rows_u = predict_primary(up, GramSet(Xraw, up.P, up.Erows, None), w)
        du = float(np.max(np.abs(np.array([r["acc"] for r in rows_u]) - ref_acc)))
        rows_g = predict_primary(up, GramSet(preps[name], up.P, up.Erows, None), w)
        dg = float(np.max(np.abs(np.array([r["acc"] for r in rows_g]) - ref_acc)))
        print(f"REPRO {ds} {name} fused@w={w} vs {ref.relative_to(ROOT)}: unguarded max|diff|={du:.3g}"
              f" (exact), guarded max|diff|={dg:.3g} (guard_dropped={dropped[name]}, "
              f"width {widths[name]} vs {Xraw.shape[1]})")
        assert du <= 1e-9, (name, du)
    # 5) alone baselines vs the committed P4 rows
    al = alone_rows(u, preps, args.draws, args.n, ALPHAS)
    p4 = pd.read_csv(ROOT / "results" / "phase0" / "p4" / "p4_units.csv")
    p4 = p4[p4.dataset == ds]
    for name in ("minirocket", "multirocket", "mr_hydra"):
        ref = p4[p4.baseline == name].sort_values("draw")
        assert len(ref) == args.draws, (name, len(ref))
        got = np.array([r["acc"] for r in al if r["baseline"] == name])
        d = float(np.max(np.abs(got - ref.acc.to_numpy(float))))
        print(f"REPRO {ds} {name} alone vs p4_units.csv: max|diff|={d:.3g}")
        assert d <= 1e-9, (name, d)
    # 6) twin embedding builder, the twin readout row, and the P5 late-fusion/stacking path
    tw_def = np.load(scratch / f"{ds}__f0" / "mantis__twin0.npy")
    tw_comm = np.load(ROOT / "data" / "emb" / f"{ds}__f0" / "mantis__twin0.npy")
    dt = float(np.abs(tw_def - tw_comm).max())
    print(f"REPRO {ds} mantis twin0 default output vs committed: max|diff|={dt:.3g}")
    assert dt == 0.0, dt
    for readout in READOUTS:
        arr = (tw_def if readout == "default"
               else np.load(scratch / f"{ds}__f0" / f"mantis__L{READOUT['mantis'][0][1:]}twin0.npy"))
        Xg, bp, drop = C.guarded_prepare(np.asarray(arr), u.cap)
        rows = predict_primary(up, GramSet(Xg, up.P, up.Erows, None), float(settings["w"][("mantis",
                                                                                          "twin")]))
        cellname = "default" if readout == "default" else f"{READOUT['mantis'][0]}_{READOUT['mantis'][1]}"
        p2 = pd.read_csv(ROOT / "results" / "phase0" / "p2" / "p2_cells_mantis.csv")
        p2 = p2[(p2.dataset == ds) & (p2.variant == "twin0") & (p2.cell == cellname)]
        assert len(p2) == 1, (ds, readout, cellname, len(p2))
        dd = abs(float(np.mean([r["acc"] for r in rows])) - float(p2.acc_fused.iloc[0]))
        print(f"REPRO {ds} mantis twin0 [{readout}] fused@w=0.9 vs P2: |diff|={dd:.3g}")
        assert dd <= 1e-9, (readout, dd)
    # P5 late fusion / stacking path, replayed on the same guarded block
    import p5_late_fusion as P5

    Xf, drop_f, _ = _prep(u, "mantis__twin0")
    rows_fu, cpu_fu = P5.run_unit(u, Xf, up)
    p5 = pd.read_csv(ROOT / "results" / "phase0" / "p5" / "p5_units.csv")
    p5 = p5[(p5.dataset == ds) & (p5.encoder == "mantis") & (p5.variant == "twin0")]
    p5 = p5.sort_values("draw")
    assert len(p5) == args.draws == len(rows_fu), (len(p5), len(rows_fu))
    for col in ("acc_R", "acc_enc", "acc_fuse_0.70", "acc_stack"):
        got = np.array([r[col] for r in rows_fu])
        d = float(np.max(np.abs(got - p5[col].to_numpy(float))))
        print(f"REPRO {ds} mantis twin0 P5 {col} vs p5_units.csv: max|diff|={d:.3g}")
        assert d <= 1e-9, (col, d)
    print(f"REPRO {ds} PASS widths={{'R': {widths['R']}, 'hydra': {widths['hydra']}, "
          f"'quant': {widths['quant']}, 'multirocket': {widths['multirocket']}, "
          f"'mr_hydra': {widths['mr_hydra']}}} guard_dropped={dropped}", flush=True)


# ================================================================================== measure unit
def measure_unit(args) -> None:
    """One audit-set dataset through the complete unit path, scratch cache; cost measurement only."""
    ds = args.measure_unit
    guard_no_heldout([ds])
    settings = frozen_settings()
    scratch = Path(args.scratch) / "measure" / ds
    set_emb_dir(scratch)
    u = audit_unit(ds)
    print(f"MEASURE {ds} F={len(u.yF)} E={len(u.yE)} T={u.XF.shape[2]} classes={len(u.classes)}",
          flush=True)
    lock = acquire_gpu_lock(args.gpu_uuid)
    node = dict(dataset=ds, n_fit=int(len(u.yF)), n_eval=int(len(u.yE)), T=int(u.XF.shape[2]),
                n_classes=int(len(u.classes)))
    rows = {}
    try:
        with C.Elapsed() as t:
            ensure_series(u)
        node["series_wall_s"] = t.wall
        with C.Elapsed() as t:
            cpu_blocks(u, args)
        node["cpu_blocks_wall_s"] = t.wall
        node["cpu_blocks_cpu_s"] = t.cpu
        with C.Elapsed() as t:
            emb = embed_all(u, settings, args, args.gpu_uuid)
        node["embed_wall_s"] = t.wall
        node["embed_cpu_s"] = t.cpu
        node["embed_gpu_s"] = float(sum(v.get("gpu_s", 0.0) for v in emb.values()))
        out_rows = dict(units=[], baselines=[], fusion=[], b=[])
        with C.Elapsed() as t:
            info = score_dataset(u, settings, args, out_rows)
        node["score_wall_s"] = t.wall
        node["score_cpu_s"] = t.cpu
        node["widths"] = info["widths"]
        node["guard_dropped"] = info["dropped"]
        node["rows"] = {k: len(v) for k, v in out_rows.items()}
        node["total_wall_s"] = (node["series_wall_s"] + node["cpu_blocks_wall_s"]
                                + node["embed_wall_s"] + node["score_wall_s"])
        node["total_cpu_s"] = (node["cpu_blocks_cpu_s"] + node["embed_cpu_s"]
                               + node["score_cpu_s"])
    finally:
        release_gpu_lock(lock)
    path = Path(args.scratch) / "measure" / f"measure_{ds}.json"
    path.write_text(json.dumps(node, indent=1))
    print("MEASURE " + json.dumps({k: v for k, v in node.items() if not isinstance(v, dict)},
                                  indent=1), flush=True)
    print(f"MEASURE json {path}", flush=True)


# ================================================================================== dry run
def dry_run(args) -> None:
    """Synthetic unit through the whole path (no models, no GPU) and the guard/stat machinery."""
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.pipeline import UnitProbe
    from freeze_or_rocket.units import Unit

    assert DELTA == 1.00 and LEAD_W == 0.90
    assert len(HELDOUT_H) == 12 and len(HELDOUT_H2) == 15 and len(HELDOUT_W) == 3
    assert not (set(HELDOUT_H) & set(HELDOUT_H2))
    # guards
    try:
        guard_confirm(argparse.Namespace(confirm_heldout=False), list(HELDOUT_H))
        raise AssertionError("guard did not refuse held-out data without --confirm-heldout")
    except SystemExit:
        pass
    try:
        guard_confirm(argparse.Namespace(confirm_heldout=True), list(HELDOUT_H)[:-1] + ["Tools2"])
        raise AssertionError("guard did not refuse a changed dataset list")
    except SystemExit:
        pass
    guard_confirm(argparse.Namespace(confirm_heldout=True), list(HELDOUT_H))
    try:
        guard_no_heldout(["ACSF1", HELDOUT_H[0]])
        raise AssertionError("preparation guard did not refuse held-out data")
    except SystemExit:
        pass
    # the addendum tie rule picks the smaller alpha on an exact tie
    from freeze_or_rocket import probe_linear as _PL

    a1, a2 = _alpha_smallest_tie(np.eye(4), np.eye(4)[:2], np.array([0, 0, 1, 1]),
                                 np.array([0, 1]))
    assert a1 in tuple(float(x) for x in _PL.ALPHA_GRID)
    assert a1 <= a2, (a1, a2)
    print(f"DRY tie-rule check: chosen alpha={a1}, repo-rule alpha={a2}")
    # synthetic unit through the scoring path with injected blocks
    rng = np.random.default_rng(args.seed)
    yF = np.repeat(np.arange(2), 6).astype(np.int64)
    yE = np.tile([0, 1], 6).astype(np.int64)
    u = Unit(args.dry_dataset, 0, "A", np.zeros((len(yF), 1, 16), np.float32), yF,
             np.zeros((len(yE), 1, 16), np.float32), yE, None, None, np.arange(len(yF)),
             np.arange(2))
    fake = {}
    for name, w in (("R", 32), ("hydra", 16), ("quant", 12), ("multirocket", 40), ("mr_hydra", 48)):
        fake[name] = rng.normal(size=(len(yF) + len(yE), w)).astype(np.float32)
    for fam in C.ENCODERS:
        for var in ("pre",) + tuple(f"twin{s}" for s in C.TWINS):
            fake[f"{fam}__{var}"] = rng.normal(size=(len(yF) + len(yE), 12)).astype(np.float32)
            fake[cell_block(fam, var)] = rng.normal(size=(len(yF) + len(yE), 12)).astype(np.float32)
    orig = C.guarded_block
    C.guarded_block = lambda uu, name: (fake[name].copy(), 0, {"width": fake[name].shape[1]})
    try:
        settings = dict(w={("moment", "pre"): 0.90, ("mantis", "pre"): 0.75,
                           ("mantis_plus", "pre"): 0.90, ("mantis_v2", "pre"): 0.75,
                           ("chronos", "pre"): 0.90, ("mantis", "twin"): 0.90,
                           ("mantis_plus", "twin"): 0.90, ("mantis_v2", "twin"): 0.90,
                           ("moment", "twin"): 1.00, ("chronos", "twin"): 1.00},
                          comp={"hydra": 0.50, "quant": 0.75, "mr_hydra": 0.25},
                          lam={(e, v): 0.7 for e in C.ENCODERS
                               for v in ("pre",) + tuple(f"twin{t}" for t in C.TWINS)})
        out_rows = dict(units=[], baselines=[], fusion=[], b=[])
        da = argparse.Namespace(n=2, draws=2, seed=args.seed)
        info = score_dataset(u, settings, da, out_rows)
    finally:
        C.guarded_block = orig
    assert info["acc_R"] >= 0.0
    assert len(out_rows["units"]) > 0 and len(out_rows["b"]) == 10, len(out_rows["b"])
    assert len(out_rows["baselines"]) == 3 * 2 + 3 * 2, len(out_rows["baselines"])
    off = [r for r in out_rows["units"] if r["twin_arm"] == "off_w1"]
    r_by_draw = {r["draw"]: r["acc"] for r in out_rows["units"] if r["readout"] == "R"}
    assert off and all(r["acc"] == r_by_draw[r["draw"]] for r in off), \
        "w=1 twins must equal R alone on the same draw"
    assert all(0.0 <= r["acc"] <= 1.0 for r in out_rows["units"] + out_rows["baselines"])
    # twin-off bookkeeping
    assert variants_for("moment", settings["w"]) == ["pre"]
    assert variants_for("mantis", settings["w"]) == ["pre"] + [f"twin{t}" for t in C.TWINS]
    # C1/C2 machinery: a planted 10-member family is rejected; a null is not
    B_pos = rng.normal(0.2, 0.05, size=(10, 12))
    B_null = rng.normal(0.0, 1.0, size=(10, 12))
    p1, rej1, up1, lo1 = _test_family(B_pos, [list(range(10))], (DELTA,))
    p0, rej0, up0, lo0 = _test_family(B_null, [list(range(10))], (DELTA,))
    assert rej1.all() and not rej0.any(), (rej1, rej0)
    # planted-level interpolation is monotone and bracketed
    lvl = planted_level()
    assert lvl["true_B"][0] <= DELTA <= lvl["true_B"][1]
    assert 0.0 <= lvl["rate"] <= 1.0
    print(f"DRY planted level: gamma*={lvl['gamma_star']:.4f} predicted rate={lvl['rate']:.4f} "
          f"from bracketing gammas {lvl['bracketing']}")
    # statistics path on a synthetic 12-dataset x 10-test table
    tmp = Path(args.scratch) / "dry" / "stats"
    tmp.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    units = []
    for ds in HELDOUT_H:
        for d in range(10):
            units.append(dict(dataset=ds, encoder="-", readout="R", variant="-", probe="primary",
                              draw=d, acc=0.5 + 0.01 * rng.normal(), twin_arm="on", w=1.0,
                              cell="-", guard_dropped=0, width=9995))
            for fam in C.ENCODERS:
                b = rng.normal(0.15, 0.4)
                for readout in READOUTS:
                    units.append(dict(dataset=ds, encoder=fam, readout=readout, variant="pre",
                                      probe="primary", draw=d, acc=0.5 + (b + rng.normal(0, 3)) / 100.0,
                                      twin_arm="on", w=0.9, cell=_cell_label(fam, readout),
                                      guard_dropped=0, width=1024))
                    for s in C.TWINS:
                        units.append(dict(dataset=ds, encoder=fam, readout=readout,
                                          variant=f"twin{s}", probe="primary", draw=d,
                                          acc=0.5 + rng.normal(0.0, 0.01),
                                          twin_arm="off_w1" if fam in ("moment", "chronos") else "on",
                                          w=0.9, cell=_cell_label(fam, readout), guard_dropped=0,
                                          width=1024))
                    units.append(dict(dataset=ds, encoder=fam, readout=readout, variant="pre",
                                      probe="learned_exploratory", draw=d, acc=0.5 + rng.normal(0.001, 0.01),
                                      twin_arm="on", w=0.9, cell=_cell_label(fam, readout),
                                      guard_dropped=0, width=1024))
    pd.DataFrame(units).to_csv(tmp / "h_units.csv", index=False)
    brow = collect_b(tmp)
    assert len(brow) == 120
    # candidate B vectors over the 12 datasets, then the C1/C2 rule end to end
    df = pd.DataFrame(brow)
    tests = [(fam, readout) for fam in C.ENCODERS for readout in READOUTS]
    B = np.array([[float(df[(df.encoder == f) & (df.readout == r) & (df.dataset == ds)]
                         .B_pre_points.iloc[0]) for ds in HELDOUT_H] for f, r in tests])
    p, rej, upper, lower = _test_family(B, [list(range(10))], (DELTA,))
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    assert ((upper[DELTA] > lower) | np.isclose(upper[DELTA], lower)).all()
    print(f"DRY C1/C2 table: tests={len(tests)} rejected={int(rej.sum())} "
          f"mean B range=({B.mean(1).min():.2f}, {B.mean(1).max():.2f}) points")
    # synthetic baselines + the C2 gate through the whole stats path
    base_rows = []
    for ds in HELDOUT_H:
        for d in range(10):
            for blk, arm in (("hydra", "fused"), ("quant", "fused"), ("mr_hydra", "fused"),
                             ("minirocket", "alone"), ("multirocket", "alone"), ("mr_hydra", "alone")):
                base_rows.append(dict(dataset=ds, block=blk, arm=arm, draw=d, w=0.5, alpha=1.0,
                                      acc=0.5 + 0.02 * rng.normal(), guard_dropped=0, width=100,
                                      sec=0.0))
    pd.DataFrame(base_rows).to_csv(tmp / "h_baselines.csv", index=False)
    da = argparse.Namespace(n=2, draws=2, seed=args.seed)
    stats(da, c2_assessable=False, out_dir=tmp, frozen_check=False)
    gated = pd.read_csv(tmp / "h_c1c2.csv")
    assert gated.outcome.str.startswith("not assessable").all(), gated.outcome.unique()
    assert not gated.C2.any()
    stats(da, c2_assessable=True, out_dir=tmp, frozen_check=False)
    ungated = pd.read_csv(tmp / "h_c1c2.csv")
    assert set(ungated.outcome) <= {"gain shown", "gain below Delta shown", "both", "undetermined"}
    c3 = pd.read_csv(tmp / "h_c3.csv")
    assert len(c3) == 10 and c3.confirmatory.sum() == 1, (len(c3), c3.confirmatory.sum())
    assert (tmp / "h_c1c2_encoder.csv").exists() and (tmp / "h_comparators.csv").exists()
    print(f"DRY stats gate: C2 not assessable path OK; C3 pairs={len(c3)} "
          f"confirmatory={int(c3.confirmatory.sum())}")
    # resumability: rows of a dataset without a completion marker are removed, a marked one is kept
    rt = Path(args.scratch) / "dry" / "repair"
    (rt / "done").mkdir(parents=True, exist_ok=True)
    (rt / "h_units.csv").write_text("dataset\n" + HELDOUT_H[0] + "\n" + HELDOUT_H[1] + "\n")
    (rt / "done" / f"{HELDOUT_H[1]}.json").write_text("{}")
    rep = _repair_unmarked([HELDOUT_H[0], HELDOUT_H[1]], out_dir=rt)
    assert rep == [HELDOUT_H[0]], rep
    left = pd.read_csv(rt / "h_units.csv")
    assert set(left.dataset.astype(str)) == {HELDOUT_H[1]}, left
    print("DRY resumability: unmarked partial dataset removed, marked dataset kept")
    x = rng.normal(0.05, 0.2, 12)
    lo, hi = M.bca_ci(x, n_boot=1000, seed=BCA_SEED)
    assert lo <= hi
    print(f"DRY-RUN PASS seed={args.seed} unit_rows={len(out_rows['units'])} "
          f"baseline_rows={len(out_rows['baselines'])} b_rows={len(brow)} "
          f"datasets=12 tests=10")


# ================================================================================== main
def main():
    global OUT
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--emb-dir", type=Path, default=ROOT / "data" / "emb")
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/freeze_or_rocket/phase2_h"))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--gpu-uuid", default="GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
                    help="approved GPU UUID (5, 6 or 7); queried by index, locked by UUID")
    ap.add_argument("--batch", type=int, default=0,
                    help="embedding batch; 0 = the family's committed batch (mantis 256, else 64)")
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cap-cpu-hours", type=float, default=5.0)
    ap.add_argument("--cap-gpu-hours", type=float, default=1.5)
    ap.add_argument("--first-unit-cpu-prior-s", type=float, default=2100.0,
                    help="X29: largest single-dataset estimate (KeplerLightCurves, 1,910 s CPU +10%%)")
    ap.add_argument("--first-unit-gpu-prior-s", type=float, default=130.0,
                    help="X29: largest single-dataset GPU estimate (KeplerLightCurves, 63 s + margin)")
    ap.add_argument("--validity-tol", type=float, default=0.15,
                    help="planted-check tolerance (addendum 3 section 6: +/- 15 percentage points)")
    ap.add_argument("--repro-dataset", default="ACSF1")
    ap.add_argument("--measure-unit", default=None,
                    help="one audit-set UCR dataset, full unit, scratch cache (cost measurement)")
    ap.add_argument("--stage", choices=("embed-worker",), default=None)
    ap.add_argument("--family", default="mantis")
    ap.add_argument("--variant", default="pre")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--confirm-heldout", action="store_true",
                    help="user authorisation 2026-12-01; required for any held-out computation")
    ap.add_argument("--dry-dataset", default="dry")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--validity", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    OUT = a.out_dir
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    if not (a.dry_run or a.repro_check or a.measure_unit or a.stage or a.run or a.stats
            or a.validity or a.collect):
        ap.error("select --dry-run, --repro-check, --measure-unit, --run, --stats, --validity or "
                 "--collect")
    if a.dry_run:
        dry_run(a)
    if a.repro_check:
        repro_check(a)
    if a.measure_unit:
        measure_unit(a)
    if a.stage == "embed-worker":
        assert a.dataset, "--dataset is required for --stage embed-worker"
        embed_worker(a)
    if a.run:
        run(a)
    if a.stats:
        guard_confirm(a, list(HELDOUT_H))
        stats(a)
    if a.validity:
        validity(a)
    if a.collect:
        guard_confirm(a, list(HELDOUT_H))
        collect_b(OUT)


if __name__ == "__main__":
    main()
