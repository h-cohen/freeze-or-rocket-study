"""Phase 2 stage 2: confirmatory replication on collection H2 (addendum 4 draft), derived from phase2_h.py.

Spec: PREREG-ADDENDUM-4-DRAFT.md. Frozen protocol of addendum 3, unchanged (weights, readouts, twins,
probe, Delta = 1.00). Confirmatory encoders: Mantis+, MantisV2, Chronos-T5-large (family 3 x 2 = 6 tests).
MOMENT and Mantis-8M are optional (`--include-exploratory`) and are always written as exploratory.
Chronos-T5 skips MelbournePedestrian_nmv (documented source overlap, Pedestrian Counts, Table 3).

HARD GUARD: no score is computed unless results/phase2/H2/.go exists (created by the orchestrator after
the addendum is frozen) AND --confirm-heldout is given. The only stage allowed before that is
`--measure-embed DS` (time/memory of the embedding step on ONE H2 dataset, scratch dir; no probe, no
accuracy; test labels are never used) and `--check-data` (load/shape/NaN/class-count check, train labels
only for class counts).

Stages: --dry-run (synthetic), --check-data, --measure-embed DS, --run, --stats, --validity,
--stats-pooled (H + H2, needs .go), --collect. Internal: --stage embed-worker.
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

ITEM = "phase2_H2"
OUT = ROOT / "results" / "phase2" / "H2"
H_OUT = ROOT / "results" / "phase2" / "H"
GO_FILE = OUT / ".go"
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
TARGET = HELDOUT_H2          # this script's collection
PRIMARY_ENC = ("mantis_plus", "mantis_v2", "chronos")      # confirmatory encoders (addendum 4)
EXPLORATORY_ENC = ("moment", "mantis")                     # exploratory on H2 (UCR-exposed)
ENC_RUN = PRIMARY_ENC        # set in main(); PRIMARY_ENC + EXPLORATORY_ENC with --include-exploratory
# documented overlap of a parent dataset with an encoder's pretraining corpus -> excluded for that encoder
# (Chronos-T5 Table 3 "Pedestrian Counts", Monash, Melbourne sensors 2009-2020; same source as UCR
# MelbournePedestrian). Mantis+/MantisV2: synthetic CauKer only, no exclusion.
ENC_EXCLUDE = {"chronos": ("MelbournePedestrian_nmv",)}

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
FAMILY_SIZE = 6   # 3 confirmatory encoders x 2 readouts (addendum 4)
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
# the frozen ridge grid (src/freeze_or_rocket/probe_linear.py line 23); asserted equal to PL.ALPHA_GRID in main
ALPHAS = tuple(float(a) for a in np.logspace(-3, 3, 10))
assert len(ALPHAS) == 10


def assert_alphagrid() -> None:
    from freeze_or_rocket import probe_linear as PL

    assert ALPHAS == tuple(float(x) for x in PL.ALPHA_GRID), (ALPHAS, PL.ALPHA_GRID)


# ================================================================================== guards
def heldout_names() -> set[str]:
    return set(TARGET) | set(HELDOUT_H2) | set(HELDOUT_W)


def guard_no_heldout(names) -> None:
    """Stages without .go never touch H, H2 or W by name (synthetic/freeze_or_rocket data only)."""
    bad = sorted(set(names) & heldout_names())
    if bad:
        raise SystemExit(f"refusing held-out dataset(s) {bad} outside the guarded run")


def guard_confirm(args, names, go_file: Path | None = None) -> None:
    """Scores need results/phase2/H2/.go AND --confirm-heldout AND exactly the 15 frozen H2 names."""
    go = GO_FILE if go_file is None else Path(go_file)
    if not go.exists():
        raise SystemExit(f"refusing to compute H2 scores: {go} missing (created by the orchestrator "
                         f"after addendum 4 is frozen and mirrored)")
    if not args.confirm_heldout:
        raise SystemExit("refusing to touch H2 data without --confirm-heldout")
    extra = sorted(set(names) - set(TARGET))
    missing = sorted(set(TARGET) - set(names))
    if extra or missing:
        raise SystemExit(f"H2 dataset list mismatch: extra {extra}, missing {missing}; the frozen list is "
                         f"exactly the 15 names of addendum 4")


def load_raw_h2(name: str, with_labels: bool):
    """Raw H2 arrays. with_labels=False: the loader still returns y, which is dropped unread."""
    import warnings

    from aeon.datasets import load_classification

    assert name in TARGET, f"{name} is not in the frozen collection H2"
    P6_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xtr, ytr = load_classification(name, split="train", extract_path=str(P6_DIR))
        Xte, yte = load_classification(name, split="test", extract_path=str(P6_DIR))
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    if not with_labels:
        del ytr, yte
        return Xtr, None, Xte, None
    return Xtr, np.asarray(ytr), Xte, np.asarray(yte)


# ================================================================================== units
def heldout_unit(name: str):
    """Track A unit for one collection-H dataset, official splits, the UCR analysis rules."""
    import warnings

    from aeon.datasets import load_classification

    from freeze_or_rocket.common import load_config
    from freeze_or_rocket.units import Unit, draw_cap

    assert name in TARGET, f"{name} is not in the frozen collection H2"
    if not GO_FILE.exists():
        raise SystemExit(f"refusing to build a scored unit: {GO_FILE} missing")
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
    if getattr(args, "measure_only", False):
        cmd.append("--measure-only")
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


def _peak_rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _peak_gpu_mb() -> float:
    try:
        import torch

        return torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        return 0.0


def embed_worker(args) -> None:
    """Worker process (one family, one variant, one dataset) in the family's environment."""
    family, variant, ds = args.family, args.variant, args.dataset
    assert family in C.ENCODERS
    if ds in HELDOUT_H or ds in HELDOUT_W:
        raise SystemExit(f"refusing {ds}: this script is H2 only")
    if ds in TARGET and not getattr(args, "measure_only", False):
        guard_confirm(args, list(TARGET))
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
                                    peak_rss_mb=round(_peak_rss_mb(), 1),
                                    peak_gpu_mb=round(_peak_gpu_mb(), 1),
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
        "moment_worker", ROOT / "src" / "freeze_or_rocket" / "blocks" / "moment_worker.py")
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
        "chronos_worker", ROOT / "src" / "freeze_or_rocket" / "blocks" / "chronos_worker.py")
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
    for fam in ENC_RUN:
        if u.dataset in ENC_EXCLUDE.get(fam, ()):
            continue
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
    for fam in ENC_RUN:
        if u.dataset in ENC_EXCLUDE.get(fam, ()):
            continue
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
        for name, key in (("h2_units.csv", "dataset"), ("h2_baselines.csv", "dataset"),
                          ("h2_fusion.csv", "dataset"), ("h2_b.csv", "dataset")):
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
    guard_confirm(args, args.datasets or list(TARGET))
    datasets = list(args.datasets or TARGET)
    assert len(datasets) == 15 and len(set(datasets)) == 15
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "done").mkdir(parents=True, exist_ok=True)
    for name, cols in (("h2_units.csv", UNIT_COLS), ("h2_baselines.csv", BASE_COLS),
                       ("h2_fusion.csv", FUSE_COLS), ("h2_b.csv", B_COLS)):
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
                C.append_rows(OUT / "h2_units.csv", out_rows["units"])
                C.append_rows(OUT / "h2_baselines.csv", out_rows["baselines"])
                C.append_rows(OUT / "h2_fusion.csv", out_rows["fusion"])
                C.append_rows(OUT / "h2_b.csv", out_rows["b"])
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
            _append_results_jsonl(dict(run_id="phase2_H2", exp_id="phase2_H2", status="cap_stop",
                                       duration_sec=int(time.time() - t_run),
                                       params=budget.summary(), notes=stopped))
            return
        if sum(_marker(x).exists() for x in datasets) < 15:
            print("STATS skipped: not all 15 datasets stored", flush=True)
            return
        collect_b(OUT)
        with C.Elapsed() as tv:
            v = validity(args)
        budget.add(wall=tv.wall, cpu=tv.cpu)
        print("BUDGET " + json.dumps(budget.summary()), flush=True)
        stats(args, c2_assessable=bool(v["passed"]))
    except Exception as e:
        _append_results_jsonl(dict(run_id="phase2_H2", exp_id="phase2_H2", status="error",
                                   duration_sec=int(time.time() - t_run),
                                   params=budget.summary(), notes=repr(e)[:500]))
        raise
    _append_results_jsonl(dict(
        run_id="phase2_H2", exp_id="phase2_H2", status="ok",
        duration_sec=int(time.time() - t_run), params=budget.summary(),
        notes="Collection H2 stage 2, one run, addendum 4 (see .go); protocol = addendum 3 "
              "(acd09195). Source results/phase2/H2/."))


def _unused_marker():
    pass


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
               models=dict(impl="opencode-go/deepseek-v4.1-flash#high",
                           review="opencode-go/mimo-v2.6-pro"),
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

    units = pd.read_csv(out_dir / "h2_units.csv")
    rows = []
    for ds in TARGET:
        sub = units[units.dataset == ds]
        if not len(sub):
            continue
        r = sub[(sub.readout == "R")].sort_values("draw")
        assert len(r) == 10 and r.draw.nunique() == 10, (ds, len(r))
        acc_R = float(r.acc.mean())
        for fam in ENC_RUN:
            if ds in ENC_EXCLUDE.get(fam, ()):
                continue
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
    C.write_csv(out_dir / "h2_b.csv", rows)
    exp = sum(len(TARGET) - sum(d in ENC_EXCLUDE.get(f, ()) for d in TARGET) for f in ENC_RUN) * 2
    assert len(rows) == exp, (len(rows), exp)
    return rows


def _test_family(B, groups, deltas):
    """C1/C2 rule of addendum 3 section 5 (p1_power.test_family, unchanged)."""
    import p1_power as P1

    return P1.test_family(B, groups, ALPHA, N_FLIPS, FLIP_SEED, N_BOOT, BCA_SEED, tuple(deltas))


class Ragged(list):
    """List of 1-D arrays of possibly different length with a .shape, for p1_power.test_family."""
    shape = property(lambda self: (len(self),))


def _c1c2_table(df, encs, tier: str, c2_assessable: bool, source: str):
    """C1/C2 table for one family (encs x READOUTS), Holm within the family (addendum 4 section 3)."""
    from freeze_or_rocket import metrics as M

    tests = [(f, r) for f in encs for r in READOUTS]
    rows, dsets = [], []
    for f, r in tests:
        sub = df[(df.encoder == f) & (df.readout == r)].sort_values("dataset")
        rows.append(sub.B_pre_points.to_numpy(float))
        dsets.append(list(sub.dataset))
    B = Ragged(rows)
    assert all(np.isfinite(x).all() and len(x) >= 2 for x in B)
    nfam = len(tests)
    p, rejected, upper, lower = _test_family(B, [list(range(nfam))], (DELTA,))
    padj = M.holm(p)
    rank = np.empty(nfam, int)
    rank[np.argsort(p)] = np.arange(1, nfam + 1)
    c1 = (padj < ALPHA) & (lower > 0.0)
    c2 = (upper[DELTA] < DELTA) & bool(c2_assessable)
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
        g = df[(df.encoder == fam) & (df.readout == readout)]
        out.append(dict(tier=tier, encoder=fam, readout=readout, n_datasets=len(dsets[i]),
                        mean_B_pre_points=float(B[i].mean()),
                        mean_B_twin_points=float(g.B_twin_points.mean()),
                        mean_G_cond_points=float(g.G_cond_points.mean()),
                        p_signflip=float(p[i]), p_holm=float(padj[i]), holm_rank=int(rank[i]),
                        holm_family_size=nfam,
                        holm_level=float(1.0 - ALPHA / (nfam - int(rank[i]) + 1)),
                        bca_lo=float(lower[i]), bca_hi=float(upper[DELTA][i]), delta=float(DELTA),
                        C1=bool(c1[i]), C2=bool(c2[i]), outcome=outcome,
                        c2_assessable=bool(c2_assessable), source=source))
    return out, tests, B, dsets


def _encoder_labels(out, encs, source):
    enc_rows = []
    for fam in encs:
        o = {r["readout"]: r["outcome"] for r in out if r["encoder"] == fam}
        assert set(o) == set(READOUTS), (fam, o)
        combined = o["default"] if o["default"] == o["chosen"] else "readout-dependent (see c1c2 csv)"
        enc_rows.append(dict(encoder=fam, outcome_default=o["default"], outcome_chosen=o["chosen"],
                             outcome_per_encoder=combined,
                             rule="identical labels -> that label; otherwise stated as readout-dependent",
                             source=source))
    return enc_rows


def stats(args, c2_assessable: bool | None = None, out_dir: Path | None = None,
          frozen_check: bool = True) -> None:
    """H2 alone (primary): confirmatory family = PRIMARY_ENC x 2 readouts (Holm over 6); the other
    encoders present in h2_b.csv form a separate EXPLORATORY family (labelled, never confirmatory)."""
    import pandas as pd

    from freeze_or_rocket import metrics as M

    od = Path(out_dir) if out_dir is not None else OUT
    if frozen_check:
        assert args.n == 5 and args.draws == 10, (args.n, args.draws)
        assert_alphagrid()
    if c2_assessable is None:
        c2_assessable = _validity_gate(od)
    rows = collect_b(od)
    df = pd.DataFrame(rows)
    src = "results/phase2/H2/h2_b.csv [derived here]"
    out, tests, B, dsets = _c1c2_table(df, PRIMARY_ENC, "confirmatory", c2_assessable, src)
    enc_rows = _encoder_labels(out, PRIMARY_ENC, src)
    exp_encs = tuple(e for e in EXPLORATORY_ENC if e in set(df.encoder))
    if exp_encs:
        o2, _, _, _ = _c1c2_table(df, exp_encs, "exploratory", c2_assessable, src)
        out += o2
        enc_rows += [dict(r, tier="exploratory") for r in _encoder_labels(o2, exp_encs, src)]
    C.write_csv(od / "h2_c1c2.csv", out)
    C.write_csv(od / "h2_c1c2_encoder.csv", enc_rows)
    # C3: best confirmatory pair by mean B_pre; D = acc(MR-Hydra alone) - acc(R + E_pre)
    base = pd.read_csv(od / "h2_baselines.csv")
    mrh = base[(base.block == "mr_hydra") & (base.arm == "alone")]
    assert mrh.dataset.nunique() == len(TARGET) and len(mrh) == 10 * len(TARGET)
    mrh_acc = mrh.groupby("dataset").acc.mean()

    def d_vec(f, r):
        pr = df[(df.encoder == f) & (df.readout == r)].set_index("dataset")
        return np.array([100.0 * (float(mrh_acc[d]) - float(pr.loc[d, "acc_pre"])) for d in pr.index])

    best = int(np.argmax([x.mean() for x in B]))
    c3_rows = []
    for j, (f2, r2) in enumerate(tests):
        D = d_vec(f2, r2)
        lo, hi = M.bca_ci(D, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
        ci = M.mean_ci(D, n_boot=N_BOOT, seed=PERCENTILE_SEED)
        c3_rows.append(dict(encoder=f2, readout=r2, n_datasets=len(D), mean_D_points=float(D.mean()),
                            bca_lo95=float(lo), bca_hi95=float(hi), lo95=ci["lo95"], hi95=ci["hi95"],
                            p_signflip=float(M.signflip_test(D, n_flips=N_FLIPS, seed=FLIP_SEED)),
                            C3=bool(lo > 0.0), confirmatory=(j == best),
                            selection=("largest mean B_pre over the 6 confirmatory tests (addendum 3 "
                                       "rule, H2 data)" if j == best else
                                       "not selected; reported for freeze_or_rocket only"),
                            source="results/phase2/H2/h2_b.csv, h2_baselines.csv [derived here]"))
    C.write_csv(od / "h2_c3.csv", c3_rows)
    comp = []
    for (block, arm), g in base.groupby(["block", "arm"], sort=True):
        per_ds = g.groupby("dataset").acc.mean()
        r = np.array([100.0 * (per_ds[d] - df[df.dataset == d].acc_R.iloc[0]) for d in per_ds.index])
        bca = M.bca_ci(r, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
        comp.append(dict(block=block, arm=arm, n_datasets=int(len(per_ds)),
                         mean_acc_points=float(100.0 * per_ds.mean()),
                         B_vs_R_points=float(r.mean()), bca_lo95=float(bca[0]), bca_hi95=float(bca[1]),
                         p_signflip=float(M.signflip_test(r, n_flips=N_FLIPS, seed=FLIP_SEED)),
                         source="results/phase2/H2/h2_baselines.csv [derived here]"))
    C.write_csv(od / "h2_comparators.csv", comp)
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(comp).round(4).to_string(index=False), flush=True)


def stats_pooled(args) -> None:
    """Secondary: H + H2 pooled, confirmatory encoders only. Needs .go. Reads the H scored rows
    (results/phase2/H/h_b.csv, written by the already-completed H run). Not primary: extending to H2
    after seeing H was data-dependent (addendum 4 section 7)."""
    import pandas as pd

    guard_confirm(args, list(TARGET))
    hb = pd.read_csv(H_OUT / "h_b.csv")
    h2 = collect_b(OUT)
    h2 = pd.DataFrame(h2)
    hb = hb[hb.encoder.isin(PRIMARY_ENC)]
    assert hb.dataset.nunique() == 12, hb.dataset.nunique()
    assert not (set(hb.dataset) & set(h2.dataset))
    df = pd.concat([hb[h2.columns], h2[h2.encoder.isin(PRIMARY_ENC)]], ignore_index=True)
    gate = _validity_gate(OUT)
    out, _, _, _ = _c1c2_table(df, PRIMARY_ENC, "pooled_H_plus_H2_secondary", gate,
                               "results/phase2/H/h_b.csv + results/phase2/H2/h2_b.csv [derived here]")
    C.write_csv(OUT / "h2_pooled_c1c2.csv", out)
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)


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
    # P1 has no 15-dataset cell: rate at gamma* for set_size 12 and 27, linear interpolation to 15
    # [derived here, flagged in addendum 4 section 6]
    ps27 = pd.read_csv(P1_POWER_SUMMARY)
    ps27 = ps27[(ps27.probe == "fixed_w090") & (ps27.rho == 0.8) & (ps27.set_size == 27)].sort_values("gamma")
    assert list(ps27.gamma) == list(ps.gamma), "set_size 27 gamma grid differs"
    pw27 = ps27.power_mean.to_numpy(float)
    rate27 = float(pw27[j] + w * (pw27[j + 1] - pw27[j]))
    rate12 = rate
    rate = float(rate12 + (len(TARGET) - 12) / (27 - 12) * (rate27 - rate12))
    return dict(gamma_star=gamma_star, rate=rate, rate12=rate12, rate27=rate27, bracketing=(float(g[j]), float(g[j + 1])),
                true_B=(float(b[j]), float(b[j + 1])), power=(float(pw[j]), float(pw[j + 1])),
                true_B_96=(float(tb.true_B_points.iloc[0]), float(tb.true_B_points.iloc[-1])))


def validity(args) -> dict:
    """Addendum 3 section 6: Hydra detected on H; planted block at true B = Delta detected as P1 predicts."""
    import pandas as pd

    import p1_power as P1
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.blocks.planted import planted
    from freeze_or_rocket.pipeline import GramSet, UnitProbe

    guard_confirm(args, list(TARGET))
    assert args.n == 5 and args.draws == 10, (args.n, args.draws)
    assert abs(args.validity_tol - 0.15) < 1e-12, args.validity_tol
    assert DELTA == 1.00 and LEAD_W == 0.90
    base = pd.read_csv(OUT / "h2_baselines.csv")
    b = pd.read_csv(OUT / "h2_b.csv")
    hyd = base[(base.block == "hydra") & (base.arm == "fused")]
    assert hyd.dataset.nunique() == len(TARGET) and len(hyd) == 10 * len(TARGET)
    acc_R = b.groupby("dataset").acc_R.first()
    Bh = np.array([100.0 * (hyd[hyd.dataset == ds].acc.mean() - acc_R[ds]) for ds in TARGET])
    lo, hi = M.bca_ci(Bh, n_boot=N_BOOT, seed=BCA_SEED, level=0.95)
    ci = M.mean_ci(Bh, n_boot=N_BOOT, seed=PERCENTILE_SEED)
    ph = M.signflip_test(Bh, n_flips=N_FLIPS, seed=FLIP_SEED)
    lvl = planted_level()
    # planted blocks on H (P1 construction, block seeds 0, 7, 42, 123, 2026 x 10 replicates)
    set_emb_dir(Path(args.emb_dir))
    Bp = {}
    accR = {}
    for ds in TARGET:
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
        B = np.array([[Bp[(int(seed), rep, ds)] for ds in TARGET] for rep in range(10)])
        _, rej, _, _ = _test_family(B, [list(range(10))], (DELTA,))
        observed.append(float(rej.mean()))
    obs = float(np.mean(observed))
    tol = float(args.validity_tol)
    row_h = dict(check="hydra_added_to_R_detected", n_datasets=len(TARGET), mean_B_points=float(Bh.mean()),
                 bca_lo95=float(lo), bca_hi95=float(hi), lo95=ci["lo95"], hi95=ci["hi95"],
                 p_signflip=float(ph), passed=bool(lo > 0.0),
                 source="results/phase2/H2/h2_baselines.csv [derived here]")
    row_p = dict(check="planted_rho0.8_true_B_equals_delta_detected", n_datasets=len(TARGET),
                 gamma_star=lvl["gamma_star"], bracketing_gammas=list(lvl["bracketing"]),
                 bracketing_true_B=list(lvl["true_B"]), bracketing_power=list(lvl["power"]),
                 p1_predicted_rate=lvl["rate"], observed_rate=obs, per_block_seed=observed,
                 tolerance=tol, passed=bool(abs(obs - lvl["rate"]) <= tol),
                 source="results/phase0/p1/p1_true_b.csv, p1_power_summary.csv + "
                        "results/phase2/H2/h2_b.csv [derived here]")
    C.write_csv(OUT / "h2_validity.csv", [row_h, row_p])
    gate = bool(row_h["passed"] and row_p["passed"])
    C.write_csv(OUT / "h2_summary.csv", [dict(item=ITEM, delta=DELTA, lead_w=LEAD_W,
                                             validity_C2_assessable=gate,
                                             hydra_check=bool(row_h["passed"]),
                                             planted_check=bool(row_p["passed"]),
                                             source="results/phase2/H2/h2_validity.csv")])
    print(pd.DataFrame([row_h, row_p]).round(4).to_string(index=False), flush=True)
    return dict(passed=gate, hydra=bool(row_h["passed"]), planted=bool(row_p["passed"]),
                predicted_rate=lvl["rate"], observed_rate=obs)


def _validity_gate(out_dir: Path = OUT) -> bool:
    """C2 gate from a committed h2_summary.csv (used by --stats standalone)."""
    import pandas as pd

    p = out_dir / "h2_summary.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: run --validity (addendum 3 section 6) before --stats; C2 cannot "
                         f"be read without the validity checks")
    df = pd.read_csv(p)
    assert len(df) == 1 and "validity_C2_assessable" in df.columns
    return bool(df.validity_C2_assessable.iloc[0])


P1_BLOCK_SEEDS = (0, 7, 42, 123, 2026)


# ================================================================================== pre-.go stages
def check_data(args) -> None:
    """Load, equal length, no NaN, class counts (train labels only). No score, no test-label use."""
    import warnings

    rows = []
    for name in (args.datasets or TARGET):
        Xtr, ytr, Xte, _ = load_raw_h2(name, with_labels=True)
        c = np.unique(ytr, return_counts=True)[1]
        ok = (Xtr.ndim == 3 and Xte.ndim == 3 and Xtr.shape[2] == Xte.shape[2] and Xtr.shape[2] >= 16
              and np.isfinite(Xtr).all() and np.isfinite(Xte).all() and c.min() >= 5)
        rows.append(dict(dataset=name, n_train=len(Xtr), n_test=len(Xte), channels=Xtr.shape[1],
                         length=Xtr.shape[2], classes=len(c), train_min=int(c.min()),
                         train_max=int(c.max()), equal_length_no_nan=bool(ok)))
        print("CHECK", rows[-1], flush=True)
        assert ok, name
    print(f"CHECK-DATA PASS {len(rows)} datasets", flush=True)


def measure_embed(args) -> None:
    """Embedding cost on ONE H2 dataset: time and memory only. No labels, no probe, no accuracy.

    Series (z-normalised F+E rows, no labels) and embeddings go to a scratch cache; the blocks are
    deleted logic-wise by living under --scratch. GPU: whatever CUDA_VISIBLE_DEVICES / --gpu-uuid says
    (index 0 or 6 for dry runs). No GPU lock is taken, no result row under results/ is written.
    """
    from freeze_or_rocket.prepare import znorm

    ds = args.measure_embed
    assert ds in TARGET, ds
    scratch = Path(args.scratch) / "measure_embed"
    set_emb_dir(scratch)
    Xtr, _, Xte, _ = load_raw_h2(ds, with_labels=False)   # labels dropped unread
    with C.Elapsed() as t_series:
        Xz = znorm(np.concatenate([Xtr, Xte], 0))
        p = series_path(ds)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, Xz)
    args.measure_only = True
    u = type("U", (), {})()
    u.dataset = ds
    settings = frozen_settings()
    node = dict(dataset=ds, rows=int(len(Xz)), T=int(Xz.shape[2]), series_wall_s=t_series.wall,
                encoders=list(ENC_RUN), per_cell={})
    emb = embed_all(u, settings, args, args.gpu_uuid)
    for k, v in emb.items():
        node["per_cell"][k] = {q: v.get(q) for q in ("wall_s", "cpu_s", "gpu_s", "peak_rss_mb",
                                                     "peak_gpu_mb")}
    node["embed_wall_s"] = float(sum(v["wall_s"] for v in emb.values()))
    node["embed_cpu_s"] = float(sum(v["cpu_s"] for v in emb.values()))
    node["embed_gpu_s"] = float(sum(v["gpu_s"] for v in emb.values()))
    node["peak_rss_mb"] = max((v.get("peak_rss_mb") or 0) for v in emb.values())
    node["peak_gpu_mb"] = max((v.get("peak_gpu_mb") or 0) for v in emb.values())
    path = Path(args.scratch) / f"measure_embed_{ds}.json"
    path.write_text(json.dumps(node, indent=1))
    print("MEASURE-EMBED " + json.dumps({k: v for k, v in node.items() if k != "per_cell"}), flush=True)
    print(f"MEASURE-EMBED json {path}", flush=True)


# ================================================================================== dry run
def dry_run(args) -> None:
    """Synthetic unit through the whole path (no models, no GPU) and the guard/stat machinery."""
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.pipeline import UnitProbe
    from freeze_or_rocket.units import Unit

    assert DELTA == 1.00 and LEAD_W == 0.90
    assert len(HELDOUT_H) == 12 and len(TARGET) == 15 and len(HELDOUT_W) == 3
    assert not (set(HELDOUT_H) & set(HELDOUT_H2))
    # guards: .go missing, flag missing, changed list; all refuse
    tmpgo = Path(args.scratch) / "dry" / "go_test" / ".go"
    tmpgo.parent.mkdir(parents=True, exist_ok=True)
    tmpgo.unlink(missing_ok=True)
    for ns, names, go in ((argparse.Namespace(confirm_heldout=True), list(TARGET), tmpgo),
                          (argparse.Namespace(confirm_heldout=True), list(TARGET), None),
                          (argparse.Namespace(confirm_heldout=False), list(TARGET), "make"),
                          (argparse.Namespace(confirm_heldout=True), list(TARGET)[:-1] + ["X_eq"], "make")):
        if go == "make":
            tmpgo.write_text("")
            go = tmpgo
        try:
            guard_confirm(ns, names, go_file=go)
            raise AssertionError("guard did not refuse")
        except SystemExit:
            pass
        tmpgo.unlink(missing_ok=True)
    assert not GO_FILE.exists(), "dry run must not see a real .go; refusing to continue"
    tmpgo.write_text("")
    guard_confirm(argparse.Namespace(confirm_heldout=True), list(TARGET), go_file=tmpgo)
    tmpgo.unlink(missing_ok=True)
    assert "MelbournePedestrian_nmv" in ENC_EXCLUDE["chronos"] and len(ENC_EXCLUDE) == 1
    try:
        guard_no_heldout(["ACSF1", TARGET[0]])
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
    for ds in TARGET:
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
    pd.DataFrame(units).to_csv(tmp / "h2_units.csv", index=False)
    brow = collect_b(tmp)
    assert len(brow) == 5 * 2 * 15 - 2, len(brow)   # Chronos skips MelbournePedestrian_nmv
    # candidate B vectors over the 12 datasets, then the C1/C2 rule end to end
    df = pd.DataFrame(brow)
    tests = [(fam, readout) for fam in C.ENCODERS for readout in READOUTS]
    B = Ragged([df[(df.encoder == f) & (df.readout == r)].sort_values("dataset")
                .B_pre_points.to_numpy(float) for f, r in tests])
    assert len(B[tests.index(("chronos", "chosen"))]) == 14 and len(B[0]) == 15
    p, rej, upper, lower = _test_family(B, [list(range(10))], (DELTA,))
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    assert ((upper[DELTA] > lower) | np.isclose(upper[DELTA], lower)).all()
    print(f"DRY C1/C2 table: tests={len(tests)} rejected={int(rej.sum())} "
          f"mean B range=({min(x.mean() for x in B):.2f}, {max(x.mean() for x in B):.2f}) points")
    # synthetic baselines + the C2 gate through the whole stats path
    base_rows = []
    for ds in TARGET:
        for d in range(10):
            for blk, arm in (("hydra", "fused"), ("quant", "fused"), ("mr_hydra", "fused"),
                             ("minirocket", "alone"), ("multirocket", "alone"), ("mr_hydra", "alone")):
                base_rows.append(dict(dataset=ds, block=blk, arm=arm, draw=d, w=0.5, alpha=1.0,
                                      acc=0.5 + 0.02 * rng.normal(), guard_dropped=0, width=100,
                                      sec=0.0))
    pd.DataFrame(base_rows).to_csv(tmp / "h2_baselines.csv", index=False)
    da = argparse.Namespace(n=2, draws=2, seed=args.seed)
    stats(da, c2_assessable=False, out_dir=tmp, frozen_check=False)
    gated = pd.read_csv(tmp / "h2_c1c2.csv")
    assert gated.outcome.str.startswith("not assessable").all(), gated.outcome.unique()
    assert not gated.C2.any()
    stats(da, c2_assessable=True, out_dir=tmp, frozen_check=False)
    ungated = pd.read_csv(tmp / "h2_c1c2.csv")
    assert set(ungated.outcome) <= {"gain shown", "gain below Delta shown", "both", "undetermined"}
    c3 = pd.read_csv(tmp / "h2_c3.csv")
    assert len(c3) == 6 and c3.confirmatory.sum() == 1, (len(c3), c3.confirmatory.sum())
    assert set(ungated[ungated.tier == "confirmatory"].encoder) == set(PRIMARY_ENC)
    assert (ungated.tier == "exploratory").sum() == 4 and (ungated.holm_family_size == 6).sum() == 6
    assert (tmp / "h2_c1c2_encoder.csv").exists() and (tmp / "h2_comparators.csv").exists()
    print(f"DRY stats gate: C2 not assessable path OK; C3 pairs={len(c3)} "
          f"confirmatory={int(c3.confirmatory.sum())}")
    # resumability: rows of a dataset without a completion marker are removed, a marked one is kept
    rt = Path(args.scratch) / "dry" / "repair"
    (rt / "done").mkdir(parents=True, exist_ok=True)
    (rt / "h2_units.csv").write_text("dataset\n" + TARGET[0] + "\n" + TARGET[1] + "\n")
    (rt / "done" / f"{TARGET[1]}.json").write_text("{}")
    rep = _repair_unmarked([TARGET[0], TARGET[1]], out_dir=rt)
    assert rep == [TARGET[0]], rep
    left = pd.read_csv(rt / "h2_units.csv")
    assert set(left.dataset.astype(str)) == {TARGET[1]}, left
    print("DRY resumability: unmarked partial dataset removed, marked dataset kept")
    x = rng.normal(0.05, 0.2, 15)
    lo, hi = M.bca_ci(x, n_boot=1000, seed=BCA_SEED)
    assert lo <= hi
    print(f"DRY-RUN PASS seed={args.seed} unit_rows={len(out_rows['units'])} "
          f"baseline_rows={len(out_rows['baselines'])} b_rows={len(brow)} "
          f"datasets=15 confirmatory_tests=6")


# ================================================================================== main
def main():
    global OUT
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--emb-dir", type=Path, default=ROOT / "data" / "emb")
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/opencode/phase2_h2"))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--gpu-uuid", default="GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
                    help="approved GPU UUID (5, 6 or 7); queried by index, locked by UUID")
    ap.add_argument("--batch", type=int, default=0,
                    help="embedding batch; 0 = the family's committed batch (mantis 256, else 64)")
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cap-cpu-hours", type=float, default=3.0)
    ap.add_argument("--cap-gpu-hours", type=float, default=0.5)
    ap.add_argument("--first-unit-cpu-prior-s", type=float, default=600.0,
                    help="largest-dataset CPU prior for the cap check (H2 estimate, addendum 4 cost note)")
    ap.add_argument("--first-unit-gpu-prior-s", type=float, default=100.0,
                    help="largest-dataset GPU prior for the cap check (H2 estimate)")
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
    ap.add_argument("--include-exploratory", action="store_true",
                    help="also run MOMENT and Mantis-8M (exploratory, written to separate rows)")
    ap.add_argument("--measure-embed", default=None, help="one H2 dataset, embed time/memory only")
    ap.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--stats-pooled", action="store_true")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--validity", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    OUT = a.out_dir
    global ENC_RUN
    ENC_RUN = PRIMARY_ENC + EXPLORATORY_ENC if (a.include_exploratory or a.dry_run) else PRIMARY_ENC
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    if not (a.dry_run or a.measure_embed or a.check_data or a.stage or a.run or a.stats or a.validity
            or a.collect or a.stats_pooled):
        ap.error("select --dry-run, --check-data, --measure-embed, --run, --stats, --validity, "
                 "--stats-pooled or --collect")
    if a.dry_run:
        dry_run(a)
    if a.check_data:
        check_data(a)
    if a.measure_embed:
        measure_embed(a)
    if a.stage == "embed-worker":
        assert a.dataset, "--dataset is required for --stage embed-worker"
        embed_worker(a)
    if a.run:
        run(a)
    if a.stats:
        guard_confirm(a, list(TARGET))
        stats(a)
    if a.validity:
        validity(a)
    if a.stats_pooled:
        stats_pooled(a)
    if a.collect:
        guard_confirm(a, list(TARGET))
        collect_b(OUT)


if __name__ == "__main__":
    main()
