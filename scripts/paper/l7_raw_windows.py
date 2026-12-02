"""L7 (X22): raw-window MiniRocket/Hydra controls with encoder-owned preprocessing."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
UUIDS = {
    "GPU-21b34dcc-0659-c023-ebc5-79493108b99a",
    "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
    "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4",
}
DEFAULT_DATASETS = ("capture24", "hhar", "pamap2", "uci_har", "mhealth", "harth", "wisdm")
DEFAULT_FAMILIES = ("mantis", "mantis_plus", "mantis_v2")
DEFAULT_TWIN_SEEDS = (0, 7, 42, 123, 2026)


def raw_prepared(u, kind):
    from freeze_or_rocket.blocks import reference
    from freeze_or_rocket.blocks.minirocket import minirocket
    from freeze_or_rocket.prepare import BlockPrep

    X = np.concatenate([u.XF, u.XE], axis=0).astype(np.float32, copy=False)
    assert X.ndim == 3 and X.shape[0] == len(u.yF) + len(u.yE)
    assert np.isfinite(X).all(), f"{u.key}: raw windows contain non-finite values"
    if kind == "R_raw":
        z = minirocket(X, u.cap)
    elif kind == "Hydra_raw":
        z = reference.hydra(X, u.cap)
    else:
        raise ValueError(kind)
    assert z.ndim == 2 and z.shape[0] == X.shape[0] and np.isfinite(z).any()
    bp = BlockPrep.fit(z[u.cap])
    result = bp.transform(z)
    assert result.shape[0] == X.shape[0] and np.isfinite(result).all()
    return result


def acquire_lock(uuid):
    if uuid not in UUIDS:
        raise ValueError(f"unapproved GPU UUID: {uuid}")
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{uuid}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def run_unit(key, args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    target = args.out_dir / f"{u.key}.csv"
    if target.exists() and not args.overwrite:
        return "exists"
    t_cpu = time.process_time()
    rp = raw_prepared(u, "R_raw")
    hp = raw_prepared(u, "Hydra_raw")
    cpu_time = time.process_time() - t_cpu
    up = UnitProbe(u, rp, device="cuda", budgets=(args.budget,), draws=tuple(range(args.draws)))
    rrows, _ = up.run(None)
    rows = [dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block="R_raw",
                 macro_f1_points=100 * r["macro_f1"], B_points=0.0) for r in rrows]
    variants = ("pre",) + tuple(f"twin{s}" for s in args.twin_seeds)
    blocks = [f"{family}__{v}" for family in args.families for v in variants]
    for block in blocks + ["Hydra_raw"]:
        xp = prepared_block(u, block)[0] if block != "Hydra_raw" else hp
        gram = GramSet(xp, up.P, up.Erows, "cuda")
        fused, _ = up.run(gram, arms=("fused",))
        r_base = pd.DataFrame(rrows).set_index("draw")
        for r in fused:
            base = float(r_base.loc[r["draw"], "macro_f1"])
            rows.append(dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block=block,
                             macro_f1_points=100 * r["macro_f1"],
                             B_points=100 * (r["macro_f1"] - base)))
    df = pd.DataFrame(rows)
    assert len(df) == (1 + len(blocks) + 1) * args.draws
    assert df.groupby("block").size().eq(args.draws).all()
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return f"done cpu_raw={cpu_time:.1f}s"


def run(args):
    if not args.gpu_uuid:
        raise ValueError("--gpu-uuid is required for L7 --run")
    if set(args.datasets) != set(DEFAULT_DATASETS):
        raise ValueError("L7 scope is fixed by steering; run all seven specified datasets")
    if tuple(args.families) != DEFAULT_FAMILIES or tuple(args.twin_seeds) != DEFAULT_TWIN_SEEDS:
        raise ValueError("L7 Mantis families and twin seeds are fixed by A2/W1")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    lock = acquire_lock(args.gpu_uuid)
    logdir = ROOT / "results" / "logs" / "l7"
    logdir.mkdir(parents=True, exist_ok=True)
    secfile = logdir / f"gpu_seconds_{args.gpu_uuid}.txt"
    t0 = time.time()
    try:
        from freeze_or_rocket.units import trackb_unit_keys
        keys = trackb_unit_keys(args.datasets)
        expected_folds = {
            ds: len(json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text())["folds"])
            for ds in args.datasets
        }
        counts = {d: sum(ds == d for ds, _ in keys) for d in args.datasets}
        for ds in args.datasets:
            assert counts[ds] == expected_folds[ds], (ds, counts[ds])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for key in keys:
            print(key, run_unit(key, args), flush=True)
    finally:
        elapsed = time.time() - t0
        prev = float(secfile.read_text()) if secfile.exists() else 0.0
        secfile.write_text(f"{prev + elapsed:.1f}\n")
        lock.unlink(missing_ok=True)


def repro_check(args):
    # Reproduce normalized-window baseline R and R + Mantis-pre on the stored HHAR fold 0.
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit("hhar", 0)
    rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, rp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)))
    rr, _ = up.run(None)
    xp, _ = prepared_block(u, "mantis__pre")
    gram = GramSet(xp, up.P, up.Erows, None)
    fused, _ = up.run(gram, arms=("fused",))
    root = ROOT / "results" / "audit" / "hhar__f0"
    sr = pd.read_csv(root / "R.csv")
    se = pd.read_csv(root / "mantis__pre.csv")
    sr = sr[(sr.probe == "linear") & (sr.n.astype(str) == str(args.budget)) & (sr.arm == "R")]
    se = se[(se.probe == "linear") & (se.n.astype(str) == str(args.budget)) & (se.arm == "fused")]
    def diff(rows, stored):
        a = pd.DataFrame(rows).sort_values("draw")
        b = stored.sort_values("draw")
        m = a[["draw", "macro_f1"]].merge(b[["draw", "macro_f1"]], on="draw",
                                          suffixes=("_new", "_stored"))
        assert len(m) == args.draws
        return float(np.max(np.abs(m.macro_f1_new - m.macro_f1_stored)))
    d = max(diff(rr, sr), diff(fused, se))
    print(f"L7 normalized A2 repro hhar__f0 R + Mantis pre: max |macro-F1 diff|={d:.12g}")
    assert d <= args.repro_tolerance


def dry_run(args):
    rng = np.random.default_rng(args.seed)
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.units import Unit

    raw = rng.normal(size=(24, 3, 16)).astype(np.float32)
    assert raw.ndim == 3 and raw.shape == (24, 3, 16)
    # Raw/control matrices remain separate from frozen encoder features.
    yF, yE = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "B", raw[:6], yF, raw[6:], yE, None, None,
             np.arange(6), np.array([0, 1]))
    r = rng.normal(size=(10, 5)).astype(np.float32)
    emb = rng.normal(size=(10, 12)).astype(np.float32)
    up = UnitProbe(u, r, device=None, budgets=(2,), draws=(0, 1))
    base, _ = up.run(None)
    fused, _ = up.run(GramSet(emb, up.P, up.Erows, None), arms=("fused",))
    assert len(base) == len(fused) == 2 and np.isfinite(emb).all()
    print(f"L7 dry-run PASS seed={args.seed} raw_shape={raw.shape} rows={len(fused)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", choices=sorted(UUIDS))
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    ap.add_argument("--twin-seeds", type=int, nargs="+", default=list(DEFAULT_TWIN_SEEDS))
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "l" / "l7")
    ap.add_argument("--repro-tolerance", type=float, default=1e-7)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run(args)
    if not (args.dry_run or args.repro_check or args.run):
        ap.error("select --dry-run, --repro-check, or --run")


if __name__ == "__main__":
    main()
