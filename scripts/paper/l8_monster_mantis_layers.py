"""L8 (X22): MONSTER MR-Hydra conditioning with Mantis recommended layers."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
UUIDS = {
    "GPU-21b34dcc-0659-c023-ebc5-79493108b99a",
    "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
    "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4",
}
DEFAULT_TWIN_SEEDS = (0, 7, 42, 123, 2026)
DEFAULT_LAYERS = {"mantis": 2, "mantis_plus": 1, "mantis_v2": 2}


def block_names(args):
    return [(fam, layer, variant)
            for fam, layer in (("mantis", args.layer_mantis),
                               ("mantis_plus", args.layer_mantis_plus),
                               ("mantis_v2", args.layer_mantis_v2))
            for variant in [f"L{layer}pre"] + [f"L{layer}twin{s}" for s in args.twin_seeds]]


def ensure_mrh_cache(u):
    from freeze_or_rocket.blocks import cache, reference
    from importlib import import_module

    import_module("audit.data_monster").link_cache(u.dataset)
    E = import_module("02_embed")
    xz = E.Xz_of(u)
    for name, fn in (("multirocket", reference.multirocket), ("hydra", reference.hydra)):
        if cache.exists(u.key, name):
            continue
        t0 = time.time()
        z = fn(xz, u.cap)
        assert z.ndim == 2 and z.shape[0] == len(u.yF) + len(u.yE)
        cache.save(u.key, name, z, dict(seconds=time.time() - t0, note="L8 X22 MR-Hydra conditioning"))
        print(u.key, name, z.shape, f"{time.time() - t0:.1f}s", flush=True)


def embed_layers(u, args, device):
    from freeze_or_rocket.blocks import cache, mantis as MB
    from importlib import import_module

    import_module("audit.data_monster").link_cache(u.dataset)
    E = import_module("02_embed")
    xz = E.Xz_of(u)
    worker_path = ROOT / "scripts" / "b"
    sys.path.insert(0, str(worker_path))
    import variant_worker
    timings = []
    for fam, layer, variant in block_names(args):
        name = f"{fam}__{variant}"
        if cache.exists(u.key, name):
            continue
        net = variant_worker.build_mantis(fam, variant, device)
        t0 = time.time()
        z = MB.embed(net, xz, device)
        assert z.ndim == 2 and z.shape[0] == len(u.yF) + len(u.yE)
        cache.save(u.key, name, z, dict(seconds=time.time() - t0,
                                        layer=layer, note="L8 X22 recommended layer"))
        timings.append(time.time() - t0)
        print(u.key, name, z.shape, f"{timings[-1]:.1f}s", flush=True)
        del net, z
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return sum(timings)


def acquire_lock(uuid):
    if uuid not in UUIDS:
        raise ValueError(f"unapproved GPU UUID: {uuid}")
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{uuid}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def run_one(u, args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block

    embed_seconds = embed_layers(u, args, "cuda")
    ensure_mrh_cache(u)
    bp, _ = prepared_block(u, "mr_hydra")
    up = UnitProbe(u, bp, device="cuda", budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=True)
    rows, _ = up.run(None)
    output = [dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block="MRH") for r in rows]
    for fam, _layer, variant in block_names(args):
        name = f"{fam}__{variant}"
        xp, _ = prepared_block(u, name)
        gram = GramSet(xp, up.P, up.Erows, "cuda")
        fused, _ = up.run(gram, arms=("fused",))
        output.extend(dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block=name) for r in fused)
    df = pd.DataFrame(output)
    assert len(df) == (1 + len(block_names(args))) * args.draws
    assert df.groupby("block").size().eq(args.draws).all()
    p = args.out_dir / f"{u.key}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return embed_seconds


def run(args):
    if not args.gpu_uuid:
        raise ValueError("--gpu-uuid is required for L8 --run")
    if (args.layer_mantis, args.layer_mantis_plus, args.layer_mantis_v2) != (2, 1, 2):
        raise ValueError("L8 recommended layers are fixed by X13: Mantis@L2, Mantis+@L1, MantisV2@L2")
    if tuple(args.twin_seeds) != DEFAULT_TWIN_SEEDS:
        raise ValueError("L8 twin seeds are fixed by the audit convention")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    lock = acquire_lock(args.gpu_uuid)
    logdir = ROOT / "results" / "logs" / "l8"
    logdir.mkdir(parents=True, exist_ok=True)
    secfile = logdir / f"gpu_seconds_{args.gpu_uuid}.txt"
    t0 = time.time()
    try:
        from freeze_or_rocket.data_monster import DATASETS
        from freeze_or_rocket.units import get_unit
        assert len(DATASETS) == args.n_datasets
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ds in DATASETS:
            unit = get_unit(ds, 0)
            p = args.out_dir / f"{unit.key}.csv"
            if p.exists() and not args.overwrite:
                print(unit.key, "exists", flush=True)
                continue
            embedded = run_one(unit, args)
            print(unit.key, f"embed_seconds={embedded:.1f}", flush=True)
    finally:
        elapsed = time.time() - t0
        prev = float(secfile.read_text()) if secfile.exists() else 0.0
        secfile.write_text(f"{prev + elapsed:.1f}\n")
        lock.unlink(missing_ok=True)


def summarize(args):
    from freeze_or_rocket import metrics as M

    rows = []
    for p in sorted(args.out_dir.glob("*__f0.csv")):
        df = pd.read_csv(p)
        r = df[(df.block == "MRH") & (df.arm == "R")].set_index("draw")
        for fam, layer in (("mantis", args.layer_mantis),
                           ("mantis_plus", args.layer_mantis_plus),
                           ("mantis_v2", args.layer_mantis_v2)):
            pre_name = f"{fam}__L{layer}pre"
            pre = df[(df.block == pre_name) & (df.arm == "fused")].set_index("draw")
            assert set(pre.index) == set(r.index)
            bpre = pre.acc - r.acc
            twins = []
            for seed in args.twin_seeds:
                name = f"{fam}__L{layer}twin{seed}"
                t = df[(df.block == name) & (df.arm == "fused")].set_index("draw")
                assert set(t.index) == set(r.index)
                twins.append(t.acc - r.acc)
            btw = pd.concat(twins, axis=1).mean(axis=1)
            for quantity, values in (("B_pre", bpre), ("B_twin", btw), ("G_cond", bpre - btw)):
                rows.append(dict(dataset=df.dataset.iloc[0], encoder=f"{fam}@L{layer}",
                                 quantity=quantity, value=float(values.mean())))
    per = pd.DataFrame(rows)
    per.to_csv(args.out_dir / "l8_per_dataset.csv", index=False)
    out = []
    for (encoder, quantity), group in per.groupby(["encoder", "quantity"], sort=False):
        x = group.value.to_numpy(float)
        ci = M.mean_ci(x, n_boot=args.bootstrap_n, seed=args.bootstrap_seed)
        out.append(dict(encoder=encoder, quantity=quantity, n_datasets=len(x),
                        mean=ci["mean"], lo95=ci["lo95"], hi95=ci["hi95"]))
    pd.DataFrame(out).to_csv(args.out_dir / "l8_summary.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))


def repro_check(args):
    # Recompute only one stored MRH baseline (CPU, no encoder re-embedding) against I3.
    from freeze_or_rocket.blocks import reference
    from freeze_or_rocket.pipeline import UnitProbe
    from freeze_or_rocket.units import get_unit
    from importlib import import_module

    ds = args.repro_dataset
    u = get_unit(ds, 0)
    E = import_module("02_embed")
    xz = E.Xz_of(u)
    r = reference.multirocket(xz, u.cap)
    h = reference.hydra(xz, u.cap)
    from freeze_or_rocket.prepare import BlockPrep
    z = np.concatenate([r, h], axis=1)
    z, _ = reference.impute_nan(z, u.cap)
    bp = BlockPrep.fit(z[u.cap])
    xp = bp.transform(z)
    up = UnitProbe(u, xp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=True)
    rows, _ = up.run(None)
    src = ROOT / "results" / "i3" / f"{u.key}" / "MRH~n5.csv"
    assert src.exists(), f"stored I3 baseline missing: {src}"
    baseline = pd.read_csv(src)
    baseline = baseline[(baseline.probe == "linear") & (baseline.n.astype(str) == str(args.budget))]
    a = pd.DataFrame(rows).sort_values("draw")
    b = baseline.sort_values("draw")
    merged = a[["draw", "acc"]].merge(b[["draw", "acc"]], on="draw", suffixes=("_new", "_stored"))
    assert len(merged) == args.draws
    diff = float(np.max(np.abs(merged.acc_new - merged.acc_stored)))
    print(f"L8 repro {u.key} recomputed MRH vs I3 stored rows: max |diff|={diff:.12g}")
    assert diff <= args.repro_tolerance


def dry_run(args):
    rng = np.random.default_rng(args.seed)
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.units import Unit

    x = rng.normal(size=(10, 6)).astype(np.float32)
    gram = x @ x.T
    assert gram.shape == (10, 10) and np.isfinite(gram).all()
    yF, yE = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "M", np.zeros((6, 1, 8), np.float32), yF,
             np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    r = rng.normal(size=(10, 5)).astype(np.float32)
    up = UnitProbe(u, r, device=None, budgets=(2,), draws=(0, 1), support_pool=True)
    base, _ = up.run(None)
    fused, _ = up.run(GramSet(x, up.P, up.Erows, None), arms=("fused",))
    assert len(base) == len(fused) == 2
    blocks = block_names(args)
    assert len(blocks) == 18 and len({b[0] for b in blocks}) == 3
    print(f"L8 dry-run PASS seed={args.seed} blocks={len(blocks)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", choices=sorted(UUIDS))
    ap.add_argument("--layer-mantis", type=int, default=DEFAULT_LAYERS["mantis"])
    ap.add_argument("--layer-mantis-plus", type=int, default=DEFAULT_LAYERS["mantis_plus"])
    ap.add_argument("--layer-mantis-v2", type=int, default=DEFAULT_LAYERS["mantis_v2"])
    ap.add_argument("--twin-seeds", type=int, nargs="+", default=list(DEFAULT_TWIN_SEEDS))
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--n-datasets", type=int, default=22)
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--repro-dataset", default="STEW")
    ap.add_argument("--repro-tolerance", type=float, default=1e-7)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "l" / "l8")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run(args)
    if args.summarize:
        summarize(args)
    if not any((args.dry_run, args.repro_check, args.run, args.summarize)):
        ap.error("select --dry-run, --repro-check, --run, or --summarize")


if __name__ == "__main__":
    main()
