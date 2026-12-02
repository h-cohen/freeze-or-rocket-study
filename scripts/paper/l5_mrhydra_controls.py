"""L5 (X22): CPU MR-Hydra baseline, planted controls and QUANT on UCR + MONSTER."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402

DEFAULT_PLANTED_GAMMAS = (0.0, 1.0, 2.0)


def blocks(args):
    return tuple(f"planted__g{g:g}" for g in args.planted_gammas) + ("quant",)


def unit_keys(scope):
    from freeze_or_rocket.data_monster import DATASETS
    from freeze_or_rocket.units import ucr_set
    keys = []
    if scope in ("ucr", "both"):
        keys.extend((d, 0) for d in ucr_set("audit_set"))
    if scope in ("monster", "both"):
        keys.extend((d, 0) for d in DATASETS)
    return keys


def ensure_mrh_cache(u):
    from freeze_or_rocket.blocks import cache, reference
    from importlib import import_module

    if u.dataset in __import__("audit.data_monster", fromlist=["DATASETS"]).DATASETS:
        import_module("audit.data_monster").link_cache(u.dataset)
    E = import_module("02_embed")
    xz = E.Xz_of(u)
    for name, fn in (("multirocket", reference.multirocket), ("hydra", reference.hydra),
                     ("quant", reference.quant)):
        if cache.exists(u.key, name):
            continue
        t0 = time.time()
        z = fn(xz, u.cap)
        assert z.shape[0] == len(u.yF) + len(u.yE) and np.isfinite(z).any()
        cache.save(u.key, name, z, dict(seconds=time.time() - t0, note="L5 X22 MR-Hydra conditioning"))
        print(u.key, name, z.shape, f"{time.time() - t0:.1f}s", flush=True)


def run_one(key, args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    out = args.out_dir / f"{u.key}.csv"
    if out.exists() and not args.overwrite:
        return "exists"
    ensure_mrh_cache(u)
    base, _ = prepared_block(u, "mr_hydra")
    up = UnitProbe(u, base, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=(u.track == "M"))
    rows, _ = up.run(None)
    out_rows = [dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block="MRH") for r in rows]
    run_blocks = blocks(args)
    for block in run_blocks:
        xp, _ = prepared_block(u, block)
        gram = GramSet(xp, up.P, up.Erows, None)
        r, _ = up.run(gram, arms=("fused",))
        out_rows.extend(dict(row, dataset=u.dataset, fold=u.fold, track=u.track, block=block)
                        for row in r)
    df = pd.DataFrame(out_rows)
    assert len(df) == (1 + len(run_blocks)) * args.draws
    assert set(df.block) == {"MRH", *run_blocks}
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return "done"


def summarize(args):
    rows = []
    for path in sorted(args.out_dir.glob("*__f0.csv")):
        df = pd.read_csv(path)
        assert df.dataset.nunique() == 1
        r = df[(df.block == "MRH") & (df.arm == "R")].set_index("draw")
        for b in blocks(args):
            f = df[(df.block == b) & (df.arm == "fused")].set_index("draw")
            assert set(f.index) == set(r.index)
            bval = f.acc - r.acc
            rows.append(dict(dataset=df.dataset.iloc[0], block=b, B_MRH=float(bval.mean())))
        f0 = df[df.block == "planted__g0"].set_index("draw")
        for gamma_value in args.planted_gammas:
            if gamma_value == 0:
                continue
            gamma = f"planted__g{gamma_value:g}"
            fg = df[df.block == gamma].set_index("draw")
            assert set(fg.index) == set(f0.index)
            rows.append(dict(dataset=df.dataset.iloc[0], block=f"{gamma}-p0",
                             B_MRH=float((fg.acc - f0.acc).mean())))
    per = pd.DataFrame(rows)
    per.to_csv(args.out_dir / "l5_per_dataset.csv", index=False)
    ds_labels = {d: ("MONSTER" if (ROOT / "data" / "monster" / d).exists() else "UCR")
                 for d in per.dataset.unique()}
    per["cohort"] = per.dataset.map(ds_labels)
    summary = []
    for (cohort, block), g in per.groupby(["cohort", "block"], sort=False):
        ci = M.mean_ci(g.B_MRH.to_numpy(float), n_boot=args.bootstrap_n, seed=args.bootstrap_seed)
        summary.append(dict(cohort=cohort, block=block, n_units=len(g), mean=ci["mean"],
                            lo95=ci["lo95"], hi95=ci["hi95"]))
    pd.DataFrame(summary).to_csv(args.out_dir / "l5_summary.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def repro_check(args):
    from freeze_or_rocket.pipeline import UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    cases = (
        ("ACSF1", ("ACSF1", 0), ROOT / "results" / "exploratory" / "e1" /
         "ACSF1__f0" / "MRH.csv", "SE1"),
        ("STEW", ("STEW", 0), ROOT / "results" / "i3" /
         "STEW__f0" / "MRH~n5.csv", "I3"),
    )
    expected_draws = set(range(10))
    for label, key, stored_path, source in cases:
        u = get_unit(*key)
        ensure_mrh_cache(u)
        base, _ = prepared_block(u, "mr_hydra")
        up = UnitProbe(u, base, device=None, budgets=(5,), draws=tuple(range(10)),
                       support_pool=(u.track == "M"))
        recomputed, _ = up.run(None)
        recomputed = pd.DataFrame(recomputed)
        stored = pd.read_csv(stored_path)
        stored = stored[(stored.probe == "linear") & (stored.n.astype(str) == "5") &
                        (stored.arm == "R")]
        assert set(recomputed.draw) == expected_draws, \
            f"{label}: L5 recomputation did not produce draws 0-9"
        assert set(stored.draw) == expected_draws, \
            f"{label}: {source} stored rows do not contain draws 0-9"
        assert recomputed.draw.is_unique and stored.draw.is_unique
        merged = recomputed[["draw", "acc"]].merge(
            stored[["draw", "acc"]], on="draw", suffixes=("_recomputed", "_stored"),
            validate="one_to_one")
        max_diff = float(np.max(np.abs(merged.acc_recomputed - merged.acc_stored)))
        print(f"L5 repro {label} {source} MRH: rows={len(merged)} max |diff|={max_diff:.12g}")
        assert max_diff == 0.0, f"{label}: recomputed MR-Hydra rows differ from {source}"


def dry_run(args):
    rng = np.random.default_rng(args.seed)
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.units import Unit

    yF, yE = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "A", np.zeros((6, 1, 8), np.float32), yF,
             np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    r = rng.normal(size=(10, 4)).astype(np.float32)
    x = rng.normal(size=(10, 3)).astype(np.float32)
    up = UnitProbe(u, r, device=None, budgets=(2,), draws=(0, 1))
    base, _ = up.run(None)
    gram = GramSet(x, up.P, up.Erows, None)
    fused, _ = up.run(gram, arms=("fused",))
    assert len(base) == len(fused) == 2 and np.isfinite([q["acc"] for q in fused]).all()
    print(f"L5 dry-run PASS seed={args.seed} rows={len(fused)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("ucr", "monster", "both"), default="both")
    ap.add_argument("--planted-gammas", type=float, nargs="+", default=list(DEFAULT_PLANTED_GAMMAS))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "l" / "l5")
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if tuple(args.planted_gammas) != DEFAULT_PLANTED_GAMMAS:
        ap.error("L5 planted blocks are fixed by steering: gamma 0, 1, and 2")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        from freeze_or_rocket.units import get_unit
        args.out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.process_time()
        keys = unit_keys(args.scope)
        for key in keys:
            print(key, run_one(key, args), flush=True)
        elapsed = time.process_time() - t0
        log = ROOT / "results" / "logs" / "l5"
        log.mkdir(parents=True, exist_ok=True)
        with (log / "cpu_seconds.txt").open("a") as f:
            f.write(f"{elapsed:.3f}\n")
        print(f"L5 CPU seconds={elapsed:.3f}")
    if args.summarize:
        summarize(args)
    if not any((args.dry_run, args.repro_check, args.run, args.summarize)):
        ap.error("select --dry-run, --repro-check, --run, or --summarize")


if __name__ == "__main__":
    main()
