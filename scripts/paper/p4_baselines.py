"""P4 (spec phase0_2026-11-25c, DEVIATIONS X24 + the 2026-11-25c PI-ruling addendum): standard
baselines on UCR.

MiniRocket, MultiRocket and MR-Hydra alone at n = 5, 10 draws, with aeon's default classifier:
`RidgeClassifierCV(alphas = logspace(-3, 3, 10), fit_intercept = True)` (PI ruling 2026-11-25c; aeon's
own `MiniRocketClassifier` default, X24 addendum). `--alphas` overrides it.

The comparator is the probe's single-block R-alone score on the same draws, read from the committed
`results/audit/<unit>/R.csv` (probe `linear`, n = 5, arm R). No probe is refitted for it.

Phase 0 numerical guard (X24 addendum ruling 4, every Phase 0 block): each baseline block is prepared
through `phase0_common.guarded_block`, and the dropped count is stored and printed per dataset.

Stop rule (X24): P4 cap 0.8 CPU-h. Before each dataset the budget is checked against the largest
measured unit; when the next unit would exceed the cap the run stops and reports the shortfall.

Outputs (`results/phase0/p4/`): p4_units.csv (per dataset x baseline x draw), p4_summary.csv,
p4_paired.csv.

Usage
  .venv/bin/python scripts/paper/p4_baselines.py --dry-run
  .venv/bin/python scripts/paper/p4_baselines.py --repro-check
  .venv/bin/python scripts/paper/p4_baselines.py --run [--limit N] [--datasets A B ...]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import phase0_common as C  # noqa: E402  (stdlib only at import time)

C.set_thread_env(C.threads_from_argv())  # must precede numpy

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

BASELINES = ("minirocket", "multirocket", "mr_hydra")
# pipeline block name for each reported baseline (MiniRocket is the R block)
BLOCK_OF = {"minirocket": "R", "multirocket": "multirocket", "mr_hydra": "mr_hydra"}
ITEM = "p4"


def _prepared_blocks(u, names=BASELINES):
    blocks, prep = {}, {}
    for name in names:
        with C.Elapsed() as t:
            Xp, dropped, meta = C.guarded_block(u, BLOCK_OF[name])
        assert Xp.shape[0] == len(u.yF) + len(u.yE), (name, Xp.shape, len(u.yF), len(u.yE))
        assert C.np_isfinite(Xp), f"{name}: non-finite prepared block"
        blocks[name] = Xp
        prep[name] = dict(width=int(Xp.shape[1]), guard_dropped=int(dropped), sec=t.wall, meta=meta)
    return blocks, prep


def _unit_rows(u, draws, n, alphas, baseline_names=BASELINES):
    """Fit each baseline on each support draw, predict E; returns (rows, timing)."""
    from sklearn.linear_model import RidgeClassifierCV

    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.units import draw_support

    blocks, prep = _prepared_blocks(u, baseline_names)
    nF = len(u.yF)
    rows = []
    fit_wall = pred_wall = 0.0
    for name in baseline_names:
        X = blocks[name]
        for d in range(draws):
            s = draw_support(u.yF, u.classes, n, d)
            with C.Elapsed() as t:
                clf = RidgeClassifierCV(alphas=tuple(alphas)).fit(X[s], u.yF[s])
            fit_wall += t.wall
            with C.Elapsed() as t:
                pred = clf.predict(X[nF:][u.probeE])
            pred_wall += t.wall
            assert pred.shape == u.yE[u.probeE].shape, (name, pred.shape)
            acc = accuracy(u.yE[u.probeE], pred)
            assert 0.0 <= acc <= 1.0 and np.isfinite(acc)
            rows.append(dict(dataset=u.dataset, baseline=name, draw=d, n=n, acc=acc,
                             n_support=len(s), n_eval=int(len(pred)), width=blocks[name].shape[1],
                             guard_dropped=prep[name]["guard_dropped"],
                             alpha=float(getattr(clf, "alpha_", np.nan)), sec=t.wall))
    timing = dict(prep_s=sum(p["sec"] for p in prep.values()), fit_s=fit_wall, predict_s=pred_wall,
                  width={k: prep[k]["width"] for k in baseline_names},
                  guard_dropped={k: prep[k]["guard_dropped"] for k in baseline_names})
    return rows, timing


def run(args):
    from freeze_or_rocket.units import get_unit

    datasets = args.datasets or C.audit_datasets()
    assert len(set(datasets)) == len(datasets), "duplicate dataset in --datasets"
    if args.limit:
        datasets = datasets[: args.limit]
    units_csv = args.out_dir / "p4_units.csv"
    done = C.done_keys(units_csv, "dataset")
    budget = C.Budget(args.cap_hours, label=ITEM)
    est = args.first_unit_prior_s
    stopped = None
    for ds in datasets:
        if ds in done:
            continue
        try:
            budget.check(est_cpu=est)
        except C.CapReached as e:
            stopped = str(e)
            print(f"STOP {e}", flush=True)
            break
        u = get_unit(ds, 0)
        with C.Elapsed() as t:
            rows, timing = _unit_rows(u, args.draws, args.n, args.alphas)
        budget.add(wall=t.wall, cpu=t.cpu)
        est = max(est, t.cpu)
        C.append_rows(units_csv, rows)
        C.unit_line(ITEM, f"{ds}__f0", t.wall, t.cpu,
                    datasets_done=len(C.done_keys(units_csv, "dataset")), **timing)
    print("BUDGET " + json.dumps(budget.summary()), flush=True)
    if stopped:
        print(f"STOPPED short of the full list: {stopped}", flush=True)
    if args.no_summary:
        return
    n = len(C.done_keys(units_csv, "dataset"))
    if n < args.expect_datasets:
        print(f"SUMMARY skipped: {n} of {args.expect_datasets} datasets stored (partial run)", flush=True)
        return
    summarize(args)


def _probe_r_rows(dataset: str, n: int, draws: int):
    """The probe's R-alone accuracies for one dataset, from the committed results/audit rows."""
    import pandas as pd

    path = ROOT / "results" / "audit" / f"{dataset}__f0" / "R.csv"
    assert path.exists(), path
    df = pd.read_csv(path)
    df = df[(df.probe == "linear") & (df.arm == "R") & (df.n.astype(str) == str(n))]
    df = df.sort_values("draw")
    assert len(df) == draws and df.draw.nunique() == draws, (path, len(df))
    acc = df.acc.to_numpy(float)
    assert np.isfinite(acc).all() and ((0 <= acc) & (acc <= 1)).all()
    return dict(zip(df.draw.astype(int), acc))


def summarize(args):
    import pandas as pd

    from freeze_or_rocket import metrics as M

    units_csv = args.out_dir / "p4_units.csv"
    df = pd.read_csv(units_csv)
    assert set(BASELINES).issubset(set(df.baseline)), sorted(set(df.baseline))
    rows, paired = [], []
    probe = {ds: _probe_r_rows(ds, args.n, args.draws) for ds in sorted(df.dataset.unique())}
    for name in BASELINES:
        sub = df[df.baseline == name]
        per_ds = sub.groupby("dataset").acc.mean()
        assert len(per_ds) == df.dataset.nunique(), (name, len(per_ds))
        ci = M.mean_ci(per_ds.to_numpy(float), n_boot=args.bootstrap_n, seed=args.percentile_seed)
        bca = M.bca_ci(per_ds.to_numpy(float), args.bootstrap_n, seed=args.bca_seed)
        diff = np.array([per_ds[ds] - float(np.mean(list(probe[ds].values()))) for ds in per_ds.index])
        bca_d = M.bca_ci(diff, args.bootstrap_n, seed=args.bca_seed)
        p = M.signflip_test(diff, n_flips=args.signflip_n, seed=args.signflip_seed)
        rows.append(dict(baseline=name, n_datasets=len(per_ds), mean_acc=C.points(per_ds.mean()),
                         lo95=C.points(ci["lo95"]), hi95=C.points(ci["hi95"]),
                         bca_lo95=C.points(bca[0]), bca_hi95=C.points(bca[1]),
                         sec_per_unit=float(sub.groupby("dataset").sec.sum().mean()),
                         source="results/phase0/p4/p4_units.csv [derived here]"))
        paired.append(dict(baseline=name, n_datasets=len(diff), mean_diff_points=C.points(diff.mean()),
                           bca_lo95=C.points(bca_d[0]), bca_hi95=C.points(bca_d[1]), p_signflip=p,
                           comparator="probe R alone, results/audit/<unit>/R.csv (same draws)"))
    padj = M.holm([r["p_signflip"] for r in paired])
    for r, q in zip(paired, padj):
        r["p_holm"] = float(q)
        r["source"] = "results/phase0/p4/p4_units.csv [derived here]"
    C.write_csv(args.out_dir / "p4_summary.csv", rows)
    C.write_csv(args.out_dir / "p4_paired.csv", paired)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(paired).round(4).to_string(index=False))


def repro_check(args):
    """Prepared R + the probe's R-alone arm must reproduce the committed results/audit R rows."""
    from freeze_or_rocket.pipeline import UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    ds = args.repro_dataset or C.audit_datasets()[0]
    u = get_unit(ds, 0)
    with C.Elapsed() as t:
        Rp, _ = prepared_block(u, "R")      # unguarded, as the committed rows were produced
        up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
        rows, _ = up.run(None)
    stored = _probe_r_rows(ds, args.n, args.draws)
    assert len(rows) == args.draws, len(rows)
    diff = float(np.max(np.abs(np.array([r["acc"] for r in rows])
                               - np.array([stored[r["draw"]] for r in rows]))))
    print(f"P4 repro {ds} probe R-alone vs results/audit R.csv: max |diff|={diff:.12g} "
          f"({t.wall:.2f}s)")
    assert diff <= args.repro_tolerance, diff
    # the guarded R block the run uses (ruling 4): identical when nothing is dropped
    Rg, dropped_R, _ = C.guarded_block(u, "R")
    if dropped_R == 0:
        assert np.array_equal(Rg, Rp), "guarded R block differs although nothing was dropped"
    print(f"P4 repro {ds} guarded R block: dropped={dropped_R} width={Rg.shape[1]}")
    # the three baseline feature sets load, are finite, and have distinct widths
    blocks, prep = _prepared_blocks(u)
    widths = {k: v["width"] for k, v in prep.items()}
    assert len(set(widths.values())) == len(widths), widths
    print(f"P4 repro {ds} baseline widths {widths} (finite, distinct); "
          f"guard { {k: v['guard_dropped'] for k, v in prep.items()} }")


def dry_run(args):
    """Synthetic unit through the same fitting path; planted answer on the paired machinery."""
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.units import Unit

    assert len(args.alphas) == 10, args.alphas
    rng = np.random.default_rng(args.seed)
    n_cls, n_per = 2, 2
    yF = np.repeat(np.arange(n_cls), n_per).astype(np.int64)
    yE = np.array([0, 1, 0, 1], np.int64)
    u = Unit(args.dry_dataset, 0, "A", np.zeros((len(yF), 1, 8), np.float32), yF,
             np.zeros((len(yE), 1, 8), np.float32), yE, None, None, np.arange(len(yF)),
             np.arange(n_cls))
    # two informative columns (class mean separated) + noise, three baselines with different widths
    base = rng.normal(size=(len(yF) + len(yE), 6)).astype(np.float32)
    base[:, 0] += 2.0 * np.concatenate([yF, yE])
    fake = {"R": base[:, :2], "multirocket": base[:, :4], "mr_hydra": base}
    orig = C.guarded_block
    C.guarded_block = lambda uu, name: (fake[name].copy(), 0, {"width": fake[name].shape[1]})
    try:
        rows, timing = _unit_rows(u, draws=2, n=2, alphas=args.alphas)
    finally:
        C.guarded_block = orig
    assert len(rows) == 3 * 2, len(rows)
    acc = np.array([r["acc"] for r in rows])
    assert np.isfinite(acc).all() and ((0 <= acc) & (acc <= 1)).all()
    assert min(timing["width"].values()) >= 2
    d = rng.normal(0.5, 1.0, size=40)
    p = M.signflip_test(d, n_flips=2000, seed=0)
    assert p < 0.05, p
    assert C.points(np.array([0.01]))[0] == 1.0
    print(f"P4 dry-run PASS seed={args.seed} rows={len(rows)} p_planted={p:.4f} "
          f"widths={timing['width']} alphas={len(args.alphas)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS / "p4")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(np.logspace(-3, 3, 10)),
                    help="RidgeClassifierCV alphas (PI ruling: aeon's default logspace(-3, 3, 10))")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cap-hours", type=float, default=0.8, help="X24 P4 CPU cap")
    ap.add_argument("--first-unit-prior-s", type=float, default=77.53,
                    help="X24 measured P4 unit CPU seconds (StarLightCurves__f0, 77.53 s CPU)")
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--percentile-seed", type=int, default=0)
    ap.add_argument("--bca-seed", type=int, default=20261111)
    ap.add_argument("--signflip-n", type=int, default=100000)
    ap.add_argument("--signflip-seed", type=int, default=0)
    ap.add_argument("--repro-dataset", default=None)
    ap.add_argument("--repro-tolerance", type=float, default=1e-9)
    ap.add_argument("--expect-datasets", type=int, default=96)
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--dry-dataset", default="dry")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summary", action="store_true",
                    help="summary only, over the datasets already stored (sharded/resumed runs)")
    args = ap.parse_args()
    if not (args.dry_run or args.repro_check):
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if not (args.dry_run or args.repro_check or args.run or args.summary):
        ap.error("select --dry-run, --repro-check, --run, or --summary")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run(args)
    elif args.summary:
        summarize(args)


if __name__ == "__main__":
    main()
