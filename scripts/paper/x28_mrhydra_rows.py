"""X28 (user ruling 2026-12-01): MR-Hydra added to R, fixed-w rows for the P3 frozen-weight rule.

CPU only. R = MiniRocket (`prepared_block(u, "R")`); the added block is `mr_hydra` (cached
`multirocket || hydra`, prepared by `pipeline.raw_block` with nan imputation). No feature is recomputed.

Settings are those of the P3 weight source (N1/K2): n = 5, draws 0-9, the preregistered `PL.W_GRID`
fixed weights, `support_pool=True`, BLAS threads 1. For every UCR audit-set unit this writes the R arm
and the fused R + MR-Hydra arm at every grid weight; `p3_frozen_weights.py` then applies the L4(a)
leave-one-dataset-out rule unchanged.

Cap: 5 CPU-h summed process CPU time (`*.cpusec`/`*.time.json` in --out-dir); no new unit starts once
reached. Rows default to results/phase0/p3/mrh_units/<unit>.csv.

Usage:
  --dry-run       synthetic smoke test, no data
  --repro-check   R arm vs results/audit, fused at w = 1 vs R, R rows vs N1
  --run           refit units (all 96 by default, or --units)
  --estimate      extrapolate from one measured unit (--measured-json), no fitting
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

BLOCK = "mr_hydra"
CAP_S = 5 * 3600


def unit_keys():
    from freeze_or_rocket.units import ucr_set

    return [(d, 0) for d in ucr_set("audit_set")]


def unit_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _time_json(out_dir: Path, key: str) -> Path:
    return out_dir / f"{key}.time.json"


def used(out_dir: Path) -> float:
    """Tracked process CPU: every unit's .time.json, any .cpusec without one, plus overwritten runs."""
    if not out_dir.exists():
        return 0.0
    total = 0.0
    seen = set()
    for p in out_dir.glob("*.time.json"):
        key = p.name[: -len(".time.json")]
        total += float(json.loads(p.read_text())["cpu_s"])
        seen.add(key)
    total += sum(float(p.read_text()) for p in out_dir.glob("*.cpusec")
                 if p.stem not in seen)
    ledger = out_dir / "overwritten_cpu.json"
    if ledger.exists():
        total += float(json.loads(ledger.read_text())["cpu_s"])
    return total


def _add_overwritten(out_dir: Path, cpu_s: float) -> None:
    ledger = out_dir / "overwritten_cpu.json"
    old = float(json.loads(ledger.read_text())["cpu_s"]) if ledger.exists() else 0.0
    ledger.write_text(json.dumps(dict(cpu_s=old + cpu_s)))


def refit_unit(key, args, out_dir: Path):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.probe_linear import W_GRID
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    d = unit_dir(out_dir)
    out = d / f"{u.key}.csv"
    if out.exists() and not args.overwrite:
        return u.key, "exists"
    if out.exists():
        old = _time_json(d, u.key)
        if old.exists():
            _add_overwritten(d, float(json.loads(old.read_text())["cpu_s"]))
    t0_wall, t0_cpu = time.perf_counter(), time.process_time()
    Rp, _ = prepared_block(u, "R")
    assert Rp.shape[0] == len(u.yF) + len(u.yE) and np.isfinite(Rp).all()
    up = UnitProbe(u, Rp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=True)
    assert len(up.P) > 0 and len(up.yE) > 0
    rows, _ = up.run(None)
    out_rows = [dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block="R") for r in rows]
    Xp, meta = prepared_block(u, BLOCK)
    assert Xp.shape[0] == Rp.shape[0], (u.key, BLOCK, Xp.shape, Rp.shape)
    assert np.isfinite(Xp).all()
    assert meta["width"] > 0
    raw_width = int(np.load(ROOT / "data" / "emb" / u.key / "multirocket.npy", mmap_mode="r").shape[1]
                    + np.load(ROOT / "data" / "emb" / u.key / "hydra.npy", mmap_mode="r").shape[1])
    gram = GramSet(Xp, up.P, up.Erows, None)
    assert np.isfinite(gram.K_PP).all() and np.isfinite(gram.K_EP).all()
    for w in W_GRID:
        r, _ = up.run(gram, arms=("fused",), fixed_w=w)
        out_rows.extend(dict(row, dataset=u.dataset, fold=u.fold, track=u.track,
                             block=BLOCK, fixed_w=w) for row in r)
    df = pd.DataFrame(out_rows)
    expected = args.draws * (1 + len(W_GRID))
    assert len(df) == expected, f"{u.key}: {len(df)} rows != {expected}"
    assert df.acc.between(0, 1).all() and np.isfinite(df.acc).all()
    r_rows = df[df.block == "R"].sort_values("draw")
    assert set(r_rows.draw) == set(range(args.draws)) and set(r_rows.n) == {str(args.budget)}
    sub = df[(df.block == BLOCK) & (df.arm == "fused")]
    assert set(sub.draw) == set(range(args.draws)) and set(sub.n) == {str(args.budget)}
    assert set(sub.fixed_w) == set(W_GRID), (u.key, BLOCK)
    f1 = sub[np.isclose(sub.fixed_w, 1.0)].sort_values("draw")
    assert len(f1) == args.draws
    # w = 1 puts all weight on R, so the fused arm must equal the R arm exactly.
    assert np.allclose(f1.acc.to_numpy(float), r_rows.acc.to_numpy(float)), (u.key, "w=1 != R")
    out.parent.mkdir(parents=True, exist_ok=True)
    wall, cpu = time.perf_counter() - t0_wall, time.process_time() - t0_cpu
    # Cost is recorded before the CSV so a crash cannot hide CPU spend from the cap.
    (d / f"{u.key}.cpusec").write_text(str(cpu))
    (d / f"{u.key}.time.json").write_text(json.dumps(dict(
        key=u.key, dataset=u.dataset, wall_s=wall, cpu_s=cpu, n_pool=int(len(up.P)),
        n_eval=int(len(up.yE)), width=int(meta["width"]), raw_width=raw_width,
        n_nonfinite_imputed=int(meta.get("n_nonfinite_imputed", 0)), rows=len(df))))
    df.to_csv(out, index=False)
    return u.key, f"done wall={wall:.1f}s cpu={cpu:.1f}s width={meta['width']}"


def run_units(args):
    out_dir = args.out_dir
    unit_dir(out_dir)
    keys = unit_keys()
    if args.units:
        wanted = set(args.units)
        keys = [k for k in keys if k[0] in wanted]
        assert len(keys) == len(wanted), f"unknown --units {wanted - {k[0] for k in keys}}"
    t0_wall, t0_cpu = time.perf_counter(), time.process_time()
    for key in keys:
        if used(out_dir) > CAP_S:
            print(f"cap {CAP_S / 3600:.1f} CPU-h reached; no new unit started (next {key})", flush=True)
            break
        name, status = refit_unit(key, args, out_dir)
        print(name, status, f"CPU-h used {used(out_dir) / 3600:.3f}", flush=True)
    wall, cpu = time.perf_counter() - t0_wall, time.process_time() - t0_cpu
    print(f"X28 run units={len(keys)} wall={wall:.1f}s cpu={cpu:.1f}s "
          f"sum-unit-cpu-h={used(out_dir) / 3600:.4f}")


def repro_check(args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.probe_linear import W_GRID
    from freeze_or_rocket.units import get_unit

    ds = args.repro_dataset
    u = get_unit(ds, 0)
    Rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=True)
    rows, _ = up.run(None)
    mine = pd.DataFrame(rows).sort_values("draw")
    stored = pd.read_csv(ROOT / "results" / "audit" / f"{u.key}" / "R.csv")
    stored = stored[(stored.probe == "linear") & (stored.n.astype(str) == str(args.budget)) &
                    (stored.arm == "R")].sort_values("draw")
    m = mine[["draw", "acc"]].merge(stored[["draw", "acc"]], on="draw", suffixes=("_x28", "_stored"))
    assert len(m) == args.draws, f"{ds}: {len(m)} baseline rows != {args.draws}"
    dR = float(np.max(np.abs(m.acc_x28.to_numpy() - m.acc_stored.to_numpy())))
    print(f"X28 repro {ds} MiniRocket arm vs results/audit/{u.key}/R.csv: rows={len(m)} "
          f"max |diff|={dR:.12g}")
    assert dR <= args.repro_tolerance
    if args.n1_dir is not None:
        n1 = pd.read_csv(args.n1_dir / "units" / f"{u.key}.csv")
        n1 = n1[(n1.probe == "linear") & (n1.n.astype(str) == str(args.budget)) &
                (n1.block == "R") & (n1.arm == "R")].sort_values("draw")
        assert len(n1) == args.draws, f"{ds}: N1 R rows {len(n1)} != {args.draws}"
        mn = mine[["draw", "acc"]].merge(n1[["draw", "acc"]], on="draw", suffixes=("_x28", "_n1"))
        assert len(mn) == args.draws, f"{ds}: matched N1 rows {len(mn)} != {args.draws}"
        dN = float(np.max(np.abs(mn.acc_x28.to_numpy(float) - mn.acc_n1.to_numpy(float))))
        print(f"X28 repro {ds} R arm vs N1 R rows: max |diff|={dN:.12g}")
        assert dN <= args.repro_tolerance
    r_acc = mine.acc.to_numpy(float)
    Xp, meta = prepared_block(u, BLOCK)
    print(f"X28 repro {ds} {BLOCK} prepared width={meta['width']} "
          f"imputed={meta.get('n_nonfinite_imputed', 0)}")
    gram = GramSet(Xp, up.P, up.Erows, None)
    f, _ = up.run(gram, arms=("fused",), fixed_w=1.0)
    fd = pd.DataFrame(f)
    assert len(fd) == args.draws and np.allclose(fd.w.to_numpy(float), 1.0)
    fa = fd.sort_values("draw").acc.to_numpy(float)
    d1 = float(np.max(np.abs(fa - r_acc)))
    print(f"X28 repro {ds} {BLOCK} fused w = 1 vs R arm: rows={len(fa)} max |diff|={d1:.12g}")
    assert d1 <= args.repro_tolerance
    assert set(W_GRID).issuperset({0.0, 1.0})


def estimate(args):
    """Extrapolate CPU from one measured unit by the Gram/prep work it represents.

    Work proxy per dataset: width * (n_pool^2 + n_eval * n_pool) (K_PP and K_E,P entries) plus the
    per-weight probe refits, which are pool-only and independent of width; the proxy is stated in
    DEVIATIONS X28. Rows/eval counts are those the probe uses (support_pool=True, n = 5, 10 draws).
    """
    from freeze_or_rocket.units import draw_support, get_unit

    meas = json.loads(Path(args.measured_json).read_text())
    w_meas = int(meas.get("raw_width", meas["width"]))   # raw cache width, same basis as the totals
    f_meas = (meas["n_pool"] ** 2 + meas["n_eval"] * meas["n_pool"]) * w_meas
    assert f_meas > 0
    rows = []
    for key in unit_keys():
        u = get_unit(*key)
        nF = len(u.yF)
        P = np.unique(np.concatenate([draw_support(u.yF, u.classes, args.budget, d)
                                      for d in range(args.draws)]))
        n_eval = int(np.flatnonzero(u.probeE).size)
        w_mr = np.load(ROOT / "data" / "emb" / u.key / "multirocket.npy", mmap_mode="r").shape[1]
        w_h = np.load(ROOT / "data" / "emb" / u.key / "hydra.npy", mmap_mode="r").shape[1]
        width = int(w_mr + w_h)
        f = (len(P) ** 2 + n_eval * len(P)) * width
        rows.append(dict(dataset=u.dataset, n_pool=len(P), n_eval=n_eval, width=width,
                         work=float(f), n_rows_total=int(nF + len(u.yE))))
    df = pd.DataFrame(rows)
    assert len(df) == args.n_datasets, len(df)
    estimate_s = meas["cpu_s"] * float(df.work.sum()) / f_meas
    out = dict(measured_key=meas["key"], measured_cpu_s=meas["cpu_s"], measured_pool=meas["n_pool"],
               measured_eval=meas["n_eval"], measured_raw_width=w_meas, work_measured=f_meas,
               work_total=float(df.work.sum()), estimate_cpu_s=estimate_s,
               estimate_cpu_h=estimate_s / 3600, n_datasets=len(df),
               total_rows=int(df.n_rows_total.sum()))
    if args.estimate_out:
        args.estimate_out.parent.mkdir(parents=True, exist_ok=True)
        args.estimate_out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def dry_run(args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.probe_linear import W_GRID
    from freeze_or_rocket.units import Unit

    rng = np.random.default_rng(args.seed)
    yF, yE = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "A", np.zeros((6, 1, 8), np.float32), yF,
             np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    R = rng.normal(size=(10, 4)).astype(np.float32)
    up = UnitProbe(u, R, device=None, budgets=(2,), draws=(0, 1), support_pool=True)
    base, _ = up.run(None)
    assert len(base) == 2
    X = rng.normal(size=(10, 3)).astype(np.float32)
    gram = GramSet(X, up.P, up.Erows, None)
    r_acc = np.array([q["acc"] for q in sorted(base, key=lambda q: q["draw"])])
    for w in W_GRID:
        fused, _ = up.run(gram, arms=("fused",), fixed_w=w)
        assert len(fused) == 2 and np.isfinite([q["acc"] for q in fused]).all()
        assert all(np.isclose(q["w"], w) for q in fused)
        if np.isclose(w, 1.0):
            fa = np.array([q["acc"] for q in sorted(fused, key=lambda q: q["draw"])])
            assert np.allclose(fa, r_acc), "w = 1 must equal the R arm"
    print(f"X28 dry-run PASS seed={args.seed} block={BLOCK} weights={len(W_GRID)} "
          f"rows={2 * len(W_GRID)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "results" / "phase0" / "p3" / "mrh_units")
    ap.add_argument("--n1-dir", type=Path, default=ROOT / "results" / "n")
    ap.add_argument("--n-datasets", type=int, default=96)
    ap.add_argument("--units", type=str, nargs="+", default=None)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--repro-tolerance", type=float, default=0.0)
    ap.add_argument("--repro-dataset", type=str, default="ACSF1")
    ap.add_argument("--measured-json", type=Path, default=None)
    ap.add_argument("--estimate-out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.budget != 5 or args.draws != 10:
        ap.error("X28 settings are fixed: budget 5, 10 draws")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run_units(args)
    if args.estimate:
        estimate(args)
    if not any((args.dry_run, args.repro_check, args.run, args.estimate)):
        ap.error("select --dry-run, --repro-check, --run, or --estimate")


if __name__ == "__main__":
    main()
