"""N1 (DEVIATIONS X23): leave-one-UCR-dataset-out weight for Hydra and QUANT added to MiniRocket.

CPU only. R = MiniRocket (`prepared_block(u, "R")`), added blocks `hydra` / `quant` from the committed
per-unit feature caches (`data/emb/<unit>/<block>.npy`, cached for UCR in L5). Only the linear probe is
refitted: for every grid weight in `PL.W_GRID` the fused arm is refitted on the K2 settings (n = 5,
10 draws, alphas by LOO). No feature is recomputed.

Weight selection is L4(a) style: for a held-out dataset, the weight is chosen by mean test accuracy on
the other 95 datasets only, then applied to the held-out dataset. B(X) = acc(R + X) - acc(R).

Cap: 6 CPU-h summed process CPU time (`results/n/units/*.cpusec`); no new unit starts once reached.

Usage:
  --dry-run       synthetic smoke test, no data
  --repro-check   MiniRocket arm vs results/audit R rows, and fused at w = 1 vs R
  --run           refit units (all 96 by default, or --units)
  --summarize     LOO weight choice and B summaries from the unit CSVs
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

BLOCKS = ("hydra", "quant")
ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
CAP_S = 6 * 3600


def unit_keys():
    from importlib import import_module
    from freeze_or_rocket.units import ucr_set

    keys = [(d, 0) for d in ucr_set("audit_set")]
    return keys


def unit_dir(out_dir: Path) -> Path:
    p = out_dir / "units"
    p.mkdir(parents=True, exist_ok=True)
    return p


def used(out_dir: Path) -> float:
    d = out_dir / "units"
    return sum(float(p.read_text()) for p in d.glob("*.cpusec")) if d.exists() else 0.0


def refit_unit(key, args, out_dir: Path):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.probe_linear import W_GRID
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    d = unit_dir(out_dir)
    out = d / f"{u.key}.csv"
    if out.exists() and not args.overwrite:
        return u.key, "exists"
    t0_wall, t0_cpu = time.perf_counter(), time.process_time()
    Rp, _ = prepared_block(u, "R")
    assert Rp.shape[0] == len(u.yF) + len(u.yE) and np.isfinite(Rp).any()
    up = UnitProbe(u, Rp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)),
                   support_pool=True)
    assert len(up.P) > 0 and len(up.yE) > 0
    rows, _ = up.run(None)
    out_rows = [dict(r, dataset=u.dataset, fold=u.fold, track=u.track, block="R") for r in rows]
    for block in BLOCKS:
        Xp, _ = prepared_block(u, block)
        assert Xp.shape[0] == Rp.shape[0], (u.key, block, Xp.shape, Rp.shape)
        gram = GramSet(Xp, up.P, up.Erows, None)
        for w in W_GRID:
            r, _ = up.run(gram, arms=("fused",), fixed_w=w)
            out_rows.extend(dict(row, dataset=u.dataset, fold=u.fold, track=u.track,
                                 block=block, fixed_w=w) for row in r)
    df = pd.DataFrame(out_rows)
    expected = args.draws * (1 + len(BLOCKS) * len(W_GRID))
    assert len(df) == expected, f"{u.key}: {len(df)} rows != {expected}"
    assert df.acc.between(0, 1).all() and np.isfinite(df.acc).all()
    assert df[df.block == "R"].draw.nunique() == args.draws
    for block in BLOCKS:
        sub = df[(df.block == block) & (df.arm == "fused")]
        assert sub.draw.nunique() == args.draws and set(sub.fixed_w) == set(W_GRID), (u.key, block)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    wall, cpu = time.perf_counter() - t0_wall, time.process_time() - t0_cpu
    (d / f"{u.key}.cpusec").write_text(str(cpu))
    (d / f"{u.key}.time.json").write_text(json.dumps(dict(key=u.key, dataset=u.dataset,
                                                          wall_s=wall, cpu_s=cpu,
                                                          n_pool=int(len(up.P)),
                                                          n_eval=int(len(up.yE)), rows=len(df))))
    return u.key, f"done wall={wall:.1f}s cpu={cpu:.1f}s"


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
    print(f"N1 run units={len(keys)} wall={wall:.1f}s cpu={cpu:.1f}s "
          f"sum-unit-cpu-h={used(out_dir) / 3600:.3f}")


def _load_unit(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert df.dataset.nunique() == 1
    return df[df.probe == "linear"]


def summarize(args):
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.probe_linear import W_GRID
    from freeze_or_rocket.units import ucr_set

    files = sorted((args.out_dir / "units").glob("*__f0.csv"))
    assert files, "no unit CSVs"
    data = {p.name.replace("__f0.csv", ""): _load_unit(p) for p in files}
    datasets = sorted(data)
    expected = sorted(ucr_set("audit_set"))
    assert len(expected) == args.n_datasets, f"audit_set has {len(expected)} != {args.n_datasets}"
    missing, extra = sorted(set(expected) - set(datasets)), sorted(set(datasets) - set(expected))
    assert not missing and not extra, f"unit CSVs do not match audit_set: missing={missing} extra={extra}"
    for d in datasets:
        assert data[d][data[d].block == "R"].draw.nunique() == args.draws, (d, "R draw-count")
        for block in BLOCKS:
            x = data[d][(data[d].block == block) & (data[d].arm == "fused")]
            assert x.draw.nunique() == args.draws and set(x.draw) == set(range(args.draws)), (d, block)
    per = []
    for held in datasets:
        others = [d for d in datasets if d != held]
        for block in BLOCKS:
            scores = {}
            for w in W_GRID:
                vals = []
                for d in others:
                    df = data[d]
                    x = df[(df.block == block) & (df.arm == "fused") &
                           np.isclose(pd.to_numeric(df.fixed_w, errors="coerce"), w)]
                    x = x[x.n.astype(str) == str(args.budget)].sort_values("draw")
                    assert len(x) == args.draws and x.draw.nunique() == args.draws, (d, block, w, len(x))
                    vals.append(x.acc.mean())
                scores[w] = float(np.mean(vals))
            w_sel = max(W_GRID, key=lambda w: (scores[w], -w))
            df = data[held]
            r = df[(df.block == "R") & (df.arm == "R") &
                   (df.n.astype(str) == str(args.budget))].sort_values("draw")
            assert len(r) == args.draws
            f1 = df[(df.block == block) & (df.arm == "fused") &
                    (df.n.astype(str) == str(args.budget)) & np.isclose(df.fixed_w, 1.0)]
            assert len(f1) == args.draws
            assert np.allclose(f1.sort_values("draw").acc.to_numpy(float), r.acc.to_numpy(float)), \
                f"{held} {block}: fused at w = 1 differs from R"
            f = df[(df.block == block) & (df.arm == "fused") &
                   (df.n.astype(str) == str(args.budget)) & np.isclose(df.fixed_w, w_sel)]
            f = f.sort_values("draw")
            per.append(dict(dataset=held, block=block, w=w_sel, n_datasets=len(others),
                            B=float(f.acc.mean() - r.acc.mean()),
                            acc_fused=float(f.acc.mean()), acc_R=float(r.acc.mean()),
                            selected_on=f"other {len(others)} UCR datasets (mean test accuracy)"))
    per_df = pd.DataFrame(per)
    per_df.to_csv(args.out_dir / "n1_per_dataset.csv", index=False)
    rows = []
    for block, g in per_df.groupby("block", sort=False):
        v = g.B.to_numpy(float)
        p = M.mean_ci(v, n_boot=args.bootstrap_n, seed=args.percentile_seed)
        b = M.bca_ci(v, n_boot=args.bootstrap_n, seed=args.bca_seed)
        rows.append(dict(block=block, n_datasets=len(v), mean=float(np.mean(v)), lo95=p["lo95"],
                         hi95=p["hi95"], bca_lo95=b[0], bca_hi95=b[1],
                         w_counts=json.dumps({str(k): int(c) for k, c in
                                              g.w.value_counts().sort_index().items()})))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "n1_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    paired_vs_pre(per_df, args)


def paired_vs_pre(per_df: pd.DataFrame, args) -> pd.DataFrame:
    """Paired B(E_pre) - B(Hydra) per encoder, both arms under L4(a) leave-one-out weights.

    B(E_pre) is read from the committed L4(a) per-dataset output (results/l/l4a_per_dataset.csv,
    weight w_pre chosen on the other 95 datasets); B(Hydra) is the N1 per-dataset B. Pairing is on
    dataset: both sources average the same draws 0-9 of the same UCR units, and the shared
    MiniRocket arm mean is checked against the committed K2 R rows.
    """
    from freeze_or_rocket import metrics as M

    l4a = pd.read_csv(args.l4a_csv)
    required = {"dataset", "encoder", "w_pre", "B_pre"}
    assert required.issubset(l4a.columns), f"{args.l4a_csv}: missing {required - set(l4a.columns)}"
    hyd = per_df[per_df.block == "hydra"][["dataset", "w", "B", "acc_R"]].rename(
        columns={"w": "w_hydra", "B": "B_hydra", "acc_R": "acc_R_hydra"})
    assert hyd.dataset.is_unique and len(hyd) == args.n_datasets
    assert set(l4a.encoder) == set(ENCODERS), f"unexpected encoders {sorted(set(l4a.encoder))}"
    assert set(l4a.dataset) == set(hyd.dataset), "L4(a) and N1 dataset sets differ"
    # Matched draws: shared MiniRocket arm vs the committed K2 R rows (10 draws, same units).
    for ds in hyd.dataset:
        k2 = pd.read_csv(args.k2_dir / f"{ds}__f0.csv")
        k2 = k2[(k2.probe == "linear") & (k2.n.astype(str) == str(args.budget)) & (k2.arm == "R") &
                (k2.block == "R")].sort_values("draw")
        assert len(k2) == args.draws and set(k2.draw) == set(range(args.draws)), (ds, "K2 R rows")
        r_n1 = float(hyd.loc[hyd.dataset == ds, "acc_R_hydra"].iloc[0])
        assert np.isclose(r_n1, k2.acc.mean(), atol=1e-12), (ds, r_n1, k2.acc.mean())

    rows, paired = [], []
    for enc in ENCODERS:
        g = l4a[l4a.encoder == enc]
        assert len(g) == args.n_datasets and g.dataset.is_unique, (enc, len(g))
        m = g[["dataset", "w_pre", "B_pre"]].merge(
            hyd, on="dataset", how="inner", validate="one_to_one")
        assert len(m) == args.n_datasets, f"{enc}: {len(m)} matched datasets != {args.n_datasets}"
        assert np.isfinite(m[["B_pre", "B_hydra"]].to_numpy(float)).all()
        d = (m.B_pre - m.B_hydra).to_numpy(float)
        p = M.mean_ci(d, n_boot=args.bootstrap_n, seed=args.percentile_seed)
        b = M.bca_ci(d, n_boot=args.bootstrap_n, seed=args.bca_seed)
        rows.append(dict(encoder=enc, n_datasets=len(d), mean=p["mean"], lo95=p["lo95"],
                         hi95=p["hi95"], bca_lo95=b[0], bca_hi95=b[1],
                         w_pre_counts=json.dumps({str(k): int(c) for k, c in
                                                  m.w_pre.value_counts().sort_index().items()})))
        paired.append(m.assign(encoder=enc, diff=m.B_pre - m.B_hydra))
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "n1_paired_vs_pre.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(
        args.out_dir / "n1_paired_vs_pre_per_dataset.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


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
    m = mine[["draw", "acc"]].merge(stored[["draw", "acc"]], on="draw", suffixes=("_n1", "_stored"))
    assert len(m) == args.draws, f"{ds}: {len(m)} baseline rows != {args.draws}"
    dR = float(np.max(np.abs(m.acc_n1.to_numpy() - m.acc_stored.to_numpy())))
    print(f"N1 repro {ds} MiniRocket arm vs results/audit/{u.key}/R.csv: rows={len(m)} max |diff|={dR:.12g}")
    assert dR <= args.repro_tolerance
    r_acc = mine.acc.to_numpy(float)
    for block in BLOCKS:
        Xp, _ = prepared_block(u, block)
        gram = GramSet(Xp, up.P, up.Erows, None)
        f, _ = up.run(gram, arms=("fused",), fixed_w=1.0)
        fd = pd.DataFrame(f)
        assert len(fd) == args.draws and np.allclose(fd.w.to_numpy(float), 1.0)
        fa = fd.sort_values("draw").acc.to_numpy(float)
        d1 = float(np.max(np.abs(fa - r_acc)))
        print(f"N1 repro {ds} {block} fused w = 1 vs R arm: rows={len(fa)} max |diff|={d1:.12g}")
        assert d1 <= args.repro_tolerance
    assert set(W_GRID).issuperset({0.0, 1.0})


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
    for _ in BLOCKS:
        X = rng.normal(size=(10, 3)).astype(np.float32)
        gram = GramSet(X, up.P, up.Erows, None)
        for w in W_GRID:
            fused, _ = up.run(gram, arms=("fused",), fixed_w=w)
            assert len(fused) == 2 and np.isfinite([q["acc"] for q in fused]).all()
            assert all(np.isclose(q["w"], w) for q in fused)
    print(f"N1 dry-run PASS seed={args.seed} blocks={BLOCKS} weights={len(W_GRID)} rows={2 * len(W_GRID)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "n")
    ap.add_argument("--l4a-csv", type=Path, default=ROOT / "results" / "l" / "l4a_per_dataset.csv")
    ap.add_argument("--k2-dir", type=Path, default=ROOT / "results" / "k2")
    ap.add_argument("--n-datasets", type=int, default=96)
    ap.add_argument("--units", type=str, nargs="+", default=None)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--percentile-seed", type=int, default=0)
    ap.add_argument("--bca-seed", type=int, default=20261111)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--repro-tolerance", type=float, default=0.0)
    ap.add_argument("--repro-dataset", type=str, default="ACSF1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.budget != 5 or args.draws != 10:
        ap.error("N1 settings are fixed by steering: budget 5, 10 draws")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run_units(args)
    if args.summarize:
        summarize(args)
    if not any((args.dry_run, args.repro_check, args.run, args.summarize)):
        ap.error("select --dry-run, --repro-check, --run, or --summarize")


if __name__ == "__main__":
    main()
