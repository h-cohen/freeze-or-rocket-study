"""P1 (spec phase0_2026-11-25c, DEVIATIONS X24 + P1 addendum): power with partly redundant blocks.

Block for one series (spec): z = sqrt(rho) * P r + sqrt(1-rho) * (gamma M[y] + eps)
  r   standardised MiniRocket vector (the probe's prepared R block, / sqrt(width));
  P   fixed 128 x width Gaussian projection, columns scaled to unit variance on the fit cap;
  M, eps from freeze_or_rocket.blocks.planted (gamma * M[class] + eps, seed = the cell's planted seed).

Grid (X24 / addendum): rho in {0, 0.5, 0.8, 0.95}; gamma in the repo's planted grid
{0, 0.5, 1, 2, 4, 8}; 5 block seeds (0, 7, 42, 123, 2026); 10 replicates; n = 5; 10 draws; 96 UCR
audit-set datasets. A *family* is the 10 replicates inside one block seed (simulated, independent;
stated simplification). A block seed fixes the projection P and the base planted seed; replicate r
uses planted seed 100 * block_seed + r. Probes: (a) the fixed-weight rule from P3, run as **two
separate arms** — w = 0.75 and w = 0.90 (PI ruling 2026-11-25c; X24 addendum) — and (b) the learned
leave-one-out weight over PL.W_GRID. All three are reported.

Reports (per rho, gamma, probe, dataset set):
  - true B = mean over members and datasets of the fused gain on all test data, mean over draws;
  - power of the draft's confirmatory test (C1 rule, X24 addendum): two-sided sign-flip (100,000
    flips, seed 0), Holm over the 10 members of a family, alpha = 0.05, AND the Holm-level BCa lower
    bound > 0 (10,000 resamples, seed 20261111, level 1 - alpha/(10 - rank + 1));
  - probability that the Holm-level BCa upper bound falls below Delta in {0.5, 0.75, 1.0} points;
  - the 80%-power minimum detectable B at each rho (linear interpolation between the two grid cells
    that bracket the target power; flagged).
The dataset set is the full 96 or a random subset of 27 or 12 UCR datasets (fixed seeds, 5 subsets per
size) because the held-out family H may have only 12 datasets. Subsets reuse the stored per-cell B
vectors: no probe is refitted, so their CPU cost is the statistics step only.

Cap (X24): P1 20 CPU-h. Before each dataset the budget is checked against the running median unit
cost; no new unit starts once the cap is reached.

Sources: results/k2 (P3 weights), results/audit (R-alone repro), data/emb (R caches via the pipeline).

Usage
  .venv/bin/python scripts/paper/p1_power.py --dry-run
  .venv/bin/python scripts/paper/p1_power.py --repro-check
  .venv/bin/python scripts/paper/p1_power.py --run        # per-cell refits, then statistics
  .venv/bin/python scripts/paper/p1_power.py --stats      # statistics only, from stored rows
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

ITEM = "p1"
DIM = 128


# ------------------------------------------------------------------------------- block construction
def projected_r(u, seed: int, dim: int = DIM, Xp: np.ndarray | None = None) -> np.ndarray:
    """P r for all rows: fixed Gaussian projection, columns scaled to unit variance on the fit cap.

    ``Xp`` is the already prepared R block (the run passes its guarded copy); by default it comes from
    ``pipeline.prepared_block``.
    """
    from freeze_or_rocket.pipeline import prepared_block

    if Xp is None:
        Xp, _ = prepared_block(u, "R")
    rng = np.random.default_rng(int(seed))
    P = rng.normal(0.0, 1.0 / np.sqrt(Xp.shape[1]), (dim, Xp.shape[1]))
    Z = Xp.astype(np.float64) @ P.T
    sd = Z[u.cap].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    out = (Z / sd).astype(np.float32)
    assert out.shape == (Xp.shape[0], dim), out.shape
    assert C.np_isfinite(out), "non-finite projection"
    return out


def planted_seed(block_seed: int, replicate: int) -> int:
    """Deterministic planted-generator seed for one (block seed, replicate) family member."""
    return int(block_seed) * 100 + int(replicate)


def cell_block(U: np.ndarray, y_all: np.ndarray, n_classes: int, rho: float, gamma: float,
               seed: int) -> np.ndarray:
    from freeze_or_rocket.blocks.planted import planted

    Z = (np.sqrt(rho) * U + np.sqrt(1.0 - rho) * planted(y_all, n_classes, gamma,
                                                         dim=U.shape[1], seed=seed)).astype(np.float32)
    assert Z.shape == U.shape and C.np_isfinite(Z), (Z.shape, U.shape)
    return Z


# ------------------------------------------------------------------------------- one dataset
def fixed_key(w: float) -> str:
    """Probe/column label of a fixed-weight arm, e.g. 0.75 -> 'w075'."""
    return f"w{int(round(float(w) * 100)):03d}"


def run_dataset(u, args):
    """All P1 cells of one dataset: returns rows (one per dataset x seed x replicate x rho x gamma).

    Per cell: one probe run per fixed-weight arm (PI ruling: w = 0.75 and w = 0.90, separate arms) and
    one learned-LOO-weight run.
    """
    from freeze_or_rocket.pipeline import GramSet, UnitProbe

    Rp, dropped_R, _ = C.guarded_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
    base, _ = up.run(None)
    assert len(base) == args.draws, len(base)
    base_acc = np.array([r["acc"] for r in base], float)
    assert C.np_isfinite(base_acc)
    y_all = np.concatenate([u.yF, u.yE])
    n_cls = len(u.classes)
    keys = [fixed_key(w) for w in args.fixed_weights]
    rows = []
    for seed in args.block_seeds:
        U = projected_r(u, seed, args.dim, Rp)
        assert U.shape[1] == args.dim
        for rep in range(args.replicates):
            pseed = planted_seed(seed, rep)
            for rho in args.rhos:
                for gamma in args.gammas:
                    with C.Elapsed() as t:
                        Z = cell_block(U, y_all, n_cls, rho, gamma, pseed)
                        Xp, _, dropped = C.guarded_prepare(Z, u.cap)
                        assert Xp.shape[1] <= args.dim and Xp.shape[1] > 0, Xp.shape
                        G = GramSet(Xp, up.P, up.Erows, None)
                        row = dict(dataset=u.dataset, block_seed=int(seed), replicate=int(rep),
                                   rho=float(rho), gamma=float(gamma), n=args.n,
                                   n_draws=args.draws, acc_R=float(base_acc.mean()))
                        for w, key in zip(args.fixed_weights, keys):
                            fx, _ = up.run(G, arms=("fused",), fixed_w=w)
                            assert len(fx) == args.draws
                            af = np.array([r["acc"] for r in fx], float)
                            assert C.np_isfinite(af)
                            row[f"acc_fixed_{key}"] = float(af.mean())
                            row[f"B_fixed_{key}_points"] = float(100.0 * (af.mean() - base_acc.mean()))
                            row[f"w_fixed_{key}"] = float(w)
                        ln, _ = up.run(G, arms=("fused",))
                        al = np.array([r["acc"] for r in ln], float)
                        assert len(ln) == args.draws and C.np_isfinite(al)
                        row.update(acc_learned=float(al.mean()),
                                   B_learned_points=float(100.0 * (al.mean() - base_acc.mean())),
                                   w_learned_mean=float(np.mean([r["w"] for r in ln])),
                                   guard_dropped=int(dropped), guard_dropped_R=int(dropped_R),
                                   width=int(Xp.shape[1]))
                    row["sec"] = float(t.cpu)   # read after __exit__: cpu is set there
                    rows.append(row)
    expect = (len(args.block_seeds) * args.replicates * len(args.rhos) * len(args.gammas))
    assert len(rows) == expect, (len(rows), expect)
    return rows


def _check_stored_arms(units_csv: Path, fixed_weights) -> None:
    """Resume safety: a stored table must hold exactly the fixed-weight arms of this run."""
    import csv

    if not units_csv.exists() or units_csv.stat().st_size == 0:
        return
    with open(units_csv, newline="") as f:
        header = next(csv.reader(f))
    want = {f"B_fixed_{fixed_key(w)}_points" for w in fixed_weights}
    have = {c for c in header if c.startswith("B_fixed_")}
    assert have == want, f"{units_csv}: stored fixed-weight arms {sorted(have)} != {sorted(want)}"


def run(args):
    from freeze_or_rocket.units import get_unit

    print(f"P1 fixed-weight arms {list(args.fixed_weights)} + learned LOO weight", flush=True)
    datasets = args.datasets or C.audit_datasets()
    assert len(set(datasets)) == len(datasets)
    if args.limit:
        datasets = datasets[: args.limit]
    units_csv = args.out_dir / "p1_units.csv"
    _check_stored_arms(units_csv, args.fixed_weights)
    budget = C.Budget(args.cap_hours, label=ITEM)
    seen = []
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
            rows = run_dataset(u, args)
        C.append_rows(units_csv, rows)
        budget.add(wall=t.wall, cpu=t.cpu)
        seen.append(t.cpu)
        gp = [r["guard_dropped"] for r in rows]
        C.unit_line(ITEM, f"{ds}__f0", t.wall, t.cpu, cells=len(rows),
                    guard_dropped_max=max(gp), datasets_done=len(C.done_keys(units_csv, "dataset")))
    print("BUDGET " + json.dumps(budget.summary()), flush=True)
    if stopped:
        print(f"STOPPED short of the full list: {stopped}", flush=True)
    if args.no_stats:
        return
    if len(C.done_keys(units_csv, "dataset")) < args.expect_datasets:
        print(f"STATS skipped: {len(C.done_keys(units_csv, 'dataset'))} of {args.expect_datasets} "
              f"datasets stored (partial run); rerun with --stats once complete", flush=True)
        return
    statistics(args)


# ------------------------------------------------------------------------------- statistics
def _member_matrix(df, probe: str, rho: float, gamma: float, datasets: list[str]):
    """B over the 96 datasets for every family member (block_seed, replicate), as (n_members, n_datasets)."""
    col = f"B_{probe}_points"
    sub = df[(df.rho == rho) & (df.gamma == gamma)]
    assert len(sub), (rho, gamma)
    members = sorted(set(zip(sub.block_seed.astype(int), sub.replicate.astype(int))))
    pos = {ds: i for i, ds in enumerate(datasets)}
    out = np.full((len(members), len(datasets)), np.nan)
    for m, (s, r) in enumerate(members):
        x = sub[(sub.block_seed == s) & (sub.replicate == r)]
        assert x.dataset.nunique() == len(x) == len(datasets), (s, r, len(x))
        idx = np.array([pos[d] for d in x.dataset])
        out[m, idx] = x[col].to_numpy(float)
    assert C.np_isfinite(out), "missing B values"
    return members, out


def family_groups(members, family_size: int):
    """Groups of ``family_size`` members (one block seed = one simulated family)."""
    by_seed = {}
    for i, (s, _) in enumerate(members):
        by_seed.setdefault(s, []).append(i)
    groups = []
    for s in sorted(by_seed):
        g = by_seed[s]
        assert len(g) == family_size, (s, len(g))
        groups.append(g)
    assert sum(len(g) for g in groups) == len(members)
    return groups


def test_family(B, groups, alpha, n_flips, flip_seed, n_boot, bca_seed, deltas):
    """Sign-flip p per member, Holm inside each simulated family, BCa bounds at the Holm level.

    C1 rejection rule (X24 addendum, PI ruling): Holm p < alpha AND the Holm-level BCa lower bound > 0.
    """
    from freeze_or_rocket import metrics as M

    n = B.shape[0]
    p = np.array([M.signflip_test(B[m], n_flips=n_flips, seed=flip_seed) for m in range(n)])
    assert C.np_isfinite(p) and ((0 <= p) & (p <= 1)).all()
    rejected = np.zeros(n, bool)
    lower = np.full(n, np.nan)
    upper = {d: np.full(n, np.nan) for d in deltas}
    for g in groups:
        padj = M.holm(p[g])
        assert padj.shape == (len(g),)
        rank = np.empty(len(g), int)
        rank[np.argsort(p[g])] = np.arange(1, len(g) + 1)
        for m, r in zip(g, rank):
            level = 1.0 - alpha / (len(g) - int(r) + 1)
            lo, hi = M.bca_ci(B[m], n_boot=n_boot, seed=bca_seed, level=level)
            assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi, (m, lo, hi)
            lower[m] = lo
            for d in deltas:
                upper[d][m] = hi
        rejected[g] = (padj < alpha) & (lower[g] > 0.0)
    return p, rejected, upper, lower


def dataset_sets(datasets, sizes, reps, seed):
    """Fixed dataset subsets: the full set once, and ``reps`` random subsets per requested size."""
    rng = np.random.default_rng(int(seed))
    out = []
    for size in sizes:
        if size == len(datasets):
            out.append((f"full_{size}", np.arange(len(datasets))))
            continue
        assert 0 < size < len(datasets), size
        for k in range(reps):
            out.append((f"subset_{size}#{k}", np.sort(rng.choice(len(datasets), size, replace=False))))
    return out


def mdb_from_curve(true_b, power, target):
    """Smallest true B whose power reaches the target, by linear interpolation between grid cells."""
    order = np.argsort(true_b)
    b, pw = np.asarray(true_b, float)[order], np.asarray(power, float)[order]
    hit = np.flatnonzero(pw >= target)
    if hit.size == 0:
        return float("nan"), "none_above_target"
    i = int(hit[0])
    if i == 0:
        return float(b[0]), "lower_grid_edge"
    if not pw[i - 1] < target <= pw[i]:
        return float(b[i]), "grid_cell"
    if pw[i] == pw[i - 1]:
        return float(b[i]), "grid_cell"
    w = (target - pw[i - 1]) / (pw[i] - pw[i - 1])
    return float(b[i - 1] + w * (b[i] - b[i - 1])), "linear_interp"


def statistics(args):
    import pandas as pd

    units_csv = args.out_dir / "p1_units.csv"
    _check_stored_arms(units_csv, args.fixed_weights)
    df = pd.read_csv(units_csv)
    datasets = sorted(df.dataset.unique())
    assert len(datasets) == args.expect_datasets, f"{len(datasets)} datasets stored, expected " \
                                                 f"{args.expect_datasets}"
    rhos = sorted(float(v) for v in df.rho.unique())
    gammas = sorted(float(v) for v in df.gamma.unique())
    assert rhos == sorted(args.rhos), (rhos, args.rhos)
    assert gammas == sorted(args.gammas), (gammas, args.gammas)
    sets = dataset_sets(datasets, args.subset_sizes, args.subset_reps, args.subset_seed)
    probes = tuple(f"fixed_{fixed_key(w)}" for w in args.fixed_weights) + ("learned",)
    truth, power_rows, mdb_rows = [], [], []
    cache = {}
    for probe in probes:
        for rho in rhos:
            curve = {}
            for gamma in gammas:
                members, B = _member_matrix(df, probe, rho, gamma, datasets)
                groups = family_groups(members, args.family_size)
                truth.append(dict(rho=rho, gamma=gamma, probe=probe, true_B_points=float(B.mean()),
                                  sd_members_points=float(B.mean(1).std(ddof=1)),
                                  n_members=len(members), n_datasets=len(datasets),
                                  source="results/phase0/p1/p1_units.csv [derived here]"))
                for set_name, idx in sets:
                    _, rej, upper, lower = test_family(B[:, idx], groups, args.alpha,
                                                       args.signflip_n, args.signflip_seed,
                                                       args.bca_n, args.bca_seed,
                                                       tuple(args.deltas))
                    cache[(probe, rho, gamma, set_name)] = (float(B[:, idx].mean()), float(rej.mean()))
                    row = dict(rho=rho, gamma=gamma, probe=probe, dataset_set=set_name,
                               n_datasets=len(idx), true_B_points=float(B[:, idx].mean()),
                               power=float(rej.mean()), n_members=len(members),
                               n_rejected=int(rej.sum()),
                               source="results/phase0/p1/p1_units.csv [derived here]")
                    for d in args.deltas:
                        row[f"P_upper_below_{d}"] = float(np.mean(upper[d] < d))
                    power_rows.append(row)
            # MDB per rho and dataset set: gammas ordered by their true B
            for set_name, idx in sets:
                good = all((probe, rho, g, set_name) in cache for g in gammas)
                assert good
                tb = [cache[(probe, rho, g, set_name)][0] for g in gammas]
                pw = [cache[(probe, rho, g, set_name)][1] for g in gammas]
                mdb, how = mdb_from_curve(tb, pw, args.power_target)
                mdb_rows.append(dict(rho=rho, probe=probe, dataset_set=set_name,
                                     power_target=args.power_target, mdb_points=mdb,
                                     how=how, n_datasets=len(idx),
                                     source="results/phase0/p1/p1_units.csv [derived here]"))
    pw = pd.DataFrame(power_rows)
    C.write_csv(args.out_dir / "p1_true_b.csv", truth)
    C.write_csv(args.out_dir / "p1_power.csv", power_rows)
    C.write_csv(args.out_dir / "p1_mdb.csv", mdb_rows)
    # summary across the subset replicates: mean / min / max power and MDB per size
    pw["set_size"] = pw.dataset_set.str.extract(r"(\d+)").astype(int)
    agg = (pw.groupby(["probe", "rho", "gamma", "set_size"])
           .agg(power_mean=("power", "mean"), power_min=("power", "min"),
                power_max=("power", "max"), n_sets=("power", "size"),
                true_B_points=("true_B_points", "mean")).reset_index())
    for d in args.deltas:
        q = pw.groupby(["probe", "rho", "gamma", "set_size"])[f"P_upper_below_{d}"].mean()
        agg[f"P_upper_below_{d}_mean"] = [
            float(q.loc[(r.probe, r.rho, r.gamma, r.set_size)]) for r in agg.itertuples()]
    C.write_csv(args.out_dir / "p1_power_summary.csv", agg.to_dict("records"))
    md = pd.DataFrame(mdb_rows)
    md["set_size"] = md.dataset_set.str.extract(r"(\d+)").astype(int)
    mds = (md.groupby(["probe", "rho", "set_size"])
           .agg(mdb_mean=("mdb_points", "mean"), mdb_min=("mdb_points", "min"),
                mdb_max=("mdb_points", "max"), n_sets=("mdb_points", "size")).reset_index())
    C.write_csv(args.out_dir / "p1_mdb_summary.csv", mds.to_dict("records"))
    print(agg.round(4).to_string(index=False))
    print(mds.round(3).to_string(index=False))


# ------------------------------------------------------------------------------- repro / dry run
def repro_check(args):
    """Prepared R + probe R-alone must reproduce the committed results/audit R rows (same draws)."""
    import pandas as pd

    from freeze_or_rocket.pipeline import UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    ds = args.repro_dataset or C.audit_datasets()[0]
    u = get_unit(ds, 0)
    with C.Elapsed() as t:
        Rp, _ = prepared_block(u, "R")     # unguarded, as the committed rows were produced
        up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
        rows, _ = up.run(None)
    path = ROOT / "results" / "audit" / f"{ds}__f0" / "R.csv"
    src = pd.read_csv(path)
    src = src[(src.probe == "linear") & (src.arm == "R") & (src.n.astype(str) == str(args.n))]
    src = src.sort_values("draw")
    assert len(src) == args.draws
    diff = float(np.max(np.abs(np.array([r["acc"] for r in rows]) - src.acc.to_numpy(float))))
    print(f"P1 repro {ds} probe R-alone vs results/audit R.csv: max |diff|={diff:.12g} ({t.wall:.2f}s)")
    assert diff <= args.repro_tolerance, diff
    # the guarded R block the run uses (ruling 4); R has dropped 0 in the UCR scan, so it must match
    Rg, dropped_R, _ = C.guarded_block(u, "R")
    print(f"P1 repro {ds} guarded R block: dropped={dropped_R} width={Rg.shape[1]}")
    # projection and planted cell shapes/guard on the same unit (no score kept)
    U = projected_r(u, args.block_seeds[0], args.dim, Rg)
    y_all = np.concatenate([u.yF, u.yE])
    Z = cell_block(U, y_all, len(u.classes), args.rhos[-1], args.gammas[-1],
                   planted_seed(args.block_seeds[0], 0))
    Xp, bp, dropped = C.guarded_prepare(Z, u.cap)
    assert Xp.shape == (len(y_all), bp.width) and bp.width <= args.dim
    print(f"P1 repro {ds} projected block {U.shape} -> prepared {Xp.shape} guard_dropped={dropped}")


def dry_run(args):
    """Synthetic unit through the cell path + planted-answer check of the power/MDB machinery."""
    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.units import Unit

    rng = np.random.default_rng(args.seed)
    yF = np.repeat(np.arange(2), 2).astype(np.int64)
    yE = np.array([0, 1, 0, 1], np.int64)
    u = Unit(args.dry_dataset, 0, "A", np.zeros((len(yF), 1, 8), np.float32), yF,
             np.zeros((len(yE), 1, 8), np.float32), yE, None, None, np.arange(len(yF)),
             np.arange(2))

    import freeze_or_rocket.pipeline as P

    orig = P.prepared_block
    P.prepared_block = lambda uu, name: (rng.normal(size=(len(yF) + len(yE), 12)).astype(np.float32),
                                         {"width": 12})
    try:
        U = projected_r(u, 0, args.dim)
        assert U.shape == (len(yF) + len(yE), args.dim)
        Z = cell_block(U, np.concatenate([yF, yE]), 2, 0.8, 1.0, planted_seed(0, 0))
        Xp, bp, dropped = C.guarded_prepare(Z, u.cap)
        assert Xp.shape == Z.shape and dropped >= 0
        # a tiny-variance component passes the absolute floor but is caught by the relative guard
        Zc = Z.copy()
        Zc[:, 3] = (1e-7 * rng.normal(size=Z.shape[0])).astype(np.float32)
        _, bpc, droppedc = C.guarded_prepare(Zc, u.cap)
        assert droppedc >= 1 and bpc.width <= Xp.shape[1], (droppedc, bpc.width)
    finally:
        P.prepared_block = orig

    # planted-answer power: a 10-member family with a small but clear gain is rejected; a null is not
    B_pos = rng.normal(0.2, 0.05, size=(10, 40))
    B_null = rng.normal(0.0, 1.0, size=(10, 40))
    B_mid = rng.normal(0.01, 0.2, size=(10, 40))        # noisy: intervals include 0
    groups = [list(range(10))]
    p, rej, upper, lower = test_family(B_pos, groups, 0.05, 5000, 0, 1000, 20261111, (0.5,))
    assert rej.all(), p
    assert (lower > 0).all(), lower
    assert np.mean(upper[0.5] < 0.5) == 1.0
    _, rej0, _, low0 = test_family(B_null, groups, 0.05, 5000, 0, 1000, 20261111, (0.5,))
    assert rej0.mean() < 0.5
    _, rejm, _, lowm = test_family(B_mid, groups, 0.05, 5000, 0, 1000, 20261111, (0.5,))
    # C1 rule: rejected requires the Holm-level BCa lower bound > 0 (never p alone)
    for r_, l_ in ((rej0, low0), (rejm, lowm)):
        assert np.all(~r_ | (l_ > 0.0)), (r_, l_)
    assert (lowm < 0).any() and not rejm.any(), (lowm, rejm)
    # MDB interpolation: power 0 -> 1 between true B = 0 and 2 gives 1.6 at target 0.8
    mdb, how = mdb_from_curve([0.0, 1.0, 2.0], [0.0, 0.5, 1.0], 0.8)
    assert abs(mdb - 1.6) < 1e-12 and how == "linear_interp", (mdb, how)
    mdb2, how2 = mdb_from_curve([0.0, 1.0], [0.0, 0.1], 0.8)
    assert np.isnan(mdb2) and how2 == "none_above_target"
    sets = dataset_sets([f"d{i}" for i in range(30)], (30, 12), 2, 7)
    assert len(sets) == 1 + 2 and all(len(idx) in (12, 30) for _, idx in sets)
    # full statistics path on a synthetic per-cell table (4 datasets, 2 rho, 2 gamma, 1 seed x 10 reps)
    import copy

    import pandas as pd

    rng2 = np.random.default_rng(args.seed + 1)
    rhos, gammas = [0.0, 0.8], [1.0, 2.0]
    dss = [f"d{i}" for i in range(4)]
    keys = [fixed_key(w) for w in args.fixed_weights]
    rows = []
    for ds in dss:
        for rho in rhos:
            for g in gammas:
                for rep in range(10):
                    b = 100.0 * rng2.normal(0.4 if g > 1 else 0.05, 0.3)
                    row = dict(dataset=ds, block_seed=0, replicate=rep, rho=rho, gamma=g,
                               n=2, n_draws=2, acc_R=0.5, acc_learned=0.5,
                               B_learned_points=b, w_learned_mean=0.75,
                               guard_dropped=0, guard_dropped_R=0, width=128, sec=0.0)
                    for w, key in zip(args.fixed_weights, keys):
                        row[f"acc_fixed_{key}"] = 0.5
                        row[f"B_fixed_{key}_points"] = b
                        row[f"w_fixed_{key}"] = w
                    rows.append(row)
    # the real cell loop must log a positive per-cell cpu time: `sec` is read after Elapsed.__exit__
    orig_raw = P.raw_block
    P.raw_block = lambda uu, name: (rng.normal(size=(len(yF) + len(yE), 12)).astype(np.float32),
                                    {"width": 12})
    try:
        da = copy.copy(args)
        da.block_seeds, da.replicates, da.rhos, da.gammas = [0], 1, [0.8], [1.0]
        da.dim, da.n, da.draws = 12, 2, 2
        drows = run_dataset(u, da)
    finally:
        P.raw_block = orig_raw
    assert len(drows) == 1, len(drows)
    assert drows[0]["sec"] > 0.0, f"per-cell sec not logged after the timer: {drows[0]['sec']}"
    assert drows[0]["guard_dropped_R"] == 0 and drows[0]["width"] == 12, drows[0]

    tmp = args.dry_dir / "p1_stats"
    tmp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp / "p1_units.csv", index=False)
    sa = copy.copy(args)
    sa.out_dir = tmp
    sa.expect_datasets = len(dss)
    sa.rhos, sa.gammas = rhos, gammas
    sa.subset_sizes, sa.subset_reps = [len(dss), 2], 1
    sa.signflip_n, sa.bca_n = 2000, 500
    statistics(sa)
    tb = pd.read_csv(tmp / "p1_true_b.csv")
    n_probes = len(args.fixed_weights) + 1
    assert len(tb) == len(rhos) * len(gammas) * n_probes, len(tb)
    assert set(tb.probe) == set(f"fixed_{k}" for k in keys) | {"learned"}, set(tb.probe)
    assert np.isfinite(tb.true_B_points).all()
    pw = pd.read_csv(tmp / "p1_power.csv")
    assert set(pw.dataset_set) == {"full_4", "subset_2#0"} and ((0 <= pw.power) & (pw.power <= 1)).all()
    assert (tmp / "p1_mdb.csv").exists() and (tmp / "p1_power_summary.csv").exists()
    # timing of one statistics call at n = 96 (used for the addendum cost estimate, no score)
    x = rng.normal(1.0, 1.0, 96)
    with C.Elapsed() as t:
        M.signflip_test(x, n_flips=args.signflip_n, seed=0)
        M.bca_ci(x, n_boot=args.bca_n, seed=20261111)
    print(f"P1 dry-run PASS seed={args.seed} stats_call_96={t.cpu:.3f}s cpu "
          f"flips={args.signflip_n} boot={args.bca_n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS / "p1")
    ap.add_argument("--fixed-weights", type=float, nargs="+", default=[0.75, 0.90],
                    help="fixed-weight arms, one probe run each (PI ruling: 0.75 and 0.90)")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 0.8, 0.95])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--block-seeds", type=int, nargs="+", default=[0, 7, 42, 123, 2026])
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--family-size", type=int, default=10)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cap-hours", type=float, default=20.0, help="X24 P1 CPU cap")
    ap.add_argument("--first-unit-prior-s", type=float, default=700.0,
                    help="P1 unit scaled to one dataset: X24 0.555 s/cell x 1,200 cells + the second "
                         "fixed-w arm (X24 addendum: 17.9 CPU-h total over 96 datasets)")
    ap.add_argument("--signflip-n", type=int, default=100000, help="draft: 100,000 permutations")
    ap.add_argument("--signflip-seed", type=int, default=0)
    ap.add_argument("--bca-n", type=int, default=10000, help="draft: 10,000 resamples")
    ap.add_argument("--bca-seed", type=int, default=20261111)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    ap.add_argument("--subset-sizes", type=int, nargs="+", default=[96, 27, 12])
    ap.add_argument("--subset-reps", type=int, default=5, help="random subsets per requested size")
    ap.add_argument("--subset-seed", type=int, default=20261125)
    ap.add_argument("--power-target", type=float, default=0.8)
    ap.add_argument("--expect-datasets", type=int, default=96)
    ap.add_argument("--repro-dataset", default=None)
    ap.add_argument("--repro-tolerance", type=float, default=1e-9)
    ap.add_argument("--dry-dataset", default="dry")
    ap.add_argument("--dry-dir", type=Path, default=Path("/tmp/freeze_or_rocket/phase0_dry"))
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    if not (args.dry_run or args.repro_check):
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if not (args.dry_run or args.repro_check or args.run or args.stats):
        ap.error("select --dry-run, --repro-check, --run, or --stats")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run(args)
    elif args.stats:
        statistics(args)


if __name__ == "__main__":
    main()
