"""P3 (DEVIATIONS X24, spec phase0_2026-11-25c): frozen block weight per encoder and per twin family.

CPU arithmetic over committed CSVs only. No probe is fitted and no score is produced.

Rule (L4(a), DEVIATIONS X22): for a held-out dataset, the weight that maximizes mean test accuracy over
the other 95 datasets; ties go to the smaller w. Twins are averaged over the 5 seeds before their common
w is selected, exactly as L4(a) did.

One frozen weight per family, stated convention (the rule's pooled choice): the same rule applied to all
96 development datasets, i.e. argmax_w of the family's mean accuracy over all 96 datasets (pre = the pre
block; twin family = the 5 twins averaged per dataset, then over datasets); ties go to the smaller w.
This is the L4(a) rule with an empty hold-out complement. The per-held-out choices are reported too (mode
and its share) for audit only; they are not the frozen value.

Sources
  K2: results/k2/<unit>.csv, fixed-w refits of R + each encoder pre/twin block, n = 5, 10 draws.
  N1: results/n/units/<unit>.csv, the same refits for Hydra and QUANT (comparators under the same rule).
  X28: results/phase0/p3/mrh_units/<unit>.csv (optional, --mrh-units-dir), the same refits for MR-Hydra
  (`scripts/paper/x28_mrhydra_rows.py`, user ruling 2026-12-01). Its row goes to the sibling CSV
  --mrh-out (p3_frozen_weights_mrhydra.csv) so the committed files keep their 12 rows byte-identical;
  the 12 existing weights are re-derived and asserted equal to the committed CSV on every --run.

Outputs (results/phase0/p3/): p3_frozen_weights.csv, p3_loo_choices.csv, p3_pooled_curves.csv,
p3_twin_individual.csv (diagnostic; not used); with --mrh-units-dir also p3_frozen_weights_mrhydra.csv.

Usage: --dry-run | --repro-check | --run
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.probe_linear import W_GRID  # noqa: E402

ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
TWINS = (0, 7, 42, 123, 2026)
COMPARATORS = ("hydra", "quant")
N_DATASETS = 96
N_DRAWS = 10


def _filter(df: pd.DataFrame) -> pd.DataFrame:
    required = {"dataset", "arm", "probe", "n", "draw", "acc", "block", "fixed_w"}
    assert required.issubset(df.columns), sorted(required - set(df.columns))
    out = df[(df.probe == "linear") & (df.n.astype(str) == "5")].copy()
    out["fixed_w"] = pd.to_numeric(out.fixed_w, errors="coerce")
    return out


def load_frames(directory: Path, expected: int) -> dict[str, pd.DataFrame]:
    files = sorted(directory.glob("*__f0.csv"))
    assert len(files) == expected, f"expected {expected} frames in {directory}, found {len(files)}"
    out = {}
    for path in files:
        df = _filter(pd.read_csv(path))
        assert df.dataset.nunique() == 1, path
        name = str(df.dataset.iloc[0])
        assert path.name == f"{name}__f0.csv", (path.name, name)
        out[name] = df
    return out


def weights_of(frames: dict[str, pd.DataFrame]) -> list[float]:
    grids = {tuple(sorted(f.fixed_w.dropna().unique())) for f in frames.values()}
    assert len(grids) == 1, f"fixed_w grids differ across datasets: {len(grids)}"
    grid = list(grids.pop())
    assert grid == list(W_GRID), (grid, W_GRID)
    return grid


def block_acc(df: pd.DataFrame, block: str, w: float) -> float:
    """Mean test accuracy over the 10 draws of one block at one fixed weight."""
    x = df[(df.block == block) & (df.arm == "fused") & np.isclose(df.fixed_w, w)].sort_values("draw")
    assert len(x) == N_DRAWS and x.draw.nunique() == N_DRAWS, (block, w, len(x))
    acc = x.acc.to_numpy(float)
    assert np.isfinite(acc).all() and ((0.0 <= acc) & (acc <= 1.0)).all()
    return float(acc.mean())


def accuracy_tensor(frames, weights, families) -> dict[tuple[str, str], np.ndarray]:
    """A[(family, kind)] = (n_datasets, n_weights) mean accuracy; kind = "pre" or "twin"."""
    datasets = sorted(frames)
    out = {}
    for fam in families:
        for kind, blocks in (("pre", [f"{fam}__pre"]),
                             ("twin", [f"{fam}__twin{t}" for t in TWINS])):
            A = np.empty((len(datasets), len(weights)))
            for i, ds in enumerate(datasets):
                for j, w in enumerate(weights):
                    A[i, j] = float(np.mean([block_acc(frames[ds], b, w) for b in blocks]))
            assert np.isfinite(A).all()
            out[(fam, kind)] = A
    return out


def comparator_tensor(frames, fam, datasets, weights) -> np.ndarray:
    """A = (n_datasets, n_weights) mean accuracy of the fused R + fam arm."""
    A = np.empty((len(datasets), len(weights)))
    for i, ds in enumerate(datasets):
        for j, w in enumerate(weights):
            A[i, j] = block_acc(frames[ds], fam, w)
    assert np.isfinite(A).all()
    return A


def pooled_choice(A: np.ndarray, weights) -> int:
    """argmax over weights of the column mean; ties go to the smaller w."""
    m = A.mean(0)
    best = np.flatnonzero(np.isclose(m, m.max()))
    assert len(best) >= 1
    return int(best[0])


def loo_choices(A: np.ndarray, weights) -> np.ndarray:
    """Per held-out row: argmax over weights of the mean of the other rows; ties to smaller w."""
    n = A.shape[0]
    tot = A.sum(0)
    out = np.empty(n, np.int64)
    for i in range(n):
        m = (tot - A[i]) / (n - 1)
        out[i] = int(np.flatnonzero(np.isclose(m, m.max()))[0])
    return out


def mode_share(choices: np.ndarray, n_weights: int) -> tuple[int, float]:
    counts = np.bincount(choices, minlength=n_weights)
    best = np.flatnonzero(counts == counts.max())[0]      # ties to the smaller w
    return int(best), float(counts[best] / len(choices))


def run(args):
    k2 = load_frames(args.k2_dir, args.n_datasets)
    weights = weights_of(k2)
    assert len(weights) == len(W_GRID)
    n = load_frames(args.n1_dir / "units", args.n_datasets)
    assert sorted(n) == sorted(k2), "N1 and K2 dataset sets differ"

    tensors = accuracy_tensor(k2, weights, ENCODERS)
    comp = {}
    sources = {}
    for fam in COMPARATORS:
        comp[fam] = comparator_tensor(n, fam, sorted(n), weights)
        sources[fam] = "results/n/units/"
    if args.mrh_units_dir is not None:
        mrh = load_frames(args.mrh_units_dir, args.n_datasets)
        assert sorted(mrh) == sorted(k2), "MR-Hydra and K2 dataset sets differ"
        comp["mr_hydra"] = comparator_tensor(mrh, "mr_hydra", sorted(mrh), weights)
        mrh_path = args.mrh_units_dir.resolve()
        sources["mr_hydra"] = (str(mrh_path.relative_to(ROOT)) + "/" if mrh_path.is_relative_to(ROOT)
                               else str(mrh_path) + "/")

    frozen, choices, curves, individual = [], [], [], []
    for (fam, kind), A in tensors.items():
        j = pooled_choice(A, weights)
        ch = loo_choices(A, weights)
        mj, share = mode_share(ch, len(weights))
        frozen.append(dict(family=fam, kind=kind, w_frozen=weights[j], w_mode=weights[mj],
                           mode_share=share, mean_acc_frozen=float(A[:, j].mean()),
                           mean_acc_at_w1=float(A[:, -1].mean()), n_datasets=len(A),
                           flag_w1=bool(np.isclose(weights[j], 1.0)),
                           agree_pooled_mode=bool(j == mj), source="results/k2/"))
        for i, ds in enumerate(sorted(k2)):
            choices.append(dict(dataset=ds, family=fam, kind=kind, w_loo=weights[ch[i]]))
        for jj, w in enumerate(weights):
            curves.append(dict(family=fam, kind=kind, w=w, mean_acc=float(A[:, jj].mean()),
                               n_datasets=len(A)))
        if kind == "twin":
            for t in TWINS:
                At = np.empty_like(A)
                for i, ds in enumerate(sorted(k2)):
                    for jj, w in enumerate(weights):
                        At[i, jj] = block_acc(k2[ds], f"{fam}__twin{t}", w)
                jt = pooled_choice(At, weights)
                cht = loo_choices(At, weights)
                mjt, sharet = mode_share(cht, len(weights))
                individual.append(dict(family=fam, twin_seed=t, w_frozen=weights[jt],
                                       w_mode=weights[mjt], mode_share=sharet,
                                       mean_acc_frozen=float(At[:, jt].mean()),
                                       flag_w1=bool(np.isclose(weights[jt], 1.0)),
                                       note="diagnostic only, not the frozen value"))
    for fam, A in comp.items():
        j = pooled_choice(A, weights)
        ch = loo_choices(A, weights)
        mj, share = mode_share(ch, len(weights))
        frozen.append(dict(family=fam, kind="comparator", w_frozen=weights[j], w_mode=weights[mj],
                           mode_share=share, mean_acc_frozen=float(A[:, j].mean()),
                           mean_acc_at_w1=float(A[:, -1].mean()), n_datasets=len(A),
                           flag_w1=bool(np.isclose(weights[j], 1.0)),
                           agree_pooled_mode=bool(j == mj), source=sources[fam]))
        for i, ds in enumerate(sorted(n)):
            choices.append(dict(dataset=ds, family=fam, kind="comparator", w_loo=weights[ch[i]]))
        for jj, w in enumerate(weights):
            curves.append(dict(family=fam, kind="comparator", w=w, mean_acc=float(A[:, jj].mean()),
                               n_datasets=len(A)))

    fw = pd.DataFrame(frozen).sort_values(["kind", "family"]).reset_index(drop=True)
    base = fw[fw.family != "mr_hydra"].reset_index(drop=True)
    assert len(base) == 2 * len(ENCODERS) + len(COMPARATORS)
    check_existing(base, args.check_weights)
    assert len(fw) == len(base) + (1 if args.mrh_units_dir is not None else 0)
    assert fw.w_frozen.isin(weights).all()
    if args.mrh_units_dir is not None:
        assert args.out_dir.resolve() != args.check_weights.parent.resolve(), \
            "--out-dir must not be the committed P3 directory when --mrh-units-dir is set"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base.to_csv(args.out_dir / "p3_frozen_weights.csv", index=False)
    ch_df = pd.DataFrame(choices)
    cu_df = pd.DataFrame(curves)
    if args.mrh_units_dir is not None:
        ch_df = ch_df[ch_df.family != "mr_hydra"].reset_index(drop=True)
        cu_df = cu_df[cu_df.family != "mr_hydra"].reset_index(drop=True)
    ch_df.to_csv(args.out_dir / "p3_loo_choices.csv", index=False)
    cu_df.to_csv(args.out_dir / "p3_pooled_curves.csv", index=False)
    pd.DataFrame(individual).to_csv(args.out_dir / "p3_twin_individual.csv", index=False)
    if args.mrh_units_dir is not None:
        mrow = fw[fw.family == "mr_hydra"]
        assert len(mrow) == 1 and mrow.kind.iloc[0] == "comparator"
        args.mrh_out.parent.mkdir(parents=True, exist_ok=True)
        mrow.to_csv(args.mrh_out, index=False)
        print(f"MR-Hydra row written to {args.mrh_out}")
    print(fw.round(4).to_string(index=False))
    print(f"weights grid {weights}  draws {N_DRAWS}  datasets {len(k2)}")
    off = fw[fw.flag_w1]
    print("twins/encoders with frozen w = 1:", ", ".join(f"{r.family}[{r.kind}]" for _, r in off.iterrows())
          or "none")


def check_existing(fw: pd.DataFrame, path: Path) -> None:
    """The 12 standard rows must equal the committed P3 rows in every committed column."""
    ref = pd.read_csv(path)
    assert len(ref) == len(fw), (len(ref), len(fw))
    m = fw.merge(ref, on=["family", "kind"], suffixes=("_new", "_ref"), validate="one_to_one")
    assert len(m) == len(ref), "family/kind rows do not match the committed file"
    for col in ("w_frozen", "w_mode", "n_datasets", "flag_w1", "agree_pooled_mode", "source"):
        assert (m[f"{col}_new"].to_numpy() == m[f"{col}_ref"].to_numpy()).all(), \
            f"{col} differs: {m[['family', 'kind', f'{col}_new', f'{col}_ref']]}"
    diffs = {col: float(np.max(np.abs(m[f"{col}_new"].to_numpy(float) -
                                    m[f"{col}_ref"].to_numpy(float))))
             for col in ("mode_share", "mean_acc_frozen", "mean_acc_at_w1")}
    print(f"P3 existing weights reproduced vs {path}: n={len(m)} max |diff|={diffs} "
          f"w={ {f'{a}[{b}]': float(c) for a, b, c in zip(m.family, m.kind, m.w_frozen_new)} }")
    assert max(diffs.values()) <= 1e-12, diffs


def existing_frozen(args) -> pd.DataFrame:
    """Re-derive only the 12 pre-existing rows (K2 encoders, N1 comparators) for the repro check."""
    k2 = load_frames(args.k2_dir, args.n_datasets)
    weights = weights_of(k2)
    n = load_frames(args.n1_dir / "units", args.n_datasets)
    assert sorted(n) == sorted(k2), "N1 and K2 dataset sets differ"
    rows = []

    def row(fam, kind, A, source):
        j = pooled_choice(A, weights)
        ch = loo_choices(A, weights)
        mj, share = mode_share(ch, len(weights))
        return dict(family=fam, kind=kind, w_frozen=weights[j], w_mode=weights[mj],
                    mode_share=share, mean_acc_frozen=float(A[:, j].mean()),
                    mean_acc_at_w1=float(A[:, -1].mean()), n_datasets=len(A),
                    flag_w1=bool(np.isclose(weights[j], 1.0)),
                    agree_pooled_mode=bool(j == mj), source=source)

    for (fam, kind), A in accuracy_tensor(k2, weights, ENCODERS).items():
        rows.append(row(fam, kind, A, "results/k2/"))
    for fam in COMPARATORS:
        rows.append(row(fam, "comparator", comparator_tensor(n, fam, sorted(n), weights),
                        "results/n/units/"))
    return pd.DataFrame(rows)


def repro_check(args):
    """Stored K2 / N1 MiniRocket rows must equal the audit's committed rows (same probe, same draws),
    and the 12 committed P3 weights must be reproduced exactly."""
    for label, directory, prefix in (("K2", args.k2_dir, ""), ("N1", args.n1_dir / "units", "")):
        frames = load_frames(directory, args.n_datasets)
        ds = sorted(frames)[0]
        k = frames[ds]
        source = pd.read_csv(ROOT / "results" / "audit" / f"{ds}__f0" / "R.csv")
        source = source[(source.probe == "linear") & (source.n.astype(str) == "5")].sort_values("draw")
        actual = k[(k.block == "R") & (k.arm == "R")].sort_values("draw")
        m = actual[["draw", "acc"]].merge(source[["draw", "acc"]], on="draw", suffixes=("_run", "_stored"))
        assert len(m) == N_DRAWS, (label, len(m))
        diff = float(np.max(np.abs(m.acc_run.to_numpy() - m.acc_stored.to_numpy())))
        print(f"P3 repro {label} {ds} MiniRocket arm vs results/audit: max |diff|={diff:.12g}")
        assert diff <= args.repro_tolerance, (label, diff)
    check_existing(existing_frozen(args), args.check_weights)


def dry_run(args):
    """Planted-answer smoke test of the selection rule, no data."""
    rng = np.random.default_rng(args.seed)
    weights = list(W_GRID)
    n_ds, fams = 6, ("a", "b")
    frames = {}
    truth = {}
    for f_i, fam in enumerate(fams):
        truth[fam] = weights[[1, 4][f_i]]
    for i in range(n_ds):
        rows = []
        for fam in fams:
            for kind, blocks in (("pre", [f"{fam}__pre"]),
                                 ("twin", [f"{fam}__twin{t}" for t in TWINS])):
                for b in blocks:
                    for j, w in enumerate(weights):
                        base = 0.5 + (0.1 if np.isclose(w, truth[fam]) else 0.0) - 0.05 * abs(j - 3) / 3
                        for d in range(N_DRAWS):
                            rows.append(dict(dataset=f"d{i}", arm="fused", probe="linear", n="5", draw=d,
                                             acc=float(np.clip(base + rng.normal(0, 1e-6), 0, 1)),
                                             block=b, fixed_w=w))
            rows.append(dict(dataset=f"d{i}", arm="R", probe="linear", n="5", draw=0, acc=0.5,
                             block="R", fixed_w=np.nan))
        frames[f"d{i}"] = _filter(pd.DataFrame(rows))
    A = accuracy_tensor(frames, weights, fams)
    for fam in fams:
        for kind in ("pre", "twin"):
            j = pooled_choice(A[(fam, kind)], weights)
            assert np.isclose(weights[j], truth[fam]), (fam, kind, weights[j], truth[fam])
            ch = loo_choices(A[(fam, kind)], weights)
            assert ch.shape == (n_ds,)
            mj, share = mode_share(ch, len(weights))
            assert np.isclose(weights[mj], truth[fam]) and 0.0 <= share <= 1.0
    # ties go to the smaller w
    flat = np.zeros((3, len(weights)))
    flat[:, 2] = flat[:, 5] = 1.0
    assert pooled_choice(flat, weights) == 2
    assert loo_choices(flat, weights).tolist() == [2, 2, 2]
    # w = 1 detected as switched off
    one = np.zeros((3, len(weights)))
    one[:, -1] = 1.0
    assert np.isclose(weights[pooled_choice(one, weights)], 1.0)
    print(f"P3 dry-run PASS seed={args.seed} planted w={ {f: float(t) for f, t in truth.items()} } "
          f"weights={len(weights)} datasets={n_ds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2-dir", type=Path, default=ROOT / "results" / "k2")
    ap.add_argument("--n1-dir", type=Path, default=ROOT / "results" / "n")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase0" / "p3")
    ap.add_argument("--n-datasets", type=int, default=N_DATASETS)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--repro-tolerance", type=float, default=1e-12)
    ap.add_argument("--mrh-units-dir", type=Path, default=None)
    ap.add_argument("--mrh-out", type=Path,
                    default=ROOT / "results" / "phase0" / "p3" / "p3_frozen_weights_mrhydra.csv")
    ap.add_argument("--check-weights", type=Path,
                    default=ROOT / "results" / "phase0" / "p3" / "p3_frozen_weights.csv")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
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
