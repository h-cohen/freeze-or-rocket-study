"""L4 (X22): leave-one-UCR-dataset-out weight selection and fixed-weight sensitivity.

CPU-only arithmetic over committed `results/k2/*.csv`. No new probe is fitted.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket import probe_linear as PL  # noqa: E402

ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
TWINS = ("twin0", "twin7", "twin42", "twin123", "twin2026")


def load_k2(directory: Path, expected_datasets: int) -> dict[str, pd.DataFrame]:
    files = sorted(directory.glob("*.csv"))
    assert len(files) == expected_datasets, f"expected {expected_datasets} K2 files, found {len(files)}"
    out = {}
    for path in files:
        df = pd.read_csv(path)
        required = {"dataset", "arm", "probe", "n", "draw", "acc", "block", "fixed_w"}
        assert required.issubset(df.columns), f"{path}: missing columns {required - set(df.columns)}"
        df = df[(df.probe == "linear") & (df.n.astype(str) == "5")].copy()
        assert df.dataset.nunique() == 1 and df.dataset.iloc[0] + "__f0.csv" == path.name
        assert df[df.block == "R"].draw.nunique() == 10, f"{path}: R draw-count != 10"
        out[df.dataset.iloc[0]] = df
    return out


def fixed_rows(df: pd.DataFrame, block: str, weight: float) -> np.ndarray:
    x = df[(df.block == block) & (df.arm == "fused") &
           np.isclose(pd.to_numeric(df.fixed_w, errors="coerce"), weight)]
    x = x.sort_values("draw")
    assert len(x) == 10 and x.draw.nunique() == 10, (block, weight, len(x))
    return x.acc.to_numpy(float)


def summarize(values: np.ndarray, bootstrap_n: int, percentile_seed: int, bca_seed: int) -> dict:
    p = M.mean_ci(values, n_boot=bootstrap_n, seed=percentile_seed)
    b = M.bca_ci(values, bootstrap_n, seed=bca_seed)
    return dict(n_datasets=len(values), mean=float(np.mean(values)), lo95=p["lo95"], hi95=p["hi95"],
                bca_lo95=b[0], bca_hi95=b[1])


def run(args):
    if set(args.fixed_weights) != {0.9, 0.75}:
        raise ValueError("L4(b) weights are fixed by steering: 0.9 and 0.75")
    data = load_k2(args.k2_dir, args.n_datasets)
    datasets = sorted(data)
    weights = sorted({float(w) for df in data.values()
                      for w in pd.to_numeric(df.fixed_w, errors="coerce").dropna().unique()})
    assert weights, "K2 fixed_w grid is empty"
    per_dataset, fixed = [], []
    for held in datasets:
        others = [d for d in datasets if d != held]
        assert len(others) == args.n_datasets - 1
        # Select separately for pre and twin; twins are averaged before selecting their common w.
        for family in ENCODERS:
            pre_scores, twin_scores = {}, {}
            for w in weights:
                pre_scores[w] = np.mean([fixed_rows(data[d], f"{family}__pre", w).mean()
                                         for d in others])
                twin_scores[w] = np.mean([
                    fixed_rows(data[d], f"{family}__{twin}", w).mean()
                    for d in others for twin in TWINS
                ])
            w_pre = max(weights, key=lambda w: (pre_scores[w], -w))
            w_twin = max(weights, key=lambda w: (twin_scores[w], -w))
            r = data[held]
            r_acc = r[(r.block == "R") & (r.arm == "R")].sort_values("draw").acc.to_numpy(float)
            assert len(r_acc) == 10
            b_pre = float(fixed_rows(r, f"{family}__pre", w_pre).mean() - r_acc.mean())
            twin_b = [fixed_rows(r, f"{family}__{t}", w_twin).mean() - r_acc.mean() for t in TWINS]
            b_twin = float(np.mean(twin_b))
            per_dataset.append(dict(dataset=held, encoder=family, w_pre=w_pre, w_twin=w_twin,
                                    B_pre=b_pre, B_twin=b_twin, G_cond=b_pre - b_twin))
            for w in args.fixed_weights:
                fixed.append(dict(dataset=held, encoder=family, fixed_w=w,
                                  label="not fixed in advance",
                                  B_pre=float(fixed_rows(r, f"{family}__pre", w).mean() - r_acc.mean()),
                                  **{f"B_{t}": float(fixed_rows(r, f"{family}__{t}", w).mean()
                                                       - r_acc.mean()) for t in TWINS}))

    per = pd.DataFrame(per_dataset)
    per.to_csv(args.out_dir / "l4a_per_dataset.csv", index=False)
    ci_rows = []
    for fam, group in per.groupby("encoder", sort=False):
        for col in ("B_pre", "B_twin", "G_cond"):
            ci_rows.append(dict(encoder=fam, quantity=col,
                                **summarize(group[col].to_numpy(float), args.bootstrap_n,
                                            args.percentile_seed, args.bca_seed)))
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(args.out_dir / "l4a_summary.csv", index=False)
    pd.DataFrame(fixed).to_csv(args.out_dir / "l4b_not_fixed_in_advance.csv", index=False)
    print(ci.round(4).to_string(index=False))


def repro_check(args):
    data = load_k2(args.k2_dir, args.n_datasets)
    ds = sorted(data)[0]
    k2 = data[ds]
    source = pd.read_csv(ROOT / "results" / "audit" / f"{ds}__f0" / "R.csv")
    source = source[(source.probe == "linear") & (source.n.astype(str) == "5")].sort_values("draw")
    actual = k2[(k2.block == "R") & (k2.arm == "R")].sort_values("draw")
    m = actual[["draw", "acc"]].merge(source[["draw", "acc"]], on="draw", suffixes=("_k2", "_stored"))
    assert len(m) == 10, f"baseline row count {len(m)} != 10"
    diff = float(np.max(np.abs(m.acc_k2.to_numpy() - m.acc_stored.to_numpy())))
    print(f"L4 repro {ds} K2 R vs results/audit R: max |diff|={diff:.12g}")
    assert diff <= args.repro_tolerance


def dry_run(args):
    rng = np.random.default_rng(args.seed)
    scores = rng.normal(size=(4, 3, 2))
    assert scores.shape == (4, 3, 2) and np.isfinite(scores).all()
    held = 1
    choice = int(np.argmax(scores[[i for i in range(4) if i != held]].mean(axis=(0, 2))))
    assert 0 <= choice < 3
    print(f"L4 dry-run PASS seed={args.seed} selection_grid_index={choice}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2-dir", type=Path, default=ROOT / "results" / "k2")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "l")
    ap.add_argument("--n-datasets", type=int, default=96)
    ap.add_argument("--fixed-weights", type=float, nargs="+", default=[0.9, 0.75])
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--percentile-seed", type=int, default=0)
    ap.add_argument("--bca-seed", type=int, default=20261111)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--repro-tolerance", type=float, default=1e-12)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        run(args)
    if not (args.dry_run or args.repro_check or args.run):
        ap.error("select --dry-run, --repro-check, or --run")


if __name__ == "__main__":
    main()
