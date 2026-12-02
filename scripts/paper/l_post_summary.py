"""Post-run aggregation for L4(b) and L7 (X22).

Arithmetic only over committed CSVs: no probe is fitted, no new score is produced.
Writes results/l/l4b_summary.csv, results/l/l7_per_fold.csv, results/l/l7_summary.csv
and results/l/l7_vs_normalised.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402

ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
TWIN_SEEDS = (0, 7, 42, 123, 2026)
L7_DATASETS = ("capture24", "hhar", "pamap2", "uci_har", "mhealth", "harth", "wisdm")
L7_FAMILIES = ("mantis", "mantis_plus", "mantis_v2")


def l4b(args):
    df = pd.read_csv(args.l4_dir / "l4b_not_fixed_in_advance.csv")
    assert set(df.label) == {"not fixed in advance"}, "L4(b) label must stay 'not fixed in advance'"
    assert set(df.fixed_w) == {0.9, 0.75} and df.encoder.nunique() == 5 and df.dataset.nunique() == 96
    twin_cols = [f"B_twin{s}" for s in TWIN_SEEDS]
    rows = []
    for (enc, w), g in df.groupby(["encoder", "fixed_w"], sort=False):
        assert len(g) == 96
        b_pre = g.B_pre.to_numpy(float)
        b_twin = g[twin_cols].to_numpy(float).mean(axis=1)
        for q, x in (("B_pre", b_pre), ("B_twin", b_twin), ("G_cond", b_pre - b_twin)):
            ci = M.mean_ci(x, n_boot=args.bootstrap_n, seed=args.percentile_seed)
            rows.append(dict(encoder=enc, fixed_w=w, quantity=q, label="not fixed in advance",
                             n_datasets=len(x), mean_points=100 * ci["mean"],
                             lo95_points=100 * ci["lo95"], hi95_points=100 * ci["hi95"]))
    out = pd.DataFrame(rows)
    out.to_csv(args.l4_dir / "l4b_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


def l7_fold_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert df.groupby("block").size().eq(10).all(), f"{path}: block size != 10 draws"
    base = df[df.block == "R_raw"].groupby("draw").macro_f1_points.mean()
    rec = dict(dataset=df.dataset.iloc[0], fold=int(df.fold.iloc[0]),
               R_raw_f1=float(base.mean()))
    hy = df[df.block == "Hydra_raw"].groupby("draw").macro_f1_points.mean()
    rec["Hydra_raw_f1"] = float(hy.mean())
    rec["B_Hydra_raw"] = float((hy - base).mean())
    for fam in L7_FAMILIES:
        pre = df[df.block == f"{fam}__pre"].groupby("draw").B_points.mean()
        twins = df[df.block.isin([f"{fam}__twin{s}" for s in TWIN_SEEDS])] \
            .groupby("draw").B_points.mean()
        b_pre = float(pre.mean())
        b_twin = float(twins.mean())
        rec[f"{fam}_B_pre"] = b_pre
        rec[f"{fam}_B_twin"] = b_twin
        rec[f"{fam}_G_cond"] = b_pre - b_twin
        rec[f"{fam}_fused_f1"] = rec["R_raw_f1"] + b_pre
    return pd.DataFrame([rec])


def l7_normalised(datasets):
    """Canonical A2/W1 normalised-window B values, per dataset and encoder."""
    a5 = pd.read_csv(ROOT / "results" / "a2" / "a5_report_n5.csv")
    a5 = a5[a5.encoder.isin(L7_FAMILIES)][["dataset", "encoder", "acc_R", "B_pre", "B_twin"]]
    a5["source"] = "results/a2/a5_report_n5.csv"
    b2 = pd.read_csv(ROOT / "results" / "b2" / "b2a_cells.csv")
    b2 = b2[(b2.split == "subject") & b2.encoder.isin(L7_FAMILIES)]
    b2 = b2.assign(B_pre=b2["mean"], B_twin=np.nan, acc_R=np.nan,
                   source="results/b2/b2a_cells.csv (split=subject)")
    b2 = b2[["dataset", "encoder", "acc_R", "B_pre", "B_twin", "source"]]
    norm = pd.concat([a5, b2], ignore_index=True)
    norm = norm[norm.dataset.isin(datasets)]
    assert len(norm) == len(datasets) * len(L7_FAMILIES), (len(norm), datasets)
    return norm


def l7(args):
    files = sorted(args.l7_dir.glob("*__f*.csv"))
    assert len(files) == 28, f"expected 28 L7 fold files, found {len(files)}"
    folds = pd.concat([l7_fold_frame(p) for p in files], ignore_index=True)
    folds.to_csv(args.l7_dir / "l7_per_fold.csv", index=False)
    assert set(folds.dataset) == set(L7_DATASETS)
    rows = []
    for ds, g in folds.groupby("dataset", sort=False):
        for fam in L7_FAMILIES:
            rows.append(dict(scope=ds, encoder=fam, n_folds=len(g),
                             R_raw_f1=float(g.R_raw_f1.mean()),
                             B_pre=float(g[f"{fam}_B_pre"].mean()),
                             B_twin=float(g[f"{fam}_B_twin"].mean()),
                             G_cond=float(g[f"{fam}_G_cond"].mean()),
                             Hydra_raw_f1=float(g.Hydra_raw_f1.mean()),
                             B_Hydra_raw=float(g.B_Hydra_raw.mean())))
    overall = []
    for fam in L7_FAMILIES:
        ci = M.mean_ci(folds[f"{fam}_B_pre"].to_numpy(float), n_boot=args.bootstrap_n,
                       seed=args.percentile_seed)
        bt = M.mean_ci(folds[f"{fam}_B_twin"].to_numpy(float), n_boot=args.bootstrap_n,
                       seed=args.percentile_seed)
        g = M.mean_ci((folds[f"{fam}_B_pre"] - folds[f"{fam}_B_twin"]).to_numpy(float),
                      n_boot=args.bootstrap_n, seed=args.percentile_seed)
        overall.append(dict(scope="all7", encoder=fam, n_folds=len(folds),
                            R_raw_f1=float(folds.R_raw_f1.mean()),
                            B_pre=ci["mean"], B_pre_lo95=ci["lo95"], B_pre_hi95=ci["hi95"],
                            B_twin=bt["mean"], B_twin_lo95=bt["lo95"], B_twin_hi95=bt["hi95"],
                            G_cond=g["mean"], Hydra_raw_f1=float(folds.Hydra_raw_f1.mean()),
                            B_Hydra_raw=float(folds.B_Hydra_raw.mean())))
    summary = pd.concat([pd.DataFrame(rows), pd.DataFrame(overall)], ignore_index=True)
    summary["ci_note"] = np.where(summary.scope == "all7",
                                  "95% percentile over 28 dependent fold-units (descriptive)",
                                  "no interval: 1-5 fold-units per dataset")
    summary.to_csv(args.l7_dir / "l7_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    norm = l7_normalised(L7_DATASETS)
    ds_rows = pd.DataFrame(rows).rename(columns={"scope": "dataset"})
    merged = ds_rows.merge(norm, on=["dataset", "encoder"], how="left", validate="one_to_one",
                           suffixes=("", "_normalised"))
    merged = merged.rename(columns={"B_pre": "B_pre_raw", "B_twin": "B_twin_raw"})
    merged["delta_B_pre"] = merged.B_pre_raw - merged.B_pre_normalised
    merged["source_raw"] = "results/l/l7/<dataset>__f*.csv"
    merged.to_csv(args.l7_dir / "l7_vs_normalised.csv", index=False)
    print(merged[["dataset", "encoder", "B_pre_raw", "B_pre_normalised", "delta_B_pre",
                  "B_twin_raw", "B_twin_normalised"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l4-dir", type=Path, default=ROOT / "results" / "l")
    ap.add_argument("--l7-dir", type=Path, default=ROOT / "results" / "l" / "l7")
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--percentile-seed", type=int, default=0)
    ap.add_argument("--l4b", action="store_true")
    ap.add_argument("--l7", action="store_true")
    args = ap.parse_args()
    if args.l4b:
        l4b(args)
    if args.l7:
        l7(args)
    if not (args.l4b or args.l7):
        ap.error("select --l4b and/or --l7")


if __name__ == "__main__":
    main()
