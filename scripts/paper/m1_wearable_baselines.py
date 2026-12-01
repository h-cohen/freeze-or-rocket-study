"""M1 (EXPLORATORY, read-only): MR-Hydra alone vs MiniRocket alone on the three A2 wearables.

No probe, no GPU, no new score: everything is arithmetic over stored per-draw rows
  - MR-Hydra alone: results/i3/<dataset>__f*/MRH~n5.csv and MRH~n5.preds.npz (I3, X20)
  - MiniRocket alone: results/audit/<dataset>__f*/R.csv (+ R~1-5-10-20.csv where R.csv is absent), A2
and the A2 aggregation is reused unchanged (scripts/20_a2_stats.py: Scorer + encoder_quantities):
macro-F1 x 100 over the pooled eval windows of all folds of a dataset, per draw, averaged over the
10 stored draws at n = 5; 95% percentile interval from the paired subject-cluster bootstrap
(2,000 resamples, subjects pooled over folds, seed 0). Both baselines are scored by the same Scorer
instance, so the difference uses the same resample weights (paired).

Outputs (results/m/):
  m1_wearable_baselines.csv  acc(MR-Hydra alone), acc(MiniRocket alone), paired difference + interval
  m1_attribution.csv         the unpooled MiniRocket fold-mean (the L7 [CONFLICT] quantity), all folds
                             and the R.csv-only subset, so the 27.48 coincidence is documented
  m1_aggregation_check.csv   B(E_pre) recomputed under the A2 pooling for both R blocks vs the stored
                             results/i3/i3_wearables_n5.csv and results/a2/a5_report_n5.csv values

Usage:
  python scripts/paper/m1_wearable_baselines.py --dry-run
  python scripts/paper/m1_wearable_baselines.py
"""
import argparse
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
A2 = import_module("20_a2_stats")          # reuse the A2 aggregation, bootstrap and seed
AUD = ROOT / "results" / "audit"
I3 = ROOT / "results" / "i3"
A5 = ROOT / "results" / "a2" / "a5_report_n5.csv"
W1 = ROOT / "results" / "a2" / "w1.csv"
I3W = I3 / "i3_wearables_n5.csv"
DATASETS = ("capture24", "hhar", "pamap2")
MANTIS = ("mantis", "mantis_plus", "mantis_v2")


def r_rows(ds):
    """Stored MiniRocket rows at probe linear, n = 5, one row per (fold, draw).

    Most unit dirs hold R.csv; Capture-24 f2-f4 hold only the A15 budget-split name R~1-5-10-20.csv.
    Where both exist the values are identical (checked here), so the first file per fold is used."""
    per_fold = {}
    for f in sorted(AUD.glob(f"{ds}__f*/R*.csv")):
        d = pd.read_csv(f, dtype={"n": str})
        d = d[(d.probe == "linear") & (d.n == "5")]
        if not len(d):
            continue
        fold = int(d.fold.iloc[0])
        if fold in per_fold:                      # cross-check the duplicate file, then skip
            prev = per_fold[fold]
            m = prev.merge(d, on="draw", suffixes=("", "_b"))
            assert np.allclose(m.macro_f1, m.macro_f1_b) and np.allclose(m.acc, m.acc_b), \
                f"conflicting duplicate R rows for {ds} fold {fold}"
            continue
        per_fold[fold] = d
    assert per_fold, f"no stored R rows for {ds}"
    return pd.concat(per_fold.values(), ignore_index=True), sorted(per_fold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--n-boot", type=int, default=A2.NB)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "m")
    ap.add_argument("--dry-run", action="store_true", help="1 dataset, 50 resamples, no files written")
    a = ap.parse_args()
    if a.dry_run:
        a.datasets, a.n_boot = ["capture24"], 50

    i3w = pd.read_csv(I3W)
    assert (i3w.groupby("dataset").acc_R.nunique() == 1).all(), "acc_R differs across encoders"
    a5 = pd.read_csv(A5, dtype={"n": str})
    a5 = a5[a5.n == "5"].set_index(["dataset", "encoder"])
    w1 = pd.read_csv(W1).set_index(["dataset", "encoder"])

    base_rows, attr, chk = [], [], []
    for ds in a.datasets:
        sc = A2.Scorer(ds, cluster="subject", seed=a.seed, n_boot=a.n_boot)
        mrh = sc.score(I3, "MRH", "R", "linear", "5")
        mrk = sc.score(AUD, "R", "R", "linear", "5")
        assert np.isfinite([mrh.pt, mrk.pt]).all(), f"non-finite pooled score for {ds}"
        assert len(mrh.bs) == len(mrk.bs) == a.n_boot and len(mrh.jk) == len(mrk.jk)
        diff = mrh - mrk                       # same resample weights: paired
        lo, hi = diff.pct(0.95)
        blo, bhi = diff.bca(0.95)
        acc_mrh_csv = float(i3w[i3w.dataset == ds].acc_R.iloc[0])
        acc_mrk_csv = float(a5.loc[(ds, "mantis"), "acc_R"])
        rr, folds = r_rows(ds)
        base_rows.append(dict(dataset=ds, n_folds=len(folds), n_subjects=sc.n_clusters,
                              n_eval_windows=len(sc.y), n_boot=a.n_boot, seed=a.seed,
                              acc_mrh_pooled=mrh.pt, acc_minirocket_pooled=mrk.pt,
                              diff_mrh_minus_minirocket=diff.pt, diff_lo95=lo, diff_hi95=hi,
                              diff_bca_lo95=blo, diff_bca_hi95=bhi,
                              acc_mrh_i3_csv=acc_mrh_csv, acc_minirocket_a5_csv=acc_mrk_csv,
                              abs_diff_mrh_vs_i3_csv=abs(mrh.pt - acc_mrh_csv),
                              abs_diff_mrk_vs_a5_csv=abs(mrk.pt - acc_mrk_csv),
                              aggregation="macro-F1 x100, eval windows pooled over folds, mean over 10 draws, n=5",
                              mrh_rows=f"results/i3/{ds}__f*/MRH~n5.csv",
                              mrk_rows=f"results/audit/{ds}__f*/R*.csv"))
        # unpooled MiniRocket fold-mean (the L7 [CONFLICT] quantity)
        two = rr[rr.fold.isin([0, 1])]
        attr.append(dict(dataset=ds, acc_mrh_pooled=mrh.pt, acc_minirocket_pooled=mrk.pt,
                         minirocket_fold_mean_all_folds=float(100 * rr.macro_f1.mean()),
                         minirocket_fold_mean_folds01=float(100 * two.macro_f1.mean()),
                         n_folds_used=len(folds), n_folds_in_folds01=len(two.fold.unique()),
                         pooled_minus_fold_mean_all=float(mrk.pt - 100 * rr.macro_f1.mean()),
                         source=f"results/audit/{ds}__f*/R*.csv (macro_f1, probe linear, n=5)"))
        # M1.3: B(E_pre) under the same A2 pooling, both baselines, vs the stored tables
        for fam in MANTIS:
            b_mrh = (sc.score(I3, f"{fam}__pre", "fused", "linear", "5") - mrh).pt
            b_mrk = (sc.score(AUD, f"{fam}__pre", "fused", "linear", "5") - mrk).pt
            i3b = float(i3w[(i3w.dataset == ds) & (i3w.encoder == fam)].B_pre.iloc[0])
            a5b = float(a5.loc[(ds, fam), "B_pre"])
            chk.append(dict(dataset=ds, encoder=fam, aggregation_A2_pooled=True,
                            B_pre_mrh_recomputed=b_mrh, B_pre_mrh_i3_csv=i3b,
                            abs_diff_mrh=abs(b_mrh - i3b),
                            B_pre_minirocket_recomputed=b_mrk, B_pre_minirocket_a5_csv=a5b,
                            B_pre_minirocket_w1_csv=float(w1.loc[(ds, fam), "mean"]),
                            abs_diff_minirocket=abs(b_mrk - a5b)))
    base = pd.DataFrame(base_rows)
    at = pd.DataFrame(attr)
    ck = pd.DataFrame(chk)
    assert base.abs_diff_mrh_vs_i3_csv.max() < 1e-6, "MR-Hydra pooled score does not reproduce the I3 table"
    assert base.abs_diff_mrk_vs_a5_csv.max() < 1e-6, "MiniRocket pooled score does not reproduce A2"
    assert ck.abs_diff_mrh.max() < 1e-6 and ck.abs_diff_minirocket.max() < 1e-6, "B(E_pre) mismatch"
    assert np.allclose(ck.B_pre_minirocket_a5_csv, ck.B_pre_minirocket_w1_csv), "a5 vs w1 differ"
    cols = ["dataset", "acc_mrh_pooled", "acc_minirocket_pooled", "diff_mrh_minus_minirocket",
            "diff_lo95", "diff_hi95"]
    print(base[cols].round(4).to_string(index=False))
    print()
    print(at[["dataset", "acc_mrh_pooled", "minirocket_fold_mean_all_folds",
              "minirocket_fold_mean_folds01", "acc_minirocket_pooled"]].round(4).to_string(index=False))
    print()
    print(ck[["dataset", "encoder", "B_pre_mrh_recomputed", "B_pre_mrh_i3_csv",
              "B_pre_minirocket_recomputed", "B_pre_minirocket_a5_csv"]].round(4).to_string(index=False))
    if a.dry_run:
        print("\n[dry-run] checks pass; no files written")
        return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    base.to_csv(a.out_dir / "m1_wearable_baselines.csv", index=False)
    at.to_csv(a.out_dir / "m1_attribution.csv", index=False)
    ck.to_csv(a.out_dir / "m1_aggregation_check.csv", index=False)
    print(f"\nwrote three CSVs to {a.out_dir}")


if __name__ == "__main__":
    main()
