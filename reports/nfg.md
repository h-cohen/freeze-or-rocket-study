# Exposure split (F) and label sweep (G): EXPLORATORY

Track A, UCR audit set, linear probe (learned w), accuracy points x100. Intervals: 95% percentile bootstrap over datasets (10,000, seed 0). All numbers [derived here] from Stage 1 rows by `scripts/paper/nfg_exposure_ladder.py`; deviation note `reports/new/XFG_deviation.md`. Held-out H, H2, W not touched.

## F. Exposure split

**No usable within-encoder split.** `data/exposure.csv` flags all 96 Track A datasets "exposed" for MOMENT (and moment_small) and Mantis-8M (the papers say all UCR train splits were used). The other three encoders are "clean" on all 96. Unexposed datasets for MOMENT: 0. For Mantis-8M: 0. No conclusion on exposed vs unexposed within an encoder is possible. Files: `results/new/exposure/exposure_split.csv` (empty group has n_datasets=0 and NaN).

Per-encoder values on the whole set (all one exposure group), n=5 [derived here]:

| Encoder | group | B(E_pre) | G_cond |
|---|---|---|---|
| MOMENT | exposed | -0.28 [-0.64, 0.06] | 0.47 [0.02, 0.91] |
| Mantis-8M | exposed | 0.41 [-0.11, 0.94] | 0.83 [0.32, 1.38] |
| Mantis+ | clean | -0.34 [-0.79, 0.10] | 0.08 [-0.32, 0.46] |
| MantisV2 | clean | 0.16 [-0.42, 0.68] | 0.58 [0.06, 1.08] |
| Chronos | clean | -0.31 [-0.71, 0.09] | 0.33 [-0.08, 0.75] |

At n=all the same values are in the CSV (B(E_pre) intervals at n=all all include 0).

**Between-encoder contrast (confounded with encoder identity, not an exposure effect)**: mean of {MOMENT, Mantis-8M} minus mean of {Mantis+, MantisV2, Chronos}, per dataset, unpaired bootstrap (`exposure_diff.csv`):

| n | quantity | diff | unpaired 95% | paired 95% |
|---|---|---|---|---|
| 5 | B(E_pre) | 0.22 | [-0.29, 0.76] | [-0.10, 0.57] |
| 5 | G_cond | 0.32 | [-0.18, 0.84] | [-0.05, 0.70] |
| all | B(E_pre) | -0.11 | [-0.50, 0.27] | [-0.43, 0.19] |
| all | G_cond | -0.10 | [-0.58, 0.36] | [-0.48, 0.26] |

All include 0. The cleanest exposure comparison available is Mantis-8M vs Mantis+ (same architecture, different corpus): B(E_pre) at n=5 is 0.41 vs -0.34 per the table above, but the interval of their difference is in `results/x2/b3_exposure.csv`, not recomputed here. A true exposure test needs UCR datasets absent from the pretraining corpora (none in the audit set) or a non-UCR benchmark.

## G. Label sweep (n = labelled examples per class)

Subset: 64 audit datasets with all five budgets for all encoders (`results/new/ladder/common_subset_datasets.txt`; counts per n in `dataset_counts.csv`: n=1:96, 5:96, 10:86, 20:64, all:96). Sensitivity: ladder-flag and common (44 datasets), `ladder_ladder_common.csv`; at n=all B(E_pre) is 0.15 to 0.36 with MiniRocket 84.64 (44 datasets), but MOMENT n=1 B(E_pre) there is 0.76 [0.02, 1.49], so the n=1 reading depends on the subset.

B(E_pre) [derived here], file `ladder_common64.csv`:

| Encoder | n=1 | 5 | 10 | 20 | all |
|---|---|---|---|---|---|
| MOMENT | 0.33 [-0.31, 0.95] | -0.05 [-0.48, 0.38] | -0.04 [-0.40, 0.30] | -0.01 [-0.47, 0.41] | 0.02 [-0.49, 0.45] |
| Mantis-8M | 0.32 [-0.90, 1.46] | 0.85 [0.24, 1.54] | 0.35 [-0.06, 0.77] | 0.20 [-0.16, 0.58] | 0.41 [0.05, 0.87] |
| Mantis+ | 0.13 [-0.70, 0.97] | 0.06 [-0.38, 0.50] | 0.03 [-0.32, 0.38] | 0.36 [0.07, 0.69] | 0.49 [0.18, 0.86] |
| MantisV2 | 0.71 [-0.18, 1.61] | 0.58 [0.07, 1.14] | 0.10 [-0.32, 0.52] | 0.48 [0.21, 0.77] | 0.34 [0.02, 0.71] |
| Chronos | -0.50 [-1.46, 0.45] | -0.37 [-0.89, 0.11] | -0.08 [-0.55, 0.37] | 0.04 [-0.35, 0.45] | 0.26 [-0.07, 0.62] |

B(E_twin):

| Encoder | n=1 | 5 | 10 | 20 | all |
|---|---|---|---|---|---|
| MOMENT | -1.99 [-3.18, -0.89] | -0.74 [-1.15, -0.35] | -0.51 [-0.79, -0.29] | -0.22 [-0.47, -0.01] | -0.02 [-0.14, 0.10] |
| Mantis-8M | -1.22 [-2.01, -0.38] | -0.23 [-0.72, 0.32] | -0.23 [-0.58, 0.09] | -0.12 [-0.35, 0.13] | 0.13 [-0.08, 0.37] |
| Mantis+ | -1.22 [-2.01, -0.38] | -0.23 [-0.72, 0.32] | -0.23 [-0.58, 0.09] | -0.12 [-0.35, 0.13] | 0.13 [-0.08, 0.37] |
| MantisV2 | -0.99 [-1.80, -0.10] | -0.19 [-0.62, 0.28] | -0.14 [-0.49, 0.21] | -0.01 [-0.32, 0.29] | 0.17 [-0.06, 0.43] |
| Chronos | -3.11 [-4.05, -2.25] | -0.74 [-1.05, -0.47] | -0.44 [-0.72, -0.19] | -0.40 [-0.60, -0.22] | -0.00 [-0.06, 0.05] |

(Mantis-8M and Mantis+ twins are byte-identical by design, A17.3, so their B(E_twin) rows are equal.)

G_cond:

| Encoder | n=1 | 5 | 10 | 20 | all |
|---|---|---|---|---|---|
| MOMENT | 2.32 [1.28, 3.40] | 0.68 [0.12, 1.25] | 0.47 [0.15, 0.81] | 0.22 [-0.22, 0.64] | 0.04 [-0.48, 0.49] |
| Mantis-8M | 1.54 [0.58, 2.50] | 1.08 [0.44, 1.82] | 0.58 [0.25, 0.97] | 0.32 [0.05, 0.61] | 0.28 [-0.09, 0.79] |
| Mantis+ | 1.36 [0.65, 2.06] | 0.29 [-0.21, 0.75] | 0.26 [-0.03, 0.56] | 0.48 [0.16, 0.80] | 0.35 [0.01, 0.73] |
| MantisV2 | 1.70 [0.92, 2.52] | 0.77 [0.26, 1.35] | 0.24 [-0.10, 0.59] | 0.49 [0.18, 0.79] | 0.17 [-0.22, 0.59] |
| Chronos | 2.61 [1.54, 3.80] | 0.37 [-0.15, 0.86] | 0.36 [-0.04, 0.75] | 0.44 [0.09, 0.83] | 0.26 [-0.07, 0.62] |

MiniRocket accuracy (headroom), same 64 datasets (`minirocket_acc_common64.csv`):

| n | 1 | 5 | 10 | 20 | all |
|---|---|---|---|---|---|
| acc(R) | 53.36 [49.77, 56.95] | 68.17 [63.86, 72.53] | 73.95 [69.63, 78.29] | 77.82 [73.59, 82.01] | 84.01 [80.33, 87.47] |

**Headroom answer:** full-label MiniRocket mean accuracy is 84.01 on these 64 datasets (about 16 points below 100), versus 53.36 at n=1 [derived here].

**Readings (exploratory).**
- B(E_pre) is within about +-1 point at every n. Intervals that exclude 0: Mantis-8M n=5 and all, MantisV2 n=5, 20, all, Mantis+ n=20, all. MOMENT and Chronos never exclude 0 with a positive sign. The pattern is not monotone in n; no evidence here that B(E_pre) shrinks as labels grow.
- B(E_twin) is strongly negative at small n and tends to 0 at "all" (Chronos -3.11 at n=1 to -0.00). So G_cond at small n is mostly twin loss, and at "all" G_cond ~ B(E_pre) (twin ~ 0 or slightly positive).
- Headroom is large at small n but B(E_pre) does not grow into it; at n=all with ~16 points of headroom the gain is <=0.5 points.
- 64-dataset subset is not a random subset (needs enough per-class train samples for n=20); read as conditional on that.

Figure: `results/new/ladder/ladder.pdf` (B(E_pre) vs n, Okabe-Ito colours, markers and line styles differ by encoder, 95% bootstrap bars).
