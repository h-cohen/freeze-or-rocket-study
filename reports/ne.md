# NE: twin lesson, exploratory (EXPLORATORY; see XE_deviation.md)

All numbers [derived here] from committed files; accuracy points vs MiniRocket alone, n=5, linear probe, 96 UCR development datasets unless stated. 95% percentile bootstrap over datasets.

## E1. Fixed w=0.5 with intervals (fills Fig 2b)
Source `results/new/twin/e1_w05_intervals.csv` (BCa columns there too). Means match sensitivity.csv SE2.

| Encoder | B(E_pre) | B(E_twin) | G_cond |
|---|---|---|---|
| MOMENT | -0.54 [-1.15, 0.03] | -3.12 [-4.06, -2.26] | 2.58 [1.80, 3.45] |
| Mantis-8M | 0.19 [-0.44, 0.85] | -0.71 [-1.30, -0.10] | 0.91 [0.24, 1.64] |
| Mantis+ | -0.59 [-1.18, -0.01] | -0.71 [-1.30, -0.10] | 0.12 [-0.48, 0.70] |
| MantisV2 | -0.04 [-0.68, 0.57] | -0.69 [-1.26, -0.13] | 0.66 [0.02, 1.31] |
| Chronos | -0.62 [-1.20, -0.05] | -4.22 [-5.13, -3.34] | 3.60 [2.80, 4.43] |

At w=0.5 no encoder has B(E_pre) clearly above 0; MOMENT and Chronos G_cond is positive because B(E_twin) is strongly negative.

## E2. Simulation: why a random block hurts (toy, `e2_sim.csv`)
Setup: 10 classes, 5 train/class, R block 1000 features with class signal in 5%, X block with no class signal; blocks standardised and /sqrt(width); fused linear kernel; ridge alpha by LOO; 200 replicates. R alone: 57.2% accuracy. Mean change in accuracy points (SE <= 0.35):

| X block | width | w=0.9 | 0.75 | 0.5 | 0.25 |
|---|---|---|---|---|---|
| white noise | 256 | -0.8 | -8.6 | -28.6 | -41.4 |
| white noise | 1024 | -0.3 | -2.6 | -15.2 | -35.1 |
| low-rank nuisance (8 factors) | 256 | -8.9 | -20.4 | -29.9 | -37.4 |
| low-rank nuisance (8 factors) | 1024 | -8.6 | -20.1 | -29.3 | -36.6 |

Explanation:
1. With 50 training points the fused kernel is w K_R + (1-w) K_X; the class signal lives only in K_R and its weight falls with w.
2. A white-noise block has Gram close to identity (a harmless ridge shift) plus off-diagonal noise of size 1/sqrt(width); narrower blocks add more of it, so 256 hurts about twice as much as 1024 at w=0.5.
3. A low-rank block (like real embeddings, which are dominated by a few nuisance directions) adds large class-irrelevant eigen-directions that LOO ridge cannot shrink without also shrinking the signal; harm is almost independent of width and already large at w=0.9.
4. Damage shrinks monotonically as w -> 1; at w=1 it is zero by construction.
5. Caveat: magnitudes here far exceed the real -0.3 to -4 points because this R is weak and the toy blocks have equal kernel scale; the sim shows direction and ordering (smaller w, smaller width for white noise, low rank), not size. Real twin blocks are random-weight network features of the series, not independent noise.

## E3. Twins for MOMENT and Chronos at w=0.90
No embedding or GPU needed: all 5 twin seeds were already refit at w=0.90 in K2 (`results/k2`); the frozen protocol set w=1 (B=0 exactly), the data for 0.90 exist. Source `e3_w090_twins.csv`, `e3_curve_by_w.csv`. K2 at w=0.5 reproduces SE2 exactly (`e3_check_k2_vs_se2.csv`).

| Encoder (w=0.90) | B(E_pre) | B(E_twin), 5 seeds averaged | G_cond |
|---|---|---|---|
| MOMENT | 0.14 [-0.03, 0.30] | -0.29 [-0.55, -0.05] | 0.42 [0.21, 0.65] |
| Chronos | 0.43 [0.22, 0.66] | -0.41 [-0.58, -0.25] | 0.84 [0.60, 1.10] |
| Mantis-8M (ref) | 0.59 | 0.11 [-0.10, 0.34] | 0.48 [0.27, 0.71] |
| Mantis+ (ref) | 0.28 | 0.11 [-0.10, 0.34] | 0.17 [-0.03, 0.39] |
| MantisV2 (ref) | 0.47 | 0.09 [-0.15, 0.33] | 0.38 [0.15, 0.64] |

Per-seed B(E_twin): MOMENT -0.22 to -0.36, Chronos -0.39 to -0.43 (seeds agree; `e3_w090_twins.csv`).
B(E_twin) and G_cond by w (means): MOMENT B_twin -15.2/-9.2/-6.1/-3.1/-1.1/-0.3/0 at w = 0/0.1/0.25/0.5/0.75/0.9/1; Chronos -30.1/-17.2/-9.6/-4.2/-1.6/-0.4/0. Twin harm is monotone in 1-w; at w=0.9 MOMENT and Chronos twins still lose (CI excludes 0) while Mantis twins do not. G_cond at w=0.9 is positive but small, and is mostly B(E_pre) minus B(E_twin).

## E4. Does twin degradation generalise? (UEA 20 datasets, MONSTER 22 datasets, n=5)
Source `e4_uea_monster_twin.csv`; learned-w means match committed tables. Entries: mean [95% CI].

| Collection | Encoder | w | B(E_pre) | B(E_twin) | G_cond |
|---|---|---|---|---|---|
| UEA | MOMENT | learned | -1.51 [-4.54, 0.21] | -0.27 [-2.69, 2.26] | -1.24 [-3.54, 0.53] |
| UEA | MOMENT | 0.5 | -3.45 [-9.37, -0.17] | -4.70 [-11.30, -0.28] | 1.25 [-0.64, 2.89] |
| UEA | Mantis-8M | learned | 1.53 [0.45, 2.75] | 0.52 [0.01, 1.04] | 1.00 [0.08, 2.05] |
| UEA | Mantis-8M | 0.5 | 0.69 [-0.97, 2.28] | 0.43 [-1.80, 2.51] | 0.26 [-1.18, 1.64] |
| UEA | MantisV2 | learned | 1.04 [-0.08, 2.39] | 0.42 [-0.09, 0.97] | 0.62 [-0.30, 1.66] |
| UEA | MantisV2 | 0.5 | 0.39 [-1.71, 2.39] | 0.37 [-1.52, 2.23] | 0.02 [-1.45, 1.42] |
| UEA | Chronos | learned | 0.60 [-0.28, 1.62] | 0.64 [-2.22, 4.43] | -0.04 [-3.19, 2.43] |
| UEA | Chronos | 0.5 | -0.27 [-2.03, 1.27] | -3.81 [-10.34, 0.45] | 3.53 [0.08, 8.77] |
| MONSTER | MOMENT | learned | 0.75 [-0.04, 1.60] | -0.29 [-1.03, 0.41] | 1.04 [0.10, 2.18] |
| MONSTER | MOMENT | 0.5 | 0.43 [-0.68, 1.53] | -2.80 [-4.94, -0.81] | 3.23 [1.35, 5.49] |
| MONSTER | Mantis-8M | learned | 1.08 [-0.01, 2.42] | -0.18 [-0.76, 0.57] | 1.26 [0.32, 2.43] |
| MONSTER | Mantis-8M | 0.5 | 0.68 [-0.73, 2.22] | -1.26 [-2.13, -0.30] | 1.94 [0.64, 3.32] |
| MONSTER | MantisV2 | learned | 1.26 [0.26, 2.49] | -0.42 [-0.85, 0.09] | 1.69 [0.71, 2.86] |
| MONSTER | MantisV2 | 0.5 | 0.37 [-1.06, 1.87] | -1.26 [-1.97, -0.50] | 1.63 [0.41, 2.98] |
| MONSTER | Chronos | learned | 1.52 [-0.13, 3.96] | -0.48 [-0.87, -0.05] | 2.00 [0.47, 4.34] |
| MONSTER | Chronos | 0.5 | 0.67 [-1.03, 2.96] | -2.71 [-4.27, -1.34] | 3.39 [1.54, 5.77] |

(Mantis+ shares Mantis twins; full list incl. Mantis+ in the CSV.) Reading: on MONSTER the twin loses at w=0.5 for all five encoders (CIs exclude 0) and mildly at learned w for Chronos only; G_cond is positive there largely through B(E_twin). On UEA (20 datasets, wide CIs, EigenWorms-dominated spread) MOMENT and Chronos twins lose at w=0.5 (CI touches 0 for Chronos) but Mantis twins do not and learned-w twin effects are not distinguishable from 0. Degradation therefore generalises to MONSTER, and weakly to UEA for MOMENT/Chronos; UEA is underpowered.
