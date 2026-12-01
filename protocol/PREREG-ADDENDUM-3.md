# Preregistration addendum 3: confirmatory held-out study

**Status:** frozen 2026-12-01, approved by the user, before any held-out score was computed. Filled from
committed Phase 0 outputs only (Phase 0 complete, no cuts: P1 96/96 and P2 96/96 in all five families, X27
ruling `94b5775d`, results `e5b46c43`; MR-Hydra comparator weight X28, `6d66091c`). Every value below names
its committed source (path @ commit). Nothing in it changes after the freeze; deviations are logged in
DEVIATIONS.md. The C2 margin was decided by the user on 2026-12-01 (§5: w = 0.90, Δ = 1.00 points). One
open data note, to be resolved before the W run and logged as a deviation if it changes anything: the KU-HAR
subject count [CONFLICT] (§2).

## 1. Purpose
The earlier study used UCR, UEA, MONSTER and wearable data, and several of its protocol choices were made after seeing results. This addendum treats all of that as development. It tests the main claims once, on data not used before, with a protocol frozen beforehand.

## 2. Data
- **Held-out collection H (12 datasets; `results/p6/heldout_ucr.csv` @ `0245aeb3`, `new_archive_2024` rows with `eligible=True`):**
  AconityMINIPrinterLarge, AconityMINIPrinterSmall, Colposcopy, Covid3Month_disc, ElectricDeviceDetection, FloodModeling1_disc, FloodModeling2_disc, FloodModeling3_disc, KeplerLightCurves, PhoneHeartbeatSound, SharePriceIncrease, Tools.
  Official train/test splits, n = 5 labels per class, 10 support draws. The eligibility rules are those of the UCR analysis.
  **Exclusions from the 46-candidate bake-off pool (all reasons and exposure from `results/p6/heldout_ucr.csv` @ `0245aeb3`):**
  16 UCR-archive datasets not in our 96 are ineligible under the UCR rules (15 with `min_class_train<5`: Adiac, DiatomSizeReduction, ECG5000, FaceFour, FacesUCR, FiftyWords, InsectEPGSmallTrain, Mallat, OliveOil, Phoneme, PigAirwayPressure, PigArtPressure, PigCVP, Symbols, WordSynonyms; SmoothSubspace for T<16) and are all exposed (UCR archive train splits are in the Mantis-8M corpus and in MOMENT's Time Series Pile);
  3 new 2024-archive datasets are excluded for unequal length (`eligibility_fail=unequal_length`): AsphaltObstaclesUni, AsphaltPavementTypeUni, AsphaltRegularityUni;
  the 15 reprocessed variants form H2 below.
  **Exposure per encoder (H):** none — not named in any documented pretraining corpus of the five primary encoders or A1 (Mantis+/V2 pretraining data is synthetic only) (`exposure`/`exposure_source` columns, `results/p6/heldout_ucr.csv` @ `0245aeb3`).
- **Held-out variant collection H2 (15 datasets, exploratory, never pooled with H; `results/p6/heldout_ucr.csv` @ `0245aeb3`, `reprocessed_variant` rows, `_eq` padded / `_nmv` missing-rows-dropped reprocessings):**
  AllGestureWiimoteX_eq, AllGestureWiimoteY_eq, AllGestureWiimoteZ_eq, GestureMidAirD1_eq, GestureMidAirD2_eq, GestureMidAirD3_eq, GesturePebbleZ1_eq, GesturePebbleZ2_eq, PLAID_eq, PickupGestureWiimoteZ_eq, ShakeGestureWiimoteZ_eq, DodgerLoopDay_nmv, DodgerLoopGame_nmv, DodgerLoopWeekend_nmv, MelbournePedestrian_nmv.
  These are exposed (their parent datasets are in the UCR archive, whose train splits are in the Mantis-8M corpus and in MOMENT's Time Series Pile), hence exploratory only.
- **Held-out wearable collection W (3 datasets; `results/p6/heldout_har.csv` @ `0245aeb3`):**
  DSADS (8 subjects, 45 channels, 19 activities, 25 Hz — resampled to 50 Hz for the 128-sample window), KU-HAR (90 stated subjects, 6 channels, 18 activities, 100 Hz), HAR70+ (18 subjects, 6 channels, 7 activities, 50 Hz); all CC BY 4.0, none named in any documented pretraining corpus of the five primary encoders or A1.
  Subject-disjoint folds, 128-sample windows and macro-F1, as in the earlier wearable analysis; raw and normalised windows as specified below.
  **[CONFLICT]** (carried from `results/p6/heldout_har.csv` @ `0245aeb3`, KU-HAR row): 90 participants stated; the raw zip has 1945 csv over 89 subject ids (1012 and 1059 absent, 1101 present). To be resolved before the W run.
- Datasets in a documented pretraining corpus of an encoder are excluded from that encoder's tests and reported separately.

## 3. Blocks and probe (frozen from Phase 0)
- **Baseline R:** MiniRocket (9,996 features).
- **Encoders:** MOMENT-1-large, Mantis-8M, Mantis+, MantisV2 and Chronos-T5-large, each at (a) its default output and (b) the readout chosen on UCR in P2 (`results/phase0/p2/p2_choice.csv` @ `e5b46c43`; Phase 0 complete, so every choice is made on the full n = 96 datasets per family; chosen mean B(E_pre) vs default, in points):
  - MOMENT-1-large: layer 11, masked mean (cell `L11_mean`; MOMENT's mean and own pooling coincide — the package default is a masked mean over patches, `results/phase0/p2/p2_grid.csv` @ `e5b46c43`) — +0.189 vs +0.137;
  - Mantis-8M: layer 1, mean — +0.879 vs +0.705;
  - Mantis+: layer 1, mean — +0.592 vs +0.284;
  - MantisV2: layer 1, mean — +1.064 vs +0.541;
  - Chronos-T5-large: layer 23, mean — +0.476 vs +0.434.
  Five twins per architecture; seeds 0, 7, 42, 123 and 2026.
- **Probe (primary):** kernel ridge on standardised blocks scaled by 1/sqrt(width), with the block weight fixed per encoder at the P3 value (`results/phase0/p3/p3_frozen_weights.csv` @ `30d5f307`, n = 96): MOMENT 0.90, Mantis-8M 0.75, Mantis+ 0.90, MantisV2 0.75, Chronos-T5 0.90; and the ridge strength by closed-form leave-one-out over the grid ALPHA_GRID = `np.logspace(-3, 3, 10)` — ten log-spaced ridge strengths from 1e-3 to 1e3 (`src/audit/probe_linear.py`, line 23, @ `ebda900e`); ties go to the smaller ridge strength. Twins use the same rule, with their own w from P3: Mantis-8M 0.90, Mantis+ 0.90, MantisV2 0.90; MOMENT 1.00 and Chronos-T5 1.00, i.e. the twin block is switched off (flag_w1; frozen mean accuracy equals R alone), so no twin-side readout conclusion exists for those two architectures (`results/phase0/p3/p3_frozen_weights.csv` @ `30d5f307`).
- **Probe (secondary):** the weight learned by leave-one-out from the support set, as before.
- **Comparators:**
  - Hydra (w = 0.50) and QUANT (w = 0.75) added to R under the same rule (comparator weights from `results/phase0/p3/p3_frozen_weights.csv` @ `30d5f307`); MR-Hydra added to R under the same rule at **w = 0.25** (P3 L4(a) frozen weight over the 96 UCR datasets; row `results/phase0/p3/p3_frozen_weights_mrhydra.csv` @ `6d66091c`, DEVIATIONS X28);
  - MiniRocket, MultiRocket and MR-Hydra alone, with the default aeon classifier. Development-set reference (P4, 96 datasets; `results/phase0/p4/p4_summary.csv` and `results/phase0/p4/p4_paired.csv` @ `6bfcaba7`): probe R alone mean accuracy 72.312 (BCa 95% [68.495, 76.007]); MultiRocket alone 72.938; MR-Hydra alone 73.290; MR-Hydra alone minus probe R alone: mean +0.978 points, BCa 95% [0.350, 1.825], sign-flip p = 0.0058, Holm p = 0.0174 (exactly as in `p4_paired.csv`);
  - late fusion (probability averaging, weight fixed in P5: `results/phase0/p5/p5_choices.csv` @ `f82d4331`, n = 96) and stacking (P5).

## 4. Quantities
- **Primary:** B(E_pre) = acc(R ⊕ E_pre) − acc(R), per dataset, averaged over draws.
- **Diagnostic:** B(E_rand) and G_cond = B(E_pre) − B(E_rand).
- **Practical:** D = acc(MR-Hydra alone) − acc(R ⊕ E_pre).

## 5. Confirmatory hypotheses and tests
The family for collection H is 5 encoders × 2 readouts = 10 tests per hypothesis, with Holm correction within each hypothesis. The test is a two-sided sign-flip test with 100,000 permutations. Intervals are BCa at the Holm-adjusted level for that encoder's rank, with 10,000 resamples. One convention is used throughout.

- **C1 (gain).** B(E_pre) > 0. Supported for an encoder if the Holm-adjusted p < 0.05 and the Holm-level interval lies above 0.
- **C2 (small).** B(E_pre) < Δ, where Δ is the 80%-power minimum detectable B at redundancy ρ = 0.8 for the 12-dataset family, rounded up to the next 0.25 points. Supported if the upper end of the Holm-level interval is below Δ.
  **User decision (Research Director, 2026-12-01): lead weight w = 0.90, Δ = 1.00 points** (the frozen MOMENT / Mantis+ / Chronos-T5 weight; probe `fixed_w090`): the 80%-power minimum detectable B at ρ = 0.8 for the 12-dataset family is MDB mean 0.876 points (range 0.585–1.120), rounded up to the next 0.25 points → **Δ = 1.00 points** (`results/phase0/p1/p1_mdb_summary.csv` @ `e5b46c43`, rows `rho=0.8`, `set_size=12`, mean over the 5 subsets; the round-up to 0.25 is applied per this section's rule [derived here]).
  At 12 datasets, **no grid Δ of 0.75 points or less reaches 80% power at either weight**, so a smaller Δ cannot be substituted (`reports/paper_phase0_2026-11-25.md` revision 3 @ `e5b46c43`); for context, the 96-dataset MDB from the completed P1 is 0.243 points at w = 0.90 (`p1_mdb_summary.csv`, `set_size=96` rows, @ `e5b46c43`) — Δ itself is read at the 12-dataset family size per this section's rule.
  Note: the alternative lead weight w = 0.75 (the frozen Mantis-8M / MantisV2 weight) would have given Δ = 2.00 points; the choice was made after the Phase 0 power analysis and before any held-out score was computed.
- **C3 (practical).** D > 0 for the best encoder–readout pair. One test, interval as above.
- **C4 (wearable, collection W).** For each Mantis encoder at its chosen readout, B(E_pre) > 0 against MiniRocket on raw windows, tested one-sided per dataset with Holm over 9. Supported if it holds for at least two encoders on at least two datasets. Added to MR-Hydra and to hand-crafted HAR features, it is reported with the same test as secondary.

Reported outcomes per encoder: "gain shown" (C1), "gain below Δ shown" (C2), both, or neither ("undetermined"). No other verdict categories.

## 6. Validity checks (must pass before C1 and C2 are read)
- Hydra added to R is detected on H (95% interval above 0).
- The planted block with ρ = 0.8 at the strength whose true B equals Δ is detected at the rate P1 predicts (± 15 percentage points).

If a check fails, C2 is reported as "not assessable".

## 7. Analyses that are not confirmatory
Everything else, including the learned-weight probe, the recent encoders, UEA, MONSTER, the earlier wearable data and **collection H2 (§2)**, is reported as exploratory and labelled in every table and figure. H2 is never pooled with H in any confirmatory statement.

## 8. Numerical guard
Before standardisation, components whose fit-set variance is below 1e-10 times the largest are dropped, and their number is logged.
