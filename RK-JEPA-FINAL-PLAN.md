# RK-JEPA beyond ROCKET: final implementation plan

Date: 2026-11-11. This file is self-contained and is the only plan to execute. It merges and supersedes `IMPLEMENTATION_PLAN-c.md`, `RK-JEPA-Excess-Predictability-Implementation-Plan.md`, `RKJepa/HANDOFF.md` and every older plan file. Read it fully before doing anything. You need no other file except `checks/closed_form_jepa_head.py`, which is reference code for section 6.4.

---

## 1. Question, claim and scope

**Question.** When a JEPA is trained to predict fixed MiniRocket signatures of the future from the past (RK-JEPA), does its frozen encoder hold label-useful information beyond what MiniRocket features of the same input already give, after controlling for an untrained encoder of the same architecture?

**Contribution.** A controlled decomposition of where any value of RK-JEPA comes from:

1. the feature bank itself (direct MiniRocket);
2. a linear self-supervised head on the bank (closed form);
3. nonlinear use of the bank's features;
4. information in the raw signal that the bank misses.

It is measured on two public benchmarks: a broad one with many datasets (UCR, official splits) and one with a real distribution shift (wearable activity recognition, unseen subjects).

**What must not be claimed** (already published; IDs come from earlier project notes and are re-checked in task T0):

| Not a contribution | Prior work |
|---|---|
| Frozen random targets for time-series SSL | LFR (arXiv 2310.07756) |
| Future / next-latent prediction for time series | CF-JEPA (2606.07031), LeNEPA (2607.00958) |
| Closed-form two-view head on random temporal features | Šakėnas 2010 (echo state networks) |
| "Pretraining barely beats random init / ROCKET" | Isiacik & Ifrim (2610.30950), "Big Models, Small Gains" (2611.06988) |
| Unlabelled data + MiniRocket at few labels | "Free Data, Costly Labels" (2026) |

**Both outcomes are reportable.** Positive: RK-JEPA adds label-useful information not linearly recoverable from ROCKET. Null: a linear head on ROCKET features is all a ROCKET-target JEPA learns.

**Claim limits.**
- All claims are about RK-JEPA. Statements about JEPAs in general are limited to what the learned-target comparator in section 9 supports.
- "⊥" (section 6.5) means "not linearly recoverable from ROCKET under this projection". Never write "information ROCKET cannot express".
- Predictor comparisons are empirical. Never call the best predictor a ceiling.

---

## 2. Ground rules

1. **Public data only**, from the sources in section 4. Downloads from those sources are approved. Anything else (other datasets, mirrors, pretrained models) requires asking the user first. Never use or request proprietary data.
2. **No leakage.** Every fitted object (MiniRocket biases, scalers, PCA, target scaling, predictors, encoders, residualisation maps) is fitted on the fit set of the current unit only (section 5.1). Labels are used only to draw few-label support sets and to score.
3. **Subject-disjoint evaluation in Track B.** No subject appears on both sides of a fold.
4. **Decisions are fixed in advance.** Thresholds, seeds, grids and dataset rules in this file are frozen. If a change is unavoidable, record it in `DEVIATIONS.md` with date and reason before running the affected step. Anything added later is labelled exploratory.
5. **Report everything.** Every dataset or fold that is excluded, fails or is skipped appears in the results with its reason. No dataset is dropped because its results are weak.
6. **Stop at each gate** (section 8), write the gate report, then continue or stop as the rule says.
7. **Do not touch** `RKJepa/` or the other plan files. All work goes in `decomp/` (section 10).
8. **Machine limits.** CPU only, 8 cores, 14 GB RAM, often only about 3 GB free. One dataset at a time, float32 everywhere, the caps in section 5.5 are mandatory. Runs that take more than two minutes go in the background with a log file and must be resumable.
9. **Seeds do not add independent evidence.** The unit of analysis is the dataset (Track A) or the subject (Track B). Average over seeds and label draws first.
10. Keep `RESULTS.md` append-only with dated entries.

**Division of work.** The executing agent is the lead: it owns decisions, gate reports and reviews. Routine tasks (downloads, parsers, baselines, evaluation scripts) may be delegated to sub-agents, one heavy computation at a time. A sub-agent's report is not proof: the lead runs every acceptance check itself.

---

## 3. Study design at a glance

| Stage | What | Output | Gate |
|---|---|---|---|
| 0 | Prior-art check, environment, data, audit, synthetic test | frozen dataset lists, passing tests | G0 |
| 1 | Predictability ladder: how well can the future target be predicted, and by what | `ladder.csv` | G1, G2 |
| 2 | Representations: train encoders, residualise against ROCKET, few-label probes | `fewlabel.csv` | primary decision |
| 3 | Comparators and ablations | `comparators.csv`, `ablations.csv` | none (secondary) |
| 4 | Statistics, figures, final report | `reports/final.md` | none |

Both tracks run the same code. A track that fails G1 stops; the other continues.

---

## 4. Data

### 4.1 Track A: UCR archive (breadth)

- Source: UCR Time Series Classification Archive, 128 univariate datasets, loaded with `aeon.datasets.load_classification(name, split="train"|"test", extract_path=...)`. Official train/test splits. This is the benchmark used by the papers in section 1.
- **Eligibility**, computed by script, not guessed. A dataset is eligible if all hold:
  - equal-length series and no missing values;
  - length T ≥ 128;
  - training split has at least 100 series;
  - every class has at least 5 training series.
- Expect roughly 40–60 eligible datasets. If fewer than 30, stop and report to the user.
- **Pilot datasets**, used for debugging and timing: `TwoPatterns`, `SwedishLeaf`, `Yoga`. They stay in the analysis; report the primary result with and without them.

### 4.2 Track B: wearable activity recognition (unseen subjects)

All four are on the UCI Machine Learning Repository (record IDs verified 2026-11-11). Download the official archive from `https://archive.ics.uci.edu/dataset/<ID>` only. Record URL, citation, licence and SHA-256 of each archive in `datasets.md`. The column layouts below are from the dataset documentation as remembered; **verify each against the README inside the archive** and record any difference in `DEVIATIONS.md`.

| Dataset | UCI ID | Subjects | Rate | Channels used | Folds |
|---|---|---|---|---|---|
| UCI HAR | 240 | 30 | 50 Hz | body acceleration xyz + gyroscope xyz from `Inertial Signals/` (6). Not the 561 engineered features, not total acceleration. | Official split: 21 fit subjects, 9 held-out subjects (1 fold) |
| MHEALTH | 319 | 10 | 50 Hz | chest acc (3), left-ankle acc + gyro (6), right-arm acc + gyro (6) = 15. Not ECG, not magnetometer. | 5 folds of 2 subjects |
| HARTH | 779 | 22 | 50 Hz | back acc xyz + thigh acc xyz (6) | 5 folds (5, 5, 4, 4, 4 subjects) |
| WISDM Smartphone and Smartwatch | 507 | 51 | 20 Hz | phone accelerometer xyz (3). Phone gyroscope and watch are not used: they are not sample-aligned with the phone accelerometer. | 5 folds (11, 10, 10, 10, 10 subjects) |

Expected file layouts (to be confirmed against each README):
- UCI HAR: `{train,test}/Inertial Signals/body_acc_{x,y,z}_*.txt`, `body_gyro_{x,y,z}_*.txt`, `subject_*.txt`, `y_*.txt`; 6 classes.
- MHEALTH: `mHealth_subject<N>.log`, 24 columns: 1–3 chest acc, 4–5 ECG, 6–8 left-ankle acc, 9–11 left-ankle gyro, 12–14 left-ankle magnetometer, 15–17 right-arm acc, 18–20 right-arm gyro, 21–23 right-arm magnetometer, 24 label (0 = null, 1–12 activities).
- HARTH: one CSV per subject with `timestamp, back_x, back_y, back_z, thigh_x, thigh_y, thigh_z, label`; some files carry an extra index column.
- WISDM: `raw/phone/accel/data_<subject>_accel_phone.txt`, subjects 1600–1650, lines `subject,activity_code,timestamp,x,y,z;` with 18 activity codes; timestamps are in nanoseconds.

- **Fold assignment:** sort subject IDs, shuffle with `numpy.random.default_rng(20261111)`, cut into folds of the sizes above in order. Write the subject lists to `data/splits/<dataset>.json` before any model runs.
- **Replacement:** PAMAP2 (UCI ID 231, 9 subjects, 3 folds of 3) replaces a dataset only if that dataset fails the audit for a data-integrity reason (cannot be parsed, fewer than 8 usable subjects). Never because of weak results. HAPT is not used: it is the same study as UCI HAR.

**Windows.**
- Window length 128 samples.
- UCI HAR: use the supplied windows as they are (they overlap by 50% within a subject, which is harmless under subject-disjoint folds).
- MHEALTH, HARTH, WISDM: cut non-overlapping 128-sample windows in sample order within each subject recording, without looking at labels. Never cross a subject or source-file boundary. For WISDM, convert timestamps to seconds and also start a new window run at any gap above 1 s. No interpolation.
- **Cap:** at most 600 windows per subject, drawn uniformly at random without labels (`default_rng(0)`), fixed once when the dataset cache is built.

**Labels.**
- UCI HAR: supplied window label.
- Others: a window is *pure* if all 128 samples carry the same activity label; its class is that label.
- Unsupervised steps (targets, ladder, encoder training, residualisation) use **all** windows, pure or not.
- The few-label probe (support and evaluation) uses pure windows only, and for MHEALTH excludes the null class (label 0). This filter is fixed here and is the only use of labels to select data.
- Per fold, a class with fewer than 5 pure windows in the fit set or none in the evaluation set is dropped from that fold's probe and logged. This is decided in the audit, before any model result.

Horizons differ in seconds (WISDM windows are 6.4 s, the others 2.56 s). Report per dataset; never pool raw target errors across datasets.

### 4.3 Disk

About 1.5 GB of archives (UCR about 0.3 GB zipped, Track B about 0.75 GB, PAMAP2 0.66 GB only if needed). Keep 8 GB free for extraction and caches. Raw data and caches are git-ignored.

---

## 5. Common protocol

### 5.1 Units, fit set, evaluation set

A **unit** is one (dataset, fold) pair with a fit set F and an evaluation set E.

| Track | F | E | Inner validation split of F |
|---|---|---|---|
| A | official training split | official test split | random 20% of series, `default_rng(0)` |
| B | windows of fit subjects | windows of held-out subjects | all windows of a random 20% of fit subjects (at least 1), `default_rng(0)` |

Everything is fitted on F. The inner validation split is used for early stopping and hyperparameter choice, without labels. Final linear models are refitted on all of F with the chosen hyperparameters; neural models keep the early-stopped weights.

### 5.2 Segments and normalisation

A series x has C channels and length T. Drop trailing samples so that T is a multiple of 4. Let L = T/4 and cut x into four ordered segments s1, s2, s3, s4.

- **Context** c = (s1, s2). **Future** f = (s3, s4).
- **Context normalisation** (for targets, ladder and encoder training): per series and per channel, subtract the mean and divide by the standard deviation of the context only; apply the same two numbers to the future. If the standard deviation is below 1e-6, divide by 1.
- **Full-series normalisation** (for downstream representations): per series and per channel, z-normalise with the statistics of the whole series, same rule for near-constant channels.

### 5.3 Feature banks

Use `aeon.transformations.collection.convolution_based.MiniRocket`, which accepts arrays of shape (n, C, length) and handles several channels. A unit test must confirm the output width and that it runs on length 32.

| Bank | Settings | Fitted on | Used for |
|---|---|---|---|
| φ_seg | `n_kernels=2000`, `random_state=0` | context segments s1 and s2 of F (context-normalised) | signatures of single segments |
| φ_full | `n_kernels=10000`, `random_state=0` | full series of F (full-series normalised) | the standard ROCKET baseline |

Signatures, in temporal order:
- context signature g_c = [φ_seg(s1), φ_seg(s2)];
- future signature g_f = [φ_seg(s3), φ_seg(s4)].

S_c and S_f are g_c and g_f after column standardisation with the mean and standard deviation of F (g_c statistics for S_c, g_f statistics for S_f). Columns with standard deviation below 1e-8 on F are removed.

### 5.4 Target

1. PCA of S_f on F (`sklearn.decomposition.PCA`, `svd_solver="randomized"`, `random_state=0`).
2. k = min(64, number of components whose eigenvalue exceeds 1e-8 times the largest). Record k and the eigenvalue spectrum per unit.
3. Target y = the k PCA scores multiplied by one scalar so that the total variance on F equals k. The spectrum is kept: components are **not** individually whitened. (Whitening is an ablation, section 9.3.)

The target is the absolute future signature. Future-minus-context targets are out of scope.

### 5.5 Memory caps

- Unsupervised fitting (banks, PCA, predictors, encoders, residualisation) uses at most 5,000 series of F in Track A and 10,000 windows of F in Track B, drawn once with `default_rng(0)`. The full F remains the pool for labelled draws.
- Transform in batches of at most 1,000 series and reduce to PCA scores before the next batch where the full matrix is not needed.
- No float64 matrix larger than 1 GB. An earlier run was killed at 6,000 series × 10,000 features.

### 5.6 Encoder and training

One architecture everywhere, for any channel count and length:

- stem: Conv1d(C → 64, kernel 7, same padding), GroupNorm(8), ReLU;
- 4 residual blocks, each two Conv1d(64 → 64, kernel 7, same padding) with dilation 1, 2, 4, 8 for blocks 1–4, GroupNorm(8) and ReLU, identity skip;
- global mean pooling and global max pooling over time, concatenated (128);
- Linear(128 → 128). Output z has 128 dimensions.

RK-JEPA: z = encoder(context), prediction = MLP(128 → 256 → k, ReLU) of z, loss = mean squared error to y. The bank and the target transform are frozen. The predictor is discarded after training.

Training settings for every neural model in this plan: AdamW, learning rate 1e-3, weight decay 1e-4, batch size 64 (Track A) or 128 (Track B), at most 100 epochs, early stopping with patience 10 on the inner-validation loss, best weights restored, `torch.set_num_threads(8)`, `torch.manual_seed(seed)`. No hyperparameter search.

**Compute budget.** After Stage 0, time the full pipeline on the three pilot datasets and on UCI HAR, and project the total. If the projection exceeds 10 days, apply these reductions in order until it fits, and record them: (1) at most 50 epochs; (2) fitting cap 2,000 (Track A) and 5,000 (Track B); (3) ask the user.

---

## 6. Measurements

### 6.1 Predictability metric

Q = 1 − Σ‖y − ŷ‖² / Σ‖y − ȳ_F‖², computed on E, where ȳ_F is the mean target on F. The constant predictor has Q = 0 by definition. Also report the unweighted mean of per-component R² as a secondary number.

Confidence bounds: bootstrap with 1,000 resamples, over series of E in Track A and over subjects in Track B (pool the E sets of all folds of a dataset, resample subjects, recompute Q). Differences between predictors use the paired version (same resample for both).

### 6.2 The ladder

All predictors are fitted on F and scored on E, using identical series and the same target.

| Name | Input | Model |
|---|---|---|
| P0 constant | none | ȳ_F |
| P1 linear on features | S_c | PCA of S_c to p ∈ {16, 64, 256} (p < number of fit series), then ridge with α ∈ {1e-2, …, 1e4} (7 values). p and α chosen on the inner validation split. This is reduced-rank regression; plain ridge on the full features is not an accepted substitute. |
| P2 nonlinear on features | first 256 PCA scores of S_c | MLP 256 → 256 → 256 → k, ReLU |
| P3 raw MLP | context-normalised context, flattened (C·2L values) | MLP with two hidden layers of equal width h → k, with h the integer that makes the parameter count closest to P2's |
| P4 raw CNN (this is RK-JEPA) | context-normalised context | encoder + predictor of section 5.6, seed 0 |

Derived quantities per dataset:
- **feature-nonlinear excess** = Q(P2) − Q(P1);
- **raw excess** = Q(P4) − max(Q(P1), Q(P2));
- best empirical predictor = max over P1–P4.

Reference line, descriptive only: **measurement reliability** = correlation, over series of F, between the target computed from odd-indexed and from even-indexed samples of the future (each sub-series transformed with φ_seg and projected with the fitted target transform), averaged over components. If the halved segment is shorter than 16 samples, report "not available".

### 6.3 Shuffle control

Once per dataset: permute the pairing between contexts and futures within F and refit P1 and P2. Their Q on E must be at most 0.01. A larger value means leakage or a bug; stop and fix.

### 6.4 Representations

All are computed on the full series at evaluation time, with full-series normalisation, unless stated.

| Name | Definition | Dim |
|---|---|---|
| R-ROCKET | φ_full features | about 10,000 |
| R-HEAD | Closed-form linear two-view head. Standardise g_c and g_f with pooled statistics of F; PCA of the pooled rows to r = min(256, rank) giving U_c, U_f. C = Cov(pooled U) + 1e-6·I, D = Cov(U_c − U_f). Solve `scipy.linalg.eigh(D, C)`, eigenvalues ascending. Keep the first k_h eigenvectors W, with k_h = position of the largest gap between consecutive eigenvalues among the first 64, and at least 8. Representation = ((U_c + U_f)/2)·W. Computed on context-normalised series. Reference: `checks/closed_form_jepa_head.py`. | k_h |
| R-PCA | first k_h columns of (U_c + U_f)/2: same features and dimension as R-HEAD, no view-invariance criterion | k_h |
| R-RAND | encoder of 5.6 at random initialisation, seeds 0, 1, 2 | 128 |
| R-RKJEPA | encoder of 5.6 after RK-JEPA training, seeds 0, 1, 2 (seed 0 is P4) | 128 |
| R-RKJEPA⊥, R-RAND⊥ | residualised versions, section 6.5 | 128 |

The trained and the random encoder share architecture, seeds for initialisation (R-RAND seed s is the initial state of R-RKJEPA seed s), and all later processing.

### 6.5 Residualisation against ROCKET

For an embedding Z (standardised per dimension on F):

1. PCA of R-ROCKET on F to p components, ridge from those scores to Z with penalty α. Choose p ∈ {16, 64, 256} and α ∈ {1e-2, …, 1e4} by out-of-sample R² of Z on the inner validation split. No labels.
2. **Residuals on F are cross-fitted:** split F into 5 folds (by subject in Track B), fit the map on 4 and take residuals on the fifth.
3. **Residuals on E** come from the map fitted on all of F.
4. Report the out-of-sample linear R² from ROCKET to Z for both encoders.

Required unit test: cross-fitted residuals on F have near-zero out-of-fold linear correlation with the p ROCKET components.

Note for interpretation: with a linear probe, ROCKET ⊕ Z⊥ and ROCKET ⊕ Z span almost the same functions, so the fusion comparisons test added value, and residualisation mainly matters for the standalone Z⊥ probes. Report both.

### 6.6 Few-label probe

- Labels per class n ∈ {1, 5, 10, 20}, plus all labels of F. Skip a setting for a dataset if any class has fewer than n labelled fit series.
- 10 draws of the support set, seeds 0–9, identical across all arms. In Track B the support is drawn from fit subjects only.
- Features are standardised per column with statistics of F (unlabelled). In a fusion, each block is then divided by the square root of its width, so that blocks have equal total variance.
- Classifier: `RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))`; for n = 1 use `RidgeClassifier(alpha=1.0)`.
- Metrics on E: accuracy and macro-F1. Primary metric is accuracy in Track A and macro-F1 in Track B.

Arms:

| Arm | Features | Role |
|---|---|---|
| A | R-ROCKET | baseline |
| B | R-ROCKET ⊕ R-RKJEPA⊥ | primary |
| C | R-ROCKET ⊕ R-RAND⊥ | primary control |
| D | R-HEAD | linear SSL head |
| D0 | R-PCA | control for D |
| B′, C′ | R-ROCKET ⊕ R-RKJEPA, R-ROCKET ⊕ R-RAND (not residualised) | diagnostic |
| S1–S4 | R-RKJEPA, R-RAND, R-RKJEPA⊥, R-RAND⊥ alone | secondary |

---

## 7. Synthetic known-answer test (code check only)

Synthetic data is used only to check the code. No synthetic number goes in the paper's results.

Generator (as in `checks/closed_form_jepa_head.py`, `persistent=True`, signal strength 1.0): T = 512, 4 classes; each series is a tone of frequency 0.10 + 0.012·class with random phase; each half independently gets a random-frequency sinusoid (amplitude 0.5–2), white noise (0.5–1.5) and a 20-sample noise burst (2–4); then the whole series is multiplied by a random gain (0.5–2) and gets a linear trend with random slope in [−1, 1]. Sizes: 1,500 unlabelled, 400 labelled pool, 600 test.

---

## 8. Gates and decision rules

### G0: code and data are sound

All must hold before real-data modelling:

1. `pytest` passes, including the leakage tests of section 11.
2. On synthetic data: P0 gives |Q| ≤ 0.01; P1 has a bootstrap lower bound above 0; the shuffle control gives Q ≤ 0.01 for P1 and P2; R-HEAD beats R-ROCKET at 5 labels per class (earlier observation with a 3,000-kernel bank on halves: 0.976 against 0.896). If the last check fails, report the numbers; do not tune until it passes.
3. Track A: `eligible.csv` has 128 rows and at least 30 eligible datasets.
4. Track B: at least three datasets parse with at least 8 usable subjects, subject-disjoint folds, at least 2 held-out subjects per fold, and at least 4 probe classes per fold after the rules of section 4.2.

### G1: is the target predictable at all? (per track)

A dataset passes if the best of P1–P4 has a 95% bootstrap lower bound of Q above 0.

- Track A proceeds if at least half of the eligible datasets pass.
- Track B proceeds if at least 2 datasets pass and at least 3 datasets have k ≥ 16.
- A track that fails stops; report "future MiniRocket signatures are not predictable from the past on this benchmark". If both fail, stop and consult the user.

### G2: where is the predictability? (per track, sets the framing only)

A dataset **shows raw excess** if the paired bootstrap 95% lower bound of the raw excess is above 0 and the raw excess is at least 0.01. Same rule for feature-nonlinear excess.

- Track A is labelled **RAW-POSITIVE** if at least one third of eligible datasets show raw excess, otherwise **RAW-NULL**.
- Track B is labelled RAW-POSITIVE if at least 2 datasets show raw excess.

Stage 2 runs on all eligible datasets in either case, because the seed-0 encoder already exists from P4.

### Primary decision (Stage 2)

**Track A.** Dataset is the unit. Test B against C at 5 labels per class, accuracy, Wilcoxon signed-rank across datasets, two-sided, α = 0.05. Confidence interval of the mean difference by bootstrap over datasets (10,000 resamples).

| Outcome | Condition |
|---|---|
| Positive | B > C significant, and mean(B − C) ≥ 1 accuracy point, and mean(B) ≥ mean(A) |
| Null | 95% interval of mean(B − C) lies inside ±1 point |
| Inconclusive | anything else. Report as such. |

**Track B.** Per dataset, macro-F1 at 5 labels per class, paired subject-clustered bootstrap (2,000 resamples over held-out subjects pooled across folds) for B − C and B − A. A dataset **supports** the claim if both lower bounds are above 0.

| Outcome | Condition |
|---|---|
| Positive | at least 3 of 4 datasets support (2 of 3 if only three are eligible), and the equal-weight mean of B − C is at least 0.5 macro-F1 points |
| Null | no dataset supports, and in every dataset the interval of B − C lies inside ±1 point |
| Inconclusive | anything else |

**Secondary tests**, Holm-corrected together within each track: B vs A, D vs A, D vs D0, B vs D, S3 vs S4, each at 1, 5, 10 and 20 labels per class. Track B uses the hierarchical bootstrap (datasets, then subjects) for the pooled effect; state plainly that four datasets support no broad claim.

**Exploratory, labelled as such:** Spearman correlation across Track A datasets between raw excess and B − C.

### What each outcome means for the paper

| G1 | G2 | Primary | Paper |
|---|---|---|---|
| fail (both tracks) | – | – | Short negative note at most. Consult the user. |
| pass | RAW-NULL | Null | "A linear head is all a ROCKET-target JEPA learns": decomposition paper with D, D0 and the ladder as the main evidence. |
| pass | RAW-POSITIVE | Null | Predictable but not useful: the encoder learns structure that does not help classification. Lead with the excess-versus-gain figure. |
| pass | any | Positive in A, or in both | RK-JEPA adds information beyond linear ROCKET. Strongest version. |
| pass | any | tracks disagree | Report the disagreement as the finding (official-split benchmark versus unseen subjects). No pooled claim. |
| pass | any | Inconclusive | Report as inconclusive. Do not present it as a method success. |

---

## 9. Stage 3: comparators and ablations

Run after the primary decision is written. Results are secondary and cannot change it. Dataset list for this stage: a fixed random sample of 15 eligible Track A datasets (`default_rng(0)`) plus UCI HAR and HARTH. If the primary outcome is Positive, extend 9.1 and 9.2 to all datasets.

### 9.1 Random-network target (is the ROCKET bank special?)

Same pipeline as RK-JEPA with one change: the target map is not φ_seg but a frozen randomly initialised encoder of section 5.6 (seed 100) applied to s3 and s4, outputs concatenated (256), then the target transform of section 5.4. Train a fresh encoder (seeds 0, 1, 2) to predict it. Arm **E1** = R-ROCKET ⊕ R-RNDTGT⊥. Report its Q against its own P0.

### 9.2 Learned target (does the result extend beyond fixed targets?)

Same encoder trained with a VICReg objective on the two views (context, future), both context-normalised: projector MLP 128 → 256 → 64 on each view with shared weights; loss = 25·MSE(invariance) + 25·variance hinge (target standard deviation 1) + 1·covariance penalty. Same optimiser, epochs and early stopping (on the inner-validation loss). Arm **E2** = R-ROCKET ⊕ R-VICREG⊥.

Tests: E1 vs C, E2 vs C, B vs E1, B vs E2 at 5 labels per class, Holm-corrected with each other.

### 9.3 Ablations

| ID | Change | What is rerun | Question |
|---|---|---|---|
| AB1 | Pooled future: target from φ_seg fitted and applied on the whole future half (one signature, no order); context signature likewise from the whole context | ladder P0–P4 | Does keeping segment order make the target harder to copy linearly? |
| AB2 | Regularised whitening: scale component i by 1/√(λ_i + 0.01·λ_max), then rescale total variance to k | ladder P0–P4, arms B and C | Does equalising target directions change the excess or the gain? |
| AB3 | Target bank size: φ_seg with 500 and 10,000 kernels | ladder P0–P4 | Is the result sensitive to bank size? |
| AB4 | Context-only evaluation: every representation computed on the context half only | arms A, B, C | Does the gain depend on the encoder seeing more than it was trained on? |

---

## 10. Repository layout

Create `/home/hadar/Cloud/Work/Postdoc/jepa-rocket/decomp/` as a new git repository.

```
decomp/
  README.md              how to reproduce every number
  RESULTS.md             append-only dated log
  DEVIATIONS.md          any change to this plan
  datasets.md            sources, citations, licences, hashes, splits
  env/requirements.txt   pinned versions
  configs/study.yaml     every constant of sections 4–9
  data/                  raw/, cache/, splits/, eligible.csv   (raw and cache git-ignored)
  src/decomp/
    data_ucr.py          loading, eligibility
    data_har.py          four parsers, windows, labels, folds
    units.py             unit iterator: yields F, E, inner split, groups
    features.py          normalisation, segments, banks, signatures, target
    predictors.py        P0–P4, shuffle control
    encoder.py           encoder, RK-JEPA training, VICReg, random-target
    representations.py   R-* and residualisation
    probe.py             few-label protocol
    metrics.py           Q, bootstraps, reliability, tests
    synthetic.py         generator of section 7
  scripts/               one entry point per task, each with --dataset and resume
  tests/
  results/               one long-format CSV per stage, logs, run manifests
  reports/               gate reports written by the lead
```

Every script reads `configs/study.yaml`, writes the config hash and git commit into its output, skips units already done, and logs failures instead of crashing the loop.

---

## 11. Tasks

Each task lists its acceptance check. Do them in order; tasks inside one stage may run in parallel if only one is computing heavily.

### Stage 0

**T0. Prior-art check (lead).** Confirm each paper in section 1 exists and says what the table claims. Search for: nonlinear predictability beyond fixed-feature predictors in time-series SSL; residualising learned embeddings against ROCKET or other fixed features; closed-form JEPA or two-view heads on random features. Write `reports/prior_art.md` with sources. If a paper already reports this decomposition, stop and tell the user.

**T1. Environment.** `uv` virtual environment in `decomp/.venv`, Python 3.11, with `aeon`, `torch` (CPU build), `scikit-learn`, `scipy`, `numpy`, `pandas`, `pyyaml`, `matplotlib`, `pytest`. Pin versions.
*Accept:* `decomp/.venv/bin/python -c "import aeon, torch, sklearn"` runs; MiniRocket transforms an array of shape (4, 3, 32).

**T2. Track A data.** `scripts/00_ucr.py`: for all 128 datasets record name, T, train size, test size, classes, smallest class count, equal-length flag, missing-value flag, verdict and failing criterion. Download failures are listed with the error.
*Accept:* `data/eligible.csv` has 128 rows; the lead checks three datasets by hand.

**T3. Track B data.** Download the four archives, write `datasets.md`, implement the parsers, windows, caps, labels and folds of section 4.2. `scripts/00_har.py --check` prints per dataset and subject: windows, pure windows, class counts, fold membership.
*Accept:* tests `test_subjects_disjoint`, `test_windows_do_not_cross_files_or_gaps`, `test_window_cap_is_label_free`, `test_uci_har_official_split_preserved` pass; split files exist.

**T4. Features and target.** `features.py` and `units.py`.
*Accept:* tests pass: context normalisation is unchanged when future samples are altered; no fitted parameter changes when E is transformed; target total variance on F equals k; signature order is (s1, s2) and (s3, s4); k and spectrum are written per unit.

**T5. Predictors and metrics.** `predictors.py`, `metrics.py`, `encoder.py` (RK-JEPA part).
*Accept:* on synthetic data P0 gives |Q| ≤ 0.01 and the shuffle control holds.

**T6. Representations and probe.** `representations.py`, `probe.py`.
*Accept:* residualisation test of section 6.5 passes; identical support sets across arms are asserted in a test.

**T7. Synthetic test.** `scripts/01_synthetic.py` prints pass or fail for each item of G0.2.

**T8. Gate G0 (lead).** Freeze `eligible.csv`, the split files and `configs/study.yaml`; commit; write `reports/gate0.md`. Then run the timing pilot of section 5.6 and record the projection.

### Stage 1

**T9. Ladder.** `scripts/02_ladder.py` over all units: one row per (dataset, fold, predictor) in `results/ladder.csv` with Q, per-component R², chosen hyperparameters, k, reliability, shuffle-control values, runtime and peak memory. Save P4 encoders and all E predictions.
*Accept:* one row set or one logged failure per unit.

**T10. Gates G1 and G2 (lead).** Apply section 8 exactly. Write `reports/gate1_gate2.md` with the per-dataset table, counts and labels per track. Stop a track that fails G1.

### Stage 2

**T11. Encoders.** `scripts/03_train.py`: RK-JEPA seeds 1 and 2 for every unit (seed 0 exists), and save the matching initial states as R-RAND.

**T12. Few-label evaluation.** `scripts/04_fewlabel.py`: all arms of section 6.6, long format `results/fewlabel.csv` (dataset, fold, arm, n, draw, encoder seed, accuracy, macro-F1), plus per-window predictions for Track B so that subject bootstraps can be recomputed, plus `results/residual_r2.csv`.

**T13. Primary decision (lead).** `scripts/05_stats.py` computes every test of section 8. Write `reports/primary.md` with the outcome per track and every number behind it. Commit before Stage 3.

### Stage 3

**T14. Comparators.** Section 9.1 and 9.2 → `results/comparators.csv`.

**T15. Ablations.** Section 9.3 → `results/ablations.csv`.

### Stage 4

**T16. Figures and tables.** (1) Q of P1–P4 per dataset, sorted, with reliability; (2) raw excess against B − C; (3) accuracy against labels per class for A, B, C, D; (4) critical-difference ranking of A, B, C, D, E1, E2 on Track A; (5) Track B per-dataset intervals for B − C and B − A; (6) table of ROCKET-to-embedding R² for trained and random encoders.

**T17. Final report (lead).** `reports/final.md`: outcome by the table in section 8, all numbers, excluded datasets and folds, deviations, runtimes and machine, and what was not tested. Do not write the paper.

---

## 12. Known risks

| Risk | Handling |
|---|---|
| Small training sets leave the encoder under-trained | The random-encoder control (C) keeps the comparison fair. A null is stated for these data sizes only. |
| Stationary series: the future looks like the context | P1 will sit near the reliability line and no excess is possible. That is a finding; the reliability column shows it. |
| Short segments give a low-rank target | k and the spectrum are reported; Track B requires k ≥ 16 on three datasets. Do not change segment length after seeing results. |
| Linear baseline looks weak because of high-dimensional overfit | P1 is reduced-rank with tuned rank and penalty. |
| Residualisation overfits (more features than series or subjects) | Rank-limited map, cross-fitted on F, out-of-sample R² reported, identical treatment of the random encoder. |
| 128 appended dimensions are swamped by 10,000 ROCKET features | Block scaling in section 6.6, identical for B and C. |
| Class evidence lies in one half of the series | Per-dataset results are always reported; AB4 tests context-only evaluation. |
| Target gain reflects nuisance, not task | Target predictability is only a gate. The headline is the few-label test. |
| Four Track B datasets are too few for general claims | Per-dataset subject-clustered intervals; claims limited to these datasets. |
| Earlier pilot predicted worse than a constant | It used 10-sample sub-windows and whole-series normalisation. G0 checks that the pipeline is now correct. |
