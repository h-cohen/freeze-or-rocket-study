# Do pretrained time-series encoders add to random kernels? Execution plan

Version 2.1, 2026-11-13 (revised after independent critique, and after the results of the earlier `decomp/` study; see section 0.1). This file is self-contained and is the only plan to execute. It supersedes `RK-JEPA-FINAL-PLAN.md` and every other plan, proposal and hand-off file in this project. Read it fully before doing anything.

---

## 0. Needed from the user before starting

Check these first and ask once, in one message, for whatever is missing. Do not block on them: the plan says what to do without each.

| Item | If missing |
|---|---|
| A Hugging Face token with the TabPFN model licence accepted (weights are gated and non-commercial) | Use the SVM fallback of section 6.5 and record it. |
| Confirmation that at least 60 GB of disk is free for caches | Stop and ask. |

Downloads of the datasets in section 4 and the checkpoints and packages in section 5 are approved.

### 0.1 Existing work: the `decomp/` repository

An earlier study of RK-JEPA alone was run in `<project root>/decomp/` (git, branch `main`, primary decision at commit `0aa468f`, deviations D1–D21 in its `DEVIATIONS.md`). Read its `reports/primary.md`, `reports/gate1_gate2.md` and `DEVIATIONS.md` before Stage 0. Treat it as follows.

**Reuse (copy code into `audit/` with its tests; never edit `decomp/`):**
- UCR loading and eligibility, the four Track B parsers, windows, caps, labels and subject folds. The fold seed and rules are the same as in section 4, so the Track B splits must come out identical; assert this.
- MiniRocket feature code, bootstrap code, the synthetic generator.
- Cached Track B windows and downloaded archives.

**Import as finished results (do not rerun):**
- The predictability ladder on 51 UCR datasets and 4 wearable datasets. This is the ladder of section 10.2; it was run with the earlier plan's settings, which differ slightly (hyperparameters chosen on an inner validation split; see D18, D19). Report it as run, with those settings stated.
- The trained RK-JEPA encoders (seeds 0–2) and their initial states.
- The closed-form head results.

**What it found, and what that means here:**
1. The future target is predictable everywhere (51/51 and 4/4), but the raw-signal CNN beat the best feature-based predictor on 1 of 51 datasets (median raw excess −0.063). A linear or small nonlinear map on random-kernel features predicts the target better than the trained encoder does.
2. RK-JEPA alone beat its random initialisation clearly (57.2 against 50.1 accuracy on 15 UCR datasets at 5 labels; 47.0 against 24.7 macro-F1 on two wearable datasets), yet fused with MiniRocket it added nothing over the fused random encoder (−0.20 points, 95% interval −0.59 to +0.18, on 51 datasets). This is the pattern the audit tests for in public encoders.
3. **Under a fixed equal block weight, fusing any encoder block with MiniRocket lost about 6 points on UCR and about 13 on the wearable datasets.** The comparison in point 2 was therefore made under a probe that damages the baseline. This is why section 6.4 learns the block weight, and why gate G1 checks that the loss is gone. Point 2 must be re-measured under the new probe before it is cited.
4. The closed-form head beat MiniRocket on UCI HAR at 1 and 5 labels but was about 20 points below it on UCR. It is not a general result; report it in the mechanism section only.
5. A post-hoc isotropy extension (target whitening, SIGReg) gave small or no effects. It is not part of this paper. Do not continue it.

**Disclosure required in the final report:** the learned block weight was adopted after seeing point 3 on RK-JEPA and random encoders. No result for any external pretrained encoder had been seen when this plan was fixed.

**Hardware known from that study:** 7 RTX 2080 Ti GPUs (11 GB each), 40 cores, 251 GB RAM. GPU 0 is shared with other users; do not use it. When waiting on background jobs, do not use `pgrep -f` patterns that match the waiting command itself.

---

## 1. What the paper is

### 1.1 Question

Recent studies compare frozen pretrained time-series encoders *against* ROCKET-family features and against their own random initialisation. None runs the controlled test of whether pretraining *adds* to ROCKET.

**Primary question.** At few labels, does pretraining put label-useful information into a frozen encoder that a probe cannot already get from MiniRocket features of the same input?

**Method.** Conditional probing (Hewitt et al., EMNLP 2021): compare a probe on a baseline with a probe on the baseline plus the representation. The baseline is MiniRocket. The control is the same architecture at random initialisation, so that the effect of pretraining is separated from the effect of adding any extra feature block. Known-complementary feature blocks and planted signals are run through the identical pipeline to show what the test can and cannot detect.

### 1.2 Contributions

1. **A complementarity benchmark for time-series features (load-bearing).** A fixed protocol that measures how much any feature block adds to MiniRocket at few labels, with positive controls, a planted-signal sensitivity curve, and a stated minimum detectable effect.
2. **The audit (load-bearing).** That protocol applied to public pretrained encoders and their random twins, on a broad benchmark and an unseen-subject benchmark, under a linear and a nonlinear probe. Output: for each encoder, the pretraining gain alone, the pretraining gain conditional on MiniRocket, and a verdict.
3. **Explanation (exploratory).** Which dataset properties go with a conditional gain.
4. **Mechanism case study (secondary).** For one encoder with a fixed, known training target (RK-JEPA), a predictability ladder shows how much of the target is linearly predictable from random-kernel features.

The paper stands on 1 and 2. Either answer is reportable.

### 1.3 Prior work and what must not be claimed

Status on 2026-11-13: the first two were read on arXiv; no citing papers on Semantic Scholar. Task T0 must resolve every entry to a URL and a supporting sentence, and drop any claim it cannot support.

| Work | What it did | What it left open |
|---|---|---|
| Isiacik & Ifrim, "Random Initialization as a Baseline for Time Series Foundation Models", arXiv 2610.30950; code `github.com/mlgig/tsfm-random-init-baselines` | 7 foundation models against 5 random twins each, UEA multivariate, full labels, mean gain 2.58 points (1.43–5.19 per model) | No fusion with ROCKET, no few-label setting, no UCR. Their ROCKET comparison is "an external performance reference rather than a controlled test". |
| Jain et al., "Big Models, Small Gains", arXiv 2611.06988 | 2 frozen forecasters on 6 MONSTER datasets, random-weight copies, 1%/10% labels | One random seed; one exploratory fusion-like result where the random copy gave the same gain. |
| Mantis, arXiv 2502.15637 (latest version, section 4.4) | Concatenates Mantis with other models and Catch22 | No ROCKET-family features, no random control, no few-label test. |
| "Pre-trained Forecasting Models: Strong Zero-Shot Feature Extractors for Time Series Classification", arXiv 2510.26777 | Frozen forecasters as classification features | No conditioning on ROCKET. |
| Hewitt et al., "Conditional probing", arXiv 2109.09234 | The probing method | Not applied to time series. **The method is theirs; cite it, do not claim it.** |
| RocketPFN (2606.21786), MASHT (2607.19234) | ROCKET features + tabular in-context model | A linear probe is not the strongest use of ROCKET; hence section 6.5. |
| LFR (2310.07756), CF-JEPA (2606.07031), LeNEPA (2607.00958), Feature-Informed SSL (MiLeTS 2026) | Fixed or handcrafted targets, future prediction | RK-JEPA is **not** a contribution as a method. |

Claim limits:
- "Adds beyond ROCKET" means "adds to MiniRocket under the stated probe at the stated label budget". At 5 labels per class this is sample-limited usefulness, not information content. Never write "information ROCKET cannot express".
- Frozen encoders and the listed checkpoints only. Nothing about fine-tuning.
- No sentence may say a gain was "split" or "decomposed" into parts. The quantities of section 6.7 are reported side by side.
- The exposure analysis is descriptive (section 7.3).

---

## 2. Ground rules

1. **Public data and public models only**, from sections 4 and 5. Anything else requires asking the user. Never use or request proprietary data.
2. **No leakage.** Everything fitted by us is fitted on the fit set of the current unit only (section 6.1). Labels are used only to draw support sets, to score, and to build the planted-signal control.
3. **Subject-disjoint evaluation in Track B.**
4. **Preregistration.** Before any number is produced on non-pilot data, commit `configs/study.yaml` and `PREREGISTRATION.md` (sections 4–9 of this file plus the final encoder list) and record the hash in `RESULTS.md`. Later changes go in `DEVIATIONS.md` with date and reason before the affected step runs. Later additions are labelled exploratory.
5. **Report everything.** Excluded, failed or skipped datasets, folds and encoders appear in the results with the reason. Nothing is dropped for weak results.
6. **Stop at each gate** (section 9) and write its report.
7. **Do not touch** `RKJepa/` or other plan files, and do not modify anything inside `decomp/` (read and copy only). All work goes in `audit/` (section 11).
8. **Hardware.** First record GPU model, count and memory, CPU cores, RAM, free RAM and free disk in `RESULTS.md`. Neural models run on GPU. CPU-side matrices stay under half of free RAM, float32, one dataset at a time. Runs over two minutes go in the background with a log and must be resumable.
9. **Unit of analysis:** the dataset (Track A) or the subject (Track B). Average over draws, seeds and twins within a dataset first.
10. **Speed matters.** Two closely related papers appeared in the three weeks before this plan. Stage 1 comes before everything optional.
11. `RESULTS.md` is append-only with dated entries.
12. **Effort limit for external components:** if a model or package cannot be made to work after three distinct attempts or half a working day, log it, apply the stated fallback, and move on.

The executing agent is the lead. Routine tasks may be delegated; the lead runs every acceptance check itself.

---

## 3. Stages

| Stage | What | Needs |
|---|---|---|
| 0 | Prior-art recheck, environment, data, wrappers, protocol code, pilot, preregistration | – |
| 1 | **Benchmark controls and audit** | 0 |
| 2 | Sensitivity analyses and explanation | 1 |
| 3 | Mechanism case study: import the finished ladder from `decomp/`, rerun RK-JEPA through the new audit | 0, and Stage 1 code |
| 4 | Statistics, figures, final report | 1–3 |
| Optional | Section 10, only with the user's agreement after Stage 4 | – |

---

## 4. Data

### 4.1 Track A: UCR archive

- 128 univariate datasets, official train/test splits, `aeon.datasets.load_classification`.
- **Audit set:** equal length, no missing values, length ≥ 16, at least 5 training series in every class.
- **Large-fit subset:** audit-set datasets with at least 100 training series. Used wherever something must be estimated from unlabelled fit data (residualisation, TS2Vec).
- **Ladder subset:** large-fit datasets with length ≥ 128. Used in Stage 3.
- Computed by script, frozen in `data/eligible.csv`. Stop and report if the audit set has fewer than 60 datasets or the ladder subset fewer than 30.
- **Pilot datasets:** `TwoPatterns`, `SwedishLeaf`, `Yoga`. They stay in the analysis; the primary result is reported with and without them.

### 4.2 Track B: wearable activity recognition, unseen subjects (supporting evidence)

UCI Machine Learning Repository, record IDs verified. Download from `https://archive.ics.uci.edu/dataset/<ID>` only; record URL, citation, licence and SHA-256 in `datasets.md`. Verify layouts against each README; record differences in `DEVIATIONS.md`.

| Dataset | UCI ID | Subjects | Rate | Channels used | Folds |
|---|---|---|---|---|---|
| UCI HAR | 240 | 30 | 50 Hz | body acceleration xyz + gyroscope xyz from `Inertial Signals/` (6) | official: 21 fit, 9 held-out (1 fold) |
| MHEALTH | 319 | 10 | 50 Hz | chest acc (3), left-ankle acc + gyro (6), right-arm acc + gyro (6) = 15 | 5 folds of 2 |
| HARTH | 779 | 22 | 50 Hz | back acc xyz + thigh acc xyz (6) | 5 folds (5, 5, 4, 4, 4) |
| WISDM Smartphone and Smartwatch | 507 | 51 | 20 Hz | phone accelerometer xyz (3) | 5 folds (11, 10, 10, 10, 10) |

Expected layouts:
- UCI HAR: `{train,test}/Inertial Signals/body_acc_{x,y,z}_*.txt`, `body_gyro_{x,y,z}_*.txt`, `subject_*.txt`, `y_*.txt`.
- MHEALTH: `mHealth_subject<N>.log`, 24 columns: 1–3 chest acc, 4–5 ECG, 6–8 left-ankle acc, 9–11 left-ankle gyro, 12–14 magnetometer, 15–17 right-arm acc, 18–20 right-arm gyro, 21–23 magnetometer, 24 label (0 = null).
- HARTH: one CSV per subject, `timestamp, back_x, back_y, back_z, thigh_x, thigh_y, thigh_z, label`; some files have an extra index column.
- WISDM: `raw/phone/accel/data_<subject>_accel_phone.txt`, subjects 1600–1650, lines `subject,activity_code,timestamp,x,y,z;`, timestamps in nanoseconds.

Rules:
- **Folds:** sort subject IDs, shuffle with `numpy.random.default_rng(20261111)`, cut into the fold sizes above; write `data/splits/<dataset>.json` before any model runs.
- **Windows:** 128 samples. UCI HAR: supplied windows (they overlap by 50% within a subject; record this). Others: non-overlapping, in sample order, within one subject and one file, cut without looking at labels; WISDM also restarts at timestamp gaps above 1 s. No interpolation.
- **Cap:** at most 600 windows per subject, drawn without labels (`default_rng(0)`) when the cache is built.
- **Labels:** UCI HAR uses the supplied label. Elsewhere a window is *pure* if all 128 samples share one label. The probe uses pure windows only and, for MHEALTH, excludes the null class. Per fold, a class with fewer than 5 pure fit windows or no evaluation windows is dropped from that fold's probe and logged. Fixed in the data audit, before any model result.
- **Replacement:** PAMAP2 (UCI ID 231, 9 subjects, 3 folds of 3) only for a data-integrity failure.
- Record as limitations: per-window z-normalisation removes gravity and intensity cues; WISDM windows last 6.4 s against 2.56 s elsewhere.

---

## 5. Feature blocks

### 5.1 Conditioning set

**R** = `aeon` `MiniRocket(n_kernels=10000, random_state=0)` fitted on the fit set (9,996 features; aeon's native handling for several channels).

### 5.2 Pretrained encoders (the primary family)

| Name | Checkpoint (existence verified) | Package |
|---|---|---|
| MOMENT | `AutonLab/MOMENT-1-large` | `momentfm` |
| Mantis | `paris-noah/Mantis-8M` | `mantis-tsfm` |
| Mantis+ | `paris-noah/MantisPlus` | `mantis-tsfm` |
| MantisV2 | `paris-noah/MantisV2` | `mantis-tsfm` |

All are frozen; no fine-tuning anywhere.

**Input rules.** Start from the series z-normalised per channel (section 6.2).
- MOMENT: if length < 512, left-pad with zeros and pass the matching `input_mask`; if length > 512, linearly interpolate to 512. Embedding = output of the `embedding` task.
- Mantis family: linearly interpolate to 512; let the model apply its own internal scaling. Embedding = default output of the package's `transform`, final layer, no layer search. Record the class each checkpoint needs (MantisV2 uses a different architecture class from Mantis-8M).
- Several channels (Track B): encode each channel separately and concatenate. If the concatenated width exceeds 4,096, reduce pretrained and twin embeddings alike to min(1,024, n_fit − 1) principal components fitted on the fit set.

**Random twins.** 5 per architecture, seeds 0, 7, 42, 123, 2026. Build the same architecture from its configuration without loading the checkpoint's state, using the package's own default initialisation under `torch.manual_seed(seed)`. If the package can only construct through `from_pretrained`, load and then re-initialise every module with the model's own initialisation routine. The repository of Isiacik & Ifrim may be used as reference code if its licence allows. Acceptance test: every weight tensor of a twin differs from the checkpoint and from the other twins; tensors that the default initialisation sets to constants (normalisation scales and biases) are listed in `models.md`.

Record per checkpoint: licence, parameter count, embedding width, file hash.

Minimum to proceed: MOMENT and at least two Mantis-family checkpoints. Otherwise stop and report.

### 5.3 In-domain reference encoder (not in the primary family)

**TS2Vec**, official code `github.com/zhihanyue/ts2vec`, defaults: output width 320, batch size 8, learning rate 1e-3, the code's default iteration rule, native multi-channel input, `encoding_window="full_series"`. Trained on the unlabelled fit set, seeds 0, 1, 2; twins are 5 untrained encoders. Large-fit subset and Track B only. It is self-supervision on the target dataset, not pretraining, and is reported separately under that label.

### 5.4 Reference blocks (positive controls; no twins)

All from `aeon`, default settings, fitted on the fit set:
- **Hydra** features (`HydraTransformer`),
- **Catch22** features,
- **QUANT** interval features (the transformer used by aeon's QUANT classifier; if no transformer is exposed, drop this block and record it),
- **MR-Hydra**: MultiRocket features concatenated with Hydra features (used in section 8).

### 5.5 Planted-signal blocks (sensitivity controls)

For each unit and each clean fraction c ∈ {0, 0.2, 0.4, 0.6}: take every series' true class, replace it by a uniformly random class with probability 1 − c (`default_rng(0)`), one-hot encode, multiply by a fixed random matrix to 128 dimensions (entries N(0, 1/√128)), and add N(0, 1) noise. c = 0 is the pure-noise block and plays the role of the twin.

### 5.6 Exposure table

Build `data/exposure.csv`, one row per (encoder, dataset), including Track B datasets: **exposed** if the encoder's paper or model card says the dataset was in its pretraining corpus, **clean** if the corpus is synthetic or documented to exclude it, **unknown** otherwise, with the source. Starting points to confirm: MOMENT's corpus includes UCR/UEA training splits; the original Mantis corpus includes UCR, UEA and activity-recognition data; Mantis+ and MantisV2 are synthetic only.

---

## 6. Protocol

### 6.1 Units

A **unit** is one (dataset, fold) with fit set F and evaluation set E. Track A: official train and test splits. Track B: windows of fit subjects and of held-out subjects.

Unsupervised fitting uses at most 5,000 series of F (Track A) or 10,000 windows (Track B), drawn once with `default_rng(0)`. The caps are part of the protocol. The full F is the pool for labelled draws.

### 6.2 Normalisation and feature preparation

- Every series is z-normalised per channel over its full length (divide by 1 if the standard deviation is below 1e-6). Models that normalise internally receive this input unchanged.
- Every feature block is standardised per column with the mean and standard deviation of F. Columns with standard deviation below 1e-8 on F are dropped; block width is counted after dropping.
- Each block is then divided by the square root of its width, so every block has unit total variance on F.
- Wherever PCA to p components is asked for, use min(p, n_fit − 1).

### 6.3 Label budgets and draws

- Labels per class n ∈ {1, 5, 10, 20}, plus all labels of F. A setting is skipped for a dataset if any class has fewer than n labelled fit series.
- 10 draws per setting, seeds 0–9, identical across every arm and block. Track B draws from fit subjects only.
- n = 5 is primary. n = 1 is descriptive only.
- Label-budget curves are reported twice: on all datasets available at each n, and on the common subset available at every n.

### 6.4 Linear probe with learned block weight (primary)

For blocks X₁ (always R when present) and X₂, with linear Gram matrices K₁ and K₂ computed from the prepared features:

K_w = w·K₁ + (1 − w)·K₂, w ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}.

Fit kernel ridge regression to one-hot class targets (centred on the support set), α ∈ `np.logspace(-3, 3, 10)`. Choose (w, α) by closed-form leave-one-out squared error on the support set; ties go to the larger w, then the larger α. Predict the class with the largest output. A single block is the case w = 1 or w = 0 with α chosen the same way. For n = 1: w = 0.5, α = 1.

Record the chosen w for every fit. Required test: with w fixed, predictions equal those of `sklearn` `RidgeClassifier` on the concatenated, correspondingly scaled features.

The fixed-weight version (w = 0.5 always) is sensitivity run SE2.

### 6.5 Nonlinear probe

Inputs: R reduced to its first 256 principal components (fitted on F), the other block reduced to its first 64; both then standardised. Budgets n ∈ {5, 10, 20}, draws 0–2.

- **TabPFN** if the token of section 0 is available: pin the package and model version, record its licence and documented limits, and run only datasets within the class and sample limits of that version.
- **Fallback:** RBF-kernel SVM, `gamma="scale"`, C ∈ {0.1, 1, 10} chosen by 3-fold stratified CV on the support set.

### 6.6 Arms

For every block X among {pretrained encoder, each of its twins, each reference block, each planted block}: **X alone** and **R⊕X**. Plus **R alone**.

### 6.7 Quantities per dataset

acc is accuracy (Track A) or macro-F1 (Track B). Twin values are averaged over the 5 twins.

| Symbol | Definition | Meaning |
|---|---|---|
| B(X) | acc(R⊕X) − acc(R) | what block X adds to MiniRocket |
| G_alone | acc(E_pre) − acc(E_rand) | pretraining gain as usually reported |
| **G_cond** | acc(R⊕E_pre) − acc(R⊕E_rand) = B(E_pre) − B(E_rand) | **pretraining gain conditional on MiniRocket (primary)** |
| S | acc(E_pre) − acc(R) | the usual "beats ROCKET" comparison |
| RER(X) | B(X) / (1 − acc(R)), for acc(R) < 0.99 | relative error reduction, to compare across headroom |

Also per encoder: the fraction of datasets where R⊕E_pre exceeds all 5 twins; the mean chosen w for pretrained and for twins; and the descriptive ratio mean(G_cond)/mean(G_alone) with a bootstrap interval, reported only when the interval of mean G_alone excludes 0 and always shown next to the same ratio's reference value from the planted blocks.

### 6.8 Low-rank ROCKET residual (secondary; large-fit subset and Track B only)

For an embedding Z standardised on F: PCA of R to p ∈ {16, 64, 256}, ridge to Z with α ∈ {1e-2, …, 1e4} (7 values); (p, α) chosen by 5-fold cross-validated R² on F (folds by subject in Track B), no labels. Residuals on F are cross-fitted over those folds; residuals on E use the map fitted on all of F. Report the cross-validated R² from R to Z for pretrained and twins, and G_perp = acc(Z⊥_pre) − acc(Z⊥_rand). Call it "the residual after removing a low-rank linear ROCKET projection", nothing stronger.

---

## 7. Decisions

### 7.1 Validity of the test (decided before looking at encoders)

At each label budget, on Track A:
- **Positive control detected** if the 95% bootstrap interval (over datasets, 10,000 resamples) of mean B(Hydra) excludes 0 from below.
- **Sensitivity curve:** mean B(planted, c) − B(planted, 0) for each c, with intervals, and the standalone accuracy of each planted block. The smallest c whose interval excludes 0 is the detection threshold.
- **Minimum detectable effect:** the half-width of the 95% interval of mean G_cond, per encoder.

If the positive control is not detected at n = 5, the verdict "does not add" may not be issued at n = 5; issue verdicts at the smallest budget where it is detected and say so.

### 7.2 Primary test, per encoder of the primary family

Track A audit set, n = 5, probe of section 6.4. Estimand: the mean over datasets.

- Test of mean G_cond = 0: paired sign-flip permutation test over datasets (100,000 flips), two-sided; Holm correction across the primary family, α = 0.05.
- Intervals: bootstrap over datasets, 10,000 resamples; 95% for reporting, 90% for the equivalence rule.
- Equivalence margin: ±1 accuracy point, chosen because it is below the smallest per-model mean gain (1.43 points) published by Isiacik & Ifrim.

Verdicts, checked in this order:

| Verdict | Condition |
|---|---|
| No pretraining gain to explain | 95% interval of mean G_alone includes 0 |
| Adds beyond MiniRocket | Holm-adjusted p < 0.05 with mean G_cond > 0, and mean G_cond ≥ 1 point |
| Does not add | 90% interval of mean G_cond inside ±1 point, and the positive control is detected |
| Inconclusive | anything else |

The primary family is the pretrained encoders of section 5.2 that pass gate G0, fixed in the preregistration. TS2Vec and RK-JEPA receive the same computation but are reported outside the family, uncorrected, and labelled as such.

**Track B (supporting).** Per dataset and encoder, paired subject-clustered bootstrap of G_cond (2,000 resamples of held-out subjects pooled across folds; macro-F1 recomputed on the pooled windows of each resample). Holm correction across encoders × datasets. Reported per dataset. The bootstrap does not include variation from the choice of fit subjects; state this. No pooled claim.

### 7.3 Secondary analyses

1. **Label budget:** all quantities at n ∈ {1, 10, 20, all}.
2. **Nonlinear probe:** G_cond and B under section 6.5. A verdict is *probe-robust* if both probes agree.
3. **Headroom:** RER, and G_cond within terciles of acc(R).
4. **Reference scale:** B of Hydra, Catch22 and QUANT next to B(E_pre) and B(E_rand) in the headline figure.
5. **Practical comparison:** acc(R⊕E_pre) against acc(MR-Hydra alone) at each budget.
6. **Exposure (descriptive only):** table of G_cond by encoder and exposure status; Mantis against Mantis+ on Track A as a contrast between a real-data corpus that includes the benchmark and a synthetic corpus, same architecture. Exposure is confounded with corpus type and training recipe, and no encoder has both strata; say so and run no significance test.
7. **Low-rank residual:** section 6.8.
8. **Contrast with published numbers:** G_alone and S at full labels beside the 2.58-point figure, with benchmark and protocol differences stated. This is a contrast, not a replication.
9. **Explanation (exploratory):** Spearman correlation across Track A datasets between G_cond and each of: log length, log training size, number of classes, acc(R), and (large-fit subset) the R-to-embedding R². Holm within this family.

### 7.4 What each outcome means

| Outcome across the primary family | Paper |
|---|---|
| None adds; most "do not add" or "no gain to explain" | "At few labels, the gain from pretraining does not survive conditioning on random kernels", supported by the controls of 7.1 and the nonlinear probe. |
| Some add | Which, how much, at which budgets, and how that compares with Hydra's B. |
| Most add | "Pretrained encoders complement random kernels even where they do not beat them"; lead with B and the practical comparison. |
| Mostly inconclusive | Present as a benchmark and measurement paper with intervals and detection thresholds. Tell the user before Stage 4. |

---

## 8. Stage 2: sensitivity (Track A, n = 5, linear probe unless stated)

| ID | Change | Question |
|---|---|---|
| SE1 | Conditioning set = MR-Hydra instead of MiniRocket | Does the verdict hold against the strongest random-kernel features? |
| SE2 | Fixed block weight w = 0.5 | Does the verdict depend on learning the weight? |
| SE3 | Embeddings reduced to 64 principal components before fusion | Does embedding width drive the result? |
| SE4 | MOMENT-1-small in place of MOMENT-1-large | Does model size change the verdict? |

---

## 9. Gates

**G0, before any non-pilot number.**
1. `pytest` passes (acceptance tests in section 12).
2. **Probe sanity on synthetic data** (generator of section 12, T6): R⊕noise block changes accuracy by less than 1 point on average; R⊕(planted, c = 0.6) raises it; the learned w moves toward the planted block as c grows.
3. Data: audit set ≥ 60, ladder subset ≥ 30; at least three Track B datasets with ≥ 8 usable subjects, ≥ 2 held-out subjects per fold, ≥ 4 probe classes per fold.
4. Encoders: the minimum of section 5.2 produces embeddings and twins on the pilot datasets.
5. Prior-art recheck (T0) finds no paper that already reports this audit.

**G1, pilot.** Run Stage 1 end to end on the three pilot datasets and UCI HAR. Time it and project compute and disk for the full run. If the projection exceeds 10 days or the free disk, reduce in this order and record it: MOMENT-1-small replaces MOMENT-1-large (and SE4 is dropped); twins from 5 to 3; cache embeddings as float16; ask the user. The pilot may fix bugs, not change protocol constants. Then commit the preregistration with the final encoder list.

G1 also includes the **fusion-loss check**, on the three pilot datasets and UCI HAR at n = 5, using a random twin and the pure-noise planted block as the added block:
- with fixed w = 0.5, record B (the earlier study saw about −6 points on UCR and −13 on wearables);
- with the learned weight, mean B must be no lower than −1 point for both blocks.

If the learned weight does not remove the loss, stop and report to the user before preregistering: the probe is not fit for the audit as specified.

**G2, after Stage 1.** `reports/audit.md` with section 7.1 first, then verdicts and the outcome of section 7.4. Commit before Stage 2. Tell the user the outcome in a few lines.

**G3, start of Stage 3.** Confirm that `decomp/` is at or after commit `0aa468f`, that its tests pass, and that its ladder and encoder files are complete for all 67 units. The ladder is imported, not rerun. If any unit is missing, run only that unit with `decomp/`'s own scripts and settings, in a copy, and record it.

---

## 10. Stage 3: mechanism case study, and optional work

Stage 3 covers the 51 UCR datasets and the Track B units of the `decomp/` study. It cannot change any verdict of section 7.

Sections 10.1–10.3 describe what `decomp/` already ran; they are kept here so the report can state the method, and they are the specification for any missing unit. **The only new computation in Stage 3 is:** embed the existing RK-JEPA encoders and their twins on full series, run them through sections 6 and 7 with the new probe, and compare with the earlier fixed-weight result. `decomp/` has 3 trained seeds and their 3 initial states; create 2 further random initialisations so that there are 5 twins.

If time allows after Stage 2, the VICReg and random-network-target encoders already trained in `decomp/` on 17 datasets may be run through the same probe and reported as further in-domain references, outside the primary family.

### 10.1 In-house encoder and RK-JEPA

Encoder, for any channel count and length: stem Conv1d(C → 64, kernel 7, same padding), GroupNorm(8), ReLU; 4 residual blocks, each two Conv1d(64 → 64, kernel 7, same padding) with dilation 1, 2, 4, 8 for blocks 1–4, GroupNorm(8), ReLU, identity skip; global mean and max pooling concatenated (128); Linear(128 → 128).

Training: AdamW, learning rate 1e-3, weight decay 1e-4, batch size 64 (Track A) or 128 (Track B), at most 100 epochs, early stopping with patience 10 on a validation loss, best weights restored, no search. The validation split is a random 20% of F's series (Track A) or all windows of a random 20% of fit subjects, at least one (Track B), `default_rng(0)`.

Segments and target:
- Drop trailing samples so the length is a multiple of 4; four equal segments s1–s4; context c = (s1, s2), future f = (s3, s4).
- Context normalisation: per series and channel, mean and standard deviation of the context only, applied to the future too.
- Segment bank φ_seg = `MiniRocket(n_kernels=2000, random_state=0)` fitted on context segments of F. Signatures g_c = [φ_seg(s1), φ_seg(s2)], g_f = [φ_seg(s3), φ_seg(s4)], column-standardised on F (S_c, S_f), constant columns dropped.
- Target y: PCA of S_f on F (`svd_solver="randomized"`, `random_state=0`), k = min(64, n_fit − 1, number of eigenvalues above 1e-8 of the largest), scores multiplied by one scalar so total variance on F is k. Not whitened per component. Record k and the spectrum.

RK-JEPA: z = encoder(context); prediction = MLP(128 → 256 → k, ReLU)(z); mean squared error to y. Seeds 0, 1, 2; twins are the 3 initial states plus 2 more initialisations (seeds 3, 4). The predictor is kept for the ladder and not used afterwards.

RK-JEPA then goes through sections 6 and 7 like any encoder, embedded on full series with full-series normalisation. State in the report that this differs from its training input (context halves, context normalisation).

### 10.2 Ladder

Q = 1 − Σ‖y − ŷ‖² / Σ‖y − ȳ_F‖² on E. Bootstrap (1,000 resamples) over series of E (Track A) or subjects (Track B); paired for differences.

| Name | Input | Model |
|---|---|---|
| P0 | none | mean target on F |
| P1 linear on features | S_c | PCA to p ∈ {16, 64, 256}, ridge α ∈ {1e-2, …, 1e4}; (p, α) by 5-fold CV on F; refitted on F |
| P2 nonlinear on features | first 256 PCA scores of S_c | MLP 256 → 256 → 256 → k, training settings of 10.1 |
| P3 raw MLP | flattened context | two equal hidden layers, parameter count closest to P2's |
| P4 raw CNN | context | RK-JEPA, seed 0, with its predictor |

Per dataset: feature-nonlinear excess = Q(P2) − Q(P1); raw excess = Q(P4) − max(Q(P1), Q(P2)). A dataset *shows* an excess if the paired 95% lower bound is above 0 and the excess is at least 0.01.

Controls: shuffling the context–future pairing within F must give Q ≤ 0.01 for P1 and P2 on every dataset, otherwise stop and fix. Measurement reliability: correlation between targets computed from odd- and even-indexed samples of the future (omitted if the halved segment is under 16 samples).

### 10.3 Closed-form linear head (secondary)

This section is authoritative; `checks/closed_form_jepa_head.py` in the project root is an earlier variant, useful only as an illustration.

Views g_c and g_f standardised with pooled statistics of F; PCA of the pooled rows to r = min(256, n_fit − 1) giving U_c, U_f; C = Cov(pooled U) + 1e-6·I; D = Cov(U_c − U_f); `scipy.linalg.eigh(D, C)` ascending; W = first k_h eigenvectors, k_h = position of the largest gap among the first 64 eigenvalues, at least 8. **HEAD** = ((U_c + U_f)/2)·W; **PCA-k** = first k_h columns of (U_c + U_f)/2. Report acc(HEAD), acc(PCA-k), acc(R), B(HEAD) at each budget.

### 10.4 Stage 3 report

Counts of datasets with a predictable target (best of P1–P4 has a lower bound above 0), with feature-nonlinear excess and with raw excess; RK-JEPA's audit quantities; Spearman correlation between raw excess and RK-JEPA's G_cond (exploratory). If fewer than half of the ladder-subset datasets have a predictable target, report that future MiniRocket signatures are not predictable on this benchmark and keep the section short.

### 10.5 Optional, only with the user's agreement after Stage 4

- **Complement-regularised encoder:** RK-JEPA plus λ times the mean squared cross-correlation between the batch-standardised embedding and the first 64 whitened PCA scores of S_c, plus a variance hinge; λ ∈ {0.1, 1, 10}; compared with the same model at λ = 0 through B.
- **Residual target:** RK-JEPA trained on y minus the cross-fitted P1 prediction, scaled to unit standard deviation on F.
- **Mantis intermediate layer** recommended by its README, as a further sensitivity run.

---

## 11. Repository layout

Create `<project root>/audit/` as a new git repository (project root = the directory containing `plan/` and `checks/`).

```
audit/
  README.md  RESULTS.md  DEVIATIONS.md  PREREGISTRATION.md  datasets.md  models.md
  env/                        requirements files (one per environment if needed)
  configs/study.yaml          every constant of sections 4–10
  data/                       raw/, cache/, splits/, eligible.csv, exposure.csv
  src/audit/
    data_ucr.py  data_har.py  units.py
    blocks/                   minirocket.py, reference.py, planted.py, one wrapper per encoder
    prepare.py                normalisation, standardisation, block scaling, PCA rule
    probe_linear.py  probe_nonlinear.py  residual.py
    metrics.py                quantities of 6.7, bootstraps, permutation test, verdicts
    mechanism/                inhouse.py, target.py, ladder.py, head.py
    synthetic.py
  scripts/                    one entry point per task, --dataset, resumable
  tests/
  results/                    long-format CSVs, logs
  reports/
```

Feature blocks are cached per (unit, block, seed) so probes and sensitivity runs never recompute them. Every script writes the config hash and git commit into its output, skips finished units, and logs failures without stopping the loop.

---

## 12. Tasks

### Stage 0

**T0. Prior-art recheck (lead).** Resolve every row of section 1.3 to a URL and a quoted supporting sentence. Search arXiv and Semantic Scholar for work since 2026-10-01 that fuses pretrained time-series embeddings with ROCKET-family features, measures complementarity to ROCKET, or applies conditional probing to time series. Read FETERS (arXiv 2608.16385), not read when this plan was written. Recheck forward citations of 2610.30950, 2611.06988 and 2502.15637. Write `reports/prior_art.md`. If a paper already reports this audit, stop and tell the user.
*Accept:* every row has a URL and a quote, or is removed.

**T1. Environment.** `uv`, Python 3.11, CUDA build of `torch`, `aeon`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `pyyaml`, `matplotlib`, `pytest`, `momentfm`, `mantis-tsfm`, `tabpfn`, TS2Vec as a pinned git checkout. Pin versions. If packages conflict, use one environment per encoder and exchange embeddings as files.
*Accept:* imports work; `torch.cuda.is_available()`; MiniRocket transforms arrays of shape (4, 3, 32) and (4, 1, 16).

**T2. Track A data.** `scripts/00_ucr.py` → `data/eligible.csv` with, per dataset: length, sizes, classes, smallest class, flags, and membership of the audit set, large-fit subset and ladder subset with the failing criterion.
*Accept:* 128 rows; three datasets checked by hand.

**T3. Track B data.** Parsers, windows, caps, labels, folds, `datasets.md`.
*Accept:* tests `test_subjects_disjoint`, `test_windows_do_not_cross_files_or_gaps`, `test_window_cap_is_label_free`, `test_uci_har_official_split_preserved`.

**T4. Blocks.** MiniRocket, reference blocks, planted blocks, one wrapper per encoder with `load()`, `twin(seed)`, `embed(X)`; `models.md`; `data/exposure.csv`.
*Accept:* the twin test of section 5.2; embeddings deterministic for a fixed input; MOMENT's mask is all ones for length ≥ 512 and marks padding otherwise; no wrapper receives labels; planted block with c = 0 is independent of labels.

**T5. Protocol code.** `prepare.py`, `probe_linear.py`, `probe_nonlinear.py`, `residual.py`, `metrics.py`.
*Accept:* nothing fitted changes when E is transformed; support sets identical across arms; the equivalence test of section 6.4; block total variance is 1 on F; leave-one-out error matches brute-force refitting on a small case; the permutation test returns p ≈ 1 for symmetric noise and p < 0.01 for a planted shift.

**T6. Synthetic generator and probe sanity.** Generator: length 512, 4 classes; a tone of frequency 0.10 + 0.012·class with random phase; each half independently gets a random-frequency sinusoid (amplitude 0.5–2), white noise (0.5–1.5) and a 20-sample noise burst (2–4); then a random gain (0.5–2) and a linear trend with slope in [−1, 1]; 1,500 unlabelled, 400 labelled pool, 600 test. `scripts/01_synthetic.py` prints pass or fail for G0 item 2.

**T7. Gates G0 and G1 (lead)**, then the preregistration commit.

### Stage 1

**T8. Controls and audit run.** `scripts/02_audit.py` over all units, blocks and budgets → `results/audit.csv` (dataset, fold, block, pretrained-or-twin seed, arm, probe, n, draw, chosen w, chosen α, accuracy, macro-F1), per-window predictions for Track B, `results/embedding_r2.csv`.
*Accept:* every (unit, block, arm, n) has its rows or a logged reason; R-alone accuracy at full labels on the pilot datasets is within 3 points of published MiniRocket accuracy.

**T9. Gate G2 (lead).** `scripts/03_stats.py` computes sections 6.7 and 7. Write `reports/audit.md`. Commit.
*Accept:* rerunning the script from `results/` reproduces every number in the report.

### Stage 2

**T10.** SE1–SE4 → `results/sensitivity.csv`; secondary analyses of section 7.3 → `reports/secondary.md`.
*Accept:* each sensitivity run states whether each encoder's verdict changed.

### Stage 3

**T11.** Gate G3, then copy the ladder and closed-form-head tables from `decomp/results/` into `results/imported/` with the source commit hash.
**T12.** RK-JEPA and twins through the new audit → `reports/mechanism.md`, including the ladder summary, the old fixed-weight result beside the new learned-weight result, and the disclosure of section 0.1.
*Accept:* imported tables match `decomp/` byte for byte; every unit has RK-JEPA audit rows or a logged reason.

### Stage 4

**T13. Figures and tables.** (1) headline: per encoder, G_alone and G_cond with intervals, and B of the reference blocks on the same axis; (2) sensitivity curve of the planted blocks and the minimum detectable effect; (3) B(E_pre), B(E_rand) and B(Hydra) against labels per class, common subset; (4) linear against nonlinear probe; (5) G_cond by tercile of acc(R) and as relative error reduction; (6) chosen block weights; (7) exposure table; (8) verdict table with SE1–SE4; (9) ladder Q per dataset and raw excess against RK-JEPA's G_cond; (10) Track B per-dataset intervals.

**T14. Final report (lead).** `reports/final.md`: validity of the test, verdicts, outcome by section 7.4, every number, exclusions, deviations, hardware and runtimes, limitations, and what was not tested. Do not write the paper.

---

## 13. Risks

| Risk | Handling |
|---|---|
| A paper with this audit appears first | T0; Stage 1 first; the controls and benchmark framing are unlikely to be duplicated. |
| The headline reflects the fusion rule, not information | Learned block weight; SE2; chosen weights reported. |
| A null is not believable | Positive control, planted-signal curve, minimum detectable effect; "does not add" is conditional on them. |
| Any block gains less beside a stronger baseline | Reference blocks on the same axis, relative error reduction, terciles of acc(R); no "decomposition" wording. |
| "A nonlinear probe on ROCKET would recover it" | Section 6.5; verdicts marked probe-robust or not. |
| Exposure cannot be isolated | Descriptive only, stated as confounded. |
| Twins are noisy | 5 per architecture, averaged; rank of the pretrained model among twins. |
| Tiny training sets | PCA rule of 6.2; residualisation and TS2Vec restricted to the large-fit subset. |
| Embedding width differs | Comparisons are within an encoder and its twins; SE3; width rule for Track B. |
| Track B is small | Supporting evidence, Holm-corrected, per dataset, no pooled claim. |
| Stage 3 is null | The audit does not depend on it. |
| The learned weight is chosen from 25 or fewer labelled series and is noisy | Same rule for pretrained and twins; chosen weights reported; fusion-loss check in G1; SE2. |
| The probe was changed after seeing RK-JEPA results | Disclosed (section 0.1); external encoders were unseen; SE2 reports the old fixed-weight probe. |
