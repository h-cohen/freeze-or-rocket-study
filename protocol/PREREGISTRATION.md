# Preregistration

Audit: "Do pretrained time-series encoders add to random kernels?" Sections 4–9 of
`FINAL-EXECUTION-PLAN.md` v2.1 (2026-11-13), reproduced below with the user's amendments 1–4
(2026-11-13) applied in place: sections 5.5, 7.1 (sensitivity curve) and G0 item 2. Anywhere the text
refers to the clean fraction c of a planted block, read the strength gamma (AMENDMENT 4).
Implementation readings and departures are listed in `DEVIATIONS.md` (A1–A13 at the time of this
commit) and are part of this preregistration. All constants are in `configs/study.yaml` (hash recorded
in `RESULTS.md`).

## Final encoder list (primary family, section 7.2)

Five encoders, each with 5 random-initialised twins (seeds 0, 7, 42, 123, 2026); Holm over these five:

| Name | Checkpoint @ revision | Exposure (Track A / Track B) |
|---|---|---|
| MOMENT | `AutonLab/MOMENT-1-large` @ ca58581b | UCR exposed (training splits) / unknown |
| Mantis | `paris-noah/Mantis-8M` @ bc7d5ab4 | UCR exposed / UCI HAR exposed, others unknown |
| Mantis+ | `paris-noah/MantisPlus` @ c379ffe7 | clean (synthetic CauKer) |
| MantisV2 | `paris-noah/MantisV2` @ 8f6ca35c | clean (synthetic CauKer) |
| Chronos | `amazon/chronos-t5-large` @ 0e46c9c7 | clean (forecasting corpora; A13) |

No G1 fallback was needed (MOMENT-1-large kept, 5 twins, float32 caches). Mantis-8M and Mantis+ share
one architecture, so their twins are the same networks (`models.md`).

## Fixed implementation choices recorded before any non-pilot number

- Nonlinear probe: TabPFN, `tabpfn==10.0.0`, default model TabPFN-3.5 (A5); limits cover all datasets.
- MOMENT runs in its own environment (A4); GPUs selected by UUID (A2).
- Statistics of F computed on the cap rows (A6); reference-block settings (A7); twin construction (A8);
  "all labels" budget uses one draw (A9).
- G1 fusion-loss check: "a random twin" is each primary encoder's twin with seed 0; the check passes if
  the mean B over the four pilot units, learned weight, is ≥ −1 point for every such twin and for the
  pure-noise block (γ = 0).
- Track B dataset-level macro-F1 and its subject bootstrap use the pooled held-out windows of all folds
  (macro-F1 over the union of the folds' probe classes), as section 7.2 states; bootstrap p-values for
  Holm are two-sided: 2·min(P*(G ≤ 0), P*(G ≥ 0)).
- Detection threshold and positive control: an interval "excludes 0" means its lower bound is above 0
  (the plan's "from below" for Hydra; the same reading for the planted curve).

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
| Chronos (added, A13) | `amazon/chronos-t5-large` | `chronos-forecasting` |

All are frozen; no fine-tuning anywhere.

**Input rules.** Start from the series z-normalised per channel (section 6.2).
- MOMENT: if length < 512, left-pad with zeros and pass the matching `input_mask`; if length > 512, linearly interpolate to 512. Embedding = output of the `embedding` task.
- Mantis family: linearly interpolate to 512; let the model apply its own internal scaling. Embedding = default output of the package's `transform`, final layer, no layer search. Record the class each checkpoint needs (MantisV2 uses a different architecture class from Mantis-8M).
- Chronos (A13): each channel separately; if length > 512, linearly interpolate to 512, otherwise unchanged (native variable-length context); Chronos' own mean scaling and tokenisation. Embedding = mean of the final encoder states over the context tokens, EOS excluded.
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

### 5.5 Planted-signal blocks (sensitivity controls) — AMENDMENT 1 (user, 2026-11-13)

For each unit and each strength gamma in {0, 2, 4, 8}:
    block = gamma * M[y] + eps
where y is the series' true class; M has one row per class and 128 columns, with entries drawn N(0, 1)
and then divided by sqrt(128), so each row has norm about 1; eps has independent N(0, 1) entries. M and
eps are drawn with numpy default_rng(0) and are the same for every gamma. gamma = 0 is the pure-noise
block and plays the role of the twin. Every series carries the same weak evidence about its class; no
labels are corrupted. The block then goes through the normal feature preparation of section 6.2 like
any other block. (Implementation: M drawn before eps; rows without a usable label get eps only;
DEVIATIONS A10.)

**Strength grid extended (DEVIATIONS A11, 2026-11-13, on pilot data only):** gamma ∈ {0, 0.5, 1, 2, 4, 8}.
The amendment-1 strengths are unchanged; 0.5 and 1 are added because gamma = 2 was already detected on
all four pilot units.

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
- **Sensitivity curve (AMENDMENT 2):** mean B(planted, gamma) - B(planted, 0) for each gamma, with intervals, and the standalone accuracy of each planted block at the same label budget. The smallest gamma whose interval excludes 0 is the detection threshold; report it as the standalone accuracy a 128-dimensional block needs before the test registers it.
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
3. **Headroom:** RER, and G_cond within terciles of acc(R). In addition (DEVIATIONS A12, descriptive
   only, no new test): every headline quantity (B of every block, G_alone, G_cond, S, RER, chosen w)
   broken down by acc(R) < 90% vs ≥ 90% at the same label budget.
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
2. **Probe sanity on synthetic data (AMENDMENT 3):** on the synthetic generator (unchanged), at 5 labels per class, averaged over the 10 draws: (a) R + planted(gamma = 0) changes accuracy by less than 1 point; (b) R + planted(gamma = 8) raises accuracy by at least 3 points; (c) the mean chosen w at gamma = 8 is below the mean chosen w at gamma = 0. Report standalone accuracy, B and mean chosen w at all four strengths; gamma = 2 and 4 are descriptive. (Passed 2026-11-13: +0.00, +9.03, w 0.01 < 1.00.)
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

