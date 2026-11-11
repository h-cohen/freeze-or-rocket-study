# Hand-off: Random-Kernel-Target JEPA for time series (RK-JEPA)

Written 2026-11-10 for an agent starting with no prior context. This file is
self-contained and is the **authoritative** plan. Where older files in this
folder disagree with it, this file wins.

## 0. What you are being asked to do

Run a staged empirical study that decides whether one specific idea is worth
a paper, and stop early if it is not.

**The idea.** Train a time series encoder with a joint-embedding predictive
objective whose target is *fixed*: the encoder sees a past context and
predicts, for future segments, a frozen ROCKET-family (random convolutional
kernel) signature that keeps coarse temporal order and is whitened on
unlabeled training data.

**The question that decides everything.** At matched settings, do
random-kernel targets give a better frozen encoder than (a) random-network
targets and (b) fixed spectral targets? If not, there is no paper about
ROCKET and JEPA in this design, and you report that.

**Your deliverables.** Code, a frozen dataset list, per-stage result tables,
and a short written report after each stage saying whether its gate passed.
Do not write the paper.

## 1. Ground rules

1. **Report what happened.** Negative and null results are valid outcomes.
   Never tune on evaluation datasets, never drop datasets after seeing
   results, never present a number without saying which split produced it.
2. **Public data only.** The owner's own data is proprietary and must not be
   used or requested.
3. **Ask the owner before downloading datasets or model code**, naming the
   source and approximate size.
4. **Stop at every gate** (section 8) and report before continuing.
5. **No leakage.** Every statistic used to build targets or normalise
   inputs comes from the training split, and the context is never normalised
   with future samples (section 4.5).
6. **Fix choices before looking.** Hypotheses, thresholds, dataset list and
   the analysis script are committed with a time stamp before any evaluation
   dataset is touched. Anything decided later is labelled exploratory.
7. Keep a running `RESULTS.md` with dated entries. Do not edit old entries.

## 2. Background you need

- **ROCKET family.** Thousands of fixed random 1-D convolution kernels with
  dilations; each output is pooled over time (mainly the proportion of
  positive values) and a ridge classifier is fitted on the features.
  MiniRocket is the fast, nearly deterministic variant. No training of the
  kernels.
- **JEPA.** An encoder sees part of the input; a predictor predicts a
  *representation* of another part. Usually the target representation comes
  from a network that is also training, so something must prevent collapse:
  a moving-average teacher (I-JEPA style) or a regulariser. **LeJEPA**
  (arXiv 2511.08544) uses SIGReg, which pushes embeddings toward an
  isotropic Gaussian using a characteristic-function test on random 1-D
  projections.
- **Why this is timely.** Frozen pretrained time series encoders gain on
  average 2.58 points over their own random initialisation on the UEA
  archive and ROCKET beats the best of them (arXiv 2610.30950). The same
  pattern is reported on MONSTER (arXiv 2611.06988) and for EEG models
  (arXiv 2610.32067). LeJEPA pretraining for forecasting helps some
  backbones and hurts others (arXiv 2609.31680).

## 3. Prior work and the exact novelty claim

### 3.1 What exists (cite all of these)

| Work | What it does | Consequence for us |
|---|---|---|
| LFR, Sui et al., ICLR 2024, arXiv 2310.07756 | Encoder predicts outputs of frozen, randomly initialised networks from the **same** input; includes time series (HAR, Epilepsy, MIMIC-III); batch Barlow-style loss, alternating updates, diversity selection of projectors | Frozen random targets on time series are **not** new. Required baseline. Code: github.com/layer6ai-labs/lfr (not verified by the author of this file). |
| VQ-MTM, Gui et al., ICML 2024 | Masked modelling for EEG with a frozen random projection and frozen random codebook as targets (BEST-RQ style) | Frozen random targets in a masked layout on time series also exist. Cite. |
| BEST-RQ, arXiv 2202.01855; Random Teachers, arXiv 2302.12091 | Frozen random targets in speech and vision | Background |
| SpecBraM, arXiv 2610.07484 | Masked prediction of **fixed band-power** targets for EEG, with a matched 2 x 2 of tokenizer by target; target choice mattered more than tokenizer | Fixed hand-crafted spectral targets are the obvious competitor. Hence the spectral target family in section 5. |
| CF-JEPA, arXiv 2606.07031; HEPA, arXiv 2605.11130; TS-JEPA, arXiv 2509.25449; LeNEPA, arXiv 2607.00958 | Time series JEPAs predicting future or masked latents, some horizon-conditioned, all with learned targets | Past-to-future and horizon-conditioned prediction are **not** new. |
| W-JEPA, arXiv 2610.19411 | Wavelet tokens as input units, moving-average target | Fixed transform on the input side, not the target side |
| arXiv 2510.22655 | Augmentation-free time series learning via frame projections | Neighbour of LFR |
| KerJEPA, arXiv 2512.19605 | Shows SIGReg approximates a sliced MMD | Do not claim a new SIGReg interpretation |
| MDN-VJEPA 2610.13956, VJEPA 2601.14354, Var-JEPA 2603.20111 | Probabilistic and mixture predictors for JEPA | Reason the "Switch-JEPA" idea in this folder was not adopted |

### 3.2 The claim

A target-design and empirical contribution: **ordered, whitened
random-kernel signatures of future segments as a fixed JEPA target for time
series**, with a matched measurement of what the target family, the
whitening and the layout each contribute.

Not claimed: first use of frozen random targets; novelty of future
prediction; that the encoder contains information ROCKET lacks; any
optimality or Gaussianity property.

### 3.3 How the novelty was checked, and its limits

- Forward-citation lists pulled from the Semantic Scholar API on 2026-11-10
  (scripts in `checks/citation_search/`): ROCKET 1,215, MiniRocket 651,
  MultiRocket 283, Hydra 138, BEST-RQ 282, LFR 24, Random Teachers 9,
  LeJEPA 336. Total 3,038 records.
- Screens: ROCKET-family citers whose text places kernel features next to
  target, teacher, distillation or pretext (4 hits, none relevant); 90
  ROCKET-family citers with self-supervised titles (none uses random-kernel
  features as a target); all LFR and Random Teachers citers; BEST-RQ citers
  on time series or biosignals; LeJEPA citers on time series (108).
- **Result: no paper found that uses ROCKET-family features as a
  pretraining target.**
- Limits: 499 of the 2,287 ROCKET-family citing records had no abstract and
  were screened by title only. Semantic Scholar coverage is incomplete.
  OpenReview submissions under review were not searched. Most neighbours
  above were read as abstracts or search summaries, not in full. Re-run the
  scripts and read VQ-MTM, SpecBraM, CF-JEPA and HEPA in full before stage 1.

## 4. Method specification

### 4.1 Layout

- Series $x \in \mathbb{R}^{C \times T}$. Context $x_{\mathrm{ctx}} = x_{1:T_c}$,
  $T_c = T/2$.
- $K$ contiguous, non-overlapping future segments after the context, each
  cut into $m$ ordered sub-windows $w_{j,1..m}$.
- $(K, m)$ is the first of $(3,4), (2,2), (1,2)$ whose sub-windows are at
  least **32 samples**. A dataset that fails all three is excluded.

### 4.2 Target

A frozen map $\phi$ is applied to every sub-window and the results are
concatenated in temporal order:
$s_j(x) = [\phi(w_{j,1}), \dots, \phi(w_{j,m})]$.

On training-split future signatures only, fit per-feature standardisation
$(\mu, S)$ and the top-$k$ principal directions $U_k$ with eigenvalues
$\Lambda_k$. Then

$$\tau_j(x) = A\,U_k^{\top} S^{-1}(s_j(x) - \mu)$$

- Whitened: $A = \Lambda_k^{-1/2}$ (training covariance $I_k$).
- Not whitened: $A = cI$, with $c$ set so the total training variance is $k$.
- $k = \min(128, \text{smallest available rank across the target families on
  that dataset})$, so every factorial cell on a dataset has the same $k$.
  Report $k$.

Target families $\phi$:

| Family | Definition |
|---|---|
| Random kernels (proposed) | MiniRocket (aeon implementation), applied per channel and concatenated; bias quantiles fitted on training sub-windows |
| Random network | frozen two-layer 1-D CNN with random weights, global average pooling, 512 outputs |
| Spectral | log power in 16 log-spaced frequency bands per channel, from the real FFT of the sub-window |

### 4.3 Objective

$$\mathcal{L} = \frac{1}{K}\sum_{j=1}^{K}\big\| g_\psi(f_\theta(x_{\mathrm{ctx}}), e_j) - \tau_j(x) \big\|_2^2$$

$f_\theta$ sees only the context; $e_j$ is a learned horizon embedding;
nothing in the target pipeline receives gradients; $g_\psi$ is discarded
after training.

"Same-input" layout (a factorial level): identical, except that the targets
are the ordered signatures of the context's own last sub-windows, with no
augmentation, as in LFR.

### 4.4 Reference predictors (no trained encoder)

Fit on the training split without labels; report train and test target
error for each, and for the trained model.

| Name | Input | Model |
|---|---|---|
| Constant | none | training mean |
| Tail copy | signature of the context-tail window of future-segment length | ridge, penalty by 5-fold CV |
| Full-context linear | ordered signature of the whole context, same $\phi$ and sub-window length | ridge |
| Full-context MLP | same input | MLP with the predictor's architecture, same steps |
| Raw-context MLP | raw context | MLP with about the parameter count of encoder plus predictor |

"The encoder learned something beyond reusing a signature of the context" is
asserted only against the **strongest** of these.

### 4.5 Normalisation

Normalise each series with the mean and standard deviation of **its context
only**, per channel, and apply the same two numbers to its future segments.
Do not z-normalise over the whole series: that leaks future statistics into
the context. (The existing pilot does this wrong; see section 7.)

### 4.6 Evaluation of the representation

- Frozen encoder, embedding of the **context-length** input for every
  method, including the ROCKET baselines (primary). Full-series embedding is
  a secondary table.
- One-vs-rest ridge probe; penalty by 5-fold cross-validation on the
  labelled subset.
- Label budgets: 5 and 20 per class (stratified, capped at the smallest
  class; exclude datasets whose smallest class has fewer than 5 training
  series), and full labels.
- Five seeds; a seed fixes both the label draw and the initialisation; the
  same draws are used for every method.

## 5. Experiments

### 5.1 Matched factorial (the core experiment)

Same encoder, context input, predictor, loss, $k$, optimiser and step count
in every cell.

| Factor | Levels |
|---|---|
| Target family | random network, spectral, random kernels |
| Whitening | off, on |
| Layout | same-input, past-to-future |

Twelve cells. The proposed method is random kernels, whitened,
past-to-future.

Analysis: mixed-effects model with dataset and seed as random effects, all
main effects and interactions, with intervals; plus the direct contrasts in
section 6.

### 5.2 Baselines outside the factorial

| Group | Methods |
|---|---|
| No training | untrained encoder, five initialisations |
| Random-kernel classifiers | MiniRocket, MultiRocket, MiniRocket-PCA at the encoder's embedding size |
| Random-target learning | official LFR with its own loss and selection |
| Learned-target JEPAs | LeJEPA (two augmented views, invariance loss plus SIGReg, weight as in arXiv 2609.31680); a moving-average-teacher JEPA with multi-horizon forward prediction |
| Supervised | same encoder trained from scratch on the same label budget |

### 5.3 Backbones

A dilated 1-D CNN and a patch transformer, about one million parameters
each. Fix the configurations before any evaluation run.

### 5.4 Ablations (proposed cell only, after stage 1)

Ordered against global pooling within a segment; number of future segments;
bank (MiniRocket, MultiRocket, Hydra); adding the LeJEPA loss.

### 5.5 Fairness

- Same step count and same tuning budget for every trained method; tuning
  only on development datasets.
- The proposed method's settings are those of section 4 and are not tuned.
- Report wall-clock time, parameters, and target-computation time.

## 6. Hypotheses and decision rules

Unit of analysis: one evaluation dataset, summarised by its mean over seeds
(and backbones where stated). Primary metric: probe accuracy at 5 labels per
class.

**Primary family (three tests, Holm-corrected, level 0.05):**

| # | Hypothesis | Passes if |
|---|---|---|
| P1 | Training helps | Proposed cell above the untrained encoder: one-sided Wilcoxon signed-rank over datasets, and mean gain of at least 0.5 points |
| P2 | Random kernels are the right target | Proposed cell above the **better** of the matched random-network cell and the matched spectral cell (same whitening and layout): same test and floor |
| P3 | Not worse than learned targets | Lower end of the one-sided 95% bootstrap interval over datasets for (proposed minus the better of LeJEPA and the moving-average JEPA) is above -1 point |

**Secondary (report with intervals; no pass/fail claims):**

- S1: trained test target error below the strongest reference predictor on
  at least two thirds of datasets, with median relative reduction of at
  least 5%.
- S2: main effects of whitening and of layout, and all interactions.
- S3: share of (dataset, backbone) pairs where pretraining beats the
  untrained encoder, proposed against LeJEPA, with a bootstrap interval for
  the difference.
- S4: encoder concatenated with MiniRocket-PCA, reduced to MiniRocket-PCA's
  size, against MiniRocket and MiniRocket-PCA at 5 labels per class.
- S5: Spearman correlation between a non-stationarity score and the S1
  relative reduction. Score: mean squared distance between whitened
  MiniRocket features of the two halves of the same series, divided by the
  mean squared distance between first halves of different series; training
  split, no labels.

**Power.** Seeds do not add datasets. With three corrected one-sided tests
the first must reach 0.0167; by the sign-test bound the method must win on
about 11 of 12 datasets, or 16 of 20. With fewer than 12 evaluation
datasets, make no confirmatory claims.

**What each outcome means.**

| Result | Conclusion |
|---|---|
| P1, P2, P3 pass | Method paper is justified |
| P1 passes, P2 fails | The gain is not due to random kernels. No ROCKET-JEPA paper. Report which target family won. |
| P1 fails | Stop |

## 7. What already exists in this folder

| Path | What it is | Trust |
|---|---|---|
| `HANDOFF.md` | this file | authoritative |
| `paper-proposal.md` | long-form proposal; Appendix B holds the decisions this file is built from | body partly superseded |
| `rjepa-formalisation.md` | formal statement and prior-art table | section 0 current, rest historical |
| `switch-jepa-proposal.md` | a regime-switching variant | **not adopted**; do not implement |
| `research-plan*.md`, `paper-proposal.pre-revision.md`, `paper-proposal-review.md` | earlier plans and a review | history only |
| `Untrained JEPA and ROCKET Research.md` | original background note | contains errors; do not cite from it |
| `checks/pilot_rjepa.py` | pilot: untrained, LeJEPA, RK-JEPA, an LFR-style stand-in, MiniRocket references | runs, but **does not implement this plan** |
| `checks/real_rocket_family.py` and the other `checks/*.py` | simulations about which time lags MiniRocket can detect | side result, see 7.2 |
| `checks/citation_search/` | scripts for the forward-citation search | re-runnable |

### 7.1 Pilot: known state and required changes

Only synthetic runs exist. The latest (3 classes, length 256, sub-windows of
10 samples): the trained model's future-target error was 0.810 against 0.676
for a constant and 0.678 for the tail copy, and its probe accuracy was the
lowest of the trained methods. Sub-windows were far too short, so this says
little, but it is the only evidence so far and it is negative.

Required changes before any real run:

1. The $(K,m)$ rule with the 32-sample minimum (currently hard-coded 3 and
   4, minimum 8).
2. Context-only normalisation (currently whole-series).
3. All five reference predictors, with train and test errors.
4. The twelve factorial cells with one loss and a shared $k$.
5. Context-length evaluation for every method.
6. The official LFR as a separate arm (the current one is a stand-in with a
   simplified loss and no projector selection).
7. Constant-encoder checks: embedding variance and target effective rank.

### 7.2 Side result on lags (do not build claims on it)

On aeon's MiniRocket, white noise against a process correlated at one
planted lag was classified at 0.47 to 0.52 for lags 13, 29, 52 and 61 and at
1.000 for lags 12, 16, 24, 28, 60 and 64. The explanation offered (features
of a marginally pooled, fixed-dilation bank depend in expectation only on
lags $j \cdot d$, $j \le 8$, $d$ a dilation) has no written proof and covers
MiniRocket only. Use it at most to motivate the bank ablation.

## 8. Stages, gates and deliverables

Stop and report at each gate.

| Stage | Work | Deliverable | Gate to continue |
|---|---|---|---|
| 0a | Enumerate public classification datasets (UCR, UEA, MONSTER minus its on-request dataset) with length of at least 128 and at least 500 training series. Count once any dataset that appears in two archives. Name five development datasets from different domains. If fewer than 12 evaluation datasets remain, lower the training-size floor to 200, once. | `datasets.md` with the frozen list and the rule applied | at least 12 evaluation datasets |
| 0b | Rewrite the pilot to section 4 and 7.1 with unit tests for the target pipeline (shapes, no future leakage, training-only statistics, identity covariance of whitened training targets) | code and passing tests | owner reviews |
| 0c | Run the proposed cell, the untrained encoder and the reference predictors on the five development datasets | table of target errors and probe accuracy | S1 criterion on at least 4 of 5, and proposed above untrained at 5 labels per class on at least 4 of 5 |
| 1 | Twelve-cell factorial plus official LFR on the development sets and ten evaluation sets, one backbone | factorial table and effect estimates | point estimate of the P2 contrast positive |
| 2 | Full evaluation: all evaluation datasets, both backbones, all baselines, ablations | final tables, analysis script output | none; report |

Before stage 1, commit the hypotheses, thresholds, dataset list and analysis
script with a time stamp.

If a gate fails, do not adjust the method to make it pass. Report the
failure, the numbers, and what you think it means.

## 9. Practical notes

- **Environment.** Python with `aeon`, `torch`, `scikit-learn`, `numpy`.
  The environment used so far was temporary and is gone; create a new one.
- **Compute.** The machine used so far has 8 CPU cores, 14 GB of memory and
  no GPU. The pilot took about three minutes per small dataset there. Stage
  1 and 2 need a GPU; raise this with the owner before starting them.
- **Data loading.** UCR and UEA through `aeon.datasets.load_classification`;
  MONSTER through the `monster-monash` organisation on Hugging Face. Ask
  before downloading.
- **MiniRocket on short windows.** It needs inputs of at least 9 samples
  and has few usable dilations at 32. Check the effective rank of the
  features on 32-sample sub-windows early; a degenerate target is a reason
  to exclude a dataset by rule, not to change the rule.
- **Subject-grouped data.** Where an archive defines subject-grouped folds,
  keep them, for pretraining as well as probing.

## 10. Known risks, stated plainly

1. **The target may be unpredictable beyond copying.** On stationary data
   the future signature is close to the context's own. Then S1 fails and the
   method is distillation. Stage 0c tests this first.
2. **Random kernels may not beat spectral or random-network targets.** Then
   P2 fails and there is no paper on this idea.
3. **Too few datasets** for dataset-level tests. Stage 0a decides.
4. **Undiscovered prior work.** The citation search has the limits in 3.3.
5. **The realistic best case is a careful empirical paper**, not a
   breakthrough. Do not oversell results in reports.
