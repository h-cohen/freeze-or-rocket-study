# DEVIATIONS from FINAL-EXECUTION-PLAN.md (v2.1)

Each entry: date, what changed, reason. Written before the affected step runs.

## 2026-11-13 — A1. Repository location

§11 places `audit/` in the project root, "the directory containing `plan/` and `checks/`". Neither
directory exists on this machine. The project root is taken as `/mnt5/home/hadar/jepa-rocket/`, which
contains `RKJepa/` and `decomp/` (same reading as decomp D2). `audit/` is created there, as a sibling of
`decomp/`. Nothing is written inside `RKJepa/` or `decomp/` (ground rule 7).

## 2026-11-13 — A2. GPUs used

GPU 3 is faulty. GPUs 0, 1, 2 and 4 were busy with other users' jobs at record time. GPU 0 is never used
(§0.1). Jobs run on GPUs 5, 6 and 7 by default; GPUs 1, 2 and 4 are used only if idle at launch.
`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set so that CUDA indices match `nvidia-smi` indices.

## 2026-11-13 — A3. Hugging Face token storage

By user instruction the token is hardcoded in plain text in `src/audit/_secrets.py`. The file is
git-ignored so the token is never committed. It will move to an environment variable later.

## 2026-11-13 — A4. Two Python environments (T1)

`momentfm==0.1.4` pins `numpy==1.25.2` and `transformers==4.33.3`, which conflict with the core stack
(numpy 2.3.5, aeon 1.6.0). As T1 allows, MOMENT runs in its own environment `.venv-moment`
(`env/requirements-moment.txt`) and writes embeddings to files; everything else runs in `.venv`
(`env/requirements-core.txt`). Core pins match `decomp/` (aeon 1.6.0, torch 2.14.1+cu126, numpy 2.3.5,
scikit-learn 1.9.1, scipy 1.17.1) except pandas 2.3.3 (required by tabpfn 10.0.0 / mantis-tsfm 1.1.0;
decomp used 3.0.6). TS2Vec: official code at commit b0088e14a99706c05451316dc6db8d3da9351163 (MIT),
vendored in `third_party/ts2vec/` and run with the core stack, not its 2021 pins.

## 2026-11-13 — A5. TabPFN needs a Prior Labs licence key, not only the HF token

`tabpfn==10.0.0` refuses to download weights without a one-time licence acceptance at
ux.priorlabs.ai and a `TABPFN_TOKEN` API key (`TabPFNLicenseError`). The HF token alone does not
satisfy this, and the licence check is not bypassed. Until the user provides `TABPFN_TOKEN`, §6.5's
SVM fallback is the nonlinear probe. The choice is fixed in the preregistration at G1; if no key is
available then, the SVM fallback is preregistered.

### 2026-11-13 — A5 update. TabPFN key provided; only v2 licensed

The user provided a `TABPFN_TOKEN` (hardcoded in the git-ignored `src/audit/_secrets.py` by user
instruction). With it, `tabpfn==10.0.0` loads only model version **v2**
(`ModelVersion.V2`, HF repo `Prior-Labs/TabPFN-v2-clf`); v2.5, v2.6, v3 and v3.5 fail with
"the license ... has not been accepted for your account". §6.5 therefore uses TabPFN v2 (documented
limits: ≤ 10,000 training samples, ≤ 500 features, ≤ 10 classes); datasets outside these limits are
skipped for the nonlinear probe and logged. If the user accepts a newer licence before the
preregistration commit, the newer version may be pinned instead; after preregistration the version is
frozen. The SVM fallback is not used.

### 2026-11-13 — A5 second update. TabPFN-3.5 pinned (supersedes the v2 choice above)

The user accepted the Prior Labs licences. All versions now load. Pinned: `tabpfn==10.0.0` with its
default model **TabPFN-3.5** (`tabpfn-v3.5-20260909.safetensors`, non-commercial licence,
https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE). Runtime limits reported by the
package for this model: ≤ 160 classes, ≤ 20,000 features, ≤ 1,000,000 samples, so every dataset is
within limits (inputs are 256 + 64 features, supports ≤ 20 × classes). Default estimator settings,
`random_state=0`, `device="cuda"`. Decided before any nonlinear-probe result exists.

## 2026-11-13 — A6. "Statistics of F" use the cap rows

Section 6.2 standardises blocks "with the mean and standard deviation of F"; section 6.1 limits
unsupervised fitting to at most 5,000 (Track A) / 10,000 (Track B) series of F drawn once with
`default_rng(0)`. Column standardisation, constant-column dropping, every PCA and every fitted
transform (MiniRocket, reference blocks, TS2Vec) are treated as unsupervised fits and use the cap rows.
When F is under the cap (all but a few units) this is all of F. Same reading as decomp D9.

## 2026-11-13 — A7. Reference-block details (section 5.4)

- aeon `HydraTransformer` and `MultiRocket` default to `random_state=None` (non-reproducible); both
  use `random_state=0`. Other settings default. MiniRocket as specified (`random_state=0`).
- aeon `Catch22` numba kernel rejects float32 input; it is given float64 input (same values).
- Any non-finite feature value (e.g. Catch22 on a constant series) is replaced by the F-column mean
  before preparation; the count is stored in the block's metadata and reported.
- QUANT: aeon exposes `QUANTTransformer`, used with defaults; the block is kept.

## 2026-11-13 — A8. Twin construction details (section 5.2)

Mantis twins are built from `config.json` filtered to the class constructor's arguments, which is what
`from_pretrained` does; twins and checkpoints have identical parameter names and shapes. The
"differs from the checkpoint" acceptance is checked on parameters (weights); fixed buffers (Mantis
scalar-encoder `scales`, positional-encoding tables, MOMENT `position_embedding.pe`) are identical by
construction and listed in models.md. Planted block: "N(0, 1/√128)" read as standard deviation 1/√128.

## 2026-11-13 — A9. Label budget "all" uses one draw

With all labels of F the support set is deterministic, so the 10 draws would be identical; one draw
(draw 0) is run.

### 2026-11-13 — A2 update. GPUs are selected by UUID

CUDA does not count the faulty GPU 3, so CUDA device indices (even with `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
are shifted against `nvidia-smi` indices above 2. All jobs now set `CUDA_VISIBLE_DEVICES` to the GPU
UUID (`audit.common.gpu_visible`). The pilot Mantis and TS2Vec embeddings launched earlier with plain
indices 5 and 6 ran on physical GPUs 6 and 7 (idle); embeddings do not depend on the device.

## 2026-11-13 — A10. Planted-signal block replaced (user amendments 1–4)

**What changed.** The planted block changed from a label-noise one-hot code (clean fraction
c ∈ {0, 0.2, 0.4, 0.6}, projection entries with standard deviation 1/√128) to
γ·M[y] + noise (γ ∈ {0, 2, 4, 8}).

**Why.** In G0 item 2 the old block was near chance alone (27% against 25% chance at c = 0.6, n = 5).
Randomly wrong labels cannot add to a baseline more accurate than the block. Numbers on the synthetic
task at n = 5 (acc(R) = 91.0%):
- old block: B = +0.00 points at every c, mean w = 1.00.
- variance-1/√128 reading: alone 42% at c = 0.6, B = +0.0.
- matrix standard deviation 1: alone 64%, B = −1.0.
- matrix standard deviation 3 (30× the spec): alone 66%, B = −1.3.
- near-oracle block (noisy one-hot of the true class): B = +9.0 points, mean w = 0.02, so the probe works.

Found on synthetic data only, before preregistration and before any real-data number.
Decided by the user, 2026-11-13. The authoritative text follows verbatim.

> AMENDMENT 1: replaces section 5.5 (planted-signal blocks) in full
>
>   For each unit and each strength gamma in {0, 2, 4, 8}:
>       block = gamma * M[y] + eps
>   where y is the series' true class; M has one row per class and 128 columns, with
>   entries drawn N(0, 1) and then divided by sqrt(128), so each row has norm about 1; eps
>   has independent N(0, 1) entries. M and eps are drawn with numpy default_rng(0) and are
>   the same for every gamma. gamma = 0 is the pure-noise block and plays the role of the
>   twin. Every series carries the same weak evidence about its class; no labels are
>   corrupted. The block then goes through the normal feature preparation of section 6.2
>   like any other block.
>
> AMENDMENT 2: replaces the "Sensitivity curve" bullet in section 7.1
>
>   Sensitivity curve: mean B(planted, gamma) - B(planted, 0) for each gamma, with
>   intervals, and the standalone accuracy of each planted block at the same label budget.
>   The smallest gamma whose interval excludes 0 is the detection threshold; report it as
>   the standalone accuracy a 128-dimensional block needs before the test registers it.
>
> AMENDMENT 3: replaces gate G0 item 2 (probe sanity on synthetic data)
>
>   On the synthetic generator (unchanged), at 5 labels per class, averaged over the 10
>   draws:
>     (a) R + planted(gamma = 0) changes accuracy by less than 1 point;
>     (b) R + planted(gamma = 8) raises accuracy by at least 3 points;
>     (c) the mean chosen w at gamma = 8 is below the mean chosen w at gamma = 0.
>   Report standalone accuracy, B and mean chosen w at all four strengths. The two middle
>   strengths (2 and 4) are descriptive and carry no pass condition.
>   If (b) fails while the gamma = 8 block alone scores above 90%, the probe is at fault:
>   stop and report. If the gamma = 8 block alone scores below 90%, the block is built
>   wrongly: fix the code.
>
> AMENDMENT 4: in task T4's acceptance tests, "planted block with c = 0 is independent of
> labels" becomes "planted block with gamma = 0 is independent of labels". Anywhere else
> the plan refers to the clean fraction c of a planted block, read it as the strength
> gamma, with the pure-noise block being gamma = 0.

**Implementation details (lead).**
- One generator `default_rng(0)`, drawn in the order M (classes × 128) then eps (rows × 128).
- y is the class index within the unit's probe classes.
- Rows without a usable label get the M-term 0, i.e. eps only. These are the unlabelled synthetic pool
  rows and Track B windows that are impure or outside the fold's probe classes. They never enter a
  support set or the evaluation; they only contribute to the F statistics of the preparation step.
- The synthetic generator is unchanged.

## 2026-11-13 — A11. Planted strengths 0.5 and 1 added (pre-registration change made on pilot data only)

**What.** The planted grid becomes γ ∈ {0, 0.5, 1, 2, 4, 8}. The existing strengths are kept unchanged;
0.5 and 1 are added. G0 item 2 conditions are unchanged; they still use γ = 0 and 8.

**Why.** The user (comment 1, 2026-11-13) asked for the planted numbers at γ = 2 and 4. If γ = 2 was
already clearly detected on the pilot units, γ = 0.5 and 1 were to be added so the sensitivity curve
can locate a detection threshold.

Pilot numbers, n = 5, linear probe, mean over draws 0–9 (`results/planted_pilot_n5.csv`). Track A
accuracy, UCI HAR macro-F1, in %. B in points.

| γ | TwoPatterns (R 72.5): alone / B / w | SwedishLeaf (R 85.1) | Yoga (R 51.8) | UCI HAR (R 68.6) |
|---|---|---|---|---|
| 0 | 25.1 / −0.33 / 0.93 | 6.7 / 0.00 / 1.00 | 50.0 / −0.31 / 0.58 | 16.2 / −0.24 / 0.96 |
| 2 | 45.6 / +0.41 / 0.57 | 18.3 / +0.19 / 0.98 | 68.7 / +10.27 / 0.48 | 34.2 / +1.44 / 0.86 |
| 4 | 85.9 / +17.79 / 0.24 | 66.7 / +5.33 / 0.90 | 94.0 / +38.18 / 0.08 | 77.6 / +18.77 / 0.50 |
| 8 | 100.0 / +27.54 / 0.04 | 99.8 / +14.19 / 0.65 | 100.0 / +48.22 / 0.00 | 100.0 / +31.42 / 0.08 |

- γ = 8 is a ceiling: the block alone scores ≈ 100% on every pilot.
- γ = 2 gives B > 0 on all four pilots (mean +3.08), so it would already be "detected" and the curve
  could not locate a threshold.
- Synthetic task, n = 5 (acc(R) 91.0%), alone / B / w:

  | γ | Alone | B | w |
  |---|---|---|---|
  | 2 | 45% | +0.00 | 1.00 |
  | 4 | 87% | +3.65 | 0.77 |

Added strengths, measured after the decision, descriptive only:
- Pilot means over the four units:

  | γ | Alone | B | w |
  |---|---|---|---|
  | 0.5 | 25.7% | +0.05 | 0.86 |
  | 1 | 28.9% | +0.79 | 0.83 |

- Synthetic task: γ = 0.5 alone 27%, B +0.00, w 1.00; γ = 1 alone 31%, B +0.00, w 1.00.

Pilot data only; before preregistration; no real non-pilot number exists.

## 2026-11-13 — A12. Headroom breakdown added (user comment 3; descriptive only)

Every headline quantity (B of every block, G_alone, G_cond, S, RER, chosen w) is also reported
separately for datasets with acc(R) < 90% and ≥ 90% at the same label budget. This is in addition to
the terciles of acc(R) of section 7.3.3. It is descriptive only: no new test. Reason: R alone is near
the ceiling on some datasets (pilot full-label R: TwoPatterns 99.7%, SwedishLeaf 96.2%), where no block
can add.

## 2026-11-13 — A13. Chronos-T5-large added as a fifth primary encoder (user comment 2)

User comment 2: check whether a public Chronos checkpoint fits the pipeline with 5 twins, estimate the
extra compute from pilot timings, and add it as a fifth encoder in the preregistration if it fits the
10-day budget. Decided on pilot timings only; no Chronos audit number existed when deciding.

- **Checkpoint.** FETERS (arXiv 2608.16385) does not name its Chronos checkpoint and has no public
  code. Choice: `amazon/chronos-t5-large` @ `0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a` (Apache-2.0,
  708,963,328 parameters, d = 1,024). Reason: "Chronos" without a suffix names the original T5 family
  (Chronos-Bolt and Chronos-2 are separately named families); within it, the largest checkpoint gives
  pretraining the most favourable chance, which is the conservative choice for a test of whether
  pretraining adds.
- **Input rule** (as for the other encoders where the plan is silent): each channel separately;
  T > 512 → linear interpolation to 512 (Chronos' context length); T ≤ 512 unchanged (Chronos takes a
  variable-length context natively, so no padding); Chronos' own mean scaling and quantisation applied.
- **Embedding:** `ChronosPipeline.embed` encoder output, mean over the T context-token positions, EOS
  token excluded. Track B: channel embeddings concatenated; width > 4,096 → PCA to 1,024 on F, as for
  MOMENT.
- **Twins:** `AutoModelForSeq2SeqLM.from_config(checkpoint config)` under `torch.manual_seed(seed)`,
  seeds 0, 7, 42, 123, 2026, same tokenizer; no checkpoint state. Acceptance test
  (`tests_chronos/test_chronos.py`) passes: every parameter tensor differs from the checkpoint and
  between twins, except LayerNorm weights (constant 1).
- **Exposure:** clean (Chronos paper Table 3: forecasting corpora, TSMixup, KernelSynth; no UCR/UEA,
  no HAR data).
- **Family:** the primary family (Holm) grows from 4 to 5 encoders.
- **Cost** (pilot timings, RTX 2080 Ti, 11 GB): embedding ≈ 16k channel-tokens/s for the
  large model, i.e. ≈ 1.5 GPU-h per variant over the full corpus (≈ 84M channel-positions), ≈ 9 GPU-h
  for pre + 5 twins; audit +6 blocks per unit ≈ +13 GPU-h (90 → 103 GPU-h projected). Total ≈ 22 GPU-h,
  ≈ 8 h wall-clock on 3 GPUs. Within the 10-day budget, so added without asking (per the comment).

## 2026-11-14 — A14. TabPFN predicts in test-row batches (bug fix, results unchanged)

In the Stage 1 audit, TabPFN ran out of memory on the 11 GB GPUs for test sets of 362–2,850 rows.
92 block failures across 7 units are logged in `results/logs/audit_failures_pass1.log`. TabPFN now
predicts in batches of at most 512 test rows, halving the batch on out-of-memory. Test rows attend only
to the support set, so predictions do not depend on batching. `tests/test_protocol.py` checks that
predictions and probabilities are bit-identical. Failed blocks are rerun with the fix; no setting changed.

## 2026-11-15 — A15. WISDM: linear-probe memory limit at the "all" budget; budgets split (no setting changed)

On WISDM (Track B, 28,310 windows), the "all labels" budget has about 22,600 support rows. The linear
probe's float64 eigendecomposition of that Gram matrix needs about 15 GB of GPU memory; the GPUs have
11 GB. All 5 WISDM folds failed at the start of the unit, before any budget ran (CUDA OOM;
`results/logs/audit_failures_pass2.log`). On CPU, one such decomposition takes about 14 minutes.
About 430 are needed per fold, which is infeasible within the budget.

Changes, none of which alters a number:
- `probe_linear._eigh` uses the GPU only up to 12,000 rows and CPU LAPACK above that. This is the same
  routine already used below 1,500 rows. `fit_predict` keeps only the current best eigendecomposition
  in memory (RAM), with the same selection.
- `02_audit.py --budgets` restricts the label budgets. Its output files are `<block>~<budgets>.csv` and
  `.preds.npz`, which the stats script reads together with the default files.
- WISDM is run with budgets 1, 5, 10 and 20; every setting is unchanged.

WISDM at "all" is **not computed yet**. That is a user decision (2026-11-15). HARTH (about 10,500
support rows) and MHEALTH fit on the GPU.

## A16 (2026-11-15): GPU Gram in feature chunks (WISDM mr_hydra)

On WISDM folds 0 and 1, the `mr_hydra` block (about 50,000 features) failed with CUDA OOM in
`probe_linear.gram`. The float64 copy of the pool matrix (about 22,600 rows) needed about 9 GB on an
11 GB card. `gram` now splits the feature dimension so each GPU copy stays under 2 GB, and sums the
partial products in float64. When the matrix already fits, it uses a single chunk, which is the
same computation as before. The result equals `A @ B.T` to float64 rounding (test
`test_gram_feature_chunked_matches_cpu`). The failed blocks are rerun with the new code; no other
block is recomputed.

## A17 (2026-11-15): user decisions before any verdict is computed (pre-verdict amendments)

Logged before `03_stats.py --stage audit` computes the final verdicts. Each item is a decision by the
user on 2026-11-15.

### A17.1 WISDM at n = "all": not computed (compute limit)

Option (a) of A15. WISDM at the "all" budget is reported as "not computed (compute limit)", and the
WISDM label-budget curve ends at n = 20. No low-rank path is built. Every other dataset and budget is
computed. The primary analysis (Track A, n = 5) and Track B at n = 5 are not affected.

### A17.2 Robustness check of the primary test (can only make verdicts more conservative)

The paired sign-flip test stays the preregistered primary test, unchanged. Added:
- **Skewness.** For each encoder (and budget), report the sample skewness of the per-unit G_cond
  values (Track A: one value per dataset). The statistic is the adjusted Fisher-Pearson coefficient,
  `scipy.stats.skew(bias=False)`. It is shown next to the skewness of the "Skewed" case in
  `scripts/sim_fpr.py`. In that case each G_cond is sqrt(0.5)·(shared) + sqrt(0.5)·(own), with
  both terms centred lognormal(0, 1). The population skewness of lognormal(0, 1) is
  (e + 2)·sqrt(e − 1) ≈ 6.18, so the sum has skewness 2·0.5^1.5·6.18 ≈ 4.37. That simulation had a
  family of 4 encoders, against 5 now.
- **BCa interval.** For each encoder, a BCa bootstrap 95% interval for mean G_cond: 10,000
  resamples over units, seed 20261111, acceleration from the jackknife.
- **Agreement rule.** The sign-flip result and the BCa interval *agree* when both reject mean
  G_cond = 0 or both do not. Rejection for the sign-flip test is the p-value used in the verdict:
  Holm-adjusted inside the primary family, uncorrected outside it. Rejection for the bootstrap is a
  95% BCa interval that excludes 0.
  - A verdict "Adds beyond MiniRocket" or "Does not add" stands only if the two agree.
  - If they disagree, the verdict becomes "Inconclusive (test-sensitive)".
  - "No pretraining gain to explain" and "Inconclusive" are not changed.
  - The preregistered verdict is kept in its own column (`verdict_prereg`) next to the final one.
- **Scope.** The rule is applied to every Track A verdict: every budget, the full set and the
  pilot-excluded set (A17.4), and both the linear and the nonlinear probe. Track B issues no
  verdicts and is not affected.
- **Reading.** Comparing a Holm-adjusted test with an unadjusted 95% interval can only add
  disagreements, and every disagreement moves a verdict to inconclusive. That is the conservative
  reading.

**Statement about the trial runs (truthful).** On 2026-11-15, between about 19:40 and 19:50 IST, I
ran `03_stats.py --stage audit` twice to test the script on the units finished at that time. Track A
(all 96 datasets) was complete; WISDM folds 2–4 were not. Both runs crashed in the Track B step:
- the first on a loader bug, fixed in fb36537;
- the second on missing WISDM fold 4 files.

Before crashing, the runs **saved** these files to `results/stats/`:
- `validity_trackA.csv`
- `primary_trackA.csv`, which contains `p_signflip`, `p_holm` and `verdict` columns for Track A at
  every budget, for the full set and without the pilots;
- `planted_ratio.csv` and `headroom_trackA.csv`;
- `nonlinear_trackA.csv`, which contains p-values and verdicts;
- `per_dataset_trackA_n5.csv`.

The runs **printed** no verdicts or p-values: the print statements come after the Track B step, and
the console log holds only the run time and the traceback. **I did not open, print or summarise any
of these saved files.** I listed only their names, sizes and modification times. The user has not
seen them either. They are overwritten by the final run. Before this, the only stats run on audit
data was the G1 pilot (pilot units only, `reports/gate1.md`).

### A17.3 Identical Mantis-8M and Mantis+ twins: no change to the analysis

Holm is valid under any dependence, so the primary family and the test stay as they are.
`reports/audit.md` states the shared twin baseline wherever both encoders are shown. It adds one
descriptive line: the paired difference Mantis+ − Mantis-8M in G_cond per dataset, which is free of
twin noise because the twin term cancels. The line gives the mean and a 95% percentile bootstrap
interval (10,000 resamples over datasets, seed 0, as for the other intervals). No test is run.

### A17.4 Pilot-unit sensitivity (descriptive, no new test)

TwoPatterns, SwedishLeaf, Yoga and uci_har were used to make preregistration choices and are also in
the final data. `reports/audit.md` reports every primary quantity recomputed without these four
units, beside the full result:
- **Track A:** the three UCR pilots are removed, and the positive control and sensitivity curve
  are recomputed on the reduced set.
- **Track B:** the uci_har rows are dropped. Track B is reported per dataset, so its other rows do
  not change.

The A17.2 rule is also applied to the pilot-excluded verdicts. These verdicts are descriptive, and
the primary verdict remains the one on the full set.

## X1 (2026-11-16): exploratory additions after G2 (user instruction; not preregistered)

Added after G2 was committed (3998a83). None of these changes the preregistered analysis or any G2
number. Every number from them is labelled **exploratory** in every report, and no test enters the
Holm family. They are run from cached embeddings by `scripts/05_exploratory.py` and summarised by
`scripts/06_exploratory_summary.py`. Results go to `results/exploratory/` and
`reports/exploratory.md`.

- **E1. MR-Hydra as baseline.**
  - Quantity: G_cond at n = 5 with MR-Hydra (MultiRocket + Hydra) in place of MiniRocket:
    acc(MRH ⊕ E_pre) − acc(MRH ⊕ E_twin).
  - Scope: all 5 encoders, all 5 twins, the same linear probe with learned w, draws 0–9.
  - Units: Track A (96) and Track B UCI HAR, MHEALTH and HARTH. WISDM is skipped for memory.
  - Reporting: beside the MiniRocket-baseline result. Track A intervals are a bootstrap over
    datasets (10,000 resamples, seed 0, percentile). Track B intervals are the subject-clustered
    pooled bootstrap of Stage 1 (2,000 resamples, seed 0).
  - Relation to Stage 2: this overlaps with SE1, which is not started. SE1 stays as preregistered
    in Stage 2; E1 does not replace it.
- **E2. Pretrained encoder against a free block.**
  - Quantity: B(E_pre) − B(Hydra) and B(E_pre) − B(QUANT) at n = 5, MiniRocket baseline.
  - Units: the same as E1.
  - Data: Stage 1 result files only, with the same interval methods. No new compute.
- **E3. Support-set signals.** For each unit (Track A dataset; Track B dataset × fold), encoder and
  draw at n = 5, two signals are computed from the support set only:
  - (i) the learned w;
  - (ii) the leave-one-out gain of R ⊕ E_pre over R alone.

  The LOO gain is the closed-form LOO **class accuracy** of the fused probe at its chosen (w, α)
  minus that of R alone at its chosen α. The same smoother is used as in the probe. The stored LOO
  squared error is reproduced as a check.

  The LOO squared-error reduction is also reported. It is ≥ 0 by construction, because w = 1 is in
  the grid, so it cannot drive a rule. Reported:
  - the Spearman correlation across units between each signal (mean over draws) and test-set
    B(E_pre), with a 95% bootstrap interval over units (2,000 resamples, seed 0);
  - the rule "add the encoder only if the LOO accuracy gain > 0", decided per draw, against always
    adding and never adding. The comparison gives the mean test score and the share of correct
    decisions; a correct decision is adding when B > 0 and not adding when B ≤ 0.

  No test-set information enters the rule.
- **Prior art.** `reports/prior_art.md` adds arXiv 2611.06988.

## X2 (2026-11-16): steering decisions and further analyses after G2 (user instruction)

Logged before any of parts B, C or D is run. No preregistered verdict changes. Every number from parts
B and C is **exploratory**. Part D is prepared only and gets its own preregistration
(`PREREG-ADDENDUM.md`); no UEA probe or accuracy is computed before the user replies.

**Part A, decisions by the user.**
- A1: accept the section 7.4 consequence. Reports lead with effect sizes and intervals, with the
  verdict table (preregistered and A17.2 columns) beside them.
- A2: Stage 2 goes ahead, SE1–SE4 as preregistered.
- A3: secondary analyses 7.3.4–7.3.9 now, exposure table first.
- A4: Track B stays supporting and per dataset; a cross-dataset summary is allowed, labelled
  exploratory.
- A5: the nonlinear probe gets equal prominence only if it passes B2.

**Stage 2 implementation notes (no protocol change).**
- **SE1** (MR-Hydra as conditioning set, Track A, n = 5, linear) is the same computation as E1 on
  Track A, so the E1 Track A files are used. G_alone does not depend on the baseline and is taken
  from Stage 1.
- **SE2** (w = 0.5) uses the `linear_w05` rows already computed in Stage 1.
- **SE3** (each encoder block, pretrained and twins, reduced to 64 PCs before the probe; alone and
  fused arms) and **SE4** (MOMENT-1-small and its 5 twins in place of MOMENT-1-large) are new runs:
  Track A, n = 5, draws 0–9.
- **Verdicts:** every SE verdict uses the section 7.2 rules, with the A17.2 column beside it. The
  positive control is the Stage 1 one at n = 5 (detected). For SE1 that control is not
  re-estimated, because Hydra is part of the MR-Hydra baseline.

**Part B, separating the confounds.**
- **B1.** For every track, budget and probe, including n = 1, G_cond is split into B(E_pre) and
  B(E_twin), where B(E_twin) is the mean over the 5 twins. Intervals are as in Stage 1:
  - Track A: bootstrap over datasets (10,000 resamples, seed 0, percentile);
  - Track B: subject-clustered pooled bootstrap (2,000 resamples, seed 0).

  Track B uses the stored predictions: linear at every budget (WISDM without "all", A17.1) and
  nonlinear at n = 5, 10, 20.
- **B2, part (a).** Same units, draws 0–2, at n = 5, 10, 20. Absolute scores are reported for
  linear R, TabPFN R (256 PCs), and both probes on R ⊕ E_pre and R ⊕ E_twin. Then
  TabPFN(R ⊕ E_pre) minus the better R-only probe, computed two ways:
  - per dataset, where the better probe is picked with test scores, so it is an oracle and
    conservative against the encoder;
  - the probe that is better on average.

  B(Hydra) and the planted curve are also reported under TabPFN.
- **B2, part (b).** 24 Track A datasets are drawn with `numpy.random.default_rng(20261111).choice`
  from the sorted audit set, without replacement. At n = 5, draws 0–2, TabPFN is rerun with the
  least-compressed R that fits on the GPUs:
  - Arms: R alone and R ⊕ X for E_pre and each twin. X stays at 64 PCs.
  - Candidate R forms, in order: full standardised R (no PCA), then 2,000, 1,000 and 512 PCs.
  - Choice: the first candidate whose fit and predict runs without OOM on the largest of the 24
    datasets, by test rows times features. This is checked before any score is computed and uses
    no labels of E.
  - TabPFN-3.5 handles wide inputs by feature subsampling inside its ensemble. This is a default
    of the package and is recorded, not changed.
  - Reported: whether G_cond and B(E_pre) persist against the 256-PC result on the same 24
    datasets.
- **B3.** Pretraining corpora are recorded from the papers with quotes (Mantis arXiv 2502.15637,
  arXiv 2602.17868, MOMENT, Chronos). The quotes are gathered by a research sub-agent and checked
  by the lead. G_cond and B(E_pre) at n = 5 are reported for exposed and unexposed datasets per
  encoder. Mantis+, with the same architecture and twin as Mantis-8M, is the placebo: it is split
  by Mantis-8M's exposure status. If an encoder has no within-encoder variation in exposure, that
  is stated and only the between-track contrast is shown.
- **B4.** Each unit's MiniRocket-alone score is measured on odd draws (1, 3, 5, 7, 9) and its gains
  on even draws (0, 2, 4, 6, 8), all at n = 5. Reported:
  - the Spearman correlation over Track A datasets, with a bootstrap interval;
  - a three-bin table by terciles of the odd-draw R score on Track A.

  Track B units (dataset × fold) are listed, marked, and binned with the same cut points.
- **B5.** For MHEALTH, HARTH and WISDM, per fold at n = 5: G_cond, B(E_pre) and B(E_twin) in
  macro-F1 on that fold's held-out subjects, with a subject bootstrap within the fold (2,000
  resamples, seed 0).

**Part C, new analyses on existing data.**
- **C1.** Same units, n = 5 and "all", linear probe. Scores of R, E_pre (alone), E_twin (alone,
  mean of twins), Hydra (alone) and R ⊕ E_pre. Then B(E_pre | R) = (R ⊕ E_pre) − R and
  B(R | E_pre) = (R ⊕ E_pre) − E_pre, per encoder, with intervals as in B1.
- **C2.** Large-fit subset of Track A plus Track B, n = 5, linear probe, draws 0–9. For each block
  X in {E_pre, 5 twins} (prepared as in Stage 1):
  - **Map.** A ridge map from prepared R to X, with no labels. It uses `residual.py`: PCA of R with
    p ∈ {16, 64, 256} and α ∈ {1e-2, …, 1e4}. It is cross-fitted in 5 folds over all rows of the
    unit (F and E), random for Track A and by subject for Track B, so every row's X_hat is
    out-of-fold. (p, α) are chosen by pooled held-out R² over those folds, the `residual.py` rule;
    this makes the reported R² mildly optimistic, and that is stated.
  - **Definitions.** X_hat is the out-of-fold prediction and X_res = X − X_hat. Both are prepared
    like any block (standardised on F, divided by sqrt(width)).
  - **Reported:**
    - (i) held-out R²;
    - (ii) the score of X_hat alone, and E_pre_hat − E_twin_hat beside G_alone;
    - (iii) the score of X_res alone and of R ⊕ X_res with learned w, pretrained against twins;
    - (iv) calibration: a random Gaussian projection of prepared R to the width of X (seed 0),
      scored alone.
  - **Fit-row curve.** (i)–(iii) are repeated with the map fitted on m random training rows per
    fold, m ∈ {250, 1000, 4000, all}, keeping only the levels below the available rows. (p, α)
    are re-chosen at each m.
  - **Compute.** At n = 5 the probe needs Grams only over E rows and the union of support rows, so
    C2 uses a support-restricted Gram. The result is identical to the full Gram's submatrix.

**Part D, UEA replication (prepare only).** Equal-length UEA multivariate datasets, matching
arXiv 2610.30950 where possible.
- **Exclusions:** only by a size rule on channels, length and rows, fixed in `PREREG-ADDENDUM.md`
  before any accuracy exists.
- **Channels:** handled as in Track B.
- **Allowed now:** data download and all embeddings (pretrained, twins, R, reference blocks).
- **Not allowed until the user replies:** any probe or accuracy.

## X3 (2026-11-16): second steering message (paper-writing side); checks, fixes, exploratory additions

Logged before X3a and X3b are run. No preregistered verdict changes. Everything below is
**exploratory** and outside the Holm family, except SE1, which is preregistered Stage 2 (A2 of X2).
State before any fix: commit `e0424f9`.

**Checks and fixes (items 1–2).**
- **Embedding identity.** For all 116 units, the cached Mantis-8M, Mantis+ and MantisV2 blocks
  were compared by SHA-256 and element-wise (`results/x2/check_embedding_identity.csv`). The
  pretrained blocks differ on every unit. The twins of Mantis-8M and Mantis+ are byte-identical on
  every unit, which is by design (A17.3: same architecture, same seeds). The identical WISDM
  nonlinear B(E_pre) at two decimals (5.2100 against 5.2095) is a coincidence of the pretrained
  arms; the intervals differ.
- **MHEALTH, MR-Hydra baseline, MOMENT and Chronos.** The chosen w (weight on the baseline) is 1.0
  on all 50 fold × draw settings, for E_pre and for every twin
  (`results/x2/check_mhealth_mrhydra_w.csv`). The fused arm equals MR-Hydra alone, so
  G_cond = 0.00 [0.00, 0.00] is a true zero, not a bug.
- **SE1 statistics.** The MR-Hydra baseline rows of the E1 files had no "variant" label. The
  per-dataset group-by dropped rows with a missing key, so SE1 was computed on 0 datasets. Fix: label
  those rows like the Stage 1 R rows (`family = "R"`, `variant = "-"`). SE2–SE4 are unchanged
  (byte-identical `results/sensitivity.csv` rows after the refactor into `se_frames()`).

**TabPFN with full R (item 3).**
- **3a.** Same 24 datasets, n = 5 and draws 0–2 as B2(b), full standardised R. Fused arms run for
  Hydra, Catch22, QUANT, MR-Hydra, and the planted blocks at every γ in `PLANTED_GAMMA`
  (0, 0.5, 1, 2, 4, 8). X is prepared as in B2(b): 64 PCs, standardised. Output:
  `results/x2/b2b_controls/`.
- **How TabPFN-3.5 handles wide input.** Recorded from the installed package (tabpfn 10.0.0) and
  the checkpoint metadata (`tabpfn-v3.5-20260909.safetensors`):
  - `max_features_per_estimator` = 768;
  - `N_ESTIMATORS` = 8, fixed by the checkpoint, so it is not auto-scaled;
  - `FEATURE_SUBSAMPLING_METHOD` = "balanced".

  At about 10,060 columns the package warns: "Running 8 estimators covers at most 6144 of 10060
  features ... the remaining features are never sampled by any ensemble member." Each estimator
  therefore sees about 768 / 10,060 of the columns, which is about 5 of the 64 columns of X. This
  is the package default (X2, B2(b)) and is not changed. It is reported because it bears on what the
  full-R result can show. At 320 columns (256 + 64) every estimator sees every column.
- **3d** (all datasets) is not started. Its cost and design are reported to the user first.

**Track B channel experiments (item 4, exploratory).** Track B units, n = 5, linear probe with
learned w, draws 0–9. Scored with macro-F1 and the subject-clustered pooled bootstrap, as in Stage 1
Track B.
- **X3a, channel handling matched.** R′ is aeon MiniRocket (n_kernels = 10,000, random_state = 0)
  fitted on F cap rows separately for each channel of the z-normalised series, then concatenated.
  The input is the same as R. This mirrors the encoders, which embed each channel separately and
  concatenate.
  - No reduction is applied, because the linear-kernel probe handles the width through Grams; the
    instruction says "if needed".
  - If a unit runs out of memory, the encoder width rule (PCA to 1,024 above 4,096 columns, fitted
    on F cap rows) is applied to R′ for that unit, and this is noted.
  - Reported: acc(R′), and B(E_pre), B(E_twin) and G_cond against R′ for every encoder. Encoder
    blocks are as in Stage 1 Track B.
- **X3b, one channel.** The channel is fixed before any score is seen: the first accelerometer axis
  of the first sensor.

  | Dataset | Channel used |
  |---|---|
  | UCI HAR | body_acc_x |
  | MHEALTH | chest_acc_x |
  | HARTH | back_x |
  | WISDM | phone_acc_x |

  - R1 is MiniRocket on that channel alone, with the same settings as R.
  - Every encoder embeds each channel separately and concatenates channel-major (`mantis.py`,
    `moment_worker.py`, `chronos_worker.py`). The one-channel block is therefore the first d columns
    of the cached raw block, with d = width / number of channels, for the pretrained block and each
    twin. No PCA is applied, since the width is at most 1,024.
  - Reported: acc(R1), acc(E1_pre), acc(E1_twin), the fused arms, and B(E_pre), B(E_twin) and
    G_cond against R1.
- **Item 4a table.** From Stage 1 and E1 predictions:
  - per unit and per dataset: acc(R), acc(E_pre), acc(E_twin), acc(R ⊕ E_pre), acc(R ⊕ E_twin);
  - B(E_pre) and B(E_twin) with subject-clustered intervals for all 20 pairs;
  - B(Hydra), B(QUANT) and B(MR-Hydra) per dataset.

**UEA addendum (item 5).** `PREREG-ADDENDUM.md` is drafted and sent to the user before it is
committed. No UEA accuracy is computed before that commit.

## X4. Track U (UEA) run, 2026-11-17

- **Large-fit lookup.** `is_large_fit` read the UCR eligibility table and failed on every UEA dataset.
  UEA now returns False (`src/audit/units.py`). Effect: no TS2Vec block on UEA. TS2Vec was never
  embedded for UEA and is not one of the five encoders, so no preregistered quantity changes.
- **Probe.** Linear probe only (`--skip-nonlinear`), per the steering decision of no TabPFN on UEA.
- **Statistics.** New script `scripts/17_uea_stats.py`, output `results/uea/`. For the w = 0.5 probe,
  the R and alone arms are taken from the learned-w probe, since they do not depend on w.
- **Budget 20.** Not produced on UEA (classes with fewer than 20 training series); budgets 1, 5, 10 and
  all are present. Only n = 5 is primary.
- **One-sided tests** (H2, H3, H4a, H4b) use the same sign-flip draws as the two-sided test, counting
  flips with mean ≥ observed.
- **Timing.** The GPU embeddings started about 5.5 hours late (04:40 instead of about 23:00) because
  the launch was missed. No effect on results.

- **Note 2026-11-21 (budget 20).** The bullet above holds for the Stage 1 run in `results/uea/`. For the
  new encoders (Chronos-2, TimesFM-2.5, Toto), n = 20 exists on 11 UEA datasets:
  `results/uea_new/verdicts_all_budgets.csv`, reported in `reports/item0.md`. n = 5 stays the only primary budget.

## X5. Addendum 2, A1 (recent encoders on the 96 UCR datasets), 2026-11-17/18

- **Scope.** Primary data only: the 96 UCR audit-set datasets. UEA, Track B and the new datasets of
  A2–A4 were not run. UTICA was not used.
- **Embedding.** New script `scripts/19_a1_embed.py` runs the wrappers of
  `scripts/18_new_encoders_pilot.py` unchanged (embedding definitions, input rule, `_seed` twin
  mechanism, batch sizes) in envs `envs/{chronos2,timesfm,toto}`, on the cached z-normalised series
  (`02_embed.Xz_of`). Blocks `<chronos2|timesfm|toto>__<pre|twin0|twin7|twin42|twin123|twin2026>` are
  written to the existing block cache (`data/emb/<unit>/`, float32, JSON sidecar). One model per GPU
  (nvidia-smi indices 5, 6, 7 by UUID). All 18 blocks completed for all 96 units; no non-finite value
  was reported. Embedding seconds (GPU forward time only, excluding model loading) are in
  `results/a1/embedding_time.csv`.
- **Twin acceptance test** (PREREGISTRATION section 5.2 as applied in A8/A13): new script
  `scripts/19_a1_twin_acceptance.py`, run on CPU in each model's env. Parameter tensors only (A8). For
  all three models no twin tensor equals the checkpoint, and no non-constant tensor is equal between
  twins; tensors that the default initialisation sets to a constant (norm scales; for Chronos-2 also
  zero-initialised biases) are listed in `results/a1/twin_acceptance_<model>.json`. Passed for all three.
- **Probes.** `src/audit/pipeline.py` gains `NEW_ENCODERS = ("chronos2", "timesfm", "toto")`, kept out of
  `ENCODERS`; `scripts/02_audit.py` gains an opt-in `--new-encoders` flag that restricts the block list
  to these 18 blocks. Default block lists are unchanged. Run with `--skip-nonlinear`, budgets 1, 5,
  10, 20, all; probes `linear` and `linear_w05` (n = 5). Width rule and feature preparation unchanged.
  Because the new families are not in `ENCODERS`, the residual probe (section 6.8) was not run for them
  on the large-fit units. `raw_block`'s PCA rule (Track B/U, width > 4,096) now also covers the new
  families; it does not apply to UCR (Track A) and changed nothing here.
- **Shards.** Shard 1 of 3 ran long (Crop, ElectricDevices); two helper processes on sub-shards of the
  same units were added. A block is skipped once its CSV exists and writes are atomic, so a block
  computed twice would be overwritten by an identical deterministic result.
- **Statistics.** New script `scripts/19_a1_stats.py`, output `results/a1/`. It reuses `03_stats` and
  `17_uea_stats` functions; `S.primary` Holm family set to the three new encoders only. One-sided tests
  (N2–N4) use `17_uea_stats.one_sided_p` (100,000 flips, seed 0, count of flips with mean >= observed).
  For the w = 0.5 probe, R and alone arms are taken from the learned-w probe (as in X4). Controls
  (Hydra, QUANT, MR-Hydra, planted curve, positive control) are recomputed by `03_stats.validity` from
  the existing UCR result files, unchanged. UCR applies no minimum-count class drop; the column is 0.

## X6. B3 finer w grid (exploratory)

- **What.** User request, 2026-11-17. This analysis is exploratory, not preregistered, and changes no reported result. The fused arm of the linear probe was rerun at n = 5, draws 0-9, with w ∈ {0, .1, .25, .5, .75, .9, .95, .98, .99, 1}, under probe tag `linear_fine`. It covers all Track A, Track U and Track B units, the 5 encoders (pre + 5 twins), the reference blocks and the planted blocks.
- **What did not change.** The α grid, the LOO rule and tie-break, the draws, the block preparation and the cached embeddings. Nothing was re-embedded. Computation ran on CPU only.
- **Code.** `probe_linear.W_GRID_FINE` is added. `UnitProbe.run(w_grid=None)` is opt-in; with None, the preregistered grid is used and outputs are unchanged.
- **Scripts and outputs.** `scripts/19_b3_fine_grid.py` writes `results/b3/`, never `results/audit`. `scripts/20_b3_stats.py` writes the summaries. The report is `reports/b3_fine_grid.md`.
- **Result.** No preregistered verdict changes. On EigenWorms, B(E_pre) for MOMENT moves from -28.6 to -48.1.

## X7. Addendum 2, A2 and A2b (new wearable datasets; Q-W2), 2026-11-18

- **Data code.** New module `src/audit/data_new.py` (Capture-24, HHAR, PAMAP2) writes caches in the
  `data_har` format and reuses its rules unchanged (`window_recording`, `apply_cap`, `assign_folds`,
  `probe_classes`, fold seed 20261111). Choices the addendum leaves open, fixed before any score:
  - PAMAP2: Protocol files, subjects 101–108; channels acc ±16 g + gyro of hand, chest, ankle (18);
    activity 0 -> no label (-1). Rows with a NaN in a kept channel are dropped and start a new run, as
    does a gap > 1.5 x median dt (no interpolation, as in Track B). 100 -> 50 Hz with
    `scipy.signal.resample_poly(1, 2)` per run; label of output sample k = input sample 2k.
  - HHAR: `Phones_accelerometer.csv` (8 phones), subject = User (a–i -> 0–8), source = (user, device).
    Per stream, sorted on `Creation_Time`; new run at a gap > 1 s; 20 ms bin means (50 Hz grid), empty
    bins linearly interpolated; a bin's label is kept only if its samples agree (else -1); `null` -> -1.
  - Capture-24: P102–P151 from the ORA zip; Willetts2018 labels via `annotation-label-dictionary.csv`;
    unannotated rows -> -1 (kept for the label-free cap, never probed); run break at a time gap > 1 s;
    100 -> 50 Hz as PAMAP2.
  - Dropped classes (min-count rule): Capture-24 fold 1 bicycling (no eval window); PAMAP2 fold 1 and 2
    rope jumping (eval 0, fit 3). HHAR none. Listed in `results/a2/chance_and_classes.csv`.
- **A2b window split.** `data/splits/<ds>_win.json`: window fold j = 0..4 takes the eval size of subject
  fold (j mod K); eval windows = first n_E of `default_rng(20261111 + j).permutation(n)`; fit = the rest.
  So the five window folds are not a partition when K < 5 (HHAR, PAMAP2); a window can be in several
  eval sets. Probe classes by the same rule. Units are Track B units named `<ds>_win`
  (`units.base_dataset`, `fit_idx`/`eval_idx` in the split file). Blocks: R and the three Mantis
  families only (all A2b needs).
- **Code changes.** `units.TRACK_B` gains the 3 datasets and 3 `_win` variants; `02_embed.py`:
  `unit_keys` uses `trackb_unit_keys` for any Track B name (output for the old four unchanged),
  `fold_rows`/`ds_series`/`slice_folds` handle `_win`, `FROZEN_FAMILIES` adds the new encoders,
  `--variants` (parallel chronos/moment runs). `19_a1_embed.py`: Track B units embed once per dataset
  (`<ds>__all`) and are row-sliced, as the old encoders. `14_x3_channels.py`: `--datasets`, X3a covers the
  new encoders on the new datasets. No edit to `pipeline.py` or `probe_linear.py`.
- **Blocks.** Five primary encoders, three new ones, reference, planted. TS2Vec not run (not listed in A2).
  Linear probe only (`--skip-nonlinear`), learned w, plus `linear_w05` at n = 5. Runner scripts
  `scripts/a2/run_embed.sh`, `scripts/a2/run_audit.sh`.
- **Not completed: Capture-24 budget "all".** With ~24k fit windows every fused fit needs 7 CPU
  eigendecompositions of 24k x 24k (GPU eigh limited to 12k rows); measured > 40 min per block, about
  200 GPU-hours in total. Capture-24 (subject and window units) was run with budgets 1, 5, 10, 20
  (`--budgets`, A15 suffix `~1-5-10-20`). n = 5, the only primary budget, is complete everywhere.
- **Statistics.** New script `scripts/20_a2_stats.py`, output `results/a2/`. Pooled macro-F1 over the folds,
  2,000 subject-cluster resamples (seed 0). W1 p = (#{B* <= 0} + 1)/2,001, Holm over 9. BCa: bias from
  the bootstrap, acceleration from the leave-one-subject-out jackknife (window split: 50 random blocks of
  windows). Descriptive G_cond verdicts: two-sided bootstrap p as `03_stats.trackB`, Holm within the 5
  primary encoders x 3 datasets and separately within the 3 new encoders x 3 datasets; the A17.2 column
  needs the BCa interval to agree. A2b: D averages the 9 B(E_pre); subject split resampled by subject
  (seeds 100 + i per dataset), window split by window id (seeds 200 + i), 2,000 each, independent;
  percentile interval of the ratio. Chance macro-F1: expected macro-F1 of a uniform random predictor
  (and 100/K). Embedding time from the JSON sidecars (MOMENT/Chronos: wall time of the batch).
- **Launch fix.** A first Capture-24 probe launch with all budgets was killed after the R block (its R
  file with all budgets stays; it is identical in the n = 5 keys).

- **Note 2026-11-21 (PAMAP2 dropped classes, correction).** The dropped-classes bullet above is not exact
  for PAMAP2. `results/a2/chance_and_classes.csv` gives class 24 (rope jumping) dropped in subject fold 1
  (n_fit 8, n_eval 0; reason eval == 0) and in subject fold 2 (n_fit 3, n_eval 5; reason fit < 5). The same
  file also shows one class dropped in PAMAP2 window fold 0 (A2b, `window_split_classes_dropped_per_fold`
  = [1, 0, 0, 0, 0]); that drop was not listed above.

## X8. New encoders on the four original wearables; one-off MOMENT/Chronos timing, 2026-11-18

- **What.** Coordinator request after A2. Descriptive, not a hypothesis, not in Addendum 2's tests.
  Chronos-2, TimesFM-2.5, Toto (pretrained + twins 0, 7, 42, 123, 2026) on uci_har, mhealth, harth, wisdm,
  all folds. Embedded with `19_a1_embed.py` (Track B path, `<ds>__all` + row slices); probes with
  `02_audit.py --new-encoders --skip-nonlinear --budgets 5` (only n = 5 was asked; A15 suffix `~5`).
  R was rerun for n = 5 under the suffix; it is deterministic and equals the Stage 1 R.
- **Stats.** `scripts/21_a1b_wearables.py` (reuses the scorer of `20_a2_stats.py`): pooled macro-F1, subject
  bootstrap 2,000 (seed 0), percentile and BCa intervals. Output `results/a1b_wearables/table.csv`.
- **Timing.** `scripts/22_timing_moment_chronos.py`: the existing worker `build`/`embed` paths, batch 64,
  pretrained + twin0, on GunPoint, Yoga, Wafer, StarLightCurves, ElectricDevices; forward timed between
  `torch.cuda.synchronize()` calls, load reported separately. Section "One-off timing, not from the main
  run" in `reports/timing.md`. The first call (GunPoint, pretrained) includes CUDA warm-up.
- **Second one-off timing (2026-11-19, steering item 8).** `scripts/25_timing_oneoff_mantis_rocket.py`:
  Mantis-8M, Mantis+, MantisV2 (pretrained, GPU 7, shared with a running A4 job) and MiniRocket, Hydra
  (CPU, as `02_embed.py`) on 1,000 StarLightCurves series resampled to T = 96 and T = 1024; load and
  warm-up reported separately. Raw `results/logs/timing_oneoff_mantis_rocket.json`; `reports/timing.md`.

## X9. Addendum 2, A3 (PTB-XL, Sleep-EDF; Q-S1), 2026-11-18

All choices below were fixed before any score on PTB-XL or Sleep-EDF was computed.

- **Data code.** New module `src/audit/data_a3.py` writes `data/cache/{ptbxl,sleep_edf}.npz` in the
  `data_har` format and `data/splits/{ptbxl,sleep_edf}.json`; `units.TRACK_B` gains both, so they run as
  Track B units (subject-clustered pooled macro-F1). Raw files are only read.
  - PTB-XL: `records100` (format 16, (adc - baseline)/gain). Superclass = `diagnostic_class` of every
    `scp_codes` key with `diagnostic == 1`, **any likelihood** (this reproduces the addendum's 16,244
    single-label records and 14,627 patients; thresholds 50/100 give 15,983/14,112). Classes CD, HYP,
    MI, NORM, STTC -> 0..4. Unit fold i: eval = strat_fold pair i; fit = the other 8 strat_folds, capped
    at 10,000 records by `default_rng(0).choice(n_fit, 10000, replace=False)` (fit sizes before the cap
    12,957-13,036). Patient-disjointness of the pairs is asserted. The patient is the bootstrap cluster.
  - Sleep-EDF SC: own EDF/EDF+ reader (no mne/pyedflib in .venv); EEG Fpz-Cz, physical units.
    Epochs = hypnogram annotations cut into 30-s pieces at onset + 30k (sample = onset x 100); PSG and
    hypnogram start times asserted equal; epochs not fully inside the signal dropped. Labels W, 1, 2,
    3+4, R -> 0..4. "Movement time" and "Sleep stage ?" epochs are **removed** (not kept as unlabelled
    rows), before the cap. Trim per night: from 60 epochs before the first to 60 after the last
    epoch of stage 1/2/3/4/R, inclusive. 195,469 epochs before the cap, 46,800 after (78 x 600). Subject
    = the two digits after "SC4"; folds `data_har.assign_folds` sizes [16,16,16,15,15], seed 20261111.
  - No class was dropped by the minimum-count rule in any fold of either dataset.
- **Blocks.** As A2: five primary encoders, three new encoders, Hydra, Catch22, QUANT, MR-Hydra,
  planted; no TS2Vec. Linear probe only (`--skip-nonlinear`), learned w plus `linear_w05` at n = 5.
  The residual probe (6.8) runs for the five primary encoders, as in A2 (Track B is large-fit).
- **Disk (no effect on any number).** (a) Frozen encoder blocks of the A3 datasets exist only as
  `data/emb/<ds>__all/`; `blocks.cache.load` returns the fold's row slice (`units.fold_rows`) instead of
  a per-fold copy (`units.LAZY_DATASETS`; `02_embed.slice_folds` skips them). (b) QUANT (PTB-XL 106,932
  columns) and MultiRocket (49,728) are not cached for A3: `pipeline._load` computes them in the probe
  run from the unit's cached z-normalised series with the same functions and settings, fitted on the
  unit's cap rows. Per-fold caches would have needed about 110 GB of the ~95 GB free.
- **Grams over support rows** (`UnitProbe(support_pool=True)`, `02_audit.py --support-pool`): when the
  "all" budget is not in the run, Gram matrices are computed only for the F rows of some support draw.
  Predictions are identical (checked on ptbxl__f0, mantis__pre, n = 5: all 20 prediction vectors equal).
- **Budgets.** n = 1, 5, 10, 20 for both datasets (A15 suffix `~1-5-10-20`), complete for every block and
  fold. **Budget "all" not completed on either dataset** (descriptive only; n = 5, the only budget in
  Q-S1, is unaffected):
  - Sleep-EDF: about 37,200 fit epochs per fold, a 37k x 37k eigenproblem per fused fit (above the GPU
    eigh limit of ~12k rows; Capture-24 at 24k already exceeded 40 min per block on CPU, X7). Not started.
  - PTB-XL (10,000 fit records): started as a last pass (suffix `~all`). On GPUs shared with the A4 and
    Part B agents it took 5-14 min per block-fold and failed on f1 and f4 with CUDA OOM (9 entries in
    `results/logs/audit_failures.log`, "Tried to allocate 2.99 GiB"). The lead's fallback, the same
    solver on CPU (`02_audit.py --cpu-solver`, device None, identical math), finished 1 block per fold
    (R) in about 2 hours, i.e. > 100 CPU-hours for the 2 folds. Remaining GPU estimate for all 5 folds
    was > 30 GPU-hours on shared GPUs. The pass was stopped on 2026-11-19 with 20/59 blocks on f0,
    1 on f1 and f4, none on f2 and f3; these `~all` files are kept but not used (a pooled score needs
    all five folds). Reported as not completed.
- **GPU sharing.** From 2026-11-19 GPUs were shared with other agents through
  `results/logs/gpu_locks/<uuid>.lock`; the shard-2 work moved from GPU 7 to GPU 6
  (`scripts/a3/driver_shard2.sh`). No setting changed.
- **Stats implementation.** `23_a3_stats.py` represents the bootstrap and jackknife weight matrices by
  cluster (W @ v = per-cluster sums weighted by the same multinomial draws as
  `metrics.subject_weights`; jackknife = total minus cluster sum) because the dense jackknife matrix is
  14.6k x 16.2k on PTB-XL. Checked against the dense `20_a2_stats.Scorer` on Sleep-EDF mantis__pre
  fused: point, bootstrap and jackknife values identical (max abs difference 0).
- **Input.** Encoders unchanged (all already linearly interpolate T > 512 to 512, per channel).
  MiniRocket and reference blocks use the native length (1,000 / 3,000).
- **R512 check (descriptive).** `scripts/14_x3_channels.py a3r512`: baseline MiniRocket on the
  512-sample linear resample (`torch` `F.interpolate`, linear, align_corners=False, the encoders' rule)
  of the z-normalised series, fitted on the cap rows; not cached. Fused arm with all 8 encoders (pre +
  twins), n = 5, both datasets. Output `results/a3/r512_probe/`.
- **Statistics.** New script `scripts/23_a3_stats.py` (reuses the scorer of `20_a2_stats.py`), output
  `results/a3/`. Pooled macro-F1 over the five folds; 2,000 cluster resamples (seed 0). Q-S1 p (two-sided)
  = min(1, 2 min(#{B* <= 0} + 1, #{B* >= 0} + 1) / 2,001); Holm over the 5 listed tests. "B(E_pre) > 0"
  in the reading = Holm p < 0.05 with a positive mean. "Every 95% interval below +1 point" is checked on
  the 5 tested cells with the percentile interval (BCa version reported beside). Mantis-8M on Sleep-EDF:
  intervals only. Descriptive G_cond verdicts as in A2 (Holm within 5 primary x 2 datasets, and within
  3 new x 2). Accuracy (secondary) with the same resampling. Section 6.7: S, RER (points / (100 -
  acc(R))), fraction of folds where R + E_pre beats all 5 twins, ratio G_cond/G_alone where the G_alone
  interval excludes 0, with the planted reference ratio; section 6.8: G_perp and cross-validated R^2.

- **Note 2026-11-21 (cross-reference).** Five further A3 bullets sit at the end of X16 (B6), not here:
  bootstrap size, Q-S1 Holm p, Q-S1 and the missing "all" budget, the R512 probe run, and the Q-S1 outcome
  outside the fixed reading. They belong to A3 and are left in place.

## X10. Addendum 2, A4 (MONSTER), 2026-11-19

Choices the addendum leaves open, fixed in code (`src/audit/data_monster.py`, `units.monster_unit`,
`scripts/a4/driver.py`) before any score on a MONSTER dataset. One exception: a smoke test of the
probe code on LakeIce (R and Hydra, CPU) printed accuracies after these choices were coded and before
this entry was written. Nothing was changed after it. The smoke test printed only the MiniRocket (R)
and Hydra accuracies, with no encoder or twin score: no encoder or twin block of LakeIce existed then
(R, Hydra and Catch22 cached 02:02-02:05; first encoder block `mantis__pre` 05:57; first probe file 06:45).

- **Data access.** Only the selected rows of each `<ds>_X.npy` are read from the public HF repo
  (`monster-monash`) by HTTP range requests on the .npy body. No full X array is stored. On LakeIce the
  rows were checked to be identical to a full download. `y.npy` and (S2Agri-17/-34) the fold-0 file
  are downloaded to `data/monster_raw/<ds>/` and deleted after preparation. Stored: `data/monster/<ds>/`
  (float32 X_fit/X_eval, raw labels, row ids, info.json). Source dtypes u2 (S2Agri), i8 (Tiselac) and
  f8 (InsectSound) are cast to float32.
- **Selection.** E = sorted fold-0 test ids, capped by `units.draw_cap(n, 10000, 0)`. F = sorted
  complement of the fold-0 test ids, capped by `draw_cap(n, 5000, 0)`. The unsupervised-fit cap is
  `fit_cap_a` = 5,000, so it equals F.
- **Classes (minimum-count rule of Track B, A5).** Classes = labels present in F. A class with < 5 F
  series or 0 E series is dropped. Its series, and E series of labels absent from F, get label -1 and
  are not probed. Without the rule, one rare class would remove the n = 5 budget from a whole dataset
  under the UCR budget rule. Budgets are 5 and 20 (A4). n = 20 is run only where every kept class has
  >= 20 F series (budget rule, section 6.3).
- **Track "M".** Handled as Track U (UEA): each channel embedded separately; the PCA rule above 4,096
  columns applies to encoder blocks; accuracy; the dataset is the unit; no TS2Vec and no residual probe
  (`is_large_fit` False, as UEA).
- **Probes.** `02_audit.py --skip-nonlinear --budgets 5 20 --support-pool`. This is the linear probe
  with learned w plus `linear_w05` at n = 5, 10 draws, and Grams over support rows (X9). Predictions
  are identical to the full Grams. A15 suffix `~5-20`.
- **Shared series.** DREAMERA/DREAMERV have the same X array (LFS oid) and the same fold-0 file, so the
  same rows are selected. This is asserted. Their label-free cached blocks (all of them, including the
  fitted R, Hydra, Catch22, QUANT and MultiRocket) are computed once: `data/emb/DREAMERV__f0` is a
  symlink to `DREAMERA__f0`. The same holds for S2Agri-34 -> S2Agri-17 and S2Agri-10pc-34 ->
  S2Agri-10pc-17. Every dataset is still probed and counted separately (22 datasets).
- **R512 (descriptive).** Applies to the six datasets longer than 2,048 samples: AudioMNIST,
  AudioMNIST-DS, CornellWhaleChallenge, FruitFlies, MosquitoSound, WhaleSounds.
  `scripts/24_a4_r512.py`: MiniRocket on `pipeline.resample512` of the z-normalised series, fitted on
  F, not cached. Arms: R512 alone and fused with all 8 encoders (pre + twins), n = 5. Output
  `results/a4/r512_probe/`.
- **Disk.** Each dataset group is embedded, probed and R512-probed. Its cached blocks
  (`data/emb/<ds>__f0/*.npy` except series.npy) are then deleted. The JSON sidecars, with embedding
  time, are kept. The frozen blocks need about 141 KB per channel-series, ~210 GB for all groups,
  against ~188 GB free shared with other users. They can be recomputed from `data/monster/`. A group
  is skipped if free disk < estimate + 25 GB, and is retried once at the end. From InsectSound on,
  the group's CPU blocks (`02_embed.py --what cpu`) run as a parallel process during its GPU
  embedding instead of in a separate CPU worker; this changes only the order, not any number.
- **AudioMNIST CPU blocks (memory).** At T = 47,998 the Hydra transform of a 1,000-series batch
  (`blocks.minirocket.transform_batched`) peaked near 180 GB, and the CPU job was killed (SIGKILL) twice
  (2026-11-19 and 2026-11-20, during Hydra after R). Its probes first ran without Hydra, Catch22, QUANT
  and MR-Hydra. Those four blocks were then computed with `scripts/a4/cpu_small_batch.py AudioMNIST 100`.
  This runs `02_embed.py --what cpu` with transform batch 100 instead of 1,000. Each transformer maps
  each series independently. On random data (300 x 700, fitted on 200 rows), Hydra, MultiRocket,
  Catch22 and QUANT gave bitwise-identical outputs with batch 1,000 and 37. No number changes.
  Peak RSS with batch 100 was 41.7 GB. The four families were then probed with `02_audit.py`, using
  the A4 settings plus `--cpu-solver` (X9: same math on CPU, so no GPU was taken). Cached blocks
  deleted afterwards.
- **Order and GPUs.** The cheapest groups run first. Each group takes one GPU under the lock protocol
  (`results/logs/gpu_locks/<uuid>.lock`). GPUs 5 and 6 are used only while no A3 probe runs.

## X11. Exploratory program B (items 0, B1-B6, C5), 2026-11-19: general rules

Every number of this program is EXPLORATORY. None enters a preregistered test or changes a preregistered verdict.

- **Pipeline.** Every new block goes through the Stage 1 path unchanged: `pipeline.prepared_block` (NaN impute,
  Track B/U PCA-to-1024 rule for encoder families, standardise on the unit's cap rows, / sqrt(width)),
  `UnitProbe` (n = 5, draws 0-9, learned w, preregistered w and alpha grids unless stated), twins at seeds
  0, 7, 42, 123, 2026. Grams over support rows only (`support_pool=True`, X9; identical predictions).
  CPU Grams. Runners: `scripts/b/run_linear.py` (linear probe for new blocks), `scripts/b/b1_probes.py`.
- **Statistics.** Track A/U: dataset is the unit; percentile bootstrap (10,000, seed 0) and BCa (10,000, seed
  20261111); two-sided sign-flip (100,000 flips, seed 0); Holm within the stated family; the two verdict
  columns of `03_stats.primary` (preregistered rule and A17.2 agreement column). Track B: pooled macro-F1,
  2,000 subject-cluster resamples, scorer of `20_a2_stats.py`.
- **GPUs.** Only the three assigned UUIDs, through `scripts/b/gpu_run.sh` (lock file
  `results/logs/gpu_locks/<uuid>.lock` holding the PID; wait while a live PID holds it).
- **MultiROCKET caches.** `data/emb/*/multirocket.npy` had been deleted for disk space before this program.
  They are regenerated with `scripts/02_embed.py --what cpu` (same function and settings, CPU) only for the
  units where a probe of this program needs the MR-Hydra block; no other block is touched.
- **Item 0 (new encoders on UEA).** Chronos-2, TimesFM-2.5, Toto, pretrained + 5 twins, embedded with
  `scripts/19_a1_embed.py --units UEA` (A1 wrappers unchanged; Track U input rule) and probed with
  `scripts/02_audit.py --units UEA --new-encoders --skip-nonlinear` (all budgets, learned w and w = 0.5, as the
  primary encoders under Track U). Stats: `scripts/b/item0_uea_new.py` -> `results/uea_new/`. Descriptive:
  verdict columns are shown, Holm over the 3 new encoders, no addendum reading depends on them.

## X13. B5: intermediate layer per encoder, fixed before any B5 score (2026-11-19)

Choice made from documentation only, before any B5 embedding was probed:
- Mantis README (mantis-tsfm 1.1.0, "intermediate layers" table, count from 0): Mantis-8M layer 2, MantisPlus
  layer 1, MantisV2 layer 2, used with the README's `output_token='combined'` (CLS + mean token), which the README
  gives as the recipe for intermediate layers (`return_transf_layer=k`). Embedding width per channel doubles
  (512); the width rule handles it.
- MOMENT-1-large and Chronos-T5-large: no documented layer, so the middle layer: both have 24 encoder blocks; the
  output of block index 11 (0-based, i.e. the 12th block), read with a forward hook, before the final layer
  norm. Pooling as the default embedding: MOMENT masked mean over observed patches; Chronos mean over the T
  context tokens, EOS excluded.
- Twins: the default twin<s> of each family, read at the same layer with the same pooling.
- Blocks `<family>__L<k>pre`, `<family>__L<k>twin<s>`; worker `scripts/b/variant_worker.py`.
- Run on UCR (96 datasets, n = 5) and Track B (the four original wearables, all folds, n = 5).
- **Provenance check.** This entry was committed in f004fa28 (2026-11-19 07:07 +0200), before the first B5 probe file
  (2026-11-19 12:23). No other layer was tried.
- **B5 outcome (exploratory).** UCR: the three Mantis families at their README layer reach "adds beyond MiniRocket" in both
  columns (G_cond +1.12 to +1.32; B(E_pre) +0.58 to +0.84, intervals above 0; same-layer B(E_twin) -0.48 to -0.54).
  MOMENT and Chronos layer 11 are unchanged. This does not change any preregistered verdict, nor the B6b final-layer reading.
  `scripts/b/b45_stats.py b5`: the positive-control input was fixed to the Stage 1 linear rows (Hydra, Catch22, planted);
  no number of the encoder rows depends on it. MOMENT layer-11 embeddings first hit CUDA OOM on a shared GPU and were
  rerun with the same settings (`scripts/b/qM.sh`).

## X12. B4: alternative twin controls (2026-11-19)

- **B4a permuted twin** `<fam>__perm<s>`: the pretrained model; every parameter tensor (named_parameters order) has its
  entries shuffled by one `torch.randperm` from a Generator seeded with s. Buffers unchanged.
- **B4b rescaled twin** `<fam>__rescale<s>`: the default twin<s> (package init under seed s); every parameter tensor is
  standardised and given the mean and std of the matching pretrained tensor. A twin tensor that is constant (e.g.
  LayerNorm init) or has one entry is replaced by seeded standard normals first. Buffers of the twin unchanged.
- Seeds 0, 7, 42, 123, 2026; the five primary encoders; UCR (96), n = 5; worker `scripts/b/variant_worker.py`, existing
  wrappers for input rule and pooling. Mantis-8M and MantisPlus share default twins (as H4b); their perm/rescale differ.
- Stats `scripts/b/b45_stats.py b4`: acc(E), B(E), G_cond for default / perm / rescale side by side; Holm over 5 within
  each control; both verdict columns.
- **B4 outcome.** No verdict changes across controls (`reports/b4.md`). One block (ElectricDevices chronos__rescale7)
  was re-embedded after the disk-full event (X15); embeddings that hit CUDA OOM on a shared GPU were re-queued
  (`scripts/b/q7b.sh`, `qM.sh`, `qR.sh`), same settings.

## X14. B1: nonlinear probes keeping R at full strength (fixed before any B1 score was read beyond smoke tests)

- Smoke tests on GunPoint and CBF were run to check the code; their files were deleted and recomputed.
- **B1a kernel** (`scripts/b/b1_probes.py`): K = w K_R(linear, prepared R) + (1 - w) K_X(RBF of the prepared block),
  bandwidth s = m x {0.5, 1, 2}, m = median pairwise distance among up to 1,000 cap rows (rng 0). (w, alpha, s) by
  closed-form LOO on W_GRID_FINE x ALPHA_GRID x 3; ties larger w, alpha, s. Arms R (= Stage 1 R), alone (RBF), fused.
- **B1c MLP**: input = 64 PCs of the block (`probe_nonlinear.reduce_std`, fitted on cap rows); one hidden layer of 256
  ReLU, softmax CE, full-batch AdamW lr 1e-2, weight decay 1e-2, 300 steps, init seed 0. MLP LOO class probabilities by
  refitting without each support row (all fits batched; independent parameters). Combined with the R ridge probe's
  closed-form LOO class scores: s = w S_R + (1 - w) P_MLP, w on W_GRID_FINE by LOO squared error to one-hot; ties larger w.
  The 64-PC input (not the full block) was fixed so that LOO refits are tractable.
- **B1b stacked (TabPFN-3.5): not run because of compute (~270 GPU-hours); no substitute. Dropped for good.** One fit + predict took ~20 s on a shared 2080 Ti
  (also with classifier reuse); UCR alone needs ~50,000 fits (96 datasets x 51 blocks + R x 10 draws), ~270 GPU-hours,
  plus the wearables.
- Blocks: 5 primary + 3 new encoders (pre + 5 twins), Hydra, planted g0 and g1. UCR (96) and the 4 wearables, n = 5.
- Validity (per probe): |acc(R alone) - acc(R, linear)| <= 0.5; Hydra and planted g1 detected (sign-flip p < .05, positive
  mean, BCa lower bound > 0). A probe failing a check is marked not interpretable. Stats `scripts/b/b1_stats.py`.
- **B1 outcome.** Both probes fail the planted gamma = 1 check on UCR (kernel B -0.32, MLP -0.24); the MLP also fails
  Hydra (-0.57). On the wearables only kernel/wisdm passes. All B1 gains are reported, not interpreted (`reports/b1.md`).
- **B1 run notes.** Stragglers (ShapesAll, NonInvasiveFetalECGThorax1/2, wisdm f4, ...) were split by block across
  processes; `b1_probes.py` skips a block whose CSV another process wrote. `b1_stats.py` reads `<block>.<probe>.preds.npz`
  (Track B loader patched). No setting changed.

## X15. B2: the four original wearables (uci_har, mhealth, harth, wisdm)

- Units registered at runtime by `scripts/b/b2_patch.py` (no edit of src/): `<ds>_win` (B2a) and `<ds>_raw` (B2b).
- **B2a**: window splits written by the unchanged `data_new.make_window_splits` (data/splits/<ds>_win.json). Blocks R
  (MiniRocket fitted on each window unit's cap rows, `scripts/b/b2_win_R.py`) and the three Mantis families (row slices
  of <ds>__all). Stats as A2b (`scripts/b/b2_stats.py a`): subject side = Stage 1 results.
- **B2b**: same subject split (data/splits/<ds>_raw.json = copy), raw cached windows without per-window z-normalisation
  written as data/emb/<ds>_raw__*/series.npy; every block reads them; encoders keep their internal scaling.
- **MultiROCKET for B2b**: not cached. `<ds>_raw` is added to `units.LAZY_DATASETS` at runtime, so `pipeline._load`
  computes MultiRocket (and QUANT) in the probe run from the unit's raw series with `reference.multirocket` / `reference.quant`
  (same function and settings as `02_embed.py --what cpu`, fitted on cap rows), as A3 (X9). The deleted
  data/emb/*/multirocket.npy of other units were not regenerated: no other probe of this program needs MR-Hydra.
- **B2b R, Hydra, Catch22** for `<ds>_raw__f<k>` cached by `scripts/b/b2_exec.py scripts/02_embed.py --what cpu` (same
  functions and settings as Stage 1, fitted on cap rows of the raw series). Blocks also include planted g0/g1 and Chronos-T5.
- **B2b control result.** Planted gamma = 1 detected only on wisdm (B = 0 on mhealth and harth, negative on uci_har); B2b
  gains on uci_har, mhealth and harth are reported, not interpreted (`reports/b2.md`).
- **Disk-full event (2026-11-19, external).** /mnt5 reached 0 bytes free for some minutes. Partial `.tmp` files and
  four truncated `.preds.npz` (with their CSVs) were deleted and recomputed; jobs were restarted (skip-existing). One B4
  block (ElectricDevices chronos__rescale7) was lost and re-embedded. B2a window caches (`data/emb/<ds>_win__*/*.npy`)
  were deleted earlier to free disk; they are regenerable. No number changed.

## X16. B6: MiniRocket seeds, net-effect test, T12

- **B6a**: MiniRocket(random_state = s), s = 0..4, computed in the probe run (`scripts/b/run_linear.py`, block Rrs<s>,
  not cached); alone and fused with R (state 0). Stats `scripts/b/b6a_stats.py`; Holm over s = 1..4.
- **B6b**: existing results only (`scripts/b/b6b_signflip_equiv.py`): two-sided sign-flip of mean B(E_pre), Holm over 5;
  TOST at +/-1 (one-sided sign-flips of d + 1 and 1 - d), Holm over 5; BCa 90% interval as second column.
- **B6c**: T12 = ../decomp RK-JEPA seed-0 encoder (`results/models/<unit>__p4_seed0.pt`, read-only; bytecode not written).
  decomp's input rule (`features.full_normalise`) on the audit unit's raw series; twins = `Encoder(c_in)` under
  torch.manual_seed(s). A unit is used only if its raw F/E series and labels are identical in both repos: mhealth (all
  folds) and harth f0, f2, f3 differ and are skipped (results/b6/b6c_units.csv); Track B reported only for datasets with
  every fold (uci_har, wisdm). Outside the primary family: uncorrected p.
- **B6c coverage and control failure.** T12 is evaluated on 51 of 96 UCR datasets (those identical in both repos) and on
  uci_har and wisdm only. On that 51-dataset subset the planted gamma = 1 control was not detected (B = -0.36; Hydra
  B = +1.61). By the X14 validity rule, the Track A T12 gains are reported but not interpreted (`reports/b6.md`).
- **Bootstrap size.** Q-S1 and all A3 intervals use 2,000 cluster resamples (seed 0). The A3 section
  does not state a number; 2,000 is the parent preregistration's Track B value (section 7.2) and the A2
  value. Holm-adjusted p of the three significant Q-S1 tests is 0.005 (raw p at its floor, 1/2,001 x 2).
- **Q-S1 is unaffected by the missing "all" budget**: it uses n = 5 only, complete for all 59 blocks x
  10 units (PTB-XL f0-f4, Sleep-EDF f0-f4).
- **R512 probe** ran as a CPU job (14_x3 Grams on CPU); Sleep-EDF f0 and f3 were run in two extra
  processes to finish sooner (same code, identical deterministic output). `23_a3_stats.py r512`
  rewrites only `r512_baseline.csv` after the R512 probe finished.
- **Q-S1 outcome outside the fixed reading.** Three of the five tests are significant with B(E_pre)
  < 0. The fixed reading has no branch for significant negative B; read literally ("no test
  significant" fails), it is "undecided". Reported as such, with the sign stated.
- **Note 2026-11-21 (B6c UCI HAR, G_cond interval).** The percentile 95% upper bound of G_cond for T12 on
  UCI HAR is 6.31 (6.3148 in `results/b6/b6c_trackB.csv`). `reports/b6.md` printed 6.32; corrected there
  with a dated note. Interval: +4.52 [2.64, 6.31] (BCa [2.45, 6.08]).

## Note 2026-11-21: two incidents not recorded before

- **A3 driver deadlock, 2026-11-19.** `scripts/a3/driver.sh` waits with `pgrep -f` loops until the
  embedding processes end. One loop matched a stale shell (PID 1543252) whose command line contained the
  pattern, so the driver waited with no embedding running. The user killed that shell; the driver then
  continued to its last step, PTB-XL at budget "all" (X9).
- **API rate-limit pauses, 19-20 Nov.** The agents paused for about 5 hours at a time when the API rate limit
  was reached. GPU jobs already launched kept running during these pauses.
- **No committed output was regenerated because of either incident.** `scripts/02_audit.py` skips any block
  whose output CSV exists (line 148), so a resumed driver only computes missing blocks. The `FileNotFoundError`
  lines in `results/logs/a3/driver_{5,6,7}.log` are first-pass attempts on encoder blocks not yet embedded;
  those blocks were computed once, in the second pass. The only reruns on record are the ones already logged:
  the Capture-24 R block (X7, "Launch fix") and the PTB-XL "all" CPU fallback (X9). The pauses themselves are not
  visible in the logs (not recorded there), so their timing is from the user's account.

## X18. Paper requests 2026-11-21 (exploratory), fixed before any new score

Source: `reports/steering_2026-11-21_requests.md` (verbatim, commit 1fed7b6b). Everything here is exploratory; no
preregistered quantity, verdict or file changes. This entry is committed before any R3 score is computed.

**Requests.**
- F1-F4: checks and notes from committed files (no compute; F3 is a download of a public file).
- R1: one per-dataset table, `results/paper/per_dataset_all.csv` + `results/paper/README.md`, assembled from
  committed per-unit probe CSVs (`results/audit/`, `results/b5/`) and committed summaries. No new score.
- R2: the UCR rule "add E_pre iff its leave-one-out accuracy gain on the support set is > 0"
  (`scripts/05_exploratory.py` e3, `reports/exploratory.md` E3) on MONSTER, UEA, the seven wearables and A3.
  Condition: only if the per-draw LOO accuracy estimates are stored.
- R3: B5's Mantis setting on MONSTER (22, fold 0) and UEA (20, fold 0).

**R2 status (checked before anything else).** The rule's input is `loo_acc` from `05_exploratory.py e3`
(closed-form LOO class accuracy of the fused kernel at the stored w and alpha). It is stored only in
`results/exploratory/e3/` for the 96 UCR datasets and UCI HAR, MHEALTH, HARTH (11 units). The probe CSVs store only
`loo` = the LOO squared error used to pick (w, alpha), a different quantity. Not stored: MONSTER, UEA, WISDM,
Capture-24, HHAR, PAMAP2, PTB-XL, Sleep-EDF, and all B5 `@L` blocks. Per the request, R2 is **not recomputed**.
Recompute cost (estimate, not run): e3 is CPU (Grams of support rows only), minutes per unit where caches exist
(UEA, A2 wearables, WISDM, B5 caches on disk); MONSTER, PTB-XL and Sleep-EDF caches were deleted, so R and the
five primary pre blocks would have to be re-embedded first: about 0.5 CPU-h for MONSTER R (sum of R sidecar seconds)
plus about 1/6 of the A4 embedding time for pre blocks only (MOMENT 63,083 s / 6, Chronos-T5 145,391 s / 6, Mantis x3
about 5,586 s / 6; `results/a4/embedding_time.csv`), i.e. about 9 GPU-h for MONSTER; A3 similar order (not timed here).

**R3 settings (exactly B5 / X13; no new choice).**
- Blocks `mantis__L2pre`, `mantis_plus__L1pre`, `mantis_v2__L2pre` and twins `<fam>__L<k>twin<s>`, s in
  {0, 7, 42, 123, 2026}; `return_transf_layer=k`, `output_token='combined'`; `scripts/b/embed_variants.py` ->
  `scripts/b/variant_worker.py` (unchanged).
- Probe: `scripts/b/run_linear.py` (Stage 1 pipeline, linear probe, learned w, preregistered grids, draws 0-9),
  `--item r3`; MONSTER `--budgets 5 20` (as A4: n = 20 exists on 17 datasets), UEA `--budgets 5`. Same caps, fold 0,
  units and support draws as A4 and Track U (same `get_unit`).
- R for MONSTER: the cached R blocks were deleted by the A4 driver; R is recomputed with the same function and
  settings (`audit.blocks.minirocket.minirocket(Xz, u.cap)`, as `02_embed.py do_cpu`). Check before use: the new R
  probe rows must equal A4's `R~5-20.csv` accuracies; any difference is reported and stops R3.
- Controls reused from A4 (`results/a4/controls.csv`, `validity.csv`) and Track U (`results/uea/validity.csv`).
- Stats: the A4 / Track U functions (`scripts/24_a4_stats.py`, `scripts/17_uea_stats.py`, `03_stats.quantities`),
  Holm over the three Mantis encoders within each benchmark. MOMENT and Chronos-T5 middle blocks are not run.
- Disk: per dataset, L blocks deleted after its probes (as the A4 driver); about 70 GB in total if kept.

**R3 cost estimate.** GPU embedding: A4 Mantis x3 (pre + 5 twins, last layer) took 5,586 s = 1.55 GPU-h on MONSTER
(`results/a4/embedding_time.csv`); UEA Mantis took 0.12 GPU-h (sidecar seconds). An intermediate layer runs the same
or fewer blocks, so <= 1.7 GPU-h. Probes: A4 Mantis probes 0.59 h, Track U 0.20 h (sum of `sec`); MONSTER R 0.46 CPU-h.
Total about 3 GPU-h; with a factor 3 margin, under 10 GPU-h. **Stopping rule: above 24 GPU-h in total, do not start.**
The estimate is below it, so R3 runs.

**F2 (MantisV2 B(E_twin), MONSTER).** `results/a4/per_encoder.csv` B_twin = -0.424551 is the equal-weight mean over
the 22 datasets, identical to the per-dataset mean of `results/a4/per_dataset.csv` (-0.42455). Correct value -0.42;
the "-0.43" in `reports/a4.md` and `reports/steering_final_2026-11-20.md` is a rounding error. No number changes.

**F3 (WISDM2 subjects).** `WISDM2_subject_id.csv` downloaded from the public MONSTER HF dataset
(sha256 928d419a...807e0b3, 149,034 rows, 224 IDs, range 194-1802). Four IDs (1603, 1638, 1647, 1649; 19,074 series)
lie in 1600-1650. A numeric match does not show the same person (WISDM2 is Actitracker field data; Track B is the
2019 lab set). Reported, not acted on.

**F4. Addendum reason for excluding MONSTER's WISDM is inaccurate.** `PREREG-ADDENDUM-2.md` (A4, Excluded) says
"WISDM: already in Track B". MONSTER's WISDM is WISDM v1.1 (36 subjects, lab, 20 Hz, 6 classes;
`data/new/monster/WISDM/README.md`); Track B WISDM is the 2019 smartphone/smartwatch set (UCI ID 507, subjects
1600-1650; `reports/steering_answers_2026-11-21.md`). So the stated reason is not accurate for the data. The exclusion
itself stands; A4 and M1 are unchanged.

### X18 addendum 2026-11-22: requests P1-P3 (`reports/steering_2026-11-21b_requests.md`, commit b05eb821)

- **P1 (done before this addendum; no new score):** M1 statistics on the 21 MONSTER datasets without WISDM2, from the
  stored per-dataset values, with the A4 functions (`scripts/paper/p1_monster_wo_wisdm2.py`); positive control
  recomputed by `03_stats.validity` on the same 21 datasets.
- **P2 (done before this addendum; no new score):** `scripts/paper/fig_map.py` -> `results/paper/fig_map*.pdf`,
  Spearman with 10,000 bootstrap resamples (seed 0). Motion markers by the rule as written (domain HAR / Motion /
  motion); nothing reclassified.
- **P3 = R2, approved within 24 GPU-h.** Method exactly `scripts/05_exploratory.py e3` (`loo_accuracy`, support draws
  `draw_support(yF, classes, 5, draw)`, draws 0-9, fused kernel `w K_R + (1 - w) K_E` at the stored w and alpha of each
  draw) and the summary of `06_exploratory_summary.e3` (rule: add iff LOO accuracy gain > 0; correct call: add iff
  B_test > 0; Spearman over units with 2,000 resamples seed 0; rule - always / - never with 10,000 resamples seed 0).
  Units: UEA (20) and MONSTER (22) fold 0, accuracy; WISDM, Capture-24, HHAR, PAMAP2 all folds, per-fold macro-F1 as the
  UCR e3 Track B units; UCI HAR, MHEALTH, HARTH primary rows reuse the stored `results/exploratory/e3/`. Blocks: the five
  primary `<fam>__pre`, and `<fam>__L<k>pre` where @L exists (UCR and original wearables: `results/b5/`; MONSTER and UEA:
  `results/r3/`). A3 skipped. Built-in check: the recomputed LOO squared error must equal the stored `loo` (as e3's
  `max_rel_loo_sq_mismatch`); a mismatch above 1e-6 relative is reported.
- **Re-embedding for P3 (MONSTER only; caches deleted by the A4 driver and by R3):** R (same function as before; R3 showed
  exact reproduction) and **pre blocks only** (no twins): Mantis x3 (`mantis.load` + `mantis.embed`), MOMENT and
  Chronos-T5 (`02_embed.py --variants pre`), and the three @L pre blocks (`embed_variants.py`, variant `L<k>pre`). UEA:
  the three @L pre blocks (deleted after R3). Per MONSTER group the new caches are deleted after its e3 run.
- **P3 cost estimate:** A4 embedding time / 6 (pre only, `results/a4/embedding_time.csv`): MOMENT 10,514 s, Chronos-T5
  24,232 s, Mantis x3 931 s, @L x3 about 300 s: about **10.0 GPU-h** for MONSTER; UEA @L pre about 0.03 GPU-h. CPU: MONSTER
  R about 0.5 h; e3 a few minutes per unit. **Total about 10 GPU-h, below the 24 GPU-h cap.** Stop rule: the driver sums
  the GPU seconds of the blocks it embeds and starts no new block once the running total plus the next block's A4-based
  estimate would exceed 24 GPU-h; it then stops and reports.

## X19. Final runs R-A, R-B, R-C (2026-11-22), fixed before any new score

Source: `reports/steering_2026-11-22_final_runs.md` (commit 3c33b444). Everything exploratory; no preregistered file,
number or verdict changes; nothing is tuned on audit scores.

**EigenWorms check (no compute on GPU; CPU only).** The 3.0% LOO mismatch of UEA EigenWorms MOMENT (P3) comes from the
width rule: MOMENT is 6,144 wide, so `pipeline.raw_block` applies `prepare.pca_reduce` to min(1024, 128 - 1) = 127
components with the randomized solver (127 < 259 // 2). The last 4 components have no variance on the 128 fit rows;
`BlockPrep` standardises them to unit variance, so their values (up to about 1e5) are amplified numerical noise that
depends on the BLAS thread count. Rebuilt with 1, 4, 8, 16 threads: columns 1-123 agree within 3.4e-5, columns 124-127
differ by up to 9.6e4, the Gram changes by 92-105% (relative). Draws with w = 1.0 match to 1e-14; draws with w = 0.9
(MOMENT in the kernel) mismatch. Cache (2026-11-17 04:39) predates the probe (16:03) and was not rewritten; prepare.py
unchanged since the probe commit 53962da; eigh is CPU float64 at 128 rows. The committed EigenWorms MOMENT numbers are
therefore not reproducible across thread counts; nothing is changed (UEA already reports a sensitivity analysis
without EigenWorms).

**R-A (done before this entry; no new score):** `scripts/paper/ra_tables.py` -> `results/paper/ra_*.csv`, commit 676d8818.

**R-B. MONSTER, budget "all".** `scripts/paper/rb_monster_all.py`.
- A4 units, caps (fit <= 5,000, eval <= 10,000) and fold 0; budget "all" = every probe-labelled fit row, one draw
  (draw 0), as A9; Stage 1 linear probe (`UnitProbe`, learned w, preregistered grids), no `support_pool` (it excludes
  "all"). Eigh on GPU for 1,500 < n <= 12,000 rows, CPU LAPACK otherwise (`probe_linear._eigh`, as A4).
- Blocks: R, Hydra, MR-Hydra (CPU blocks recomputed with the `02_embed do_cpu` functions, fitted on the cap rows; R3 showed
  exact reproduction of R), E_pre of MOMENT, Mantis-8M, Mantis+, MantisV2, Chronos-T5 (pre only, as P3) and the three
  @L settings of X13 (`embed_variants.py`, `L<k>pre`). No twins, no new encoders. Caches deleted per group.
- Report: A4-style per-encoder means (percentile 10,000 seed 0, BCa 10,000 seed 20261111), B(R | E_pre), median,
  datasets with B > 0, mean without the largest and without WISDM2, two-sided sign-flip (100,000, seed 0) with Holm over
  5 (and over 3 for @L), the +/-1 TOST of B6b, B(Hydra) as positive control.
- **Cost estimate:** embedding = the P3 measurement for the same pre blocks, 7.24 GPU-h (`results/logs/p3/gpu_seconds.txt`);
  probes at "all": about 40 s per block at 5,000 fit rows (scaled from PTB-XL `mantis__pre~all.csv`, 163 s for 3 arms at
  10,000 rows), 11 blocks x 22 datasets, about 2.7 GPU-h. **Total about 10 GPU-h** (CPU: Hydra about 7.9 CPU-h and
  MultiRocket about 1.4 CPU-h from the A4 sidecars). Below the 30 GPU-h stop rule, so R-B runs. Running GPU seconds are
  summed (`results/logs/rb/gpu_seconds.txt`); no new GPU step starts above 30 GPU-h.

**R-C. Bounded fine-tuning of Mantis-8M and MantisV2.** `scripts/paper/rc_finetune.py`.
- Recipe, mantis-tsfm 1.1.0 README (verbatim):
  > "If you want to fine-tune the model on your supervised dataset, you can use the `fit` method of `MantisTrainer`:"
  > `model = MantisTrainer(device='cuda', network=network)` / `model.fit(X, y) # y is a vector with class labels` /
  > `y_pred = model.predict(X)`
  > "Since version 1.1.0, by default, the prediction head for fine-tuning is a batch normalization step + linear layer"
  Defaults of `MantisTrainer.fit` (trainer.py): `fine_tuning_type='full'`, `num_epochs=500`, `batch_size=256`,
  `base_learning_rate=2e-4`, AdamW (betas 0.9/0.999, weight decay 0.05), `learning_rate_adjusting=True`. All kept;
  full fine-tuning. No validation split, no tuning.
- Network: the frozen checkpoint as in Stage 1 (`audit.blocks.mantis.load`, last layer, CLS token); input z-normalised,
  interpolated to 512. Trained on the support set only: `draw_support(yF, classes, n, d)`, n = 5 draws 0-9 and "all"
  draw 0. Seed `set_determinism(d)` per draw (one fine-tuning seed per draw).
- Per draw: acc(FT) from `trainer.predict`; E_ft = `mantis.embed` of the fine-tuned network (last layer, CLS), prepared as
  a Track A block (impute, `BlockPrep` on the cap rows) and probed with the Stage 1 `UnitProbe` for that (n, draw) only:
  alone and fused (learned w, same grids); B(E_ft) = acc(R ⊕ E_ft) − acc(R). B(E_pre) = the stored frozen value.
- Report per encoder and budget: mean with percentile and BCa intervals of acc(FT) − acc(R), B(E_ft), B(E_ft) − B(E_pre);
  sign-flip with Holm over the two encoders; win/tie/loss against R (tie |diff| < 0.005 points); per-dataset CSV.
- **Limitation:** no twins, so no G_cond for the fine-tuned encoder.
- **Pilot timing** (fine-tuning only, no evaluation; `results/rc/pilot_timing.csv`, the 4 pilot units): UCR n = 5:
  19-27 s per fit; UCR "all": TwoPatterns (1,000 rows) 147-159 s, SwedishLeaf (500) 74-80 s, Yoga (300) 60-61 s;
  uci_har "all" (7,352 x 6 ch) 6,223-6,760 s (not in R-C).
- **Cost estimate:** n = 5: 96 x 10 x 2 x about 30 s (fit + embedding + probe) = 16 GPU-h; "all": about 0.14 s per training
  series plus 20 s, 54,136 UCR training series, x 2 encoders = about 5.3 GPU-h, plus probes about 1 GPU-h. **Total about
  22-24 GPU-h, below the 30 GPU-h cap; no cut applied before the start.** Stop rule: the running GPU seconds
  (`results/logs/rc/gpu_seconds.jsonl`) are checked before every draw; above 30 GPU-h the run stops, and the cuts of
  the request are applied in order (drop "all", drop MantisV2, n = 5 draws 0-4), each reported.

**X19 note, 2026-11-23 (steering decisions on the final-runs questions).**
- R-C: the incomplete cells are not completed; coverage is reported as it stands (Mantis-8M n = 5 complete, "all"
  91/96; MantisV2 n = 5 89/96 with all 10 draws, "all" 95/96). R-C is reported with the weight-selection caveat: the
  fine-tuned encoder was trained on the same support labels that leave-one-out uses to choose w, so w on R is about
  0.01 and B(E_ft) is not a clean "adds to R" measure. Only acc(FT) − acc(R) counts as a result.
- R-C status (added 2026-12-02): Exploratory; not reported in the paper; the question is covered by follow-up work
  (Cohen and Giryes, in preparation).
- P2 figure: the four non-human datasets in the published HAR/Motion categories (Worms, WormsTwoClass, EigenWorms,
  ArticularyWordRecognition) stay filled. Legend reworded to "published category HAR or Motion, or wearable dataset".
  `scripts/paper/fig_map.py` now keeps only budget = 5 rows (R-B added budget "all" rows to per_dataset_all.csv).
  `results/paper/fig_map_spearman.csv` is byte-identical after regeneration; only the legend text changed.

## X20. Last round before C5 (2026-11-23b): I1, I2, I3, fixed before any new score

Source: `reports/steering_2026-11-23b_requests.md` (verbatim, commit e1c01096). Everything exploratory; no preregistered
file, number or verdict changes; nothing is tuned on audit scores.

**I1 (read-only, CPU, 1 thread, no probe, no score).** `scripts/paper/i1_pca_scan.py` -> `results/paper/i1_pca_scan.csv`.
For every cached unit and encoder block (pre, twins, @L where cached; primary and new encoders) that goes through
`prepare.pca_reduce` (`pipeline.raw_block`: tracks B/U/M with width > 4096 -> 1,024 PCs; SE3 on UCR: 64 PCs of the
five primary families), the PCA is recomputed with the same function and `random_state` on 1 BLAS thread and the
fit-set (`u.cap`) column variances before `BlockPrep` are counted: components with variance < 1e-10 x the largest, and
how many of them have std >= `COL_STD_FLOOR` (1e-8), i.e. survive the constant-column drop. MONSTER and A3 (PTB-XL,
Sleep-EDF) raw blocks were deleted; they are reported as not scanned and not re-embedded.

**I2 (read-only).** Each of the 29 values checked against the committed files; result in the report.

**I3. MR-Hydra as R on MONSTER and the A2 wearables.** `scripts/paper/i3_mrhydra.py` -> `results/i3/`.
- Settings exactly SE1 = `05_exploratory.e1`: baseline arm = `prepared_block(u, "mr_hydra")` (MultiRocket ++ Hydra,
  `UnitProbe` R slot), fused arm of each encoder block with learned w and the preregistered grids; alone arms are the
  stored rows (A4 `results/audit/<ds>__f0/*~5-20.csv`, R-B `results/rb/`, A2 `results/audit/<wearable>__f<k>/`), as SE1
  takes them from Stage 1. A4 units, caps, fold 0, `support_pool` at n = 5 (as A4); "all" = draw 0 without
  `support_pool` (as R-B). MultiRocket and Hydra recomputed with the `02_embed do_cpu` functions on the cap rows;
  encoders re-embedded with `02_embed.py` (unchanged). Check: the new MR-Hydra-alone rows must equal A4's / A2's
  `mr_hydra` alone accuracies; a difference is reported.
- Stats: SE1 frame construction of `07_stage2.se_frames` + the A4 functions (`24_a4_stats.primary_set`, `report_row`:
  sign-flip 100,000 seed 0, percentile 10,000 seed 0, BCa 10,000 seed 20261111, Holm over the encoders run, A17.2
  column); R-B summaries for "all"; W1 functions of `20_a2_stats.py` (one-sided bootstrap over folds, Holm over 9).
- One job per GPU at a time under the exclusive lock (`a4/driver.acquire`), never alongside other GPU work.

**Cost estimate (real GPU time: per-block embedding seconds from the A4 sidecars, one process per GPU).**
- Embedding, MONSTER, pre + 5 twins (`results/a4/embedding_time.csv`): Mantis x3 5,586 s (1.6 h), MOMENT 63,083 s
  (17.5 h), Chronos-T5 145,391 s (40.4 h). P3 measured the pre blocks at 0.73 x the A4/6 figure (7.24 h,
  `results/logs/p3/gpu_seconds.txt`), so 43-60 GPU-h for all five encoders with twins.
- Chronos-T5 pre only: 24,232 s (6.7 h; about 4.9 h on the P3 ratio).
- Probes: A4 n = 5 linear probes 0.2 h (sum of `sec`); R-B "all" about 0.27 h per pre block, 5 blocks 1.4 h; wearables
  n = 5, 12 units x 18 blocks, under 0.5 h; plus load/prep overhead, about 2 h in total.
- Full request: about 45-62 GPU-h. **Above the 30 GPU-h cap.**

**Cut, by the request's order (MONSTER n = 5 first, then the A2 wearables, then MONSTER "all").** MONSTER n = 5 alone
exceeds the cap because of the Chronos-T5 twins (about 29-34 GPU-h on their own). A partial Chronos-T5 twin run cannot
give the 22-dataset G_cond and verdict, so the Chronos-T5 twins are cut as a whole. Run:
1. MONSTER n = 5: Mantis-8M, Mantis+, MantisV2, MOMENT (pre + 5 twins; G_cond, B(E_pre), B(E_twin), verdicts, A17.2)
   and Chronos-T5 pre (B(E_pre) only; no G_cond, no verdict). Holm over the four encoders with twins.
2. A2 wearables, n = 5, Mantis x3 pre + twins, Holm over 9.
3. MONSTER "all", E_pre only, five encoders (probed on the same pre caches, so no extra embedding).
Estimate of what runs: 19.1 h (Mantis + MOMENT) + 6.7 h (Chronos pre) + about 2 h probes = **about 28 GPU-h** on the A4
basis (about 21 h on the P3 ratio). Mantis @L blocks: not run (optional; no room under the cap on the A4 basis).
**Stop rule:** GPU step seconds summed over the three GPUs (`results/logs/i3/gpu_seconds_<gpu>.txt`); no new GPU step
starts once the total exceeds 30 GPU-h; what is then missing is reported.

## X21. Reviewer round K (2026-11-24c): K0-K3, fixed before any new score

Source: `reports/steering_2026-11-24c_requests.md` (verbatim, commit fa037ba2). Everything exploratory. No
preregistered file, number or verdict changes. Nothing is tuned on audit scores. K0 and K1 are read-only and were
committed first (04d567f8); they contain no new score.

**GPUs.** Only GPUs 5, 6 and 7 are used, addressed by UUID (GPU-21b34dcc-..., GPU-7d513fa3-..., GPU-3e8744fb-...). The
"Unknown Error" GPU at bus 0000:61:00.0 is index 3. It is not one of ours, so none is excluded. At the start all three
of ours were idle (1 MiB used). Rules: lock files `results/logs/gpu_locks/<uuid>.lock`, one job per GPU at a time,
GPU seconds logged to `results/logs/k3/gpu_seconds_<gpu>.txt`.

**K2 (oracle w, UCR, n = 5, R = MiniRocket, 5 primary encoders).**
- Not read-only. UCR Track A runs keep no stored predictions (`keep_pred` only on Track B; no `*.preds.npz` under
  `results/audit/<UCR>__f0/`). The CSV rows hold only the accuracy at the chosen w.
- Refits run on the CPU from the cached blocks (`data/emb/<ds>__f0/`, no embedding). Script
  `scripts/paper/k2_oracle_w.py`:
  - `UnitProbe(u, prepared_block(u, "R"), device=None, budgets=(5,), support_pool=True)`. X9 states that
    `support_pool` gives identical predictions.
  - For each block (pre + 5 twins), each draw and each w in `PL.W_GRID` = (0, .1, .25, .5, .75, .9, 1):
    `run(G, arms=("fused",), fixed_w=w)`. Alpha is chosen by LOO at that w, as in SE2.
  - The R arm is recomputed and checked against `results/audit/<ds>__f0/R.csv`.
- Quantities:
  - (a) per draw, max_w acc(R⊕E_pre, w) − acc(R), averaged over draws and then over datasets. This is an upper bound,
    because w is chosen on test labels.
  - (b) the same for each twin, averaged over the 5 twins. Oracle G_cond = (a) − (b).
  - (c) per encoder, the single grid w that maximises the mean test accuracy over the 96 datasets, with B(E_pre) at
    that w (also chosen on test, so also optimistic).
- Cost [derived here]:
  - E1 probed 2,850 blocks in 0.22 h on GPU with the full pool (`results/logs/e1_A*.log`).
  - K2 is 96 × 31 blocks × 7 w on 1-thread CPU with the support pool, estimated at 1-3 CPU-h.
- **Cap: 6 CPU-h**, measured as summed process CPU time. No new dataset starts after the cap is reached. Missing
  datasets are reported.

**K3.1 (MONSTER, n = 5, R = MR-Hydra, Chronos-T5-large twins).** Cost from the real logs:
- I3 Chronos-T5 *pre* embedding across 19 MONSTER series sets took 20,060 s = 5.57 GPU-h [derived here, from the
  "embed <ds> chronos" step durations in `results/logs/i3/gpu_worker_{5,6,7}.log`]. The 5 twins therefore cost
  about 27.9 GPU-h.
- On the A4 basis (`results/a4/embedding_time.csv`: 145,391 − 24,232 s for pre), the twins cost 33.7 GPU-h.
- Probes add about 0.5 GPU-h. The I3 total was 33.3 GPU-h (`results/logs/i3/gpu_seconds_*.txt`: 43,547 + 26,837 +
  49,534 s).
- **K3.1 needs about 28-34 GPU-h, above the 15 GPU-h stop rule.** G_cond, the verdict and Holm over 5 need all 22
  datasets × 5 twins, so a partial run cannot produce them. Following the X20 precedent, K3.1 is **not run**. No
  smaller design is substituted: fewer twins or fewer datasets would be a different analysis.

**K3.2 (UCR, n = 5, R = MR-Hydra, Mantis @L blocks + @L twins).**
- Settings are exactly SE1 = `05_exploratory.e1_unit`: R arm `prepared_block(u, "mr_hydra")`, fused arm with
  learned w on the preregistered grid, `budgets=(5,)`, `device="cuda"`. The blocks are `mantis__L2*`,
  `mantis_plus__L1*` and `mantis_v2__L2*` (pre + twins 0, 7, 42, 123, 2026).
- Output goes to `results/k3/ucr_mrh_atl/<unit>/`. Script `scripts/paper/k3_ucr_mrh_atl.py` reuses `e1_unit`
  logic. Alone arms come from B5 (`results/b5/<ds>__f0/`), as SE1 takes alone arms from Stage 1.
- No re-embedding is needed. The B5 @L caches are on disk for all UCR units: 300/300 files per variant.
- `multirocket.npy` was deleted for UCR. It is recomputed on the CPU with the `02_embed do_cpu` functions, as in I3.
  Sidecar total: 1.85 CPU-h over 148 units.
- Check: the new MRH rows must equal `results/exploratory/e1/<ds>__f0/MRH.csv`. Any difference is reported.
- GPU cost: probes only. E1 took 0.22 GPU-h for 2,850 blocks, and K3.2 has 96 × 18 blocks + MRH. Estimate
  **< 1 GPU-h**.
- Report: the A5 list (G_cond, B(E_pre), B(E_twin), verdicts in both columns, Holm over 3), the median, and B > 0
  counts.
- The stop rule is not changed by skipping K3.1. K3.2 runs only because it fits under 15 GPU-h.

**Stop rule (K3).** GPU step seconds are summed over the GPUs. No new GPU step starts once the total exceeds
15 GPU-h. What is missing is then reported. The new MultiRocket caches are deleted afterwards.

## X22. L round (2026-11-24e): bounded exploratory analyses, fixed before any new score

Source: `reports/steering_2026-11-24e_requests.md` (verbatim). L0–L3 are read-only and are reported in
`reports/paper_l_2026-11-24.md`; no preregistered file, number or verdict changes. All L4–L8 results,
if run, are exploratory and do not enter a preregistered Holm family. No tuning on a held-out test
score.

**L1 (UCR, n = 5).** Reuse the stored Stage-1 linear rows for `planted__g0`, `g0.5`, `g1`, `g2`,
`g4`, `g8` and untouched R. Report B(pγ) and B(p0) separately against R, over the 96 UCR datasets,
with 95% percentile intervals. These scores are already present in
`results/audit/<UCR>__f0/{R.csv,planted__g*.csv}`; no CPU refit or new score is planned. Incremental
cost estimate: 0 GPU-h, 0 CPU-h.

**L4 (CPU, UCR n = 5, five primary encoders).**
- (a) From the committed K2 fixed-w rows, for each held-out dataset choose one grid w by mean
  accuracy on the other 95 datasets, separately for E_pre and for the five twins (twins summarized
  across seeds for choosing w). Apply only that selected w to the held-out dataset. Report B(E_pre),
  B(E_twin) and G_cond with intervals.
- (b) Report both w = 0.9 and w = 0.75 for each encoder and twin; label this comparison “not fixed
  in advance.” These settings are not promoted to confirmatory evidence.
- Cost estimate: 0.33 CPU-h as a conservative refit ceiling, matching K2’s measured 0.33 CPU-h
  (`results/k2/*.cpusec`; `reports/paper_k_2026-11-24.md` §K2). K2’s committed rows already contain
  the fixed-w scores, so L4 is expected to be arithmetic over those rows and may use less CPU.

**L5 (CPU, UCR 96 + MONSTER 22, n = 5, learned w).** Use MR-Hydra as R; add planted γ = 1, γ = 2,
the p0 block and QUANT. Report each B against MR-Hydra alone and the planted contrasts γ = 1 and 2
against p0. Do not substitute a MiniRocket baseline or another γ. If MR-Hydra/MultiRocket features
are absent, recompute them on CPU with the committed I3/K3 settings. Cost estimate: 2.0 CPU-h
[estimated from K3’s 1.85 CPU-h MultiRocket sidecar total over 148 units, scaled to 118 requested
units (= 1.48 CPU-h), plus up to K2’s 0.33 CPU-h refit cost; round-up reserve]. Sources:
`DEVIATIONS.md` X21 K3.2, `results/logs/k3/cpu.log`,
`results/k3/multirocket_sidecar_backup/`, `results/k2/*.cpusec`.

**L6 (GPU, HHAR, five alternative subject partitions).** Use the three Mantis encoders, their five
twins and MiniRocket as R, under A2 settings. The existing HHAR split has 9 users and three
evaluation folds of 3 users each (6 fit users per fold): `data/splits/hhar.json`. Before any score,
generate each partition by permuting sorted subject IDs 0–8 with `numpy.random.default_rng(seed)`,
then assigning successive groups of three as folds 0–2; the other six are fit users. Fixed seeds:
**20261124, 20261125, 20261126, 20261127, 20261128**. They produce five distinct partitions,
different from the original. Report all per-partition B(E_pre), B(E_twin), G_cond and their spread.
Cost estimate: 0.2 GPU-h [1.05 × 15/96 = 0.16 GPU-h scaled from K3.2’s measured 1.05 GPU-h for
96 UCR units × 18 @L blocks plus MR-Hydra, rounded up] and 0.2 CPU-h [1.85 × 15/148 = 0.19 CPU-h
scaled from K3’s MultiRocket preparation sidecar total, rounded up]. Timing cross-check: per-block
`sec` in `results/audit/hhar__f{0,1,2}/*.csv`;
K3 GPU totals: `results/logs/k3/gpu_seconds_{5,6,7}.txt`.

**L7 (GPU, n = 5).** MiniRocket uses raw, unnormalised windows; each encoder keeps its existing
preprocessing. Scope: Capture-24, HHAR, PAMAP2 and the original four wearables; three Mantis
encoders and twins, R_raw alone, R_raw ⊕ E_pre, B(E_pre), B(E_twin), and Hydra-raw positive control.
Compare with the normalised-window A2/W1 rows; do not change metric or preprocessing. Cost estimate:
0.5 GPU-h [1.05 × 29/96 = 0.32 GPU-h scaled from K3.2, plus Hydra-raw/launch reserve] and
0.5 CPU-h [K3 sidecar scale 1.85 × 29/148 = 0.36 CPU-h, plus reserve for raw inputs and Hydra-raw].
Timing inputs: A2 per-block `sec` rows in
`results/audit/<wearable>__f*/`, B5 per-block timings in `results/b5/`, and
`results/a2/embedding_time.csv`. No standalone A2/B5 `.log` files were found; the committed rows’
measured seconds are the timing source.

**L8 (GPU, MONSTER 22, n = 5).** Use the I3 MR-Hydra conditioning settings, learned w, and the three
documented Mantis layers from X13 (Mantis-8M@L2, Mantis+@L1, MantisV2@L2), each with same-layer
twins. Re-embed only these Mantis variants because the MONSTER caches are deleted; do not re-embed
other encoders. Cost estimate: 2.0 GPU-h (about 1.55 GPU-h embedding from A4 Mantis-family totals
1,838.1 + 1,884.7 + 1,863.5 s, plus about 0.24 GPU-h for probes scaled from K3.2, rounded up)
and 0.3 CPU-h [1.85 × 22/148 = 0.28 CPU-h, rounded up, for MR-Hydra preparation]. Sources:
`results/a4/embedding_time.csv`,
`results/logs/i3/gpu_seconds_{5,6,7}.txt`, `results/b5/`, `results/k3/`, and X21.

**Budget and stop rule.** Total estimate: 2.7 GPU-h (L6–L8) and 3.33 CPU-h (L4–L8), within the
20 GPU-h + 20 CPU-h caps. Priority is L0 > L1 > L2 > L3 > L4 > L5 > L6 > L7 > L8. The cap is
summed real device time. It blocks starting new steps only; a running step may overrun and any
overrun is reported. L8 starts only if its full 2.0 GPU-h and 0.3 CPU-h estimate fits the remainder.
No partial L8 or design substitution. Report anything cut after the run stage.

### X22 addendum (before any new score), 2026-11-24

This addendum does not alter X22 settings, seeds, priority, or stop rules. No new score has been run.
The original L6/L7 cost estimates used per-probe timings and the L8 CPU estimate counted only the
MultiRocket sidecar scale; the cache and preparation costs were rechecked before implementation.

**Cache status (checked on disk).** For each of Capture-24, HHAR, PAMAP2, UCI HAR, MHEALTH, HARTH,
and WISDM, all 18 dataset-level Mantis pre/twin arrays (three families × pre + five twins) exist in
`data/emb/<dataset>__all/`. These frozen embeddings are independent of the subject partition; L6
does not need re-embedding. L7 also reuses these same existing encoder caches. For L8, none of the
three requested Mantis families' six recommended-layer variant arrays exist in the MONSTER unit
caches (0/132 files); re-embedding those variants remains necessary. L5's MR-Hydra components are
present for all 96 UCR units for Hydra, but neither the 96 UCR nor 22 MONSTER units has a cached
MultiRocket array; MONSTER Hydra is also uncached.

**Revised estimates.** GPU estimates still include measured probe cost scaled from K3.2's 1.05 GPU-h
for 96 UCR units × 18 @L blocks (`results/logs/k3/gpu_seconds_{5,6,7}.txt`); L7 includes reserve for
the raw Hydra control. Existing Mantis cache presence means no additional L6/L7 encoder embedding
time is charged. L8 re-embedding uses the measured A4 Mantis-family totals (5,586.2 s =
1.55 GPU-h; `results/a4/embedding_time.csv`), plus the K3.2-scaled probe estimate. CPU estimates
replace the former over-scaled sidecar allowances with measured block timings where available:
L6's five re-fitted HHAR MiniRocket R blocks are based on `data/emb/hhar__f{0,1,2}/R.json`;
L7's raw MiniRocket/Hydra preparation is bounded using the 29 requested fold-unit R/Hydra timings
in `data/emb/<dataset>__f*/{R,hydra}.json`; L8 retains the K3 sidecar scale for MultiRocket and
adds a conservative Hydra/preparation allowance. L5 retains its 2.0 CPU-h reserve: its dominant
MultiRocket cost is scaled from the measured K3 sidecar (1.85 CPU-h) and K2 fixed-w refits are
bounded by 0.33 CPU-h. The recorded timings are proxies for the raw-window preparation costs, not
new-run measurements.

| Item | GPU-h | CPU-h |
|---|---:|---:|
| L4 | 0 | 0.33 |
| L5 | 0 | 2.00 |
| L6 | 0.20 | 0.02 |
| L7 | 0.50 | 0.25 |
| L8 | 1.80 | 0.40 |
| **Total** | **2.50** | **3.00** |

Both totals remain below the 20 GPU-h / 20 CPU-h caps. Estimates remain estimates; actual device
seconds will be logged and the original stop rule applies.

### X22 addendum (before any new score), 2026-11-24 — L5 QUANT cache

No new score has been run. A final cache check found that QUANT is cached for all 96 UCR units but
for 0/22 MONSTER units (`data/emb/<dataset>__f0/quant.npy`). The L5 runner therefore computes QUANT
on CPU for those MONSTER units, in addition to the missing MultiRocket and Hydra blocks. The measured
UCR QUANT sidecars total 92.2 s across 96 units (`data/emb/<UCR>__f0/quant.json`); because MONSTER
unit sizes vary and no MONSTER QUANT timing exists, add 0.25 CPU-h reserve rather than assuming
directly-scaled runtime. Revised L5 estimate: 2.25 CPU-h. The revised L4–L8 CPU total is 3.25 h;
GPU total remains 2.50 h. Both remain below their 20-hour caps; unchanged priority, stop rule, and
scope apply.

### X22 addendum (before any new score), 2026-11-24 — L7 unit count correction

No new score has been run. The seven L7 datasets contain 28 folds, not 29: Capture-24 5, HHAR 3,
PAMAP2 4, UCI HAR 1 (official split), MHEALTH 5, HARTH 5, and WISDM 5, as listed in
`data/splits/<dataset>.json`. The available per-fold R/Hydra timing files cover these 28 units.
The 29-unit figure in the preceding addendum was a counting error; its rounded L7 allowances (0.50
GPU-h and 0.25 CPU-h) and totals (2.50 GPU-h, 3.25 CPU-h) are unchanged and remain conservative.

## X23. N round (2026-11-25b): Hydra and QUANT under the cross-dataset weight, fixed before any new score

Source: `reports/steering_2026-11-25b_requests.md` (verbatim, commit `befd933a`), spec
`experiments/specs/N_2026-11-25b.md`. N1 is exploratory. No preregistered file, number or verdict
changes, and no Holm family is added or altered. No tuning on a held-out test score.

**N2 (read-only, no new score).** The claim "a direct test of B(E_pre) … Holm p = 0.60" is the B6b
net-effect test. Source `results/b6/b6b_signflip_equiv.csv` (script `scripts/b/b6b_signflip_equiv.py`,
report `reports/b6.md` §B6b): two-sided sign-flip of mean B(E_pre), 100,000 draws, seed 0, UCR 96
units, n = 5, R = MiniRocket, five final-layer encoders, Holm over the five encoders. The five
Holm-adjusted p are all 0.596944 (= 5 × the smallest raw p, 0.119389: the step-down adjustment is
constant at the first step). So 0.60 is the smallest Holm p, but it is a five-way tie, not a unique
minimum. This family is UCR with MiniRocket as R; it is not the UCR/MR-Hydra family.

**N1 settings.** R = MiniRocket (`prepared_block(u, "R")`). Added blocks: `hydra` and `quant` from the
committed per-unit feature caches (`data/emb/<UCR>__f0/{hydra,quant}.npy`, all 96 UCR units present).
Only the linear probe is refitted, on the K2 settings: `PL.W_GRID` = (0, 0.1, 0.25, 0.5, 0.75, 0.9,
1.0), n = 5, 10 draws, alphas by LOO, `support_pool=True`, CPU only, single-threaded BLAS. No feature
is recomputed. Weight choice is L4(a): for each held-out dataset, one grid weight chosen by mean test
accuracy over the other 95 datasets only (ties go to the smaller w), then applied to the held-out
dataset. B(X) = acc(R ⊕ X) − acc(R). Script `scripts/paper/n1_loo_hydra_quant.py` (commit
`82f58825`); per-unit rows `results/n/units/<unit>.csv`, LOO table `results/n/n1_per_dataset.csv`,
summaries `results/n/n1_summary.csv`. Intervals: 95% percentile (`metrics.mean_ci`, 10,000, seed 0)
and BCa (`metrics.bca_ci`, 10,000, seed 20261111).

**Gates passed before this entry (no score run).** `--dry-run` PASS (synthetic unit, both blocks, 7
weights). `--repro-check` (dataset ACSF1): MiniRocket arm vs `results/audit/ACSF1__f0/R.csv`
max |diff| = 0 (10 draws); fused w = 1 vs the R arm max |diff| = 0 for both Hydra and QUANT. These are
the only checks that ran the probe; they produce no reported score.

**Measured unit and cost estimate.** One full refit, timed: dataset CricketZ (`CricketZ__f0`,
n_pool = 323, n_eval = 390, 150 rows), wall **1.33 s**, CPU **1.31 s**. This unit sits at the mean of a
static work proxy (pool² · block width summed over R/Hydra/QUANT, plus pool³ for the 14 eigendecompositions)
over the 96 UCR units, so 96 × measured ≈ proxy-scaled. Estimates [derived here]: 96 × 1.31 s = 126 s
= 0.035 CPU-h; proxy-scaled over the 96 units = 128 s = 0.036 CPU-h. **Estimate adopted for X23:
0.10 CPU-h** (round-up, about 3× the measured basis, for I/O and the heavy tail: the two
NonInvasiveFetalECGThorax units are 0.29 of total proxy each and Crop 0.15). Wall time is expected to
be close to CPU time because the run is sequential.

**Budget and stop rule.** Cap: **6 CPU-h** summed process CPU time, tracked in
`results/n/units/*.cpusec`. The cap blocks new steps only: no new unit starts once the tracked total
exceeds 6 CPU-h; a unit in flight may finish and any overrun is reported. 0 GPU-h is requested. No
partial design substitution: if the cap stops the run, that is reported and the missing datasets are
not replaced.

## X24. Phase 0 budget (2026-11-25c): one measured unit per item, extrapolated, before any new score

Sources: `reports/steering_2026-11-25c_requests.md` (commit `eea1631a`), spec
`experiments/specs/phase0_2026-11-25c.md` (commit `c9ac3798`), `paper/REVISION-PLAN.md`,
`paper/PREREG-ADDENDUM-3-DRAFT.md`. No score of any Phase 0 quantity has been computed; this entry
contains time measurements and their extrapolation only. No preregistered file, number or verdict
changes. Timing runs wrote nothing under `results/`: scratch is `/tmp/opencode/phase0_timing`.

**Harness.** `scripts/paper/phase0_timing.py`, added by the commit immediately before this entry (code
only, no score). One subcommand per CPU item plus `p2-embed` / `p2-score`. `--dry-run` PASS
(synthetic unit, planted block, both probes, 8-cell depth map [5, 11, 17, 23] for 24 layers). The
harness sets no new hyperparameter; only the extrapolation counts below are chosen here.

**Extrapolation convention.** Every CPU item is measured on two real UCR units and extrapolated by the
larger of the two per-row rates times the total rows, so both the row cost and the per-unit fixed cost
are covered:
- `EOGVerticalSignal__f0`, 724 rows, 12 classes (audit-set medians: 737 rows, 3 classes [derived here]);
- `StarLightCurves__f0`, 9,236 rows, 3 classes (large row count, small class count).
Total rows over the 96 audit-set UCR datasets: **163,584** [derived here, `data/eligible.csv`
n_train + n_test]. Rates and products below are **[derived here]** from the measured seconds.

**P3 settings.** No refit. Read the 96 committed `results/k2/<unit>.csv` frames; per family (5 encoders)
and per twin family (5 seeds), mean test accuracy at each of the 7 `PL.W_GRID` weights; the L4(a)
leave-one-dataset-out choice over those means. Measured: `EOGVerticalSignal__f0` 0.168 s wall = CPU
(parse 0.010 s, 210 fixed-w means 0.158 s); `StarLightCurves__f0` 0.486 s. Largest rate 2.32e-4 s/row →
96-dataset estimate **0.011 CPU-h**.

**P4 settings.** MiniRocket, MultiRocket and MR-Hydra alone (features from the committed per-unit
caches; MR-Hydra = `multirocket ‖ hydra` with `impute_nan`), aeon's default `RidgeClassifierCV`
(sklearn `alphas = (0.1, 1.0, 10.0)`, `fit_intercept=True`), n = 5, 10 draws, evaluation on all probe E
rows. Measured: `EOGVerticalSignal__f0` 8.52 s wall / 8.48 CPU (prep 3.12, fits 3.77, predict 1.62;
widths 9,995 / 49,557 / 57,749); `StarLightCurves__f0` 78.01 / 77.53 s. Largest rate 1.171e-2 s/row →
**0.53 CPU-h**.

**P1 settings.** One cell = one (dataset, rho, gamma, block seed): `P r` from a fixed 128 x 9996
Gaussian projection (column-scaled to unit variance on the fit cap), then
`z = sqrt(rho) P r + sqrt(1-rho) (gamma M[y] + eps)` with `M`, `eps` from `audit.blocks.planted`
(seed = the cell's seed), `BlockPrep` on the fit cap, n = 5, 10 draws, both probes (fixed w from P3;
learned LOO w over `PL.W_GRID`). Counts: 96 datasets x 4 rho x **6 gamma (assumed; the gamma grid is
not yet frozen)** x 5 block seeds x 10 replicates = **115,200 cells**, plus 96 x 5 x 10 = 4,800
projection builds. Measured at rho = 0.8, gamma = 1, seed 0: `EOGVerticalSignal__f0` 0.555 CPU s total
(projection 0.377, block build 0.0046, fixed-w probe 0.037, learned-w probe 0.136);
`StarLightCurves__f0` 5.96 CPU s (5.53 / 0.111 / 0.124 / 0.193). Largest cell rate 2.445e-4 s/row and
largest projection rate 5.989e-4 s/row → 48,099 s + 4,898 s = 52,997 s = **14.72 CPU-h**. Marginal cost
of one extra gamma value: **2.23 CPU-h**.

**P5 settings.** One unit = one (dataset, encoder, variant). Fits: R alone and the fused probe at the
fixed P3 weight (alpha by LOO); then (a) mixing of the two softmaxed decision-score matrices over an
11-point weight grid chosen by support-set accuracy, (b) ridge (alpha = 1) on the two probes'
leave-one-out decision scores on the support set, LOO refit per support row, prediction on E. Counts:
96 datasets x 5 encoders x 6 variants (pre + 5 twins) = 2,880 units. Measured on `mantis__pre`:
`EOGVerticalSignal__f0` 1.538 s wall = CPU (prep 0.605, fusion 0.933); `StarLightCurves__f0`
11.61 s (11.34 / 0.27). Largest rate 2.123e-3 s/row → **2.89 CPU-h**.

**P2 settings and measurement (GPU).** Encoder measured: **Chronos-T5-large** (largest of the five,
24 encoder layers). Depths: blocks 5, 11, 17, 23 (closest to 25/50/75/100% of depth); poolings: mean
over the T context-token positions and the last context token; variants: pre + twin0 measured, pre + 5
twins extrapolated. One forward pass per dataset-variant with four block hooks yields all 8 cells (no
per-cell pass). Measured on `LargeKitchenAppliances__f0` (750 rows, T = 720): pre 26.05 s, twin0
25.54 s, model loads 6.04 s (pre) + 19.49 s (twin from config) → 77.1 s wall for the measured unit;
rate 3.439e-2 GPU-s/row. Extrapolation: 96 datasets x 6 variants x 163,584 rows → **9.38 GPU-h**
(loads included). This applies the largest encoder's rate to all five families, so it over-covers the
three Mantis models and covers MOMENT-1-large; measuring a family again before its first score is an
allowed addendum under the spec. If P2 is instead implemented as one forward pass per cell, multiply
the embedding part by 8. Mantis families use the package's `cls_token` (own summary) and `mean_token`
poolings; for MOMENT the package default pooled output is the masked mean over patches, so its two
poolings coincide (4 distinct cells of 8). P2 scoring measured separately: 8 cells on 750 rows =
0.43 CPU s (prepare + Gram + 10 probe fits per cell) → 4,608 cell-units → **0.16 CPU-h**.

**Estimates, caps, ruling.** CPU total **18.31 CPU-h** (P1 14.72, P5 2.89, P4 0.53, P2 scoring 0.16,
P3 0.011) against the **30 CPU-h** Phase 0 cap: margin 11.69 CPU-h. Per-item caps: P1 20, P5 3.5,
P4 0.8, P3 0.05, P2 scoring 0.3 CPU-h; the cap blocks new steps only and an in-flight unit may finish.
GPU: **9.38 GPU-h** estimated, within the steering's 40 GPU-h Phase 0 envelope. GPU ruling repeated
and binding: no GPU-hour cap for Phase 0; GPUs 5, 6, 7 by UUID only, taken only when free (< 1024 MiB,
0% util), one job per GPU, `results/logs/gpu_locks/<uuid>.lock` held for the run and released on
finish, GPU seconds logged. Host note 2026-11-25: `nvidia-smi -i 5` fails with "Unknown Error" for
`0000:B2:00.0`, so GPU 5 is unusable in this session; the P2 measurement ran on
`GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57` (free at launch, lock released).

**Storage and guard.** P2 embeds per dataset in scratch and stores only per-cell scores; no embedding
cache is written (all cells x all variants on disk would be ~10^1 TB). Every new reduction step (P1
128-dim block prepare, P2 cell prepare) drops components with fit-set variance below 1e-10 times the
largest and logs the count, as required by the spec.

**Stop rule.** Before each item: if its estimate plus the CPU already used exceeds 30 CPU-h, or its own
cap, the item does not start and the shortfall is reported. Addenda to this entry are allowed before an
item's first score if a measured estimate changes; no setting of the spec is altered by this entry.

### X24 addendum (2026-11-25, before any P1 score): P1 family size and the 12/27-dataset power check

Sources: `experiments/specs/phase0_2026-11-25c.md`, X24 above, `reports/steering_2026-11-25c_requests.md`
(commit `eea1631a`), PI additions relayed with this task. No score of any Phase 0 quantity has been
computed; scripts `scripts/paper/{p1_power,p4_baselines,p5_late_fusion,p2_readouts}.py` were written, and
their `--dry-run` and repro checks were run (synthetic units and committed rows only: the checks print
max |diff| against `results/audit`, `results/k2` and `results/b5` and no Phase 0 score is stored). This
entry fixes P1's settings and adds the family-size check the PI asked for; no setting or estimate of the
spec or of X24 that is not listed here changes.

**P1 settings frozen here.** Probe and pipeline code unchanged (`audit.pipeline`, `audit.probe_linear`);
no new hyperparameter.
- rho in {0, 0.5, 0.8, 0.95}; gamma in the repo's planted grid {0, 0.5, 1, 2, 4, 8} (`PLANTED_GAMMA`),
  the 6-value grid X24's 14.72 CPU-h is computed on. Adding a gamma value costs about 2.23 CPU-h and
  needs a further addendum before it is scored.
- 5 block seeds 0, 7, 42, 123, 2026; 10 replicates; n = 5; 10 draws; 96 audit-set UCR datasets.
- A block seed fixes the projection P (128 x width of that dataset's R block, Gaussian, columns scaled
  to unit variance on the fit cap) and the base planted seed; a replicate is an independent planted
  realisation (M, eps) with seed 100 x block_seed + replicate. A *family* (the draft's 10 tests) is the
  10 replicates inside one block seed. **Stated simplification:** the 10 members of a family share P
  and differ in the planted noise; there are 5 simulated families per cell.
- Probes: (a) the fixed weight from P3, taken as the Mantis-8M pre value w = 0.75 (the lead encoder;
  read from `results/phase0/p3/p3_frozen_weights.csv`, `--weight-family/--weight-kind` change it);
  (b) the learned leave-one-out weight over `PL.W_GRID`. Both reported.
- **True B** = mean over the 10 draws and over the family's members of the fused gain on all test data,
  acc(R + X) - acc(R), in accuracy points.
- Statistics through `audit.metrics`: two-sided sign-flip, 100,000 flips, seed 0; Holm over the 10
  members; alpha 0.05; BCa 10,000 resamples, seed 20261111, level 1 - alpha/(10 - rank + 1) for rank 1 =
  smallest p; Delta in {0.5, 0.75, 1.0} points; minimum detectable B at target power 0.8 (linear
  interpolation between the two gamma cells that bracket the target, flagged in the CSV).
- **PI addition (family size).** Because the held-out family H may have only 12 datasets, power and MDB
  are reported three times: on the full 96, and with the family a random subset of 27 and of 12 UCR
  datasets. Five subsets per size, fixed seeds: `numpy.default_rng(20261125)` drawn in the order size 27
  then size 12, so the subsets are reproducible. Subsets reuse the stored per-cell B vectors: no probe is
  refitted and no new cell is scored, only the statistics are recomputed. Reported as mean/min/max over
  the 5 subsets per (rho, gamma, probe, size).
- **Cost of the addition.** Measured on this host with the repo functions (no score): sign-flip 100,000
  + BCa 10,000 at n = 96 takes 0.19 CPU s steady state, at n = 27 0.05 s, at n = 12 0.02 s.
  Calls: 50 members x 24 (rho, gamma) cells x 2 probes x 11 dataset sets = 26,400 **[derived here]** ->
  about **0.36 CPU-h** for the statistics stage; P1 total about **15.1 CPU-h** against the 20 CPU-h cap.
  The stop rule is unchanged (X24: no new unit once the cap is reached).

### X24 addendum (P4 classifier setting, recorded before P4's first score; no change)

X24's P4 text names "aeon's default `RidgeClassifierCV`" and then the sklearn defaults
(`alphas = (0.1, 1.0, 10.0)`, `fit_intercept = True`). Those are not the same thing: aeon's own
`MiniRocketClassifier` default is `alphas = logspace(-3, 3, 10)`. `p4_baselines.py` runs the X24
parenthetical (sklearn defaults) and exposes `--alphas`; the discrepancy is reported to the PI before
launch and nothing is scored on either setting yet.

### X24 addendum (P2 B5 reuse map and P5 stacking, recorded before their first score; no change)

- **P2 B5 reuse.** A cell is read from the committed B5 cache only where it coincides with it:
  `mantis__L2*`, `mantis_plus__L1*`, `mantis_v2__L2*` are `output_token='combined'` = [CLS, mean] per
  channel, giving both poolings at that depth layer; `moment__L11*` is the masked mean at block 11
  (both poolings, which coincide for MOMENT); `chronos__L11*` is the mean over the T context tokens at
  block 11 ("mean" pooling only). Every other cell is embedded fresh. Verified on this host (CPU, no
  score): the fresh hook path reproduces the B5 cache it would replace — Mantis families at layer 2 and
  the final CLS cell vs their default caches: relative max |diff| <= 1.1e-5; MOMENT block 11 masked
  mean: 7.6e-6 absolute (scale 2.36); Chronos block 11 mean: 6.1e-5 absolute (scale 15.5). Differences
  are CPU-vs-GPU float32 noise.
- **P2 depth 100% and the default output.** Grid cells are block outputs; for MOMENT and Chronos the
  100%-depth cell is the pre-final-norm block output, while the committed default embedding is
  post-final-norm. The default output is therefore scored as an extra row next to the grid, as the spec
  requires ("one of the cells or reported next to them"). For the Mantis families the default output IS
  the 100%-depth CLS cell (verified above).
- **P5 stacking.** "Leave-one-out inside the support set" uses the closed-form LOO decision scores of
  `audit.probe_linear` (the same algebra as `loo_errors`) as the stacker's training features, instead of
  X24's measured refit loop ("LOO refit per support row"). Same out-of-fold scores, lower cost, so
  X24's 2.89 CPU-h is an upper bound for P5.

### X24 addendum (PI rulings on `experiments/reviews/phase0_r1.md`, committed before any Phase 0 score)

Sources: `experiments/reviews/phase0_r1.md` (commit `cc0ee07b`), the PI rulings relayed with it, spec
`experiments/specs/phase0_2026-11-25c.md`, `reports/steering_2026-11-25c_requests.md`. No score of any
Phase 0 quantity has been computed. Files changed: `scripts/paper/{phase0_common,p1_power,p4_baselines,
p5_late_fusion,p2_readouts}.py`. No setting or estimate of X24 or of the spec that is not listed here
changes; caps are unchanged.

1. **P5 probe identity.** The "two single-block probes" are the MiniRocket-alone probe (block R) and the
   encoder-alone probe (block `<family>__<variant>`, E_pre and each twin). The P3 block weight drops out
   of P5; B is against MiniRocket alone.
2. **Chronos-T5 own pooling.** The package's default pooled output is the mean over the T context-token
   positions (`chronos_worker.py`), so own = mean at every depth: one array per depth, 4 distinct cells
   of 8 (as MOMENT), reported once and marked `coincides` in `p2_cells_*.csv` / `p2_grid.csv`. The
   committed B5 block `chronos__L11*` now feeds both pooling labels.
3. **P1 fixed-weight arms.** w = 0.75 and w = 0.90 are two separate probe runs inside the same cell loop
   (columns `B_fixed_w075_points`, `B_fixed_w090_points`, `w_fixed_w075`, `w_fixed_w090`), alongside the
   learned-LOO probe. Cost 17.9 CPU-h [derived from X24: 14.72 + 2.79 marginal second arm + 0.36
   statistics] < 20 CPU-h cap. A stored table whose fixed-weight arms differ from the run's is rejected
   instead of silently skipped on resume.
4. **Numerical guard (accepted as spec addendum §8 requires; every Phase 0 block).** Applied to P1 cell
   blocks and the R block, P2 grid cells, the default-output row and the probe's R block, P4 baseline
   feature blocks, and P5's R and encoder blocks. The dropped count is stored per cell/row and per unit
   line. Measured
   [from the repro checks on `ACSF1__f0`, no score stored]: R 0, `mantis__pre` 0, `moment__pre` 1 (width
   1024 -> 1023, so the P2 MOMENT default row is prepared at 1023), multirocket 203, mr_hydra 203.
   Review scan: `moment__pre` drops 1-2 of 1024 on 92/96 UCR datasets. Committed-row reproduction is
   checked on the unguarded prepare and still matches exactly; the guarded widths are logged next to it.
5. **P4 classifier.** aeon's own default `RidgeClassifierCV(alphas = logspace(-3, 3, 10),
   fit_intercept = True)`; `--alphas` now defaults to that grid. X24's sklearn-default parenthetical is
   superseded by this entry.
6. **P1 rejection rule (C1).** A family member is rejected only when Holm p < 0.05 AND its Holm-level BCa
   lower bound > 0 (level 1 - alpha/(10 - rank + 1)); power and MDB are computed from that conjunction.
7. **P5 stacking and lambda.** Stacker = `RidgeClassifier(alpha = 1)`, one-vs-rest on the class labels
   (not a regression on integer labels), fitted on the two probes' closed-form out-of-fold support scores.
   The mixing weight for each held-out dataset is chosen from the other 95 datasets only, and the reported
   B uses that per-dataset choice (`p5_per_dataset.csv`: `lam_loo`, `B_fuse_points`); the pooled-96 choice
   is audit only (`lam_frozen`, `B_fuse_pooled_lambda_points`, `B_fuse_pooled_lambda_audit`).

Checks rerun after these changes, no score stored: `--dry-run` and `--repro-check` PASS for P1, P4, P5 and
P2; max |diff| = 0 vs `results/audit` R rows (P1/P4/P5), vs `results/audit` `<family>__pre` arm "alone"
(P5 encoder-alone decision scores), vs `results/k2` default output fused at the frozen weight (P2), and vs
`results/b5` (P2 reuse cells).

## X25. Phase 0 cap stops and partial-run summaries (2026-11-26): P1 17/96, P4 30/96, P2 scored 15-17/96

Sources: spec `experiments/specs/phase0_2026-11-25c.md`, X24 and its four addenda,
`reports/steering_2026-11-25c_requests.md` (commit `eea1631a`), PI task relayed 2026-11-26. No held-out
data touched; no preregistered file, number or verdict changes.

**What happened (measured, from the run logs).** The CPU-bound stages and the P2 scoring stage stopped on
their X24 per-item caps, which were set inside the 30 CPU-h Phase 0 cap:
- P1: **17 of 96 datasets**, 19.8497 CPU-h (cap 20), wall 12,473 s. Stop line: `STOP p1: CPU cap would be
  exceeded: used 19.850 h + next unit 0.194 h > cap 20.000 h`. Statistics skipped by the script.
- P4: **30 of 96 datasets**, 0.5717 CPU-h (cap 0.8), wall 1,196 s. Next unit 0.238 h would exceed.
  Summary skipped by the script.
- P5: **96 of 96 datasets**, 1.5548 CPU-h (cap 3.5), wall 757 s; summary written (complete).
- P3: complete (96 datasets), estimated 0.011 CPU-h.
- P2: embeddings complete for all five families (96 datasets x 6 variants each); scoring stopped at
  **17/96** datasets for chronos, mantis, mantis_plus, moment and **15/96** for mantis_v2 (2.151 CPU-h
  scored in total against X24's 0.16 CPU-h estimate and 0.3 cap; the per-family cap passed at launch was
  0.075 CPU-h). `collect` then aborted on its 96-dataset assertion.

**This entry (committed before any number below is produced) authorises three summaries over already
stored UCR rows only.** No probe is refitted, no cell is rescored, no held-out dataset is read:
1. P1 statistics on the 17 stored datasets, subset sizes {12, 17}, 5 random 12-dataset subsets, seed
   20261125. The 96- and 27-dataset rows are not produced (not enough datasets stored). Estimated cost
   0.05 CPU-h (X24 addendum measured 0.02 s per n=12 test; 432 tests), cap 0.1 CPU-h.
2. P4 summary and paired differences on the 30 stored datasets (`--expect-datasets 30`). Estimated
   0.01 CPU-h, cap 0.05 CPU-h.
3. P2 `collect` over the stored cells with a new `--allow-partial` flag: per-family dataset counts
   (17/17/17/17/15), every mean over that family's stored datasets; the flag is reporting-only and the
   strict 96-dataset assert is unchanged when it is absent. Estimated 0.01 CPU-h, cap 0.05 CPU-h.

**Stop rule.** No new experiment unit of P1, P2, P4 or P5 starts. CPU already committed to CPU items:
24.14 CPU-h of the 30 CPU-h Phase 0 cap (P1 19.8497, P5 1.5548, P2 scoring 2.1510, P4 0.5717, P3 0.011),
leaving 5.86 CPU-h; GPU 13.87 GPU-h of 40. The three summaries above are inside that remainder.

**Label.** Every P1, P2 and P4 number produced from these partial sets is reported as partial, with its
n, and is exploratory for the purpose of addendum 3. The addendum values (Delta, readouts) remain the
PI's decision; this entry does not fill them.

### X25 addendum (2026-11-26, after the three summaries): P4 extension and measured costs

Recorded for completeness; no setting of the spec, X24 or X25 changes.

- **P4 extended to 44 datasets by an operator error.** The first P4 process stopped at 30 datasets
  (0.5717 CPU-h). A second `--run --expect-datasets 30` invocation, intended only to trigger the summary,
  restarted the per-process `Budget` at zero and scored 14 more datasets (0.0621 CPU-h, 269.1 s wall)
  before it was killed. Totals: 44/96 datasets, 0.6338 CPU-h of the 0.8 cap. The extra rows stay in
  `results/phase0/p4/p4_units.csv`; the summary is over 44, not 30.
- **P1 statistics cost 0.222 CPU-h** (15 min 36 s wall, `experiments/logs/phase0_p1_stats.log`) against
  the 0.05 CPU-h estimate in X25; 43,200 BCa calls dominate. Still inside the Phase 0 envelope.
- **P2 collect** ran with `--allow-partial`: per-family datasets 17/17/17/17/15, every mean over that
  family's stored datasets, recorded in `results/phase0/p2/p2_grid.csv` and `p2_choice.csv`.
- **Updated totals:** CPU items 24.42 CPU-h of the 30 CPU-h Phase 0 cap (P1 19.8497, P1 statistics 0.222,
  P5 1.5548, P2 scoring 2.1510, P4 0.6338, P3 0.011); GPU 13.87 GPU-h of 40. Remaining 5.58 CPU-h and
  26.13 GPU-h.

### X24 addendum (2026-11-26, USER RULING, committed before resuming): Phase 0 CPU cap 30 -> 140 CPU-h; P1, P2 scoring and P4 completed on all 96 UCR datasets

Sources: user ruling relayed 2026-11-26; spec `experiments/specs/phase0_2026-11-25c.md`; X24 and its four
addenda; X25 and its addendum; run logs named below. No held-out data touched; no preregistered file,
number or verdict changes. This entry is written and committed **before** any resumed unit is scored.

**User ruling.** The Phase 0 CPU cap rises from **30 to 140 CPU-h total** (wall time per job, summed), to
complete P1, P2 scoring and P4 on all 96 audit-set UCR datasets. GPU envelope unchanged (40 GPU-h, of
which 13.87 used); no GPU work is added by this entry.

**Measured rates from the partial runs** (all [derived here] from the named logs; CPU from each run's
`BUDGET` line):
- **P1** (`experiments/logs/phase0_p1.log`): 17 units = 71,459.099 CPU s = **19.8497 CPU-h**, wall 12,473 s;
  stored audit rows 34,767 of 163,584. Rate **2.0554 CPU-s/audit-row**; mean 1.168, median 0.192 CPU-h per
  dataset. One dataset dominates: `Crop__f0` 60,679.953 CPU s (16.86 CPU-h, 85% of the item total); the
  other 16 total 10,779 CPU s (0.187 h/dataset). Remaining 79 datasets = 128,817 rows -> **73.5 CPU-h** at
  the item's own per-row rate; full 96 -> **93.4 CPU-h**.
- **P2 scoring** (`experiments/logs/phase0_{p2,p2_moment}.log`): 83 dataset-family units = **2.1510 CPU-h**
  (chronos 0.5099/17, moment 0.5760/17, mantis 0.5140/17, mantis_plus 0.4767/17, mantis_v2 0.0744/15);
  93.3 CPU s per unit. Remaining 397 units at each family's own mean rate -> **10.30 CPU-h**; full 480 ->
  **12.45 CPU-h**.
- **P4** (`experiments/logs/phase0_p4p5.log` plus the killed second process, X25 addendum): 44 datasets =
  **0.6338 CPU-h**, 51.9 CPU s/dataset. Remaining 52 datasets -> **0.75 CPU-h**; full 96 -> **1.38 CPU-h**.
- **P1 statistics**: 0.222 CPU-h measured on 17 datasets (X25 addendum); X24 addendum's 0.36 CPU-h estimate
  is retained for the 96-dataset run (BCa at n = 96 costs more per call).

**New per-item caps (item totals, superseding X24's P1 20 / P2 scoring 0.3 / P4 0.8):** **P1 100 CPU-h**
(including its statistics stage), **P2 scoring 15 CPU-h** (collect ~0.01 inside it), **P4 2 CPU-h**
(including its summary). P5 3.5, P3 0.05 and P2 embedding (GPU, 40 GPU-h envelope) are unchanged. Sum of
item caps 100 + 15 + 2 + 3.5 + 0.05 = **120.55 CPU-h <= 140**. Stop rule unchanged from X24: a cap blocks
new units only, an in-flight unit may finish, and any overrun is reported.

**Per-process caps so no shard can exceed its item total** (a process restarts `Budget` at zero, the X25
anomaly; each number below is passed as `--cap-hours`):
- P1: 3 processes, caps **26.5 / 26.5 / 26.5** CPU-h (sum 79.5; 19.8497 used + 79.5 + 0.36 statistics =
  99.71 <= 100).
- P2 scoring: 2 processes; per-invocation caps, shard A / shard B: chronos 1.6 / 1.4, moment 1.8 / 1.6,
  mantis 1.6 / 1.4, mantis_plus 1.5 / 1.3, mantis_v2 0.3 / 0.25 (sum 12.75; 2.1510 used + 12.75 = 14.90 <=
  15).
- P4: 1 process, cap **1.366** CPU-h (sum 2.0 with the 0.6338 used).

**Shards (frozen dataset lists, committed as `experiments/configs/phase0_p{1,2}_shard*.txt`).** P1 is split
into 3 disjoint lists by greedy balance on the measured per-row rate: 24 / 27 / 28 datasets, estimated
24.48 / 24.52 / 24.54 CPU-h. P2 scoring is split into 2 disjoint lists balanced by rows over the 79
remaining datasets: A 42 datasets (67,102 rows), B 37 (61,715 rows); each process loops over the five
families. `--datasets` already existed in `p1_power.py`, `p2_readouts.py` and `p4_baselines.py`, so no new
filter flag was needed. Sharded processes append to the same per-unit CSV, so `phase0_common.append_rows`
and `done_keys` now take an `flock` (lock files under `/tmp/opencode/phase0_locks`, never in the repo); the
whole row block is written under the exclusive lock and `done_keys` reads under a shared lock.
`p4_baselines.py` gains a `--summary` mode (summary only, over stored datasets) so the final chain can run
it after the run process exits. Resume semantics are unchanged: stored datasets are skipped, `--overwrite`
does not exist, and a stored table whose fixed-weight arms differ from the run's is still rejected.

**Checks after these changes, no score stored:** `--dry-run` PASS for P1, P2 and P4; a two-process append
test (2,000 rows, 40 keys, 0 NaNs) and a lock-serialised `done_keys` read pass.

**Execution.** 3 P1 shards + 2 P2 scoring shards + 1 P4 process = 6 concurrent jobs, `--threads 8` each,
launched with `nohup` to `experiments/logs/<run_id>.log`, PIDs in `experiments/pids/<run_id>.pid`. A final
chain waits on the numeric PIDs with `kill -0` (never `pgrep -f`) and then runs P1 `--stats`, P2
`--stage collect` (strict 96-dataset assert, no `--allow-partial`) and P4 `--summary`. Head-room and free
memory are checked before launch.

## X26. Phase 0 final chain: actual completion state, summaries over stored rows, P5 stacking check (2026-11-30)

Sources: `experiments/configs/phase0_final_chain.sh` (commit `716def37`), the run logs named below,
spec `experiments/specs/phase0_2026-11-25c.md`, X24 with its addenda, X25 with its addendum. Written
**before** any number below is computed. No held-out data touched; no preregistered file, number or
verdict changes; no committed score is edited. All numbers used here are read from the named logs.

**What the final chain actually produced (measured).** The chain waited on the six numeric PIDs with
`kill -0` and then ran its three stages (`experiments/logs/phase0_final_chain.log`):
- **P1: 85 of 96 datasets** stored (`results/phase0/p1/p1_units.csv`, 102,000 rows = 85 x 1,200 cells).
  17 were stored before the resume (X25); shard 1 added 24 (BUDGET 20.102 CPU-h), **shard 2 finished all
  27 of its units** (BUDGET units 27, 8.5347 CPU-h, no STOP line), shard 3 added 17 of its 28 (BUDGET
  37.8732 CPU-h). Shard 3 stopped after `ShapesAll__f0` with
  `STOP p1: CPU cap would be exceeded: used 37.873 h + next unit 0.242 h > cap 26.500 h`; that unit alone
  took 72,533.7 CPU s (20.15 h) and finished in flight, so the shard overran its own 26.5 CPU-h cap by
  11.37 CPU-h while the P1 item total (86.36 CPU-h) stays below the 100 CPU-h item cap.
  Missing 11: SmallKitchenAppliances, Strawberry, SwedishLeaf, ToeSegmentation1, Trace, TwoPatterns,
  UWaveGestureLibraryAll, UWaveGestureLibraryZ, Wafer, Wine, Worms. **Not rerun.**
- **P2 scoring: not 96 per family.** Datasets stored per family: chronos 96, mantis_plus 96, moment 92,
  mantis 74, mantis_v2 39 (`results/phase0/p2/p2_cells_*.csv`; 54 rows per dataset). The resume SCORED
  6.1008 CPU-h in shard A (BUDGET 1.4196 / 1.5026 / 1.7708 / 1.1072 / 0.3006) and 5.6968 CPU-h in shard B
  (0.7405 / 1.6037 / 1.9141 / 0.8654 / 0.5731); with the 2.1510 CPU-h already spent the item total is
  13.9486 of the 15 CPU-h cap. Shard B stopped on moment (`used 1.604 h ... > cap 1.600 h`) and mantis
  (`used 1.914 h ... > cap 1.400 h`), shard A and B both stopped on mantis_v2 (caps 0.3 / 0.25 CPU-h);
  each stop is an in-flight-unit overrun of the per-invocation cap, as X24 allows. Missing units are
  reported in the Phase 0 report; **not rerun.**
- **P4: 96 of 96**, 0.6338 + 1.1043 = 1.7381 CPU-h of the 2 CPU-h cap; its summary was written
  (`results/phase0/p4/p4_summary.csv`, `p4_paired.csv`).
- **Chain errors, verbatim** (P1 statistics and P2 collect did not run; P4 summary did):
  `AssertionError: 85 datasets stored, expected 96` (P1 stats, rc=1) and
  `AssertionError: ('moment', 92, 96)` (P2 collect, rc=1), from `phase0_final_chain.log`.

**This entry authorises only summaries over the stored rows and one diagnostic** (no probe refit, no
cell rescored, no new dataset read):
1. **P1 statistics over the 85 stored datasets**, subset sizes {85, 27, 12}, 5 random subsets per
   non-full size, seed 20261125, all other settings unchanged (sign-flip 100,000 seed 0, Holm over 10,
   BCa 10,000 seed 20261111, C1 rule). The `full_85` row replaces the unavailable 96-dataset row and is
   labelled as such; the 27- and 12-dataset rows come from the larger pool. Estimated cost: the 17-dataset
   run cost 0.222 CPU-h for 432 family tests at n = 17; 792 tests at n = 85 is estimated **1.6 CPU-h**;
   cap **3.0 CPU-h**.
2. **P2 `collect` with `--allow-partial`** over the stored cells, reporting per-family dataset counts and
   computing every mean over that family's stored datasets (X25's reporting-only flag, unchanged).
   Estimate 0.01 CPU-h, cap 0.05 CPU-h.
3. **P5 stacking diagnostic on one dataset only**, to classify the -2.7 to -4.3 point stacking loss as
   implementation bug or genuine. It recomputes that dataset's unit variants in `/tmp`; it does not
   touch `results/phase0/p5/` and does not change any committed score. Estimate <= 0.05 CPU-h, cap
   0.2 CPU-h.
4. The Phase 0 report rewrite and the RESULTS.md append.

**Budget after this entry** (before the three summaries above): CPU 103.6121 CPU-h of the 140 CPU-h
Phase 0 cap = P1 86.3596 (incl. 0.222 old statistics), P2 scoring 13.9486, P4 1.7381, P5 1.5548,
P3 0.011; GPU 13.870 GPU-h of 40. Headroom 36.39 CPU-h; the caps above sum to 3.25 CPU-h. Stop rule
unchanged (X24): a cap blocks new units only, an in-flight unit may finish, any overrun is reported.

### X26 addendum (2026-11-30, after the summaries): measured statistics cost and corrected totals

Correction to the budget line of X26: the 103.6121 CPU-h quoted there **excluded** the 0.222 CPU-h already
spent on the 17-dataset P1 statistics (the item sum 86.3596 + 13.9486 + 1.7381 + 1.5548 + 0.011 is
103.6121). Adding that 0.222 and the new run gives the correct totals below. No setting or cap changes.

- **P1 statistics over 85 datasets: 0.296 CPU-h**, wall 0.296 h (one process, 100% of one core, start
  21:39:43 and finish 21:57:30; `experiments/logs/phase0_p1_stats85.log`), against X26's 1.6 CPU-h estimate
  and 3.0 CPU-h cap. Outputs (`p1_true_b.csv`, `p1_power.csv`, `p1_power_summary.csv`, `p1_mdb.csv`,
  `p1_mdb_summary.csv`) now cover 85 datasets and subset sizes 85 / 27 / 12; the 96-dataset row is absent.
  One 12-dataset subset at rho = 0.95 under the learned probe is `none_above_target`.
- **Corrected CPU total: 104.1301 CPU-h** of the 140 CPU-h Phase 0 cap (P1 86.3596, P1 statistics 0.222 +
  0.296, P2 scoring 13.9486, P4 1.7381, P5 1.5548, P3 0.011), remaining **35.8699 CPU-h**. GPU unchanged:
  13.870 GPU-h of 40, remaining 26.130 GPU-h.
- **P2 collect (partial)** over the stored cells ran again as X26 item 2 (reporting-only, no score):
  per-family datasets 96 / 74 / 96 / 39 / 92 for chronos / mantis / mantis_plus / mantis_v2 / moment;
  `p2_grid.csv` and `p2_choice.csv` are regenerated over those sets.
- **P5 one-dataset diagnostic** (X26 item 3) ran on `HandOutlines`, `mantis__pre`: the closed-form LOO
  scores match an explicit LOO refit exactly on all 10 draws; verdict is a genuine stacking limitation at
  n = 5, not a coding error. Script `scripts/paper/p5_stack_diag.py`; committed scores untouched.

## X27. Phase 0 cut units funded (2026-12-01, USER RULING): one measured unit each for P1 and P2, then the 11 P1 datasets and the 83 unscored P2 dataset-family units

Sources: user ruling relayed 2026-12-01; spec `experiments/specs/phase0_2026-11-25c.md`; X24 with its five
addenda, X25 with its addendum, X26 with its addendum; `reports/paper_phase0_2026-11-25.md` @ `6bfcaba7`
(cut list); the two measurement logs named below. No held-out data touched; no preregistered file, number
or verdict changes; no setting of P1 or P2 changes (same scripts, same flags, same grids, same weights).
This entry is written and committed **before** any new score is stored under `results/`.

**User ruling (2026-12-01).** Fund and finish the Phase 0 cuts inside a **new CPU envelope of 30 CPU-h
beyond the 104.1301 CPU-h already used**, i.e. a hard stop at **134.1301 CPU-h total**, which stays within
the 140 CPU-h Phase 0 cap. Units to finish: P1's 11 missing datasets (`SmallKitchenAppliances, Strawberry,
SwedishLeaf, ToeSegmentation1, Trace, TwoPatterns, UWaveGestureLibraryAll, UWaveGestureLibraryZ, Wafer,
Wine, Worms`; `experiments/configs/x27_p1_missing.txt`), and P2 scoring for the 83 unscored
dataset-family units (`mantis` 22, `mantis_v2` 57, `moment` 4;
`experiments/configs/x27_p2_{mantis,mantis_v2,moment}.txt`). No new experiment, no setting change, no
held-out data; routine retries allowed.

**Measurement convention.** One real unit per item, run through the **real scripts** with the real flags
(`--threads 8`), writing their rows to `/tmp/opencode/phase0_measure/` and **not** under `results/`; every
`results/` table is untouched at the time of this commit, so no Phase 0 score exists yet. Both
extrapolations are [derived here] from the measured seconds and from committed per-dataset costs.

**P1 measured unit** (`experiments/logs/x27_measure_p1.log`, copied from `/tmp/opencode/phase0_measure/logs/p1_measure.log`):
`SmallKitchenAppliances__f0`, 750 audit rows (375/375), T = 720, 3 classes, 1,200 cells (4 rho x 6 gamma x
5 block seeds x 10 replicates) and the 3 probe runs per cell (w = 0.75, w = 0.90, learned LOO).
**wall 94.923 s, CPU 756.489 s, GPU 0 s** (BUDGET line, cap 3.0 CPU-h). Rate **1.0087 CPU-s/audit-row**.
The 11 missing datasets hold **24,815** audit rows of the 163,584 (15.2%; `data/eligible.csv`) ->
**25,032 CPU s = 6.95 CPU-h**. Cross-check: a log-linear cost model fitted on the 85 committed P1 units
(log CPU vs log rows, log T, log classes; median actual/predicted 0.98, p90 2.05) gives **5.75 CPU-h** and
predicts the measured unit at 0.18 h against 0.21 h measured (1.16x). Estimate taken: **6.95 CPU-h**.

**P2 measured unit** (`experiments/logs/x27_measure_p2.log`, copied from `/tmp/opencode/phase0_measure/logs/p2_measure.log`): `Crop__f0` in `mantis_v2`,
24,000 audit rows (7,200/16,800), T = 46, 24 classes, 54 rows (9 cells x 6 variants) scored from the
embeddings already in scratch. **wall 135.788 s, CPU 952.080 s, GPU 0 s** (cap 3.0 CPU-h).
**No GPU work is needed:** the 83 unscored units' embeddings (`pre` + 5 twins) are still in
`/tmp/opencode/phase0_p2/` (6.2 GB), and a check found all 6 variants present for every unscored
dataset-family unit. Extrapolation: the same log-linear model per family over the committed per-dataset
`sec` sums gives mantis 0.27, mantis_v2 1.47, moment 0.01 = **1.76 CPU-h**; the measured unit came in at
0.46x its own model prediction, so a calibrated total would be 0.80 CPU-h. Estimate taken (conservative):
**1.76 CPU-h**.

**Order.** P2 first (all of it: mantis, then mantis_v2, then moment), then P1, then the two summary stages
(P1 `--stats` on the complete 96, P2 `--stage collect` strict). If the run were to threaten the 30 CPU-h
envelope, P1 datasets would be dropped from the tail of the list and reported as not run; P2 is never
dropped. The envelope is sufficient for both (estimate 8.71 CPU-h), so no cut is planned.

**Per-item caps for this envelope** (item totals, added to X24's; the cap blocks new units only and an
in-flight unit may finish, X24 stop rule unchanged):

| Stage | Estimate (CPU-h) | Cap (CPU-h) | Units |
|---|---|---|---|
| P2 scoring mantis | 0.27 | **2.0** | 22 datasets |
| P2 scoring mantis_v2 | 1.47 | **4.0** | 57 datasets |
| P2 scoring moment | 0.01 | **0.5** | 4 datasets |
| P2 collect (strict, 96 per family) | 0.01 | **0.5** | 5 families |
| P1 remaining datasets | 6.95 | **12.0** | 11 datasets |
| P1 statistics, 96 datasets | 0.4 (0.296 at 85, X26 addendum) | **2.0** | 96 datasets |
| **Total** | **9.11** | **21.0** | |

21.0 CPU-h <= the 30 CPU-h envelope: 104.1301 + 21.0 = **125.13 CPU-h <= 140**, and the hard stop
134.1301 leaves 9.0 CPU-h of unused cap margin. GPU: **0 GPU-h added**; the envelope stays 13.870/40
GPU-h. No GPU is taken unless a unit turns out to need one; if one does, GPUs 5/6/7 by UUID only, only
when free (< 1024 MiB, 0% util), one job per GPU, `results/logs/gpu_locks/<uuid>.lock` held for the run.

**Execution.** One `mantis`, one `mantis_v2` and one `moment` scoring process and one P1 process,
concurrent, `--threads 8` each; `nohup` to `experiments/logs/<run_id>.log`, PIDs in
`experiments/pids/<run_id>.pid`; CSV appends stay lock-serialised (`phase0_common.append_rows`, flock).
Resume semantics unchanged (stored datasets skipped, no `--overwrite`). Every completed unit appends its
JSON line to `experiments/results.jsonl`.

**Stop rule.** Identical to X24/X26: a cap blocks new units only; any overrun is reported with its unit.
No setting, grid, weight, seed or dataset list is changed by this entry.

### X27 addendum (2026-12-01, after the runs): measured cost of the completion, corrected totals, no cap stop

Every number below is read from the run's own `BUDGET` line, from `/usr/bin/time` around the two summary
stages, or from the committed CSVs the stages wrote. No setting changed; no cap was reached; no unit was
retried because of a failure.

| Run | Units | CPU-h | Wall | Cap | Log |
|---|---|---|---|---|---|
| P2 scoring `mantis` | 22 | **0.1789** | 103.276 s | 2.0 | `experiments/logs/x27_p2_mantis.log` |
| P2 scoring `mantis_v2` | 57 | **0.6705** | 350.391 s | 4.0 | `experiments/logs/x27_p2_mantis_v2.log` |
| P2 scoring `moment` | 4 | **0.0151** | 9.348 s | 0.5 | `experiments/logs/x27_p2_moment.log` |
| P2 collect, strict 96 | 5 families | **0.0003** | 0.98 s | 0.5 | `experiments/logs/x27_p2_collect.log` |
| P1 completion | 11 | **4.0865** | 2,603.838 s | 12.0 | `experiments/logs/x27_p1_missing.log` |
| P1 statistics, 96 | 96 | **0.373** | 1,356.33 s at 99% CPU | 2.0 | `experiments/logs/x27_p1_stats96.log` |
| **Total added** | | **5.3243** | | 21.0 | |

**GPU: 0 GPU-h added** (measured unit GPU 0 s; the 83 units scored from the embeddings already in
`/tmp/opencode/phase0_p2`, so no re-embedding and no lock was taken). Envelope unchanged at 13.870/40.

**Corrected CPU total: 109.4544 CPU-h of the 140 CPU-h Phase 0 cap** (104.1301 from X26's addendum +
5.3243), remaining **30.5456 CPU-h**; the 30 CPU-h completion envelope was used to **5.3243** (17.7%), and
the user's hard stop of 134.1301 CPU-h was never approached. Item totals after the completion: P1 90.4461
(86.3596 + 4.0865) of 100, P1 statistics 0.891 (0.222 + 0.296 + 0.373) of 3.0+2.0, P2 scoring 14.8131
(13.9486 + 0.8645) of 15, P4 1.7381 of 2, P5 1.5548 of 3.5, P3 0.011 of 0.05.

**Estimate accuracy.** P1 completion: 4.0865 against 6.95 (measured-rate) and 5.75 (cost model) = 0.59x
and 0.71x — the per-row rate measured on `SmallKitchenAppliances` over-predicts, because the 11 remaining
datasets average fewer classes (2–8, one at 15) than the analogue; the per-unit errors are recorded in the
run log line by line. P2 scoring: 0.8645 against 1.76 (1.76 over-predicts; the measured `Crop` unit had
already run at 0.46x its cost-model prediction). P1 statistics: 0.373 against 0.4 (1.07x the 85-dataset
run). All three came in under, so no cap blocked anything.

**State after the run.** `results/phase0/p1/p1_units.csv` holds 115,200 rows (96 x 1,200); every newly
stored unit has `guard_dropped = 0` and `guard_dropped_R = 0` (max over the 13,200 new rows).
`results/phase0/p2/p2_cells_*.csv` hold 5,184 rows each (96 x 54). `p1_true_b.csv`, `p1_power*.csv`,
`p1_mdb*.csv`, `p2_grid.csv` and `p2_choice.csv` are regenerated by the strict stages; `p2_grid.csv` and
`p2_choice.csv` are byte-identical on a repeat `collect` run (md5 check). The Phase 0 report was revised to
revision 3 and `RESULTS.md` appended; `experiments/results.jsonl` received one record per run.
**Delta for addendum 3 changes with the completed P1 family: 2.00 points at w = 0.75 (12-dataset MDB
1.802) and 1.00 at w = 0.90 (0.876); the full-96 MDB is 0.242 and 0.243.** The preregistered 96-dataset
value now exists. The filled addendum-3 draft is an untracked Phase 1 artifact and was **not** edited or
committed here; it still carries the superseded 2.50 / 1.25 and must be refilled from the new CSVs before
it is shown to the user.

## X28. MR-Hydra block weight under the existing P3 rule (2026-12-01, USER RULING): one measured unit, then the frozen leave-one-dataset-out weight over the 96 UCR datasets

Sources: user ruling 2026-12-01 relayed with this task; `experiments/specs/phase0_2026-11-25c.md`
(P3 rule, n = 5, `PL.W_GRID`); DEVIATIONS X22 (L4(a)) and X23 (N1); `scripts/paper/p3_frozen_weights.py`
@ `710a93a5`; `reports/paper_phase0_2026-11-25.md` §2. No held-out data is read, no preregistered file,
number or verdict changes, and no setting of P3 changes.

**User ruling.** Compute the frozen block weight for the comparator **"MR-Hydra added to R"** (MR-Hydra
features as block X in the R + X arm) with the **existing Phase 0 P3 rule**: the same L4(a) leave-one-
dataset-out choice over the 7 `PL.W_GRID` weights (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1; ties to the smaller
w), the same 96 UCR audit-set datasets, n = 5, draws 0-9, `support_pool=True`, CPU only. The frozen value
is the pooled argmax over all 96 datasets (the stated P3 convention), reported with the per-held-out mode
and its share. It is a comparator weight for the paper's R + X comparator set, exactly as Hydra (0.50) and
QUANT (0.75) were derived; it is not a new hypothesis and issues no verdict.

**What was missing, and the smallest change.** P3 (`p3_frozen_weights.py`) reads fixed-w refits from K2
(encoders) and N1 (Hydra, QUANT). Neither holds an `R + mr_hydra` fused refit, so no weight existed.
New script `scripts/paper/x28_mrhydra_rows.py` refits only the fused arm: R = `prepared_block(u, "R")`,
X = `prepared_block(u, "mr_hydra")` (cached `multirocket || hydra`, nan imputation as in P4), `GramSet`
on the support pool, one pass per grid weight, rows formatted as in N1. No feature is recomputed.
`p3_frozen_weights.py` gains `--mrh-units-dir`, which loads those rows as comparator family `mr_hydra`,
applies the unchanged `pooled_choice` / `loo_choices` / `mode_share` functions, asserts the 12 existing
rows equal the committed CSV exactly, and writes the single MR-Hydra row to the sibling
`results/phase0/p3/p3_frozen_weights_mrhydra.csv`. `p3_frozen_weights.csv` and its three companion files
keep their 12 rows; a rerun of the extended script reproduces all four committed files byte-identically
(byte comparison with `cmp -s`, `experiments/logs/x28_p3_base.log`). `--dry-run` and `--repro-check`
exist in both scripts.

**Repro checks (run before this commit, PASS).** `x28_mrhydra_rows.py --repro-check` on `ACSF1__f0`:
R arm vs `results/audit/ACSF1__f0/R.csv` max |diff| = 0; R arm vs `results/n/units/ACSF1__f0.csv` R rows
max |diff| = 0; prepared MR-Hydra width 57,893, imputed 0; fused at w = 1 vs the R arm max |diff| = 0.
`p3_frozen_weights.py --repro-check`: the 12 committed weights are reproduced exactly (hydra 0.50,
quant 0.75, moment 0.90/1.00, mantis 0.75/0.90, mantis_plus 0.90/0.90, mantis_v2 0.75/0.90, chronos
0.90/1.00; max |mean-accuracy diff| = 0 over 96 datasets).

**Measured unit** (`experiments/logs/x28_measure.log`; rows written to `/tmp/opencode/phase0_measure/`,
not under `results/`): `Crop__f0`, 24,000 audit rows (7,200/16,800), the most expensive N1 unit
(48.7 CPU-s for its two blocks), support pool 1,109, eval rows 16,800, prepared MR-Hydra width 52,800
(raw cache width 52,800 = multirocket 49,728 + hydra 3,072; no column dropped by the preparation).
**wall 249.1 s, CPU (process) 245.6 s, GPU 0 s**, peak RSS 36.1 GB on a 251 GB host; BLAS threads 1 as in
N1/K2. The fused refit costs more than N1's two narrower blocks because the Gram width is 52.8k.

**Extrapolation [derived here].** Cost proxy per dataset = raw MR-Hydra width x (pool^2 + eval x pool)
(Gram entries; raw cache width, and prepared width <= raw, so the numerator does not understate work),
a one-parameter model fitted on the measured unit: measured work 1.0487e12, total over the 96 datasets
2.5548e12 -> **598.4 CPU s = 0.166 CPU-h**. Cross-check by audit rows: 163,584 / 24,000 x 245.6 s =
1,674 s = **0.465 CPU-h**; the row-rate reading is conservative because the measured unit has the
largest eval and a large pool. Estimate taken: **0.47 CPU-h**; cap **5.0 CPU-h** (the cap blocks new
units only; an in-flight unit may finish). CPU envelope: 109.4544 CPU-h used (X27 addendum) + 0.47 =
**109.93 of the 140 CPU-h Phase 0 cap**. GPU 0.

**Execution and outputs.** `nohup` run of `x28_mrhydra_rows.py --run` over the 96 UCR audit-set units,
rows in `results/phase0/p3/mrh_units/` (96 CSVs; per-unit `.cpusec` and `.time.json`), PID in
`experiments/pids/`, log in `experiments/logs/`; resume skips stored units. Then
`p3_frozen_weights.py --run --mrh-units-dir results/phase0/p3/mrh_units --out-dir <scratch>` writes the
sibling row. One JSON line is appended to `experiments/results.jsonl`; the actual CPU is recorded in an
X28 addendum and the Phase 0 report's P3 section gains one sentence. No setting, grid, seed, weight or
dataset list is changed by this entry.

### X28 addendum (2026-12-01, after the run): actual cost, the MR-Hydra weight, no cap stop

Every number is read from the run's own log/JSON sidecars or from the committed CSVs. No setting
changed, no cap was reached and no unit was retried after a failure.

- **Run.** `scripts/paper/x28_mrhydra_rows.py --run` over all 96 UCR audit-set units (resume clean,
  96 CSVs). **wall 2,041.9 s, process CPU 2,019.8 s = 0.5611 CPU-h** (sum of per-unit process CPU
  0.5520 CPU-h), **GPU 0**, cap 5.0 CPU-h not approached. Log `experiments/logs/x28_run.log`, PID
  `experiments/pids/x28_run.pid`; peak RSS on the measured unit 36.1 GB (251 GB host), one unit at a
  time.
- **Estimate accuracy.** 0.5611 against the 0.47 CPU-h estimate = **1.19x**; the one-parameter work
  proxy under-predicted because preparation cost scales with rows x width, which the proxy omits (the
  largest early unit, `Crop__f0`, had already been measured, so the error is in the middle of the
  distribution, not in a repeat of the measured unit).
- **Weight.** The P3 rule (pooled argmax over the 7 `PL.W_GRID` weights, ties to the smaller w,
  96 datasets) gives **MR-Hydra added to R: w_frozen = 0.25**; the per-held-out choice is also 0.25 on
  89 of 96 datasets (mode share 0.9271), so pooled and mode agree. Mean accuracy 0.73410 at w = 0.25
  against 0.72312 at w = 1 (R alone), i.e. B(MR-Hydra) = +1.10 points [derived here] before any test;
  n = 96. Row: `results/phase0/p3/p3_frozen_weights_mrhydra.csv`; per-unit rows
  `results/phase0/p3/mrh_units/` (96 CSVs + `.cpusec` + `.time.json`).
- **Repro.** On the same run, `p3_frozen_weights.py` re-derived the 12 committed rows and asserted
  equality in every committed column (w_frozen, w_mode, mode_share, mean_acc_frozen, mean_acc_at_w1,
  n_datasets, flag_w1, agree_pooled_mode, source): max |diff| = 0, weights hydra 0.50 and quant 0.75
  unchanged. Each unit asserted 80 rows (R 10 + 7 weights x 10 draws), all draws 0-9, acc in [0, 1],
  finite prepared block and Grams, and fused w = 1 == R exactly.
- **Cumulative CPU.** X28 item **0.5611 of its 5.0 CPU-h cap**; Phase 0 **110.0155 of 140 CPU-h**
  (109.4544 after X27 + 0.5611). P3's own 0.05 cap is unchanged and covers only the P3 read of
  committed CSVs (0.011 used); X28 is a separate item under the user's 2026-12-01 ruling.
- **Review.** `experiments/reviews/X28_r1.md` (CHANGES_REQUIRED, 2 major + 6 minor) and
  `X28_r2.md` (**VERDICT: APPROVE**, 8/8 resolved, 2 minor residuals). Residual M1 is the cap ledger's
  crash window (a crash between the `.time.json` write and the CSV write can drop at most one unit's
  CPU, measured ≤ 0.07 CPU-h, from the tracked total); M2 was wording only and is corrected above.
  `experiments/results.jsonl` received one record for this run.

## X29. Phase 2 item H, preparation (2026-12-01, USER AUTHORISATION): collection H run script, measured unit, estimate, caps, GPU plan

Sources: user authorisation 2026-12-01 (Phase 2 item H, the 12 held-out datasets of addendum 3, **run
ONCE**, exactly per the frozen addendum, no setting changes, no tuning, no re-runs for better numbers;
the scored run waits for the user's confirmation that the OSF upload is done); `PREREG-ADDENDUM-3.md`
(frozen, tag `prereg-addendum-3`, commit `acd09195`); `experiments/specs/phase2_H.md`; X24 (measured-unit
rule, cap conventions), X27 (Phase 0 cost envelope), X28 (one measured unit, P3 L4(a) weight, GPU plan).
No held-out score is computed by this entry; no preregistered file, number or verdict changes.

**What is authorised, and what this entry fixes.** Phase 2 item H: the 12 datasets of addendum 3 §2,
official splits, n = 5 labels per class, draws 0-9, the five primary encoders at the default output and
at the P2 readout, five twins (seeds 0/7/42/123/2026), the P3 fixed block weights, comparators Hydra
w = 0.50 / QUANT w = 0.75 / MR-Hydra w = 0.25 added to R plus MiniRocket/MultiRocket/MR-Hydra alone,
P5 late fusion (weight fixed in P5) and stacking, the C1/C2 family of 10 (5 encoders x 2 readouts;
two-sided sign-flip 100,000; Holm; BCa 10,000 at the Holm level; Δ = 1.00 at the lead weight w = 0.90),
C3, and the two validity checks of addendum 3 §6. This entry records the authorisation, the spec, the
one measured unit, the extrapolated estimate, the proposed caps and the GPU plan. **Preparation only**:
the script refuses held-out datasets without `--confirm-heldout`, refuses any H2/W name, and asserts the
12-name list.

**What was missing, and the smallest change.** No H run script existed (Phase 0 scripts score the 96 UCR
audit datasets only, and the P2 embedding cells were scratch-only). One new script,
`scripts/paper/phase2_h.py` (no change to `src/audit/*` or to any Phase 0 script), with stages
`--dry-run`, `--repro-check`, `--measure-unit`, `--run --confirm-heldout`, `--stats`, `--validity`,
`--collect`, and an internal `--stage embed-worker` run in each family's own environment. Embeddings for
the default output and the chosen readout cell are produced in **one forward pass per (family, variant)**
and verified against the committed Phase 0 caches; per-family batch is the committed one (Mantis 256;
MOMENT and Chronos 64). Twins are skipped only where the frozen twin weight is exactly 1.0 (MOMENT,
Chronos-T5: the fused arm is R alone by construction; recorded as `twin_arm = off_w1`, B(E_rand) = 0).

**Repro checks (run before this commit, PASS; `experiments/logs/phase2_H_repro.log`).** On `ACSF1__f0`
(UCR audit data only, scratch cache): default outputs for all five families vs the committed
`data/emb/ACSF1__f0/<family>__pre.npy` max |diff| = 0; MOMENT L11 and Mantis+ L1 cells vs the committed
B5 blocks max |diff| = 0 and 1.19e-06; R alone vs `results/audit/ACSF1__f0/R.csv` max |diff| = 0; default
and chosen fused rows at the P3 weights vs `results/phase0/p2/p2_cells_<family>.csv` |diff| = 0 in all
10 cells; Hydra/QUANT/MR-Hydra fused arms vs `results/n/units/ACSF1__f0.csv` and
`results/phase0/p3/mrh_units/ACSF1__f0.csv` max |diff| = 0 through the unguarded path those files used;
alone baselines vs `results/phase0/p4/p4_units.csv` max |diff| = 0; the Mantis twin0 default output vs
the committed embedding max |diff| = 0, its default and chosen twin rows vs the committed P2 rows
|diff| = 0, and `p5_late_fusion.run_unit` replayed on the same guarded block vs
`results/phase0/p5/p5_units.csv` (`acc_R`, `acc_enc`, `acc_fuse_0.70`, `acc_stack`) max |diff| = 0 (the
twin builder and the fusion/stacking path are thus reproduced on real data, not only in the dry run).
Guard effect on the comparators
(addendum 3 §8 mandates the guard; those committed rows are unguarded): QUANT 6 components dropped,
accuracy 0.01; MR-Hydra 203 dropped, 0.01; Hydra 0 dropped. The addendum tie rule (smaller ridge strength)
never differed from the repo rule on the repro rows (0 of 10 R-alone and 0 of the tested fused fits).

**Measured unit** (spec §Compute, `experiments/logs/phase2_H_measure.log` and
`experiments/logs/phase2_H_measure.json`; scratch cache `/tmp/opencode/phase2_h/measure`, nothing under
`results/`): the complete H unit on `StarLightCurves__f0`, the most expensive audit-set dataset, 1.5x the
largest H dataset (KeplerLightCurves) under rows x T, 2.1x the rows of the largest H dataset by row count
(ElectricDeviceDetection) and 7.0x KeplerLightCurves' rows — F 1,000 / E 8,236, T 1,024,
3 classes. **wall 1,329.2 s, CPU 3,559.7 s = 0.989 CPU-h (parent 3,066.8 + embedding workers 492.9),
GPU 412.8 s = 0.115 GPU-h**. Components (CPU s): blocks 2,505.7 (component sum R 120.6 + Hydra 1,662.6 +
QUANT 205.5 + MultiRocket 513.2 = 2,501.8, plus 3.9 s timer overhead); workers 492.9 CPU / 412.8 GPU
(Chronos 351.7/338.9, MOMENT 52.3/41.4, 18 Mantis cells 88.9/32.5); scoring 561.1. Prepared widths R 9,975, Hydra 7,048, QUANT 6,374, MultiRocket 48,180,
MR-Hydra 55,051; guard dropped 0 / 120 / 2,620 / 1,499 / 1,796.

**Extrapolation [derived here].** Proxies from `results/p6/heldout_ucr.csv`: rows (encoder and probe
cost; all encoders see 512 samples) and rows x T (rocket blocks). H totals 15,514 rows (1.6797x the
measured unit) and 12,589,929 rows x T (1.3312x). Blocks 2,505.7 x 1.3312 = 3,336 s; scoring
561.1 x 1.6797 = 942 s; workers 492.9 x 1.6797 = 828 s + a fixed per-dataset model-load term of ~109 s
(18 Mantis builds ~4.4 s, MOMENT ~20 s, Chronos ~10 s, measured ACSF1 vs StarLightCurves) x 11 extra
datasets = 1,199 s -> 2,027 s; the validity stage is estimated at ~100 s CPU [derived here];
**CPU estimate 6,405 s = 1.78 CPU-h**. GPU 412.8 x 1.6797 + 11 x 4 = **737 s = 0.205 GPU-h**. Wall
1,329.2 x 1.6797 + 1,199 = **3,432 s ~ 57 min**. Largest single dataset
(KeplerLightCurves): ~1,910 s CPU (0.53 CPU-h) and ~63 s GPU.

**Proposed caps and stop rule.** CPU cap **5.0 CPU-h** (~2.8x the estimate) and GPU cap **1.5 GPU-h**
(~7x the estimate) for item H, a phase-2 item budget (the Phase 0 140 CPU-h / 40 GPU-h envelope is
separate and already reported in X27). Before each dataset the cap check uses the next unit's estimate =
max(largest first-unit prior: 2,100 s CPU / 130 s GPU for the KeplerLightCurves estimate; largest unit
measured so far); the per-dataset charge includes the parent process CPU and the embedding workers' CPU,
and the validity stage is charged after it runs; the cap blocks new datasets only, an in-flight dataset
may finish, and any overrun is reported. A reused embedding sidecar (crash-repair resume) is charged again,
a deliberate conservative overcount. Resumable per dataset through completion markers written after
the four CSV appends (a dataset without a marker has its partial rows removed and is recomputed, logged);
at most one automatic recovery per unit.

**GPU plan.** GPUs 5, 6, 7 only, by UUID (`GPU-21b34dcc-...b99a`, `GPU-7d513fa3-...6c57`,
`GPU-3e8744fb-...b3a4`). Host quirk: the UUID query fails (`nvidia-smi -i <uuid>` returns "Unknown
Error"), so the free check is done **by index** (`nvidia-smi -i 5|6|7`, free = < 1024 MiB used, 0% util)
and the lock is taken by UUID as `results/logs/gpu_locks/<uuid>.lock` (O_EXCL), released in a `finally`;
one job per GPU; GPU seconds are measured in the embedding workers (`torch.cuda.synchronize`) and logged
per family and per dataset. The scored run and the repro/measurement stages take the lock while they embed
(the repro embeds five families plus one Mantis twin on ACSF1); scoring and statistics are CPU-only and
take no lock.

**Execution.** The scored run is launched only after the user confirms the OSF upload, with the exact
command in `experiments/specs/phase2_H.md` (`--run --confirm-heldout --cap-cpu-hours 5.0
--cap-gpu-hours 1.5`). It writes `results/phase2/H/h_*.csv`, appends one `experiments/results.jsonl`
record, and an X29 addendum will record the actual cost. No setting, grid, seed, weight, readout or
dataset list may change; no re-run for a better number.

**Mismatches found against addendum 3 (reported, not silently resolved).** (M1) Addendum 3 §3 says ties
in the ridge-strength LOO "go to the smaller ridge strength"; `PREREGISTRATION.md` line 173 and
`src/audit/probe_linear.py::_select` use the larger α. The script implements the frozen addendum as
written, logs whether the two rules ever differ (0 differences on the repro rows) and reports the
conflict to the orchestrator. (M2) Addendum 3 §3 names 9,996 MiniRocket features; the prepared R width is
9,995 on the audit set after the standardisation floor drops one component; the transformer is unchanged
(`n_kernels=10000`, `random_state=0`) and the prepared width is logged per row.

**Review and status (2026-12-01).** Independent review `experiments/reviews/phase2_H_r1.md`
(mimo-v2.6-pro): CHANGES_REQUIRED, 0 blockers, 4 major (C2 validity gate, frozen-parameter assertions,
repro GPU lock, C3 "best pair" operationalisation) and 10 minor; all were addressed in the script, the
spec and this entry, and `experiments/reviews/phase2_H_r2.md` returns **VERDICT: APPROVE** (13 of 14
resolved; issue 8 was partial and its X29 wording is corrected here; three new minor residuals: a reused
embedding sidecar's CPU is charged again after a crash-repair resume — deliberate and now stated above;
the spec's cap-ratio sentence corrected to 2.8x; the non-confirmatory C3 rows now carry the percentile
interval instead of NaN). The C3 operationalisation is fixed in the spec ("Interpretations fixed before
any score") and is relayed to the Research Director for ratification before `--run`; it changes no
preregistered file. **No held-out score was computed; the scored run is not launched by this entry.**

**Preparation incident (2026-12-01, reported).** While smoke-testing the guards, the implementer's command
line accidentally carried `--confirm-heldout` and invoked `--run`; the process was terminated within about
two minutes, while the first dataset's encoder embeddings were still being computed. **No probe was fitted
and no accuracy, B, G_cond, C1/C2/C3 or validity quantity was computed**; nothing was written under
`results/`, no `experiments/results.jsonl` record was appended, and no completion marker exists. The
partial untracked embedding cache (`data/emb/AconityMINIPrinterLarge__f0`) and the stale GPU lock were
removed, so the authorised run starts from a clean cache. No setting, dataset, weight, readout or budget
changed and the OSF gate stands unchanged; the "run once" budget is untouched because no score exists.

## X30 (2026-12-01): ruling on addendum 3 section 6 and scope of Phase 2
User ruled: (1) addendum 3 section 6 is read literally. Failed validity check makes only C2 "not assessable"; C1 is read and reported (not supported for any of 10 pairs). The strict reading is stated in `reports/paper_phase2_H.md`. (2) W and H2 are not run; C4 and H2 are reported as not run. No setting, dataset or score changed.

## X31 (2026-12-02): addendum 4 (stage 2, H2) frozen; supersedes the X30 "H2 not run" ruling
User authorised the further confirmatory work (2026-12-01 plan; "osf is ok", 2026-12-02). Addendum 4 (`protocol/PREREG-ADDENDUM-4.md`, originally `PREREG-ADDENDUM-4-DRAFT.md`, md5 48463c74ed85c715701d0e9db774ec81, tag `prereg-addendum-4-osf`) was mirrored to OSF before any H2 score. Changes versus addendum 3, made after seeing the H result (disclosed in the paper): H2 is run once as a stage-2 confirmation for Mantis+, MantisV2, Chronos-T5 (clean of UCR exposure; Chronos on 14 datasets, MelbournePedestrian_nmv excluded for documented Monash overlap, an unverified inference [NEEDS INPUT]); MOMENT and Mantis-8M on H2 run as an exploratory family (`--include-exploratory`, fixed here, once); pooling H+H2 is secondary. Validity-check planted-rate prediction for 15 datasets is interpolated (0.937). No weight, readout, Delta or probe setting changes. Caps: 3 CPU-h, 0.5 GPU-h. Also exploratory analyses NB/NC/NE/NFG/ND in reports/new/ (notes XB, XE, XFG, XD) are development-data only.
