# Preregistration addendum: replication on the UEA multivariate archive

Wording approved by the paper-writing side on 2026-11-16. Parent preregistration: `da10ee7`, with
amendment A17 (`baf6f56`).

## 1. Purpose

To test, on data that played no part in forming them, the main statements of the UCR audit:
- that the encoders tested add little to MiniRocket;
- that a block without pretraining adds more;
- that MiniRocket adds to each encoder;
- that a fixed block weight produces an apparent gain through the loss caused by the random twin.

A second purpose is to learn whether the gains seen on wearable data go with multichannel input.

## 2. What was known when this was written

- **Results:** all Track A (UCR) and Track B (wearable) results of the audit, up to commit `5e2fca0`.
  These include the exploratory analyses B1–B5, C1, C2 and E1–E3, the sensitivity analyses SE1–SE4,
  and the secondary analyses.
- **UEA data:** there was no UEA accuracy or probe output. UEA data were downloaded and their
  metadata were read: length, channels, class counts and sizes. No UEA embedding of any kind had
  been computed (no encoder, twin, MiniRocket or reference block), so none had been probed.
- **Exposure:**
  - Mantis-8M was pretrained on a corpus that includes UEA training series, all datasets except
    EigenWorms and InsectWingbeat (arXiv 2502.15637 v1).
  - MOMENT was pretrained on the training splits of 29 of the 30 UEA datasets (arXiv 2402.03885,
    Table 16).
  - Mantis+, MantisV2 and Chronos-T5 have no documented exposure.
  - Exposure works against H1 for Mantis-8M and MOMENT.

## 3. Data

**Source:** the 30 datasets of the UEA archive, with their official train and test splits.

**Inclusion rule.** A dataset is included if all of the following hold:
- equal-length series;
- no missing values;
- length at least 16;
- at least 5 training series in every class;
- (number of training series + number of test series) × number of channels ≤ 100,000. Each series
  counts once per channel, as one univariate series, because encoders embed each channel separately.
  The counts are those of the official train and test splits.

The rule was fixed from metadata only.

**Included: 20 datasets.**

ArticularyWordRecognition, AtrialFibrillation, BasicMotions, Cricket, EigenWorms, Epilepsy, ERing,
EthanolConcentration, FingerMovements, HandMovementDirection, Heartbeat, Libras, LSST, MotorImagery,
NATOPS, PhonemeSpectra, RacketSports, SelfRegulationSCP1, SelfRegulationSCP2, UWaveGestureLibrary.

**Excluded: 10 datasets.**

| Datasets | Reason |
|---|---|
| CharacterTrajectories, InsectWingbeat, JapaneseVowels, SpokenArabicDigits | unequal length |
| PenDigits | length 8 |
| Handwriting, StandWalkJump | smallest class has 2 and 4 training series |
| DuckDuckGeese, PEMS-SF, FaceDetection | size rule |

## 4. Protocol

The protocol is identical to Track A of the preregistration (`da10ee7`) with amendment A17, except:
- **Channels, as on Track B:**
  - MiniRocket uses its native multichannel kernels.
  - Each encoder embeds every channel separately, and the embeddings are concatenated.
  - The width rule of the preregistration applies to pretrained and twin alike.
- **Score:** accuracy.

**Primary setting:** 5 labels per class, 10 support draws, and the linear probe with learned block
weight. The same five encoders and the same five twin seeds are used. The positive control (Hydra)
and the planted blocks (γ ∈ {0, 0.5, 1, 2, 4, 8}) run through the same pipeline.

## 5. Hypotheses

**Tests and intervals.** All tests use the dataset as the unit and the paired sign-flip permutation
test (100,000 flips) on the mean over datasets. Intervals are percentile and BCa bootstrap
intervals over datasets (10,000 resamples).

**H1. No encoder adds to MiniRocket.**
- **Statement:** no encoder of the primary family receives the verdict "adds beyond MiniRocket"
  under the preregistered verdict rules.
- **Rule:** two-sided test of mean G_cond = 0, Holm over the five encoders, α = 0.05, and mean
  G_cond ≥ 1 point.
- **Decision:** on the preregistered verdict column. The A17.2 column is reported beside it.
- **Failure:** H1 fails if at least one encoder receives "adds".

**H2. Hydra adds more than each encoder.**
- **Statement:** for each encoder, the mean of B(Hydra) − B(E_pre) > 0.
- **Test:** one-sided, Holm over the five encoders, α = 0.05.

**H3. MiniRocket adds to each encoder.**
- **Statement:** for each encoder, the mean of acc(R ⊕ E_pre) − acc(E_pre) > 0.
- **Test:** one-sided, Holm over the five encoders, α = 0.05.

**H4. A fixed block weight produces the gain through the twin.**
- **H4a.** For MOMENT-1-large and Chronos-T5-large: mean of G_cond(w = 0.5) − G_cond(learned w) > 0.
  One-sided, Holm over these two encoders.
  - The three Mantis encoders are reported without a hypothesis.
  - Reason: on UCR this difference was +0.04 to +0.08 for them, against +2.11 and +3.27 for MOMENT
    and Chronos.
- **H4b.** For each of the five encoders, with w = 0.5: mean B(E_twin) < 0. One-sided.
  - Mantis-8M and Mantis+ share their twins and so give one test.
  - So Holm is over four tests.

**Q6. Do the Mantis encoders add to MiniRocket on multichannel data?**
- **Test:** for Mantis-8M, Mantis+ and MantisV2, a two-sided test of mean B(E_pre) = 0 (learned w),
  Holm over the three encoders.
- **Status:** a question, with no predicted direction.
- **Reading, fixed in advance:**
  - **B(E_pre) > 0 for at least two of the three:** multichannel input is enough for these encoders
    to add to MiniRocket, without unseen subjects. H1 may fail at the same time; if so, that is
    reported as the main result of the replication.
  - **No Mantis encoder differs from zero, and every 95% interval lies below +2 points:**
    multichannel input alone does not reproduce the wearable gains, which were +2.6 to +7.3
    macro-F1 points. Unseen subjects or signal type remain as candidates.
  - **Anything else:** undecided.

**No nonlinear hypothesis.**
- The TabPFN version used subsamples input columns above 768 per ensemble member. It therefore
  cannot be given the full MiniRocket features.
- With reduced features, its baseline was nine points below the linear probe on UCR.
- If a nonlinear probe is run on UEA, it is exploratory.

## 6. What is reported whatever the outcome

**For every encoder:**
- acc(R), acc(E_pre), acc(E_twin), acc(R ⊕ E_pre) and acc(R ⊕ E_twin);
- G_alone and G_cond;
- B(E_pre) and B(E_twin), with intervals;
- both verdict columns;
- the mean chosen weight.

**Controls:**
- B of Hydra, QUANT and MR-Hydra;
- the planted-block curve.

The verdict "does not add" is issued only if the positive control is detected.

**EigenWorms** is among the 20 datasets. It is the only one Mantis-8M was not exposed to. Its result
is shown separately, without a test.

## 7. Power

- **Interval width:** with 20 datasets the intervals will be about twice as wide as on the 96 UCR
  datasets.
- **Consequences:**
  - The smallest conditional gain that can be told from zero is about one point.
  - The verdict "does not add" (a 90% interval inside ±1 point) will be hard to reach.
  - H1 can hold simply because the test is weak.
- **How H1 will be reported:** together with the intervals of B(E_pre) and G_cond. A passed H1 will
  not be described as evidence of no gain unless the intervals support it.
- **Better-powered tests:** H2 and H3 concern effects that were 1 to 7 points on UCR.

## 8. Other analyses

These are exploratory and labelled so:
- label budgets other than 5;
- SE1–SE4 analogues;
- the reconstruction analysis;
- any nonlinear probe on UEA.
