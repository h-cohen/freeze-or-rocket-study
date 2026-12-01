# Preregistration addendum 2: recent encoders, new subject-split data, large datasets

Final wording from the paper-writing side, 2026-11-17. To be committed as `PREREG-ADDENDUM-2.md` before
any accuracy, macro-F1, probe output or other score exists for a new encoder or a new dataset. Parent
preregistration `da10ee7` with amendment A17 (`baf6f56`); UEA addendum `53962da` (2026-11-16 21:37
+0200). Nothing here changes either document or any verdict already reported. Places marked ⟨…⟩ are
filled by the implementation side before the commit, without other changes.

## A0. What was known when this was written

**Results.** All results of the audit up to commit `1b048ee`:
- Track A (UCR), Track B (four wearable datasets) and the UEA replication;
- the exploratory analyses X1–X3, B1–B5, C1, C2 and E1–E3;
- the sensitivity analyses SE1–SE4 and the secondary analyses;
- the UEA sensitivity without EigenWorms.

**What had not been computed.** No accuracy, macro-F1, probe output or score of any kind for:
- the new encoders (A1), on any data;
- any block on the new datasets (A2, A3, A4).

**What had been done before this addendum, and nothing beyond it.**
- New encoders: checkpoints downloaded, configs read, and the pretrained model and one twin embedded
  on two existing pilot units (Yoga, uci_har) to check shapes, finiteness and timing
  (`results/logs/new_enc_pilot.log`). No probe was run on these embeddings.
- New datasets: files downloaded; labels, subject IDs, headers, timestamps and published metadata read
  (`reports/new_data_candidates.md`). Label counts were read as annotation counts only.

**Exposure.** Listed for each block. Sources and verbatim quotes, checked against the PDFs, are in
`reports/exposure.md`, section "Addendum 2". "Not named" means that a corpus list does not mention a
dataset; it does not mean that the dataset is absent.

**Families.** Each block (A1, A2, A3, A4) is its own family. Holm correction is applied within a
block as stated, and not across blocks.

**Incomplete blocks.**
- If a dataset or encoder cannot be completed (download, compute or disk), it is reported as not
  completed with the reason, and nothing is substituted for it.
- If a block falls below the minimum stated for it, its tests become descriptive and are reported as
  such.

## A1. Recent encoders (primary block)

**Checkpoints** (frozen; revision pinned).

| Encoder | Source @ revision | Licence | Embedding | Twin |
|---|---|---|---|---|
| Chronos-2 | `amazon/chronos-2` @ `29ec376`; arXiv 2510.15821 | Apache-2.0 | `Chronos2Pipeline.embed`, mean over context-patch tokens (REG and output tokens excluded); 768 per channel | `Chronos2Model(config)`, package initialisation |
| TimesFM-2.5 | `google/timesfm-2.5-200m-pytorch` @ `1d95242` | Apache-2.0 | none documented: mean of final transformer states over non-padded patches; 1,280 per channel | module constructor defaults |
| Toto | `Datadog/Toto-Open-Base-1.0` @ `0411ceb`; arXiv 2505.14766 | Apache-2.0 | none documented: ⟨mean of the final transformer-stack states over observed (non-padded) patches; 768 per channel⟩ | ⟨`Toto(**config)` from the checkpoint's `config.json`, the package's default initialisation, seeded by the twin seed⟩ |

**Considered and not used.**
- UTICA (`fegounna/Utica`): no licence is stated. It also has the Mantis-8M architecture and a
  synthetic corpus of the same kind as Mantis+, so it would add little that Mantis+ does not already
  test.
- TiRex: its licence restricts commercial use.
- Moirai-2: CC BY-NC licence, and its training data are not disclosed.
- ChorusTIC and TimEE: no embedding output.
- Chronicle: the embedding is not released.
- TSPulse: older than MantisV2.

No public model trained for classification or representation that is newer than MantisV2, and has a
stated licence, was found. All three new encoders are forecasting models.

**Input.**
- Each channel is embedded separately and the embeddings are concatenated.
- Series longer than 512 samples are linearly interpolated to 512. Shorter series use the model's own
  padding and mask.
- The width rule, feature preparation, the learned block weight and the twin seeds (0, 7, 42, 123,
  2026) are as in the preregistration, and so is the twin acceptance test.

**Exposure.**
- Chronos-2 (its Table 6) and TimesFM-2.5 (model card) name no UCR, UEA, wearable or new dataset.
- Chronos-2 Table 6 lists "Pedestrian Counts" (Godahewa et al., 2021), the Melbourne source of UCR
  MelbournePedestrian.
- The TimesFM-2.5 card names no pedestrian data. Its "GiftEvalPretrain" collection contains
  pedestrian_counts (our reading of the collection, not the card). The synthetic part of TimesFM-2.5 is
  not enumerated ("Synthetic and augmented data").
- Toto: arXiv 2505.14766 §3.2: "43% of our training mixture contains anonymous observability metrics
  from the Datadog platform"; public data are "the GIFT-Eval Pretrain [1] and Chronos [11]
  collections"; the HF card adds "Synthetic Data: ~1/3 of training data". No UCR, UEA, wearable or new
  dataset is named. Exposure is possible only through those two public collections, and the Datadog
  share is not enumerated.

**Data.**
- Primary: the 96 UCR datasets of the audit set.
- Secondary (descriptive): the 20 UEA datasets, the four Track B datasets and the new datasets of
  A2–A4.

**Hypotheses** (UCR, n = 5, linear probe with learned w, Holm over the three new encoders, α = 0.05):
- **N1.** No new encoder receives "adds beyond MiniRocket" under the preregistered verdict rules. The
  A17.2 column is reported beside it.
- **N2.** For each new encoder, mean B(Hydra) − B(E_pre) > 0 (one-sided).
- **N3.** For each new encoder, mean B(R | E_pre) = acc(R ⊕ E_pre) − acc(E_pre) > 0 (one-sided).
- **N4.** For each new encoder, mean G_cond(w = 0.5) − G_cond(learned w) > 0 (one-sided).

**Reading, fixed in advance.**
- If N1 fails for any new encoder, the paper reports, as a main result, that a current encoder adds
  to MiniRocket.
- N1 is read together with the intervals of B(E_pre) and G_cond. A passed N1 is not described as
  evidence of no gain unless those intervals support it.
- N4 tests whether the fixed weight inflates the conditional gain. Whether it does so through a loss
  caused by the twin is read from B(E_twin) at w = 0.5, which is reported without a test.

**Secondary (descriptive, no tests).** UCR budgets 1, 10, 20 and all labels, and the other data listed
above, each with the full reporting list (A5).

**Power.** The same 96 datasets as the primary analysis, so intervals are expected to be about as wide
(half-width about 0.4 to 0.8 points for G_cond at n = 5).

## A2. New wearable datasets (confirmatory test of the wearable exception)

**Datasets.** None is named in the corpora of Mantis-8M, MOMENT, Chronos-T5, Chronos-2, TimesFM-2.5 or
Toto. Mantis+ and MantisV2 are synthetic only.

| Dataset | Licence | Subjects used | Channels | Rate | Classes | Folds (subjects per fold) |
|---|---|---|---|---|---|---|
| Capture-24 | CC BY 4.0 | P102–P151 (the official held-out group of the dataset's own code), 50 | wrist acc x, y, z | 100 → 50 Hz | 6 (Willetts 2018 scheme) | [10, 10, 10, 10, 10] |
| HHAR | CC BY 4.0 | 9 | phone accelerometer x, y, z (all 8 phones) | each device 50–200 → 50 Hz | 6 | [3, 3, 3] |
| PAMAP2 | CC BY 4.0 | 8 (101–108) | acc ±16 g and gyro on 3 IMUs (18) | 100 → 50 Hz | 12 protocol activities | [2, 2, 2, 2] |

- **PAMAP2.**
  - The frozen configuration lists PAMAP2 as a replacement with folds [3, 3, 3]. Here it is used as a
    new dataset, not as a replacement.
  - Subject 109 is excluded because its protocol data hold one activity (24 windows) and cannot enter
    a multi-class fold. The folds are therefore [2, 2, 2, 2].
  - This decision is made from metadata only.
- **HHAR.** The subject is the user. Windows from different phones of one user stay in that user's
  fold. Device differences are part of the data and are not corrected.
- **Capture-24.**
  - The 600-window cap per subject samples across the whole recorded day without looking at labels.
  - Classes with fewer than 5 pure fit windows in a fold are dropped by the existing rule, and the
    number dropped is reported.
- **RealWorld-HAR 2016** is not used, because no licence is stated.

**Protocol.** Track B, unchanged:
- 128-sample windows; single-label windows only;
- subject-disjoint folds fixed by a seeded shuffle (fold seed 20261111) before any model runs;
- a cap of 600 windows per subject, drawn without labels;
- z-normalisation per window;
- macro-F1; n = 5; linear probe with learned w;
- every block: the five primary encoders, the three new ones, the reference blocks and the planted
  blocks.

**Hypothesis W1.** For each of Mantis-8M, Mantis+ and MantisV2 on each new dataset, mean B(E_pre) > 0.
- One-sided.
- Paired bootstrap clustered by held-out subject (2,000 resamples, subjects pooled over folds).
- Holm-corrected over the 9 encoder × dataset tests at α = 0.05.

**Reading, fixed now.**
- W1 holds for at least two of the three encoders on at least two of the three datasets: the
  exception generalises to new wearable data.
- No test is significant: the exception does not generalise beyond HARTH, MHEALTH and WISDM.
- Anything else: undecided.

**Descriptive.**
- All encoders, old and new: acc(R), acc(E_pre), B(E_pre), B(E_twin), G_cond, B(Hydra) and chance
  macro-F1.
- The same with MiniRocket computed per channel and concatenated, as in X3a.

### A2b. Question Q-W2: does the gain need unseen subjects?

**Design.** The same windows, re-split into five seeded folds by window instead of by subject, with fit
and evaluation sizes matched to the subject split.

**Statistic.**
- D is the mean of B(E_pre) over the three Mantis encoders and the three new datasets.
- Compute D_window and D_subject, and a 95% bootstrap interval of the ratio D_window / D_subject.
- Resample subjects for the subject split and windows for the window split, independently.

**Reading.**
- Interval entirely below 0.5: unseen subjects carry the exception.
- Interval entirely at or above 0.5: they do not.
- Interval contains 0.5, or the interval of D_subject includes 0: undecided.

**Power.**
- Capture-24 (50 subjects): the subject-clustered intervals should be about as wide as on HARTH and
  MHEALTH (±1 to ±2 macro-F1 points).
- HHAR (9 subjects) and PAMAP2 (8 subjects): the intervals will be wider, and a failed test there is
  weak evidence of no gain.

## A3. Subject-split data that is not motion (question Q-S1)

| Dataset | Licence | Unit | Signal | Label | Length | Folds |
|---|---|---|---|---|---|---|
| PTB-XL | CC BY 4.0 | patient (14,627) | 12-lead ECG, 100 Hz | diagnostic superclass; single-label records only (16,244; 5 classes) | 1,000 samples (10 s) | the official `strat_fold` values paired as {1,2}, {3,4}, {5,6}, {7,8}, {9,10}; patient-disjoint |
| Sleep-EDF Expanded, sleep cassette | ODC-By 1.0 | subject (78) | EEG Fpz-Cz, 100 Hz | 5 AASM stages (R&K 3 and 4 merged; M and ? dropped) | 30-s epochs, 3,000 samples | [16, 16, 16, 15, 15] |

**Settings.**
- **Sleep-EDF:**
  - epochs within 30 min of the first and last sleep epoch;
  - a cap of 600 epochs per subject drawn without labels;
  - both nights of a subject in one fold.
- **PTB-XL:** the fit set is capped at 10,000 records (seed 0), with no per-patient cap.
- **Metric:** macro-F1 for both, with accuracy as secondary; n = 5; linear probe with learned w.
- **Input:**
  - MiniRocket and the reference blocks use the native length.
  - The encoders follow the A1 input rule, so Sleep-EDF epochs reach them as a 512-sample resample.
    This removes content above about 8.5 Hz, including sleep spindles, and disadvantages the encoders.
  - As a descriptive check, B(E_pre) is also reported against MiniRocket computed on the same
    512-sample resample.

**Exposure.**
- PTB-XL is not named in any corpus.
- Sleep-EDF is in Mantis-8M's corpus: arXiv 2502.15637 v1 §2.4 names "SleepEEG (Kemp et al., 2000)".
  Kemp et al. (2000) is the reference that Sleep-EDF asks users to cite; the identification of SleepEEG
  with Sleep-EDF is ours, not the paper's words.
- Sleep-EDF is not named by MOMENT, Chronos-T5, Chronos-2, TimesFM-2.5 or Toto.
- MOMENT contains other ECG data (TSB-UAD ECG, MITDB, SVDB; UCR and UEA ECG sets). Mantis-8M names "ECG
  (Clifford et al., 2017)", the PhysioNet/CinC 2017 challenge data.

**Q-S1.** Do the Mantis encoders add to MiniRocket here?
- **Test:** mean B(E_pre) = 0, two-sided, with a subject- or patient-clustered bootstrap.
- **Holm over 5 tests:** Mantis-8M, Mantis+ and MantisV2 on PTB-XL; Mantis+ and MantisV2 on Sleep-EDF.
- **Mantis-8M on Sleep-EDF** is exposed. It is reported separately, without a test.

**Reading, fixed in advance.**
- B(E_pre) > 0 for at least two Mantis encoders on PTB-XL and for both unexposed Mantis encoders on
  Sleep-EDF: subject-split data in general, not motion signals, carry the exception.
- No test significant on either dataset, with every 95% interval below +1 point: motion signals are
  the more likely reason.
- Otherwise undecided.

## A4. Large datasets (MONSTER)

**Selection.** Fixed from metadata only, as listed in `reports/new_data_candidates.md`.
- **Included:** 22 datasets, with 20 distinct sets of series because the two label variants of each
  S2Agri set share their series: ⟨AudioMNIST, AudioMNIST-DS, CornellWhaleChallenge, CrowdSourced,
  DREAMERA, DREAMERV, FruitFlies, InsectSound, LakeIce, LenDB, MosquitoSound, S2Agri-17, S2Agri-34,
  S2Agri-10pc-17, S2Agri-10pc-34, STEW, TimeSen2Crop, Tiselac, Traffic, USCActivity, WhaleSounds,
  WISDM2⟩.
- **Excluded:**
  - Opportunity, PAMAP2, Skoda and FordChallenge: above 300,000 channel-series under the caps;
  - UCIActivity: it is UCI HAR, which is in Mantis-8M's corpus and already in Track B;
  - WISDM: already in Track B;
  - Pedestrian: its source is in the Chronos corpora and in UCR.

**Protocol.**
- Fold 0 of each dataset's official 5-fold split, grouped by subject or geography where MONSTER
  defines the folds that way.
- The evaluation set is capped at 10,000 series by a seeded random subset (seed 0). The fit set is the
  complement of the evaluation fold, capped at 5,000 series (seed 0).
- n = 5 and n = 20; linear probe with learned w.
- Blocks: the five primary encoders and their twins, reference blocks and planted blocks. The new
  encoders are descriptive.
- Series longer than 512 samples reach the encoders interpolated, for AudioMNIST about 94-fold.
- For the six datasets longer than 2,048 samples, B(E_pre) is also reported, descriptively, against
  MiniRocket computed on the 512-sample interpolation.

**Hypothesis M1.** No primary encoder receives "adds" on the pooled set at n = 5.
- The dataset is the unit.
- The verdict rules are those of UCR, including A17.2.
- Holm over five.
- The two label variants of an S2Agri set count as two datasets, as listed.

**Exposure.** InsectSound overlaps UCR InsectWingbeatSound (Mantis-8M, MOMENT). The other datasets are
not named in any corpus.

**Power.**
- With 22 datasets, intervals are expected to be about 2.1 times as wide as on the 96 UCR datasets
  (√(96/22)), as on UEA.
- The smallest detectable G_cond is about one point, and H1-type outcomes are read as on UEA.
- If fewer than 10 datasets complete, M1 becomes descriptive.

**Storage.** Embeddings are stored as computed (float32).

## A5. Reporting list (all blocks)

**Per encoder and dataset group:**
- acc(R), acc(E_pre), acc(E_twin), acc(R ⊕ E_pre), acc(R ⊕ E_twin);
- G_alone, G_cond, B(E_pre) and B(E_twin), with percentile and BCa intervals;
- raw and Holm p, and both verdict columns where verdicts are issued;
- the mean chosen w for pretrained encoders and for twins.

**Controls:**
- B of Hydra, QUANT and MR-Hydra;
- the planted-block curve;
- whether the positive control is detected. "Does not add" is issued only where it is detected.

**Also:** per-dataset CSVs, chance level per dataset, the number of classes dropped by the
minimum-count rule, and embedding time per encoder.

## Analyses not covered by this addendum

Part B of the steering message runs on data already seen and is exploratory:
- the finer w grid;
- the nonlinear probes;
- the alternative twin controls;
- the intermediate layer;
- MiniRocket seeds;
- the net-effect test;
- the earlier encoder (T12).
