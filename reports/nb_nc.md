# NB and NC: nested LODO and bounded-gain analyses (EXPLORATORY, not confirmatory)

All numbers are [derived here] from committed/produced CSVs on the 96 UCR development datasets (n = 5 labels per
class, linear kernel-ridge probe, B in accuracy points). Scripts `scripts/paper/nb_nested_lodo.py` and
`scripts/paper/nc_equivalence.py`; deviation note `reports/new/XB_deviation.md`. Held-out H, H2, W not read. These
remain development numbers: the P2 grid, P1/P4 and the dataset set are not nested.

## NB. Nested leave-one-dataset-out (source `results/new/nested_lodo/nb_summary.csv`)
Mean B(E_pre) in points with 95% BCa interval over the 96 datasets (10,000 resamples, seed 20261111). Nested: for each
dataset d, weight (P3 L4(a), `results/phase0/p3/p3_loo_choices.csv`) and readout cell (P2 rule) selected on the other 95.

| Encoder | w | Default, non-nested | Default, nested | Chosen, non-nested | Chosen, nested | Chosen cell (full / LOO differs on) |
|---|---|---|---|---|---|---|
| MOMENT | 0.90 | +0.137 [-0.040, +0.286] | +0.137 [-0.040, +0.286] | +0.189 [+0.024, +0.339] | +0.189 [+0.024, +0.339] | L11_mean / 0 of 96 |
| Mantis-8M | 0.75 | +0.705 [+0.331, +1.166] | +0.705 [+0.331, +1.166] | +0.879 [+0.557, +1.313] | +0.799 [+0.486, +1.222] | L1_mean / 2 of 96 |
| Mantis+ | 0.90 | +0.284 [+0.058, +0.522] | +0.284 [+0.058, +0.522] | +0.592 [+0.380, +0.867] | +0.592 [+0.380, +0.867] | L1_mean / 0 of 96 |
| MantisV2 | 0.75 | +0.541 [+0.154, +0.914] | +0.541 [+0.154, +0.914] | +1.064 [+0.655, +1.527] | +1.064 [+0.655, +1.527] | L1_mean / 0 of 96 |
| Chronos | 0.90 | +0.434 [+0.239, +0.680] | +0.434 [+0.239, +0.680] | +0.476 [+0.273, +0.726] | +0.476 [+0.273, +0.726] | L23_mean / 0 of 96 |

Findings. (i) The L4(a) LOO weight equals the frozen weight for all 96 held-out datasets for every encoder, so
nesting the weight changes nothing and default nested = default non-nested exactly. (ii) The readout cell choice is
also stable: it differs from the full-data choice on 2 of 96 datasets for Mantis-8M only (L3_mean instead of L1_mean)
and on none for the other four; only Mantis-8M's chosen B moves (+0.879 to +0.799). (iii) Residual optimism of
selection is therefore small in this design, but the weight was chosen on the default readout and the cell grid is
not nested (see deviation note). Per-dataset values: `nb_per_dataset.csv`; cell counts: `nb_cell_choice_counts.csv`.

## NC. Bounded gain, H0: B >= Delta (source `results/new/equivalence/nc_tests.csv`, `nc_smallest_delta.csv`)
One-sided sign-flip (100,000 flips) on Delta - B, Holm over the five encoders per Delta; upper end of the BCa
interval at the Holm level (addendum 3 section 5 convention). "Shown below Delta" needs Holm p < 0.05 (and, for the
BCa column, upper end < Delta). Smallest Delta on a 0.01-point grid.

**Protocol weights, default readout**

| Encoder | mean B | p Holm (0.5 / 0.75 / 1.0) | Holm-level BCa upper (rank-dependent, at 0.5 / 0.75 / 1.0) | Smallest Delta shown (sign-flip Holm / BCa Holm / both) |
|---|---|---|---|---|
| MOMENT | +0.137 | 0.0000 / 0.0000 / 0.0000 | 0.330 / 0.330 / 0.330 | 0.34 / 0.33 / 0.34 |
| Mantis-8M | +0.705 | 1.0000 / 0.4180 / 0.0848 | 1.166 / 1.166 / 1.166 | 1.06 / 1.17 / 1.17 |
| Mantis+ | +0.284 | 0.1408 / 0.0003 / 0.0000 | 0.600 / 0.600 / 0.600 | 0.56 / 0.61 / 0.61 |
| MantisV2 | +0.541 | 1.0000 / 0.2957 / 0.0204 | 0.969 / 0.969 / 0.969 | 0.94 / 0.97 / 0.97 |
| Chronos | +0.434 | 0.8385 / 0.0082 / 0.0000 | 0.731 / 0.731 / 0.731 | 0.68 / 0.74 / 0.74 |

**Protocol weights, chosen readout (P2)**

| Encoder | mean B | p Holm (0.5 / 0.75 / 1.0) | Holm-level BCa upper (rank-dependent, at 0.5 / 0.75 / 1.0) | Smallest Delta shown (sign-flip Holm / BCa Holm / both) |
|---|---|---|---|---|
| MOMENT | +0.189 | 0.0006 / 0.0000 / 0.0000 | 0.385 / 0.385 / 0.385 | 0.38 / 0.39 / 0.39 |
| Mantis-8M | +0.879 | 1.0000 / 1.0000 / 0.5393 | 1.379 / 1.379 / 1.379 | 1.26 / 1.38 / 1.38 |
| Mantis+ | +0.592 | 1.0000 / 0.3152 / 0.0016 | 0.938 / 0.938 / 0.938 | 0.86 / 0.94 / 0.94 |
| MantisV2 | +1.064 | 1.0000 / 1.0000 / 0.6123 | 1.527 / 1.527 / 1.527 | 1.44 / 1.53 / 1.53 |
| Chronos | +0.476 | 1.0000 / 0.0359 / 0.0001 | 0.804 / 0.804 / 0.804 | 0.74 / 0.81 / 0.81 |

**Learned-w secondary probe** (source `results/stats/per_dataset_trackA_n5.csv`)

| Encoder | mean B | p Holm (0.5 / 0.75 / 1.0) | Holm-level BCa upper (rank-dependent, at 0.5 / 0.75 / 1.0) | Smallest Delta shown (sign-flip Holm / BCa Holm / both) |
|---|---|---|---|---|
| MOMENT | -0.279 | 0.0001 / 0.0000 / 0.0000 | 0.149 / 0.149 / 0.149 | 0.14 / 0.15 / 0.15 |
| Mantis-8M | +0.405 | 0.3674 / 0.1042 / 0.0149 | 0.968 / 0.968 / 0.968 | 0.86 / 0.97 / 0.97 |
| Mantis+ | -0.341 | 0.0005 / 0.0000 / 0.0000 | 0.189 / 0.212 / 0.212 | 0.16 / 0.19 / 0.19 |
| MantisV2 | +0.161 | 0.2434 / 0.0350 / 0.0019 | 0.726 / 0.726 / 0.726 | 0.72 / 0.73 / 0.73 |
| Chronos | -0.306 | 0.0003 / 0.0000 / 0.0000 | 0.190 / 0.171 / 0.171 | 0.16 / 0.20 / 0.20 |

Positive control, Hydra added to R at w = 0.50 (`results/n/units`, `nc_hydra_reference.csv`): mean B = +1.236
points, 95% BCa [+0.772, +1.950], two-sided sign-flip p = 1.0e-05 (unadjusted,
reference only). Its upper end 1.95 exceeds every Delta tested, so no bounded-gain claim is made for Hydra, as
expected; its lower end is above 0, so the procedure detects a real gain.

Findings. At Delta = 1.0 (the addendum 3 margin) the gain is shown below Delta (Holm p and BCa) at the protocol
default for MOMENT, Mantis+, MantisV2 and Chronos but not Mantis-8M (Holm p = 0.085); at the chosen readout it is shown
for MOMENT, Mantis+ and Chronos but not for Mantis-8M or MantisV2. At Delta = 0.5 only MOMENT is shown below at either
readout. At Delta = 0.75 MOMENT, Mantis+ and Chronos are shown at the default readout (both rules); at the chosen readout only MOMENT is shown
under both rules (Chronos by sign-flip only). The Holm family is five tests (one per encoder), not the ten of the confirmatory family.
