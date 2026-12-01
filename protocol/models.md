# Models (plan section 5)

All encoders frozen; no fine-tuning. Checkpoints downloaded 2026-11-13 from Hugging Face into
`/mnt5/home/hadar/.cache/huggingface` (`HF_HOME`). Twin acceptance tests: `tests/test_encoders.py`
(Mantis family, core env) and `tests_moment/test_moment.py` (MOMENT env); per-model details in
`results/models/twins_<name>.json`.

| Name | Checkpoint @ revision | Class / package | Licence | Params | Embedding width per channel | safetensors SHA-256 |
|---|---|---|---|---|---|---|
| MOMENT (primary) | `AutonLab/MOMENT-1-large` @ ca58581b | `momentfm.MOMENTPipeline` (momentfm 0.1.4, `.venv-moment`), task `embedding` | MIT | 341,240,320 (encoder-only, embedding task) | 1,024 | `a56928052ac6f5d09b97c3834bea6ce3aef9f02b513b5fac98954e7377801572` |
| Mantis | `paris-noah/Mantis-8M` @ bc7d5ab4 | `mantis.architecture.MantisV1` (mantis-tsfm 1.1.0) | Apache-2.0 | 8,103,936 | 256 | `d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8` |
| Mantis+ | `paris-noah/MantisPlus` @ c379ffe7 | `mantis.architecture.MantisV1` | Apache-2.0 | 8,103,936 | 256 | `4106cf64e46a42ddb61c87669dd7b3fdbde1a9876bb11e6919cfc1f5e5861f18` |
| MantisV2 | `paris-noah/MantisV2` @ 8f6ca35c | `mantis.architecture.MantisV2` (different architecture class: rotary attention, RMS-type norms) | Apache-2.0 | 4,188,672 | 256 | `49d46d9a49cccdc87c46f4e0088fa52c0a6ef7eb4c13de5cc9815426b7b17ab1` |
| Chronos (added, A13) | `amazon/chronos-t5-large` @ 0e46c9c7 | `chronos.ChronosPipeline` (chronos-forecasting 2.3.2, transformers 5.23, `.venv-chronos`) | Apache-2.0 | 708,963,328 (encoder-decoder) | 1,024 | `dad1e592a5ba771788d47fd3868f174eeb07e7ca0c4d6dc5ab77674952f452e1` |
| MOMENT-1-small (SE4 only) | `AutonLab/MOMENT-1-small` @ 411e2882 | `momentfm.MOMENTPipeline` | MIT | 35,337,408 | 512 | `785e6c6f57ffa7cac7e2a1fff6369618d49f2f441563ddea76c866231e5aa877` |
| TS2Vec (in-domain reference) | trained per unit | official code @ b0088e14 (`third_party/ts2vec`) | MIT | — | 320 | — |

The mantis-tsfm README (github.com/vfeofanov/mantis) states that Mantis-8M and MantisPlus load with
`MantisV1` and MantisV2 with `MantisV2`. Its `from_pretrained` is an instance method that keeps the
instance's default output (final transformer layer, CLS token), which is the "default output of
transform" used here.

## Input rules (section 5.2)

- All: series z-normalised per channel (section 6.2); each channel encoded separately, embeddings
  concatenated. Track B: if the concatenated width exceeds 4,096, pretrained and twin embeddings alike
  are reduced to min(1,024, n_fit − 1) PCs fitted on F (MOMENT-large: 6 × 1,024 = 6,144 on UCI HAR/HARTH,
  15,360 on MHEALTH, 3,072 on WISDM; Mantis: ≤ 3,840, never reduced).
- MOMENT: T < 512 → left-pad with zeros, `input_mask` 0 on padding; T > 512 → linear interpolation to 512
  (`torch.nn.functional.interpolate`, `align_corners=False`); embedding = `embedding` task output (mean
  over unmasked patches; RevIN instance normalisation inside the model).
- Mantis family: linear interpolation to 512 (same call); the model's internal scaling is kept.
- Chronos: T > 512 → linear interpolation to 512; T ≤ 512 unchanged; Chronos mean scaling + quantisation; embedding = mean of final encoder states over the T context tokens (EOS excluded).

## Random twins (5 per architecture, seeds 0, 7, 42, 123, 2026)

- Mantis family: `cls(**config)` under `torch.manual_seed(seed)`, config = the checkpoint's
  `config.json` filtered to the constructor's arguments (the same filtering `from_pretrained` applies;
  ignored keys: Mantis-8M `debugging`; MantisPlus `kernel_size` (null), `no_diff_operator` (false),
  `no_scalars` (false), `output` ("cls_token"), `patch_length_oriented` (false); MantisV2 none). Parameter names and shapes
  match the checkpoint (asserted).
- MOMENT: `MOMENTPipeline(config, model_kwargs={"task_name": "embedding"})` under
  `torch.manual_seed(seed)`; the T5 encoder gets Hugging Face's T5 initialisation, the patch embedding
  momentfm's own. No checkpoint state is loaded.
- Chronos: `AutoModelForSeq2SeqLM.from_config(config)` under `torch.manual_seed(seed)` (Hugging Face T5
  initialisation), wrapped in `ChronosModel` with the checkpoint's tokenizer config. No checkpoint state.
- Acceptance (passed): every parameter tensor of every twin differs from the checkpoint; every
  parameter tensor differs between twins except tensors the default initialisation sets to a constant:
  - Mantis-8M / Mantis+: all LayerNorm weights (1) and biases (0) — 70 tensors, incl. `prj.0`
    (LayerNorm of the projection head).
  - MantisV2: LayerNorm weights/biases of the token generator and `prj.0`, and the transformer's
    `norm1.scale` / `norm2.scale` (RMS-norm scales, 1) — 58 tensors.
  - MOMENT-1-large: the 50 T5 `layer_norm.weight` tensors (1). MOMENT-1-small: 18.
  - Chronos-T5-large: the 122 T5 `layer_norm.weight` tensors (1), encoder and decoder (of 509) (`results/models/twins_chronos-t5-large.json`; `tests_chronos/`).
  - Fixed buffers (not weights; identical by construction): Mantis `scalar_encoders.*.scales`,
    positional-encoding tables; MOMENT `patch_embedding.position_embedding.pe`.
- Embeddings are deterministic for a fixed input (`eval()`, no dropout; asserted).
- Mantis-8M and Mantis+ share the architecture class (`MantisV1`) and every parameter shape, so twin(seed)
  is the same network for both: their twin embeddings are bit-identical (checked on the pilots,
  2026-11-13), and the two encoders share one random-init baseline. This follows from the twin
  definition (same architecture, random init, same seeds) and is not a defect. Their G_cond values
  differ only through the pretrained arm.

## Exposure

`data/exposure.csv` (`scripts/00_exposure.py`): MOMENT and MOMENT-small exposed to all UCR datasets
(training splits of the UCR/UEA archive in the Time Series Pile), unknown for Track B; Mantis-8M exposed
to UCR and UCI HAR (named in its corpus), unknown for MHEALTH, HARTH, WISDM; Mantis+ and MantisV2 clean
(synthetic CauKer corpus only). Descriptive only (section 7.3.6).
