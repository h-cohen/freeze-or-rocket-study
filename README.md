# Frozen Time-Series Foundation Models Do Not Beat MiniRocket at Few Labels

Private study repository (full history, run logs, advisor notes) for *Frozen Time-Series Foundation Models Do Not Beat MiniRocket at Few Labels: An Audit with
Random-Weight Twins and Preregistered Fusion Tests* (Hadar Cohen, Tel Aviv University).

Eight frozen time-series foundation models (MOMENT-1-large, Mantis-8M, Mantis+, MantisV2, Chronos-T5-large, Chronos-2,
TimesFM-2.5-200M, Toto-Open-Base-1.0) are compared with MiniRocket on 96 UCR datasets. MiniRocket is more accurate under a
shared ridge classifier (by 3.9 to 9.6 points at five labels per class) and when each encoder uses its authors' classifier
(by 2.0 to 12.0 points). Fused with MiniRocket, the encoders add at most about one point.

- Public release: https://github.com/h-cohen/freeze-or-rocket
- Paper: `paper/main.pdf` (source `paper/main.tex`; build with `make -C paper`)
- Preregistration, addenda and deviation log: `protocol/` (mirror: https://osf.io/f94dx/)

## Layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX source, bibliography, figures |
| `src/freeze_or_rocket/` | Library: data loaders, encoder blocks, linear and nonlinear probes, statistics |
| `scripts/` | Experiment and table scripts, numbered by pipeline stage; `scripts/paper/` holds the paper-level analyses |
| `configs/study.yaml` | Frozen study constants |
| `results/` | Result CSVs behind every table and figure (large arrays excluded) |
| `protocol/` | Preregistration, addenda, deviation log, model and dataset notes |
| `data/` | Dataset eligibility, exposure audit, UCR dataset summary |
| `tests/` | Unit tests |
| `requirements/` | Pinned environments (core, MOMENT, Chronos) |
| `notes/` | Advisor notes and summaries (study only) |
| `reports/` | Internal analysis reports (study only) |

## Paper results to files

| Result | Script | Output |
|---|---|---|
| Encoders versus MiniRocket, shared classifier, all budgets and benchmarks | `scripts/paper/s1_standalone.py` | `results/standalone/`, `paper/figures/standalone.pdf` |
| Encoders with their authors' classifier (RF / SVM) | `scripts/paper/s2_native_heads.py`, `scripts/paper/s2c_minirocket_full_heads.py` | `results/native_heads/per_dataset_raw*.csv` |
| Summary of the above and reproduction of published accuracies | `scripts/paper/s2b_native_summary.py` | `results/native_heads/standalone_native.csv`, `reproduction.csv` |
| Critical-difference diagrams; where the encoders win | `scripts/paper/s3_cd_winners.py` | `results/standalone/cd_*.csv`, `winners_*.csv`, `paper/figures/cd_*.pdf` |
| Feature-extraction cost | `scripts/paper/s4_cost.py` | `results/cost/` |
| Fusion on 96 UCR datasets | `scripts/03_stats.py` | `results/stats/primary_trackA.csv`, `results/headline.csv` |
| Headline figure | `scripts/16_headline_figure.py` | `paper/figures/headline.pdf` |
| Twin lesson figure, fixed-weight sensitivity | `scripts/16b_twin_figure.py`, `scripts/07_stage2.py` | `paper/figures/twin.pdf`, `results/sensitivity.csv` |
| Nonlinear probe | `scripts/03_stats.py` | `results/stats/nonlinear_trackA.csv` |
| Power analysis | `scripts/paper/p1_power.py` | `results/phase0/p1/` |
| Held-out replication | `scripts/paper/phase2_h.py`, `scripts/paper/phase2_h2.py` | `results/phase2/` |
| Held-out collection | `scripts/26_p6_heldout.py` | `results/p6/` |
| UEA, recent encoders, MONSTER, wearables | `scripts/17_uea_stats.py`, `scripts/19_a1_stats.py`, `scripts/24_a4_stats.py`, `scripts/20_a2_stats.py` | `results/uea/`, `results/a1/`, `results/a4/`, `results/a2/` |
| Illustrative figures | `scripts/paper/make_illustrative_figures.py` | `paper/figures/fig*` |

Raw data and embedding caches are not tracked; the scripts download the public datasets and checkpoints. The per-unit audit
outputs (`results/audit/`, about 760 MB) are not included; `scripts/02_audit.py` regenerates them.

## Setup

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements/requirements-core.lock.txt
export PYTHONPATH=src
export HF_TOKEN=...        # Hugging Face token for gated checkpoints; TABPFN_TOKEN for TabPFN
pytest tests -k "not tabpfn"   # tests/moment and tests/chronos need their own environments
```

MOMENT and Chronos need separate environments (`requirements-moment.lock.txt`, `requirements-chronos.lock.txt`).

## Integrity notes

Every reported number comes from a CSV in `results/`. Protocol changes are logged in `protocol/DEVIATIONS.md` before the
affected score was computed. Development-stage results (96 UCR datasets) informed the frozen protocol and are labelled
exploratory in the paper. The held-out replication was run once.

## Citation

```bibtex
@misc{cohen2026frozen,
  title  = {Frozen Time-Series Foundation Models Do Not Beat MiniRocket at Few Labels:
            An Audit with Random-Weight Twins and Preregistered Fusion Tests},
  author = {Cohen, Hadar},
  year   = {2026},
  url    = {https://github.com/h-cohen/freeze-or-rocket}
}
```

## License

MIT (see `LICENSE`).
