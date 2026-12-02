# Frozen Time-Series Foundation Models Do Not Beat MiniRocket at Few Labels

A preregistered measurement audit with random-weight twins. Code, protocol, result files and paper.

- Paper: `paper/main.pdf` (source `paper/main.tex`; build with `make -C paper`)
- Preregistration, addenda and deviation log: `protocol/` (mirror: https://osf.io/f94dx/)

## Layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX source, bibliography, figures |
| `src/rkjepa/` | Library: data loaders, encoder blocks, linear/nonlinear probes, statistics |
| `scripts/` | Experiment and table scripts (numbered by pipeline stage; `scripts/paper/` holds Phase 0 and the held-out run) |
| `configs/study.yaml` | Frozen study constants |
| `results/` | Result CSVs behind every table and figure (large arrays excluded) |
| `protocol/` | Preregistration, addenda 1-3, deviation log, model and dataset notes |
| `tests/` | Unit tests (probe, protocol, encoders, wearable data) |
| `requirements/` | Pinned environments (core, MOMENT, Chronos) |

## Paper results to files

| Result | Script | Output |
|---|---|---|
| Stand-alone comparison vs MiniRocket (Section 4, Tables 3-4, Fig. 3) | `scripts/paper/s1_standalone.py` | `results/standalone/`, `paper/figures/standalone.pdf` |
| 96-dataset encoder table (Table 5) | `scripts/03_stats.py` | `results/stats/primary_trackA.csv`, `results/headline.csv` |
| Fig. 1 (headline) | `scripts/16_headline_figure.py` | `paper/figures/headline.pdf` |
| Fig. 2 (twin lesson), fixed-$w$ sensitivity | `scripts/16b_twin_figure.py`, `scripts/07_stage2.py` | `paper/figures/twin.pdf`, `results/sensitivity.csv` |
| Nonlinear probe | `scripts/03_stats.py` | `results/stats/nonlinear_trackA.csv` |
| Power analysis (Table 3) | `scripts/paper/p1_power.py` | `results/phase0/p1/` |
| Held-out run (Tables 5-6) | `scripts/paper/phase2_h.py` | `results/phase2/H/` |
| Held-out collection | `scripts/26_p6_heldout.py` | `results/p6/` |
| Appendix B (UEA, recent encoders, MONSTER, wearables) | `scripts/17_uea_stats.py`, `scripts/19_a1_stats.py`, `scripts/24_a4_stats.py`, `scripts/20_a2_stats.py` | `results/uea/`, `results/a1/`, `results/a4/`, `results/a2/` |
| Illustrative figures (pipeline, power, probe sensitivity, held-out forest, boundary map) | `scripts/paper/make_illustrative_figures.py` | `paper/figures/fig{1..5}_*.{svg,pdf,png,tikz}` |

Raw data and embedding caches (`data/`) are not tracked; scripts download public datasets and checkpoints. The per-unit
audit outputs (`results/audit/`, about 760 MB) are not included; `scripts/02_audit.py` regenerates them.

## Setup

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements/requirements-core.lock.txt
export PYTHONPATH=src
export HF_TOKEN=...        # Hugging Face token for gated checkpoints; TABPFN_TOKEN for TabPFN
pytest tests -k "not tabpfn"   # tests/moment and tests/chronos need their own environments
```

MOMENT and Chronos need separate environments (`requirements-moment.lock.txt`, `requirements-chronos.lock.txt`).

## Regenerate figures

```bash
python scripts/16_headline_figure.py
python scripts/16b_twin_figure.py
python scripts/paper/make_illustrative_figures.py
make -C paper
```

## Integrity notes

Every reported number comes from a CSV in `results/`. Protocol changes are logged in `protocol/DEVIATIONS.md` before the
affected score was computed. Development-stage results (96 UCR datasets) informed the frozen protocol and are labelled
exploratory in the paper. The held-out replication (12 datasets) was run once.
