#!/bin/bash
# PREREG-ADDENDUM-2 A3 embedding runs (DEVIATIONS X9). Usage: scripts/a3/run_embed.sh {cpu|gpu5|gpu6|gpu7}
# Chronos-T5 (the slowest model) is split over the three GPUs by variant (--variants).
cd "$(dirname "$0")/../.."
U=${U:-ptbxl,sleep_edf}
PY=.venv/bin/python
export PYTHONPATH=src
case "$1" in
  cpu)  $PY scripts/02_embed.py --units $U --what cpu ;;
  gpu5) $PY scripts/02_embed.py --units $U --what mantis --gpu 5 && $PY scripts/02_embed.py --units $U --what moment --gpu 5 \
        && $PY scripts/02_embed.py --units $U --what chronos --gpu 5 --variants twin123 twin2026 ;;
  gpu6) $PY scripts/02_embed.py --units $U --what chronos --gpu 6 --variants pre twin0 \
        && $PY scripts/19_a1_embed.py --units $U --models chronos2 --gpu 6 ;;
  gpu7) $PY scripts/19_a1_embed.py --units $U --models timesfm --gpu 7 && $PY scripts/19_a1_embed.py --units $U --models toto --gpu 7 \
        && $PY scripts/02_embed.py --units $U --what chronos --gpu 7 --variants twin7 twin42 ;;
esac
