#!/bin/bash
# PREREG-ADDENDUM-2 A2/A2b embedding runs (DEVIATIONS X7). Usage: scripts/a2/run_embed.sh {cpu|gpu5|gpu6|gpu7}
cd "$(dirname "$0")/../.."
U=${U:-pamap2,hhar,capture24,pamap2_win,hhar_win,capture24_win}
PY=.venv/bin/python
export PYTHONPATH=src
case "$1" in
  cpu)  $PY scripts/02_embed.py --units $U --what cpu ;;
  gpu5) $PY scripts/02_embed.py --units $U --what mantis --gpu 5 && $PY scripts/02_embed.py --units $U --what moment --gpu 5 ;;
  gpu6) $PY scripts/02_embed.py --units $U --what chronos --gpu 6 && $PY scripts/19_a1_embed.py --units $U --models chronos2 --gpu 6 ;;
  gpu7) $PY scripts/19_a1_embed.py --units $U --models timesfm --gpu 7 && $PY scripts/19_a1_embed.py --units $U --models toto --gpu 7 ;;
esac
