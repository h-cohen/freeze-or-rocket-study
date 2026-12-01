#!/bin/bash
# PREREG-ADDENDUM-2 A2/A2b probe runs (DEVIATIONS X7). Usage: scripts/a2/run_audit.sh <gpu> <shard i/k>
# Linear probe only (learned w, plus linear_w05 at n = 5), every budget; blocks: 5 primary encoders,
# reference, planted (no TS2Vec, not listed in A2), then the 3 new encoders; A2b window units: Mantis only.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
PY=.venv/bin/python
G=$1; S=$2
$PY scripts/02_audit.py --units ${U:-capture24,hhar,pamap2} --gpu $G --shard $S --skip-nonlinear ${B:+--budgets $B} \
    --families moment mantis mantis_plus mantis_v2 chronos hydra catch22 quant mr_hydra planted
$PY scripts/02_audit.py --units ${U:-capture24,hhar,pamap2} --gpu $G --shard $S --skip-nonlinear ${B:+--budgets $B} --new-encoders
$PY scripts/02_audit.py --units ${UW:-capture24_win,hhar_win,pamap2_win} --gpu $G --shard $S --skip-nonlinear ${B:+--budgets $B} \
    --families mantis mantis_plus mantis_v2
