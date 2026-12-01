#!/bin/bash
# PREREG-ADDENDUM-2 A3 probe runs (DEVIATIONS X9). Usage: scripts/a3/run_audit.sh <gpu> <shard i/k> <units>
# Linear probe only (learned w, plus linear_w05 at n = 5). Blocks: 5 primary encoders, reference, planted
# (no TS2Vec, as A2), then the 3 new encoders; then the descriptive R512 baseline (14_x3_channels a3r512).
# Budgets via B (A15 suffix); Sleep-EDF: B="1 5 10 20" with --support-pool (X9).
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
PY=.venv/bin/python
G=$1; S=$2; U=$3
$PY scripts/02_audit.py --units $U --gpu $G --shard $S --skip-nonlinear ${B:+--budgets $B} ${SP:+--support-pool} \
    --families moment mantis mantis_plus mantis_v2 chronos hydra catch22 quant mr_hydra planted
$PY scripts/02_audit.py --units $U --gpu $G --shard $S --skip-nonlinear ${B:+--budgets $B} ${SP:+--support-pool} --new-encoders
