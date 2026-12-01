#!/bin/bash
# A3 PTB-XL budget "all" with the solver on CPU (X9: GPU OOM while GPUs are shared). Usage: <shard i/5>
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
PY=.venv/bin/python; S=$1
$PY scripts/02_audit.py --units ptbxl --gpu 6 --shard $S --skip-nonlinear --budgets all --cpu-solver \
    --families moment mantis mantis_plus mantis_v2 chronos hydra catch22 quant mr_hydra planted
$PY scripts/02_audit.py --units ptbxl --gpu 6 --shard $S --skip-nonlinear --budgets all --cpu-solver --new-encoders
echo CPU_ALL_DONE $S
