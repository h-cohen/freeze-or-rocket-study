#!/bin/bash
# EXPLORATORY program B, B2b queue: all encoders on the four wearables without per-window z-normalisation.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
R=scripts/b/gpu_run.sh; PY=.venv/bin/python; X=scripts/b/b2_exec.py
U=uci_har_raw,mhealth_raw,harth_raw,wisdm_raw
while pgrep -f "[1]9_a1_embed.py --units UEA" >/dev/null; do sleep 60; done
$R 7 $PY $X scripts/02_embed.py --units $U --what mantis --gpu 7
$R 7 $PY $X scripts/02_embed.py --units $U --what moment --gpu 7
$R 7 $PY $X scripts/19_a1_embed.py --units $U --models chronos2,timesfm,toto --gpu 7
$R 5,6,7 $PY $X scripts/02_embed.py --units $U --what chronos --gpu @GPU@
echo QB2 DONE
