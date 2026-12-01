#!/bin/bash
# EXPLORATORY program B, Chronos queue (first free of GPUs 5, 6): B4 and B5 embeddings of Chronos-T5-large.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
R=scripts/b/gpu_run.sh; PY=.venv/bin/python
V4=$(for s in 0 7 42 123 2026; do printf "perm$s,rescale$s,"; done); V4=${V4%,}
$R 5,6 $PY scripts/b/embed_variants.py --units A --families chronos --variants $V4 --gpu @GPU@
V="L11pre"; for s in 0 7 42 123 2026; do V="$V,L11twin$s"; done
$R 5,6 $PY scripts/b/embed_variants.py --units A --families chronos --variants $V --gpu @GPU@
$R 5,6 $PY scripts/b/embed_variants.py --units uci_har,mhealth,harth,wisdm --families chronos --variants $V --gpu @GPU@
echo QC DONE
