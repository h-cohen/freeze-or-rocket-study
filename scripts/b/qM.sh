#!/bin/bash
# EXPLORATORY program B: MOMENT layer-11 (B5) embeddings, rerun after CUDA OOM on a shared GPU in q7b.sh.
# Waits for the Chronos queue (qC.sh) to finish so the GPU is not shared.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
R=scripts/b/gpu_run.sh; PY=.venv/bin/python
while pgrep -f "scripts/b/[q]C.sh" >/dev/null; do sleep 60; done
V="L11pre"; for s in 0 7 42 123 2026; do V="$V,L11twin$s"; done
$R 5,6,7 $PY scripts/b/embed_variants.py --units A --families moment --variants $V --gpu @GPU@
$R 5,6,7 $PY scripts/b/embed_variants.py --units uci_har,mhealth,harth,wisdm --families moment --variants $V --gpu @GPU@
echo QM DONE
