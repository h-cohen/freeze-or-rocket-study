#!/bin/bash
# EXPLORATORY program B, GPU 6 queue (rerun after disk-full event; item 0 done): item 0 probes, then B4/B5 embeddings of the Mantis families and MOMENT.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
R=scripts/b/gpu_run.sh; PY=.venv/bin/python
while pgrep -f "[1]9_a1_embed.py --units UEA" >/dev/null; do sleep 60; done
V4=$(for s in 0 7 42 123 2026; do printf "perm$s,rescale$s,"; done); V4=${V4%,}
$R 6 $PY scripts/b/embed_variants.py --units A --families mantis,mantis_plus,mantis_v2,moment --variants $V4 --gpu 6
for spec in mantis:2 mantis_plus:1 mantis_v2:2 moment:11; do
  f=${spec%:*}; k=${spec#*:}; V="L${k}pre"; for s in 0 7 42 123 2026; do V="$V,L${k}twin$s"; done
  $R 6 $PY scripts/b/embed_variants.py --units A --families $f --variants $V --gpu 6
  $R 6 $PY scripts/b/embed_variants.py --units uci_har,mhealth,harth,wisdm --families $f --variants $V --gpu 6
done
echo Q7 DONE
