#!/bin/bash
# EXPLORATORY program B, GPU 7 queue: item 0 probes, then B4/B5 embeddings of the Mantis families and MOMENT.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
R=scripts/b/gpu_run.sh; PY=.venv/bin/python
while pgrep -f "[1]9_a1_embed.py --units UEA" >/dev/null; do sleep 60; done
$R 7 $PY scripts/02_audit.py --units UEA --new-encoders --skip-nonlinear --gpu 7
V4=$(for s in 0 7 42 123 2026; do printf "perm$s,rescale$s,"; done); V4=${V4%,}
$R 7 $PY scripts/b/embed_variants.py --units A --families mantis,mantis_plus,mantis_v2,moment --variants $V4 --gpu 7
for spec in mantis:2 mantis_plus:1 mantis_v2:2 moment:11; do
  f=${spec%:*}; k=${spec#*:}; V="L${k}pre"; for s in 0 7 42 123 2026; do V="$V,L${k}twin$s"; done
  $R 7 $PY scripts/b/embed_variants.py --units A --families $f --variants $V --gpu 7
  $R 7 $PY scripts/b/embed_variants.py --units uci_har,mhealth,harth,wisdm --families $f --variants $V --gpu 7
done
echo Q7 DONE
