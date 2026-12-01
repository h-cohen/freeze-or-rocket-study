#!/bin/bash
# EXPLORATORY program B: re-embed blocks lost in the disk-full event (ElectricDevices chronos__rescale7), after qC.sh.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
while pgrep -f "scripts/b/[q]C.sh" >/dev/null; do sleep 60; done
scripts/b/gpu_run.sh 5,6,7 .venv/bin/python scripts/b/embed_variants.py --units ElectricDevices --families chronos --variants rescale7 --gpu @GPU@
.venv/bin/python scripts/b/run_linear.py --item b4 --units ElectricDevices --blocks chronos__rescale7
echo QR DONE
