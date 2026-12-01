#!/bin/bash
# A3 probe driver for one GPU (DEVIATIONS X9). Usage: scripts/a3/driver.sh <gpu> <shard i/3>
cd "$(dirname "$0")/../.."
G=$1; S=$2
while pgrep -f "02_embed.py --units ptbxl,sleep_edf --what cpu" >/dev/null; do sleep 60; done
pass() {
  B="1 5 10 20" SP=1 scripts/a3/run_audit.sh $G $S ptbxl
  B="1 5 10 20" SP=1 scripts/a3/run_audit.sh $G $S sleep_edf
}
pass   # blocks available now (R, reference, planted, finished encoders)
while pgrep -f "02_embed.py --units ptbxl,sleep_edf|19_a1_embed.py --units ptbxl,sleep_edf" >/dev/null; do sleep 120; done
pass   # remaining encoder blocks
PYTHONPATH=src .venv/bin/python scripts/14_x3_channels.py a3r512 --datasets ptbxl sleep_edf --shard $S
B="all" scripts/a3/run_audit.sh $G $S ptbxl   # PTB-XL budget "all" (10,000 fit records), last
echo DRIVER_DONE
