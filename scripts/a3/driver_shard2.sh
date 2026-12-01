#!/bin/bash
# A3: shard 2/3 work moved off GPU 7 (lead: A4 takes GPU 7). Runs on GPU 6 after driver 6 ends.
cd "$(dirname "$0")/../.."
while pgrep -f "driver.sh 6 1/3" >/dev/null; do sleep 60; done
S=2/3; G=6
B="1 5 10 20" SP=1 scripts/a3/run_audit.sh $G $S ptbxl
B="1 5 10 20" SP=1 scripts/a3/run_audit.sh $G $S sleep_edf
PYTHONPATH=src .venv/bin/python scripts/14_x3_channels.py a3r512 --datasets ptbxl sleep_edf --shard $S
B="all" scripts/a3/run_audit.sh $G $S ptbxl
echo DRIVER_DONE
