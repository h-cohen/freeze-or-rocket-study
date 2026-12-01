#!/bin/bash
# EXPLORATORY B6c: after the T12 embedding, linear probes (CPU) on every unit that has the T12 blocks.
cd "$(dirname "$0")/../.."
while pgrep -f "[b]6c_t12_embed.py" >/dev/null; do sleep 30; done
U=$(.venv/bin/python -c "
import pandas as pd; d=pd.read_csv('results/b6/b6c_units.csv'); print(','.join(sorted({u.rsplit('__f',1)[0] for u in d[d.identical_unit].unit})))")
B="t12__pre t12__twin0 t12__twin7 t12__twin42 t12__twin123 t12__twin2026 hydra planted__g1"
for i in 0 1 2 3; do .venv/bin/python scripts/b/run_linear.py --item b6c --units $U --blocks $B --shard $i/4 & done
wait
echo B6C DONE
