#!/bin/bash
# Stage 1 full run driver (resumable: every step skips cached outputs). Logs in results/logs/stage1_*.log
cd "$(dirname "$0")/.." || exit 1
P=.venv/bin/python; L=results/logs; mkdir -p $L
# phase 1: embeddings (CPU blocks and three GPU chains in parallel)
$P scripts/02_embed.py --units all --what cpu >> $L/stage1_cpu.log 2>&1 &
( $P scripts/02_embed.py --units all --what mantis --gpu 5; $P scripts/02_embed.py --units all --what ts2vec --gpu 5 ) >> $L/stage1_gpu5.log 2>&1 &
$P scripts/02_embed.py --units all --what moment --gpu 6 >> $L/stage1_gpu6.log 2>&1 &
$P scripts/02_embed.py --units all --what chronos --gpu 7 >> $L/stage1_gpu7.log 2>&1 &
wait
echo "phase 1 done $(date)" >> $L/stage1_driver.log
# phase 2: audit, 3 shards; then one pass to fill any failed blocks
for pass in 1 2; do
  $P scripts/02_audit.py --units all --gpu 5 --shard 0/3 >> $L/stage1_audit5.log 2>&1 &
  $P scripts/02_audit.py --units all --gpu 6 --shard 1/3 >> $L/stage1_audit6.log 2>&1 &
  $P scripts/02_audit.py --units all --gpu 7 --shard 2/3 >> $L/stage1_audit7.log 2>&1 &
  wait
  echo "audit pass $pass done $(date)" >> $L/stage1_driver.log
done
