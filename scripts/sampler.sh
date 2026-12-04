#!/usr/bin/env bash
# Background sampler for a measurement block: every 10 s the CPU split (top) and GPU clocks/power.
#   setsid nohup bash scripts/sampler.sh /kaggle/working/runs/sampler.log &
# Read it next to runs/*/loadgen.log timestamps to see whether a scenario is CPU- or GPU-bound.
OUT=${1:-/kaggle/working/runs/sampler.log}
while :; do
  {
    echo "== $(date +%s) $(date +%H:%M:%S)"
    top -b -n 2 -d 2 -c -w 150 | awk '/^top -/{n++} n==2' | sed -n '3p;8,16p'
    nvidia-smi --query-gpu=index,utilization.gpu,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active \
      --format=csv,noheader
  } >> "$OUT" 2>&1
  sleep 8
done
