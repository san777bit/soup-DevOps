#!/usr/bin/env bash
# Progress of the latest (or the given) run on the Kaggle session; called through kjupyter.py:
#   .venv\Scripts\python scripts\kjupyter.py sh "bash /kaggle/working/soup/scripts/status.sh [TAG]"
R=/kaggle/working/runs
D=$R/${1:-$(cd "$R" 2>/dev/null && ls -td */ | head -1)}; D=${D%/}
echo "== $(date +%H:%M:%S)  run: $(basename "$D")"
cut -c1-200 "$D/run.log" 2>/dev/null
if [ -f "$D/loadgen.log" ] && ! grep -q "RUN DONE" "$D/run.log" 2>/dev/null; then
  echo "-- loadgen (last lines)"; cut -d' ' -f2- "$D/loadgen.log" | tail -n 4
fi
echo "-- processes"; pgrep -af "run_full.sh|vllm serve|loadgen.py|quality.py" | grep -v pgrep | cut -c1-90
echo "-- GPU (index, MiB used, util %)"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "-- all runs"; cat "$R/summary.log" 2>/dev/null
exit 0
