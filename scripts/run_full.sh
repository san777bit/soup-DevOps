#!/usr/bin/env bash
# Full contest measurement of one configuration on Kaggle T4 x2:
#   start (server/launch.sh with the given env) -> quality -> loadgen -> score -> GPU util per scenario -> stop.
#   bash scripts/run_full.sh TAG [SCENARIOS=S3,S1,S2,S4] [QUALITY=1] [BASELINE=baseline.json] KEY=VAL...
#   KEY=VAL go to launch.sh/router; SERVED_MODEL=... is also sent as --model to quality.py and loadgen.py;
#   BASELINE is the kit file score.py compares against (baseline_30b.json for the bonus model).
# Results in /kaggle/working/runs/TAG/, one-line summary appended to /kaggle/working/runs/summary.log,
# "RUN DONE TAG" at the end of runs/TAG/run.log.
set -u
TAG=$1; shift
SCEN=S3,S1,S2,S4; QUAL=1; BASE=baseline.json; MODEL=qwen3-8b; ENVS=()
for a in "$@"; do
  case "$a" in
    SCENARIOS=*) SCEN=${a#SCENARIOS=} ;; QUALITY=*) QUAL=${a#QUALITY=} ;; BASELINE=*) BASE=${a#BASELINE=} ;;
    SERVED_MODEL=*) MODEL=${a#SERVED_MODEL=}; ENVS+=("$a") ;;
    *) ENVS+=("$a") ;;
  esac
done
SOUP=$(cd "$(dirname "$0")/.." && pwd)
D=/kaggle/working/runs/$TAG
mkdir -p "$D"
export HF_HOME=${HF_HOME:-/tmp/hf}
KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$D/run.log"; }
stop_all() {
  pkill -f "vllm serve"; pkill -f "server/router.py"; pkill -f "nvidia-smi --query-gpu"
  for _ in $(seq 1 60); do
    (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) < 1000 )) && break
    sleep 2
  done
}

printf '%s\n' "SCENARIOS=$SCEN" "QUALITY=$QUAL" "BASELINE=$BASE" "${ENVS[@]}" > "$D/config.env"
git -C "$SOUP" log --oneline -1 >> "$D/config.env"
stop_all
log "$TAG: launch (${ENVS[*]})"
if ! env "${ENVS[@]}" LOG_DIR="$D/serve_logs" bash "$SOUP/server/launch.sh" > "$D/launch.txt" 2>&1; then
  log "$TAG: launch FAILED"; tail -n 25 "$D/launch.txt" | sed 's/^/    /' >> "$D/run.log"
  echo "$(date +%H:%M) $TAG launch FAILED" >> /kaggle/working/runs/summary.log
  stop_all; log "RUN DONE $TAG"; exit 1
fi
log "$TAG: $(grep -o '+[0-9]*s\] ready' "$D/launch.txt")"
setsid nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
  --format=csv,noheader,nounits -l 1 > "$D/gpu.csv" 2>/dev/null &
QARG=()
if [[ "$QUAL" == 1 ]]; then
  (cd "$D" && python "$KIT/quality.py" --model "$MODEL" --out quality.json > quality.txt 2>&1)
  log "$TAG: quality $(python -c "import json;print(json.load(open('$D/quality.json'))['acc'])" 2>/dev/null || echo FAILED)"
  [[ -f "$D/quality.json" ]] && QARG=(--quality quality.json)
fi
(cd "$D" && python -u "$KIT/loadgen.py" --model "$MODEL" --scenarios "$SCEN" --out run.json 2>&1 \
   | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done > loadgen.log)
(cd "$D" && python "$KIT/score.py" --run run.json --baseline "$KIT/$BASE" "${QARG[@]}" > score.txt 2>&1
 python "$SOUP/scripts/gpu_util.py" --smi gpu.csv --log loadgen.log --json gpu_util.json >> score.txt 2>&1)
curl -s localhost:8000/router/stats > "$D/router_stats.json"
sed 's/^/    /' "$D/score.txt" >> "$D/run.log"
echo "$(date +%H:%M) $TAG $(grep -o 'SCORE.*' "$D/score.txt") | $(grep -o 'quality: .*' "$D/score.txt")" >> /kaggle/working/runs/summary.log
stop_all
log "RUN DONE $TAG"
