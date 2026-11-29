#!/usr/bin/env bash
# Block 2 (2026-11-30, ~40 GPU min): long-prefill gate in the router for S2, then fp16 + EAGLE3 quality.
#   1. TP2 AWQ + EAGLE3 started once; only the router is restarted between variants
#   2. S2 with the gate, K=1 and K=2 (ROUTER_LONG_CHARS=8000: S2 documents are 12-16k chars,
#      the last user message in S1/S3/S4 is < 4000 chars per loadgen.py)
#   3. full run S3,S1,S2,S4 with the better K
#   4. TP2 fp16 + EAGLE3: quality only (fallback without the AWQ quality risk)
# Results: /kaggle/working/out2/<tag>/, summary in /kaggle/working/out2/block2.log, "BLOCK2 DONE" at the end.
set -u
SOUP=/kaggle/working/soup
OUT=/kaggle/working/out2
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/block2.log"; }

stop_all() {
  pkill -f "vllm serve" ; pkill -f "server/router.py" ; pkill -f "nvidia-smi --query-gpu"
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    (( used < 1000 )) && break
    sleep 2
  done
}

restart_router() {  # LONG_CHARS LONG_CONC
  pkill -f "server/router.py"; sleep 2
  setsid nohup python "$SOUP/server/router.py" --port 8000 --backends http://127.0.0.1:8001 \
    --long-chars "$1" --long-concurrency "$2" > "$OUT/router_$1_$2.log" 2>&1 < /dev/null &
  for _ in $(seq 1 30); do curl -sf localhost:8000/health > /dev/null && return 0; sleep 1; done
  log "router did not come up"; return 1
}

measure() {  # TAG SCENARIOS QUALITY(0|1)
  local d="$OUT/$1"; mkdir -p "$d"
  setsid nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -l 1 > "$d/gpu.csv" 2>/dev/null &
  local qarg=()
  if [[ "$3" == 1 ]]; then
    (cd "$d" && python "$KIT/quality.py" --out quality.json > quality.txt 2>&1)
    log "$1: quality $(python -c "import json;print(json.load(open('$d/quality.json'))['acc'])" 2>/dev/null || echo FAILED)"
    [[ -f "$d/quality.json" ]] && qarg=(--quality quality.json)
  fi
  if [[ "$2" != none ]]; then
    (cd "$d" && python -u "$KIT/loadgen.py" --scenarios "$2" --out run.json 2>&1 \
       | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done > loadgen.log)
    (cd "$d" && python "$KIT/score.py" --run run.json "${qarg[@]}" > score.txt 2>&1
     python "$SOUP/scripts/gpu_util.py" --smi gpu.csv --log loadgen.log --json gpu_util.json >> score.txt 2>&1)
    curl -s localhost:8000/router/stats > "$d/router_stats.json"
    log "$1: done"; sed 's/^/    /' "$d/score.txt" >> "$OUT/block2.log"
  fi
  pkill -f "nvidia-smi --query-gpu"
}

s2_good() { python -c "
import json; r=json.load(open('$OUT/$1/run.json'))['records']['S2']
print(sum(1 for x in r if x['status']=='ok' and x['end'] is not None and x['end']<=600 and x['e2e']<=207))" 2>/dev/null || echo 0; }

log "block2 start, kit=$KIT"
stop_all
AWQ=(MODEL_REPO=Qwen/Qwen3-8B-AWQ MODEL_REV=4da05a8edb55c6046cce958586c33b61da07bb79 MODEL_DIR=/tmp/models/Qwen3-8B-AWQ)
FP16=(MODEL_REPO=Qwen/Qwen3-8B MODEL_REV=b968826d9c46dd6066d109eabc6255188de91218 MODEL_DIR=/tmp/models/Qwen3-8B)
EAGLE=(DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3 DRAFT_REV=08610ffa01dd9f16731fe8f627b85905b6aa51c4
       DRAFT_DIR=/tmp/models/eagle3 'SPEC_CONFIG={"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}')

if env "${AWQ[@]}" "${EAGLE[@]}" GPUS_PER_REPLICA=2 LOG_DIR="$OUT/serve_awq" bash "$SOUP/server/launch.sh" > "$OUT/launch_awq.txt" 2>&1; then
  log "awq+eagle3 up: $(grep -o '+[0-9]*s\] ready' "$OUT/launch_awq.txt")"
  for k in 1 2; do
    restart_router 8000 "$k" && measure "gate-k$k-s2" S2 0
  done
  g1=$(s2_good gate-k1-s2); g2=$(s2_good gate-k2-s2)
  best=1; (( g2 > g1 )) && best=2
  log "S2 good: K=1 -> $g1, K=2 -> $g2; full run with K=$best"
  restart_router 8000 "$best" && measure "gate-k$best-full" S3,S1,S2,S4 1
else
  log "awq+eagle3 launch FAILED"; tail -n 25 "$OUT/launch_awq.txt" | sed 's/^/    /' >> "$OUT/block2.log"
fi

stop_all
if env "${FP16[@]}" "${EAGLE[@]}" GPUS_PER_REPLICA=2 LOG_DIR="$OUT/serve_fp16" bash "$SOUP/server/launch.sh" > "$OUT/launch_fp16.txt" 2>&1; then
  log "fp16+eagle3 up: $(grep -o '+[0-9]*s\] ready' "$OUT/launch_fp16.txt")"
  measure fp16-eagle3-quality none 1
else
  log "fp16+eagle3 launch FAILED"; tail -n 25 "$OUT/launch_fp16.txt" | sed 's/^/    /' >> "$OUT/block2.log"
fi

stop_all
log "BLOCK2 DONE"
