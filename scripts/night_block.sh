#!/usr/bin/env bash
# Unattended measurement block on Kaggle T4 x2 (started 2026-11-30, ~1.5 GPU hours):
#   0. wait for a running t4_matrix.py
#   1. fp16 / int8 matmul ceiling per GPU (is there prefill headroom for S2?)
#   2. TP2 AWQ + EAGLE3: quality + full loadgen (S3,S1,S2,S4) + score + GPU util  [fallback: TP2 AWQ]
#   3. same with --max-num-batched-tokens 8192, S2 only                          (H7)
#   4. TP2 W8A8-INT8: quality + S2 only, if the matrix shows its chat API works   (H2)
# Results: /kaggle/working/out/<tag>/, summary in /kaggle/working/out/night.log, "NIGHT DONE" at the end.
set -u
SOUP=/kaggle/working/soup
OUT=/kaggle/working/out
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/night.log"; }

stop_all() {
  pkill -f "vllm serve" ; pkill -f "server/router.py" ; pkill -f "nvidia-smi --query-gpu"
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    (( used < 1000 )) && break
    sleep 2
  done
}

AWQ=(MODEL_REPO=Qwen/Qwen3-8B-AWQ MODEL_REV=4da05a8edb55c6046cce958586c33b61da07bb79 MODEL_DIR=/tmp/models/Qwen3-8B-AWQ)
W8A8=(MODEL_REPO=nm-testing/Qwen3-8B-W8A8-INT8 MODEL_REV=a3789cefd35d6d17869a4adc117975045b232f88 MODEL_DIR=/tmp/models/Qwen3-8B-W8A8)
EAGLE=(DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3 DRAFT_REV=08610ffa01dd9f16731fe8f627b85905b6aa51c4
       DRAFT_DIR=/tmp/models/eagle3 'SPEC_CONFIG={"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}')

# run_cfg TAG SCENARIOS QUALITY(0|1) KEY=VAL...   (env for server/launch.sh)
run_cfg() {
  local tag=$1 scen=$2 qual=$3; shift 3
  local d="$OUT/$tag"
  mkdir -p "$d"
  stop_all
  log "$tag: launch ($*)"
  if ! env "$@" GPUS_PER_REPLICA=2 LOG_DIR="$d/serve_logs" bash "$SOUP/server/launch.sh" > "$d/launch.txt" 2>&1; then
    log "$tag: launch FAILED"; tail -n 25 "$d/launch.txt" | sed 's/^/    /' >> "$OUT/night.log"
    stop_all; return 1
  fi
  log "$tag: $(grep -o 'ready.*' "$d/launch.txt" | head -1), $(grep -o '+[0-9]*s\] ready' "$d/launch.txt")"
  printf '%s\n' "$@" > "$d/config.env"
  setsid nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -l 1 > "$d/gpu.csv" 2>/dev/null &
  local qarg=()
  if [[ "$qual" == 1 ]]; then
    (cd "$d" && python "$KIT/quality.py" --out quality.json > quality.txt 2>&1)
    log "$tag: quality $(python -c "import json;print(json.load(open('$d/quality.json'))['acc'])" 2>/dev/null || echo FAILED)"
    [[ -f "$d/quality.json" ]] && qarg=(--quality quality.json)
  fi
  (cd "$d" && python -u "$KIT/loadgen.py" --scenarios "$scen" --out run.json 2>&1 \
     | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done > loadgen.log)
  (cd "$d" && python "$KIT/score.py" --run run.json "${qarg[@]}" > score.txt 2>&1
   python "$SOUP/scripts/gpu_util.py" --smi gpu.csv --log loadgen.log --json gpu_util.json >> score.txt 2>&1)
  curl -s localhost:8000/router/stats > "$d/router_stats.json"
  log "$tag: done"; sed 's/^/    /' "$d/score.txt" >> "$OUT/night.log"
  return 0
}

log "night block start, kit=$KIT"
while pgrep -f "scripts/t4_matrix.py" > /dev/null; do sleep 30; done
log "matrix rerun finished"

# 1. matmul ceiling
python - > "$OUT/matmul.txt" 2>&1 <<'EOF'
import time, torch
for dev in range(torch.cuda.device_count()):
    torch.cuda.set_device(dev)
    for m in (2048, 8192):
        a = torch.randn(m, 4096, dtype=torch.half, device="cuda"); b = torch.randn(4096, 12288, dtype=torch.half, device="cuda")
        for _ in range(3): a @ b
        torch.cuda.synchronize(); t = time.time(); n = 20
        for _ in range(n): a @ b
        torch.cuda.synchronize(); dt = (time.time() - t) / n
        print(f"GPU{dev} fp16 {m}x4096x12288: {2*m*4096*12288/dt/1e12:.1f} TFLOPS")
    try:
        a8 = torch.randint(-8, 8, (8192, 4096), dtype=torch.int8, device="cuda"); b8 = torch.randint(-8, 8, (4096, 12288), dtype=torch.int8, device="cuda")
        for _ in range(3): torch._int_mm(a8, b8)
        torch.cuda.synchronize(); t = time.time(); n = 20
        for _ in range(n): torch._int_mm(a8, b8)
        torch.cuda.synchronize(); dt = (time.time() - t) / n
        print(f"GPU{dev} int8 8192x4096x12288: {2*8192*4096*12288/dt/1e12:.1f} TOPS")
    except Exception as e:
        print(f"GPU{dev} int8: {type(e).__name__}: {e}")
print("clocks:", torch.cuda.get_device_properties(0))
EOF
log "matmul:"; sed 's/^/    /' "$OUT/matmul.txt" >> "$OUT/night.log"

# 2. main candidate, full run
if ! run_cfg tp2-awq-eagle3 S3,S1,S2,S4 1 "${AWQ[@]}" "${EAGLE[@]}"; then
  run_cfg tp2-awq S3,S1,S2,S4 1 "${AWQ[@]}"
  BASE=("${AWQ[@]}")
else
  BASE=("${AWQ[@]}" "${EAGLE[@]}")
fi

# 3. bigger prefill chunks, S2 only
run_cfg tp2-s2-mnbt8k S2 0 "${BASE[@]}" "VLLM_EXTRA_ARGS=--max-num-batched-tokens 8192"

# 4. W8A8-INT8 (int8 tensor cores) if its chat API worked in the matrix rerun
if python - <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("/kaggle/working/soup/results/t4_matrix.jsonl") if '"w8a8"' in l]
api = rows[-1].get("api") if rows else None
sys.exit(0 if api and all(api.values()) else 1)
EOF
then
  run_cfg tp2-w8a8-s2 S2 1 "${W8A8[@]}"
else
  log "w8a8 skipped: chat API failed in the matrix"
fi

stop_all
log "NIGHT DONE"
