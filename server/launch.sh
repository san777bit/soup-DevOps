#!/usr/bin/env bash
# One command in a clean Kaggle notebook with GPU T4 x2:  bash server/launch.sh  -> http://localhost:8000
# Two engine replicas (one per GPU) behind the prefix-affinity router.
# Everything is configurable through env vars, so experiments do not need code edits.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
BASE_PORT="${BASE_PORT:-8001}"
NUM_GPUS="${NUM_GPUS:-2}"
SERVED_MODEL="${SERVED_MODEL:-qwen3-8b}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/Qwen3-8B}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3-8B}"
MODEL_REV="${MODEL_REV:-b968826d9c46dd6066d109eabc6255188de91218}"
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"
WHEELS_DIR="${WHEELS_DIR:-}"            # e.g. /kaggle/input/<dataset>/wheels; empty = pip from PyPI
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"  # e.g. "--quantization awq --max-num-seqs 64"
LOG_DIR="${LOG_DIR:-/tmp/serve_logs}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
mkdir -p "$LOG_DIR"

t0=$(date +%s)
log() { echo "[launch +$(( $(date +%s) - t0 ))s] $*"; }

# ---- 1. packages ----
if [[ -z "$WHEELS_DIR" && -d /kaggle/input ]]; then  # attached wheels dataset, wherever Kaggle mounts it
  whl="$(find /kaggle/input -name "vllm-${VLLM_VERSION}*.whl" 2>/dev/null | head -1)"
  [[ -n "$whl" ]] && WHEELS_DIR="$(dirname "$whl")"
fi
if ! python -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  if [[ -n "$WHEELS_DIR" ]]; then
    log "installing vllm from $WHEELS_DIR"
    pip install -q --no-index --find-links "$WHEELS_DIR" "vllm==$VLLM_VERSION"
  else
    log "installing vllm==$VLLM_VERSION from PyPI"
    pip install -q "vllm==$VLLM_VERSION"
  fi
fi
python -c "import aiohttp" 2>/dev/null || pip install -q aiohttp

# ---- 2. weights ----
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  log "downloading $MODEL_REPO@$MODEL_REV -> $MODEL_DIR"
  MODEL_DIR="$MODEL_DIR" MODEL_REPO="$MODEL_REPO" MODEL_REV="$MODEL_REV" python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["MODEL_REPO"], revision=os.environ["MODEL_REV"], local_dir=os.environ["MODEL_DIR"],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja"])
EOF
fi

# ---- 3. replicas ----
BACKENDS=""
for ((i = 0; i < NUM_GPUS; i++)); do
  p=$((BASE_PORT + i))
  log "starting replica $i on GPU $i, port $p"
  # shellcheck disable=SC2086
  # setsid: the servers outlive the notebook cell / shell that started them
  CUDA_VISIBLE_DEVICES=$i setsid nohup vllm serve "$MODEL_DIR" \
    --served-model-name "$SERVED_MODEL" --host 127.0.0.1 --port "$p" \
    --dtype half --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" \
    $VLLM_EXTRA_ARGS \
    > "$LOG_DIR/replica$i.log" 2>&1 &
  BACKENDS+="${BACKENDS:+,}http://127.0.0.1:$p"
done

# ---- 4. router (answers 503 on /health until all replicas are ready) ----
log "starting router on :$PORT -> $BACKENDS"
SERVED_MODEL="$SERVED_MODEL" setsid nohup python "$HERE/router.py" --port "$PORT" --backends "$BACKENDS" \
  > "$LOG_DIR/router.log" 2>&1 &

until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  if (( $(date +%s) - t0 > READY_TIMEOUT_S )); then
    log "not ready after ${READY_TIMEOUT_S}s, last replica logs:"; tail -n 30 "$LOG_DIR"/replica*.log; exit 1
  fi
  sleep 5
done
log "ready: http://localhost:$PORT (logs in $LOG_DIR)"
