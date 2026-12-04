#!/usr/bin/env bash
# One command in a clean Kaggle notebook with GPU T4 x2:  bash server/launch.sh  -> http://localhost:8000
# (the submitted solution, see PRESET below; PRESET=qwen3-30b-a3b for the bonus model)
# Engine replicas behind the router: GPUS_PER_REPLICA=1 -> one replica per GPU (data parallel),
# GPUS_PER_REPLICA=2 -> one tensor-parallel replica over both GPUs.
# Everything is configurable through env vars, so experiments do not need code edits.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 0. preset: the submitted solution unless PRESET=none; any variable set by the caller wins ----
#   qwen3-8b (default)  own W8A16 GPTQ + TP2 + EAGLE3 (3 tokens) + router long gate K=2, shortest first
#   qwen3-30b-a3b       bonus: official GPTQ-Int4 + TP2 + EAGLE3 (dynamic schedule) + the same gate
#   none                plain defaults below (experiments)
PRESET="${PRESET:-qwen3-8b}"
find_ds() {  # folder with config.json inside an attached Kaggle Dataset whose path contains $1
  [[ -d /kaggle/input ]] || return 1
  local c; c="$(find /kaggle/input -path "*$1*" -name config.json 2>/dev/null | head -1)"
  [[ -n "$c" ]] && dirname "$c"
}
if [[ "$PRESET" != none ]]; then
  : "${GPUS_PER_REPLICA:=2}"
  export ROUTER_LONG_CHARS="${ROUTER_LONG_CHARS:-8000}" ROUTER_LONG_CONCURRENCY="${ROUTER_LONG_CONCURRENCY:-2}" \
         ROUTER_LONG_ORDER="${ROUTER_LONG_ORDER:-sjf}"
fi
case "$PRESET" in
  qwen3-8b)
    if [[ -z "${MODEL_DIR:-}" ]]; then
      if d="$(find_ds soup-qwen3-8b-w8a16)"; then MODEL_DIR="$d"   # public dataset, attached to the notebook
      else  # not attached: community GPTQ-Int8 from HF (H18: same speed, quality 75.33 %)
        MODEL_REPO="${MODEL_REPO:-JunHowie/Qwen3-8B-GPTQ-Int8}"
        MODEL_REV="${MODEL_REV:-e131f54dea2ba1f99bbee218f75548ed00646cb9}"
        MODEL_DIR=/tmp/models/Qwen3-8B-GPTQ-Int8
      fi
    fi
    if [[ -z "${DRAFT_DIR:-}" && -z "${DRAFT_REPO:-}" ]]; then
      if d="$(find_ds soup-qwen3-8b-eagle3)"; then DRAFT_DIR="$d"
      else DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3; DRAFT_REV=08610ffa01dd9f16731fe8f627b85905b6aa51c4
           DRAFT_DIR=/tmp/models/eagle3; fi
    fi
    [[ -n "${SPEC_CONFIG:-}" ]] || SPEC_CONFIG='{"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}'
    # prefill attention through torch SDPA instead of the Triton kernel (H33: S2 x1.27 -> x1.94, S1 +10 %)
    export SOUP_PREFILL_SDPA="${SOUP_PREFILL_SDPA:-1}"
    # Triton decode/verify launch for batches > 32 requests: KV tile 32, 2 warps, 1 stage (H37: S4 +4 %)
    export SOUP_VERIFY_ATTN="${SOUP_VERIFY_ATTN-32,2,1,-1}"
    ;;
  qwen3-30b-a3b)
    : "${SERVED_MODEL:=qwen3-30b-a3b}"
    : "${MODEL_REPO:=Qwen/Qwen3-30B-A3B-GPTQ-Int4}" "${MODEL_REV:=9b534e4318b7ebc3c961a839f13eb18b1833f441}"
    : "${MODEL_DIR:=/tmp/models/Qwen3-30B-A3B-GPTQ-Int4}"
    : "${DRAFT_REPO:=RedHatAI/Qwen3-30B-A3B-speculator.eagle3}" "${DRAFT_REV:=6afc5aa2477b923467fb9a8d906782b984a9a6ba}"
    : "${DRAFT_DIR:=/tmp/models/eagle3-30b}"
    [[ -n "${SPEC_CONFIG:-}" ]] || SPEC_CONFIG='{"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3,"num_speculative_tokens_per_batch_size":[[1,4,3],[5,16,2],[17,4096,1]]}'
    ;;
  none) ;;
  *) echo "unknown PRESET=$PRESET (qwen3-8b | qwen3-30b-a3b | none)" >&2; exit 2 ;;
esac
PORT="${PORT:-8000}"
BASE_PORT="${BASE_PORT:-8001}"
NUM_GPUS="${NUM_GPUS:-2}"
GPUS_PER_REPLICA="${GPUS_PER_REPLICA:-1}"
PARALLEL="${PARALLEL:-tp}"  # how a multi-GPU replica is split: tp (tensor) or pp (pipeline)
# speculative decoding: optional draft/head weights and the vLLM --speculative-config JSON;
# "{DRAFT_DIR}" inside SPEC_CONFIG is replaced by the downloaded draft path
DRAFT_REPO="${DRAFT_REPO:-}"
DRAFT_REV="${DRAFT_REV:-main}"
DRAFT_DIR="${DRAFT_DIR:-/tmp/models/draft}"
SPEC_CONFIG="${SPEC_CONFIG:-}"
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

# ---- 0b. weights inside attached datasets (slow GCS FUSE mount): copy to local disk while packages install ----
STAGE_PIDS=()
stage_dir() {  # VAR: if the folder in $VAR is on /kaggle/input, copy it to /tmp/models in the background
  local src="${!1}" dst
  [[ -n "$src" && "$src" == /kaggle/input/* && -f "$src/config.json" ]] || return 0
  dst="/tmp/models/staged-$(basename "$src")"
  python "$HERE/stage_weights.py" "$src" "$dst" > "$LOG_DIR/stage_$1.log" 2>&1 &
  STAGE_PIDS+=($!)
  printf -v "$1" '%s' "$dst"
  log "copying $src -> $dst in the background"
}
stage_dir MODEL_DIR
stage_dir DRAFT_DIR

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
# DFlash drafter on fp16 (T4): guard its input projection against fp16 overflow (H28, scripts/patch_dflash_fp16.py)
[[ "$SPEC_CONFIG" == *'"dflash"'* ]] && python "$HERE/../scripts/patch_dflash_fp16.py"
# Turing attention: prefill through torch SDPA / Triton launch overrides (H33, scripts/patch_triton_prefill_tile.py)
[[ -n "${SOUP_PREFILL_SDPA:-}${SOUP_PREFILL_ATTN:-}${SOUP_VERIFY_ATTN:-}" ]] && python "$HERE/../scripts/patch_triton_prefill_tile.py"

for pid in "${STAGE_PIDS[@]}"; do
  wait "$pid" || { log "weight copy failed:"; cat "$LOG_DIR"/stage_*.log; exit 1; }
done
(( ${#STAGE_PIDS[@]} )) && log "$(cat "$LOG_DIR"/stage_*.log | tr '\n' ' ')"

# ---- 2. weights ----
fetch() {  # repo rev dir
  [[ -f "$3/config.json" ]] && return 0
  log "downloading $1@$2 -> $3"
  REPO="$1" REV="$2" DST="$3" python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["REPO"], revision=os.environ["REV"], local_dir=os.environ["DST"],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja"])
EOF
}
fetch "$MODEL_REPO" "$MODEL_REV" "$MODEL_DIR"
[[ -n "$DRAFT_REPO" ]] && fetch "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR"
SPEC_ARGS=()
[[ -n "$SPEC_CONFIG" ]] && SPEC_ARGS=(--speculative-config "${SPEC_CONFIG//\{DRAFT_DIR\}/$DRAFT_DIR}")

# ---- 3. replicas ----
BACKENDS=""
PIDS=()
NUM_REPLICAS=$((NUM_GPUS / GPUS_PER_REPLICA))
TP_ARGS=()
if (( GPUS_PER_REPLICA > 1 )); then
  if [[ "$PARALLEL" == pp ]]; then TP_ARGS=(--pipeline-parallel-size "$GPUS_PER_REPLICA")
  else TP_ARGS=(--tensor-parallel-size "$GPUS_PER_REPLICA"); fi
fi
for ((i = 0; i < NUM_REPLICAS; i++)); do
  p=$((BASE_PORT + i))
  devs=$(seq -s, $((i * GPUS_PER_REPLICA)) $(((i + 1) * GPUS_PER_REPLICA - 1)))
  log "starting replica $i on GPU $devs, port $p"
  # setsid: the servers outlive the notebook cell / shell that started them
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$devs setsid nohup vllm serve "$MODEL_DIR" \
    --served-model-name "$SERVED_MODEL" --host 127.0.0.1 --port "$p" \
    --dtype half --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" \
    "${TP_ARGS[@]}" "${SPEC_ARGS[@]}" $VLLM_EXTRA_ARGS \
    > "$LOG_DIR/replica$i.log" 2>&1 &
  PIDS+=($!)
  BACKENDS+="${BACKENDS:+,}http://127.0.0.1:$p"
done

# ---- 4. router (answers 503 on /health until all replicas are ready) ----
log "starting router on :$PORT -> $BACKENDS"
SERVED_MODEL="$SERVED_MODEL" setsid nohup python "$HERE/router.py" --port "$PORT" --backends "$BACKENDS" \
  > "$LOG_DIR/router.log" 2>&1 &

until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "a replica exited during startup, last logs:"; tail -n 30 "$LOG_DIR"/replica*.log; exit 1
    fi
  done
  if (( $(date +%s) - t0 > READY_TIMEOUT_S )); then
    log "not ready after ${READY_TIMEOUT_S}s, last replica logs:"; tail -n 30 "$LOG_DIR"/replica*.log; exit 1
  fi
  sleep 5
done
log "ready: http://localhost:$PORT (logs in $LOG_DIR)"
