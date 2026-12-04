#!/usr/bin/env bash
# Block G (2026-12-04): start time from cold caches and quality margin on the final-size hidden split.
#   cold      vLLM uninstalled, torch.compile / Triton caches removed, then `bash server/launch.sh` (PRESET=qwen3-8b:
#             SDPA prefill + 2D verify launch); time to ready, then quality on --split hidden (1000 tasks, seed 0)
#   q-nosdpa  same weights and speculation, stock Triton attention (SOUP_PREFILL_SDPA=0, SOUP_VERIFY_ATTN empty)
#   q-base    the kit's baseline server (fp16 Qwen3-8B, TP2, engine defaults, no speculation)
#   q-fp16    fp16 Qwen3-8B + EAGLE3 + SDPA prefill + 2D verify launch (max-quality variant of our server)
# Per-item answers are kept (quality.json "items") for paired comparison. Log: runs/night_g.log, "NIGHT G DONE".
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_g.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")
GQ=(MODEL_DIR=/tmp/models/Qwen3-8B-GPTQ-Int8 DRAFT_DIR=/tmp/models/eagle3)
stop_all() {
  for p in $(pgrep -f 'vllm serv[e]') $(pgrep -f 'server/route[r].py'); do kill "$p" 2>/dev/null; done
  for _ in $(seq 1 60); do
    (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) < 1000 )) && break
    sleep 2
  done
}
quality() {  # TAG
  (cd "$R/$1" && python "$KIT/quality.py" --split hidden --seed 0 --out quality_hidden.json > quality_hidden.txt 2>&1)
  log "$1: hidden quality $(python -c "import json;d=json.load(open('$R/$1/quality_hidden.json'));print(round(d['acc']*100,2), d['by_source'])" 2>/dev/null || echo FAILED)"
}
serve() {  # TAG ENV...
  local tag=$1; shift
  stop_all; mkdir -p "$R/$tag"
  local t=$(date +%s)
  if env "$@" LOG_DIR="$R/$tag/serve_logs" bash server/launch.sh > "$R/$tag/launch.txt" 2>&1; then
    log "$tag: ready after $(( $(date +%s) - t )) s; $(grep -o 'installing vllm.*\|ready.*' "$R/$tag/launch.txt" | head -2 | tr '\n' ' ')"
  else
    log "$tag: launch FAILED"; tail -n 20 "$R/$tag/launch.txt" >> "$R/night_g.log"; return 1
  fi
}

# ---- cold start ----
stop_all
pip uninstall -y vllm > /dev/null 2>&1
rm -rf /root/.cache/vllm /root/.triton /root/.cache/torch /tmp/torchinductor_root /root/.cache/flashinfer
log "cold: vllm $(python -c 'import vllm' 2>&1 | tail -1 | cut -c1-60), caches removed"
serve cold "${GQ[@]}" && quality cold

# ---- stock attention, same weights ----
serve q-nosdpa "${GQ[@]}" SOUP_PREFILL_SDPA=0 SOUP_VERIFY_ATTN= && quality q-nosdpa

# ---- the kit's baseline server ----
stop_all
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_dir="/tmp/models/Qwen3-8B",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
EOF
mkdir -p "$R/q-base"
setsid nohup vllm serve /tmp/models/Qwen3-8B --served-model-name qwen3-8b --tensor-parallel-size 2 --dtype half \
  --port 8000 > "$R/q-base/serve.log" 2>&1 < /dev/null &
until curl -sf localhost:8000/health > /dev/null; do sleep 5; done
log "q-base: ready"
quality q-base

# ---- fp16 weights with our engine settings ----
serve q-fp16 MODEL_DIR=/tmp/models/Qwen3-8B DRAFT_DIR=/tmp/models/eagle3 && quality q-fp16
stop_all
log "NIGHT G DONE"
