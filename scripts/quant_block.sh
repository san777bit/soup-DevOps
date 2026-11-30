#!/usr/bin/env bash
# Own W8A16 quantisation on the Kaggle session, then a full contest run with quality (~1 GPU hour).
# Progress: bash scripts/status.sh ; log: /kaggle/working/runs/quant.log ; "QUANT DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
OUT=/kaggle/working/weights/Qwen3-8B-W8A16
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/quant.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}

pkill -f "vllm serve"; pkill -f "server/router.py"
if [ ! -d /tmp/qlib/llmcompressor ]; then
  pip install -q --target /tmp/qlib --no-deps llmcompressor==0.15.0 compressed-tensors==0.20.1 auto-round nvidia-ml-py
fi
[ -f /tmp/models/Qwen3-8B/config.json ] || python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_dir="/tmp/models/Qwen3-8B",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja"])
EOF
log "quantise -> $OUT"
PYTHONPATH=/tmp/qlib python -u scripts/quantize_w8a16.py --model /tmp/models/Qwen3-8B --out "$OUT" > "$R/quantize.txt" 2>&1
if [ -f "$OUT/config.json" ]; then
  log "quantised: $(du -sh "$OUT" | cut -f1), $(grep -o 'saved .*' "$R/quantize.txt")"
  bash scripts/configs/own_w8a16_eagle3_gate2.sh
  log "$(tail -n 1 /kaggle/working/runs/summary.log)"
else
  log "quantisation FAILED"; tail -n 30 "$R/quantize.txt" | sed 's/^/    /' >> "$R/quant.log"
fi
log "QUANT DONE"
