#!/usr/bin/env bash
# On a Kaggle session with the KAGGLE_API_TOKEN notebook secret:
#   1. publish the EAGLE3 head as a public dataset (small; checks the publishing path early)
#   2. quantise Qwen3-8B to W8A16 with scripts/quantize_w8a16.py (~45 min on T4)
#   3. publish the quantised weights (+ the script and SOURCE.json) as a public dataset
# Log: /kaggle/working/runs/publish.log, "PUBLISH DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
W=/kaggle/working/weights
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/publish.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}

pip install -q kaggle loguru > /dev/null 2>&1  # loguru: llm-compressor dep, absent without vLLM
[ -d /tmp/qlib/llmcompressor ] || pip install -q --target /tmp/qlib --no-deps \
  llmcompressor==0.15.0 compressed-tensors==0.20.1 auto-round nvidia-ml-py > /dev/null 2>&1

fetch() {  # repo rev dir
  REPO="$1" REV="$2" DST="$3" python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["REPO"], revision=os.environ["REV"], local_dir=os.environ["DST"],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja"])
EOF
  rm -rf "$3/.cache"
}

# 1. EAGLE3 head (SKIP_EAGLE=1 when it is already published)
if [ "${SKIP_EAGLE:-0}" != 1 ]; then
fetch RedHatAI/Qwen3-8B-speculator.eagle3 08610ffa01dd9f16731fe8f627b85905b6aa51c4 "$W/Qwen3-8B-eagle3"
echo "https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3 revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4 (Apache-2.0); trained with vllm-project/speculators on ShareGPT_Vicuna_unfiltered + ultrachat_200k train_sft" > "$W/Qwen3-8B-eagle3/SOURCE.txt"
python scripts/publish_dataset.py --dir "$W/Qwen3-8B-eagle3" --slug soup-qwen3-8b-eagle3 \
  --title "Qwen3-8B EAGLE3 head (soup)" --subtitle "Copy of RedHatAI/Qwen3-8B-speculator.eagle3 @ 08610ff" \
  > "$R/publish_eagle3.txt" 2>&1
log "eagle3: $(tail -n 1 "$R/publish_eagle3.txt")"
fi

# 2. quantise
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 /tmp/models/Qwen3-8B
log "quantise"
PYTHONPATH=/tmp/qlib python -u scripts/quantize_w8a16.py --model /tmp/models/Qwen3-8B --out "$W/Qwen3-8B-W8A16" \
  > "$R/quantize.txt" 2>&1
if [ ! -f "$W/Qwen3-8B-W8A16/config.json" ]; then
  log "quantisation FAILED"; tail -n 30 "$R/quantize.txt" | sed 's/^/    /' >> "$R/publish.log"; log "PUBLISH DONE"; exit 1
fi
cp scripts/quantize_w8a16.py "$W/Qwen3-8B-W8A16/"
log "quantised: $(du -sh "$W/Qwen3-8B-W8A16" | cut -f1)"

# 3. publish the weights
python scripts/publish_dataset.py --dir "$W/Qwen3-8B-W8A16" --slug soup-qwen3-8b-w8a16 \
  --title "Qwen3-8B W8A16 GPTQ (soup)" --subtitle "int8 weights g128, GPTQ via llm-compressor, calibrated on ultrachat_200k train_sft" \
  > "$R/publish_w8a16.txt" 2>&1
log "w8a16: $(tail -n 1 "$R/publish_w8a16.txt")"
log "PUBLISH DONE"
