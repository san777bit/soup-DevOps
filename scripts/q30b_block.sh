#!/usr/bin/env bash
# Bonus feasibility block (~1.5 GPU hours): Qwen3-30B-A3B-GPTQ-Int4 on TP2 against the kit's baseline_30b.json.
#   1. router gate K=2, no speculation          (full run + quality)
#   2. router gate K=2 + EAGLE3 head (3 tokens)  (full run + quality)
# Progress: bash scripts/status.sh ; log: /kaggle/working/runs/q30b.log, "Q30B DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/q30b.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub > /dev/null 2>&1

bash scripts/configs/q30b_gate2.sh q30b-gate2
bash scripts/configs/q30b_gate2.sh q30b-eagle3-gate2 \
  DRAFT_REPO=RedHatAI/Qwen3-30B-A3B-speculator.eagle3 DRAFT_REV=6afc5aa2477b923467fb9a8d906782b984a9a6ba \
  DRAFT_DIR=/tmp/models/eagle3-30b \
  'SPEC_CONFIG={"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}'
for t in q30b-gate2 q30b-eagle3-gate2; do
  log "$t: $(grep -hE '^S[1-4]:|SCORE|quality:' "$R/$t/score.txt" 2>/dev/null | sed -E 's/ vs .*-> / /' | tr '\n' ' ')"
done
log "Q30B DONE"
