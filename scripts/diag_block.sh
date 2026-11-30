#!/usr/bin/env bash
# Quality diagnosis of speculative decoding (~1 GPU hour):
#   30B: quality twice for each of {no speculation, EAGLE3 3 tokens, dynamic schedule} -> natural run-to-run
#        answer flips vs flips caused by speculation
#   8B : own W8A16 from the public dataset + EAGLE3 dynamic schedule: full run with quality
# Log: /kaggle/working/runs/diag.log, "DIAG DONE" at the end; quality files in runs/diag-*/.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/diag.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")
DYN=',"num_speculative_tokens_per_batch_size":[[1,4,3],[5,16,2],[17,4096,1]]'
spec() { echo "SPEC_CONFIG={\"method\":\"eagle3\",\"model\":\"{DRAFT_DIR}\",\"num_speculative_tokens\":3$1}"; }
stop_all() {
  pkill -f "vllm serve"; pkill -f "server/router.py"
  for _ in $(seq 1 60); do
    (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) < 1000 )) && break; sleep 2
  done
}
Q30=(SERVED_MODEL=qwen3-30b-a3b GPUS_PER_REPLICA=2 MODEL_REPO=Qwen/Qwen3-30B-A3B-GPTQ-Int4
     MODEL_REV=9b534e4318b7ebc3c961a839f13eb18b1833f441 MODEL_DIR=/tmp/models/Qwen3-30B-A3B-GPTQ-Int4)
E30=(DRAFT_REPO=RedHatAI/Qwen3-30B-A3B-speculator.eagle3 DRAFT_REV=6afc5aa2477b923467fb9a8d906782b984a9a6ba
     DRAFT_DIR=/tmp/models/eagle3-30b)

qual2() {  # TAG KEY=VAL... : start the server, run the kit quality check twice, stop
  local tag=$1; shift; local d="$R/$tag"; mkdir -p "$d"; stop_all
  if ! env "$@" LOG_DIR="$d/serve_logs" bash server/launch.sh > "$d/launch.txt" 2>&1; then log "$tag: launch FAILED"; return 1; fi
  for i in 1 2; do
    (cd "$d" && python "$KIT/quality.py" --model qwen3-30b-a3b --out "quality$i.json" > "quality$i.txt" 2>&1)
    log "$tag run $i: $(python -c "import json;q=json.load(open('$d/quality$i.json'));print(q['acc'], q['by_source'])" 2>/dev/null || echo FAILED)"
  done
  stop_all
}

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub kaggle > /dev/null 2>&1

qual2 diag-30b-nospec "${Q30[@]}"
qual2 diag-30b-fixed3 "${Q30[@]}" "${E30[@]}" "$(spec '')"
qual2 diag-30b-dyn "${Q30[@]}" "${E30[@]}" "$(spec "$DYN")"

# 8B: own weights from the public dataset (also checks that the dataset downloads)
OWN=/tmp/models/own-w8a16
if [ ! -f "$OWN/config.json" ]; then
  python - <<EOF
import os, subprocess
from kaggle_secrets import UserSecretsClient
env = dict(os.environ, KAGGLE_API_TOKEN=UserSecretsClient().get_secret("KAGGLE_API_TOKEN"))
subprocess.run(["kaggle", "datasets", "download", "bidauletsanzhar/soup-qwen3-8b-w8a16", "-p", "$OWN", "--unzip", "-q"], env=env, check=True)
EOF
fi
log "own weights: $(du -sh "$OWN" 2>/dev/null | cut -f1) $(ls "$OWN" 2>/dev/null | tr '\n' ' ')"
OWN_W8A16_DIR=$OWN bash scripts/configs/own_w8a16_eagle3_gate2.sh diag-8b-own-dyn "$(spec "$DYN")"
log "$(tail -n 1 "$R/summary.log")"
log "DIAG DONE"
