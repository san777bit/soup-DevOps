#!/usr/bin/env bash
# Diagnostic (no score): prefill/decode probes (scripts/prefill_probe.py) on the submitted engine config, then the
# same probes with the Triton prefill-tile override (scripts/patch_triton_prefill_tile.py) for each tile given:
#   bash scripts/probe_block.sh "64,32,4,1" "64,64,4,1" ...
# Results: /kaggle/working/runs/probe.jsonl, log: /kaggle/working/runs/probe.log, "PROBE DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/probe.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
BASE=(GPUS_PER_REPLICA=2 MODEL_REPO=JunHowie/Qwen3-8B-GPTQ-Int8 MODEL_REV=e131f54dea2ba1f99bbee218f75548ed00646cb9
      MODEL_DIR=/tmp/models/Qwen3-8B-GPTQ-Int8 DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3
      DRAFT_REV=08610ffa01dd9f16731fe8f627b85905b6aa51c4 DRAFT_DIR=/tmp/models/eagle3
      'SPEC_CONFIG={"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}')
stop_all() {
  for p in $(pgrep -f 'vllm serv[e]') $(pgrep -f 'server/route[r].py'); do kill "$p" 2>/dev/null; done
  for _ in $(seq 1 60); do
    (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) < 1000 )) && break
    sleep 2
  done
}
probe() {  # TAG [ENV=...]
  local tag=$1; shift
  stop_all
  mkdir -p "$R/$tag"
  log "$tag: launch ($*)"
  if ! env "${BASE[@]}" "$@" LOG_DIR="$R/$tag/serve_logs" bash server/launch.sh > "$R/$tag/launch.txt" 2>&1; then
    log "$tag: launch FAILED"; tail -n 20 "$R/$tag/launch.txt" >> "$R/probe.log"; return 1
  fi
  python scripts/prefill_probe.py --url http://127.0.0.1:8001 --tag "$tag" --out "$R/probe.jsonl" >> "$R/probe.log" 2>&1 \
    || log "$tag: probe FAILED"
  log "$tag: $(tail -n 1 "$R/probe.jsonl")"
}

probe p-ref
python scripts/patch_triton_prefill_tile.py >> "$R/probe.log" 2>&1
for t in "$@"; do probe "p-tile-${t//,/-}" "SOUP_PREFILL_ATTN=$t"; done
stop_all
log "PROBE DONE"
