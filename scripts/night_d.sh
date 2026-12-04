#!/usr/bin/env bash
# Night block D (2026-12-04): on top of H33 (SOUP_PREFILL_SDPA=1), revisit the host-side knobs of block A.
#   h35-api2    --api-server-count 2, S1,S4
#   h36-direct  no router (loadgen -> vLLM :8000, so no long-prefill gate either), S1,S2,S4:
#               with 7x faster prefill attention, is the gate still needed for S2?
# Reference: h33-sdpa S1 90.5, S2 6.4, S4 82.5 (same session).
# Log: /kaggle/working/runs/night_d.log, "NIGHT D DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_d.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4)"; }
CFG=scripts/configs/gptq8_eagle3_gate2.sh
# wait for block C to finish (same GPUs)
while pgrep -f 'night_[c].sh' > /dev/null; do sleep 20; done
bash $CFG h35-api2 SCENARIOS=S1,S4 QUALITY=0 ROUTER_LONG_ORDER=sjf SOUP_PREFILL_SDPA=1 \
  "VLLM_EXTRA_ARGS=--api-server-count 2";                                                      row h35-api2
bash $CFG h36-direct SCENARIOS=S1,S2,S4 QUALITY=0 SOUP_PREFILL_SDPA=1 BASE_PORT=8000 PORT=8009; row h36-direct
log "NIGHT D DONE"
