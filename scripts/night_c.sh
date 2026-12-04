#!/usr/bin/env bash
# Night block C (2026-12-04): H34 decode/verify attention through one batched SDPA call (SOUP_VERIFY_SDPA=1).
# Needs eager attention for decode steps, so both runs use cudagraph_mode PIECEWISE; all with H33 (SDPA prefill).
#   h34-vsdpa  SOUP_PREFILL_SDPA=1 SOUP_VERIFY_SDPA=1 + PIECEWISE, S3,S1,S4
#   h34-pw     SOUP_PREFILL_SDPA=1 + PIECEWISE (control: cost of losing FULL decode graphs), S3,S1,S4
# Reference in the same session: h33-sdpa (FULL_AND_PIECEWISE): S1 90.5, S3 10.0, S4 82.5.
# Log: /kaggle/working/runs/night_c.log, "NIGHT C DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_c.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4); TPOT S1/S3 $(awk '$1=="S1"||$1=="S3"{print $1, $7}' $R/$1/score.txt | tr '\n' ' ')"; }
CFG=scripts/configs/gptq8_eagle3_gate2.sh
PW='VLLM_EXTRA_ARGS=--compilation-config={"cudagraph_mode":"PIECEWISE"}'
bash $CFG h34-vsdpa SCENARIOS=S3,S1,S4 QUALITY=0 ROUTER_LONG_ORDER=sjf SOUP_PREFILL_SDPA=1 SOUP_VERIFY_SDPA=1 "$PW"; row h34-vsdpa
bash $CFG h34-pw SCENARIOS=S3,S1,S4 QUALITY=0 ROUTER_LONG_ORDER=sjf SOUP_PREFILL_SDPA=1 "$PW"; row h34-pw
log "NIGHT C DONE"
