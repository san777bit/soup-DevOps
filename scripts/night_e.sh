#!/usr/bin/env bash
# Night block E (2026-12-04), all on top of H33 (SOUP_PREFILL_SDPA=1):
#   h37-v2d    SOUP_VERIFY_ATTN=32,2,1,-1: KV tile 32 / 2 warps / 1 stage for verify batches that take the 2D launch
#              (> 32 requests; attn_bench: x1.16-1.25 at 48-64 requests), S1,S4
#   h38-spec4  EAGLE3 4 draft tokens at batch 1, 3 above ([[1,1,4],[2,4096,3]]), S3
#   final-*    full run with quality (S3,S1,S2,S4): H33 + winners (> 2 % over h33-sdpa in the scenarios they touch)
# Reference: h33-sdpa S1 90.5, S3 10.0, S4 82.5 (same session).
# Log: /kaggle/working/runs/night_e.log, "NIGHT E DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_e.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
gt() { python -c "import sys; sys.exit(0 if $1 > $2 else 1)"; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4); $(grep -o 'SCORE.*\|quality: [0-9.]*' $R/$1/score.txt | tr '\n' ' ')"; }
v14() { python -c "print(max($(gpm $1 S1),.01)**.35*max($(gpm $1 S4),.01)**.2)"; }
CFG=scripts/configs/gptq8_eagle3_gate2.sh
EAGLE='{"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3'
COMMON=(ROUTER_LONG_ORDER=sjf SOUP_PREFILL_SDPA=1)

bash $CFG h37-v2d SCENARIOS=S1,S4 QUALITY=0 "${COMMON[@]}" SOUP_VERIFY_ATTN=32,2,1,-1;   row h37-v2d
bash $CFG h38-spec4 SCENARIOS=S3 QUALITY=0 "${COMMON[@]}" \
  "SPEC_CONFIG=$EAGLE,\"num_speculative_tokens_per_batch_size\":[[1,1,4],[2,4096,3]]}"; row h38-spec4

FIN=("${COMMON[@]}"); NAME=final-sdpa
if gt "$(v14 h37-v2d)" "$(v14 h33-sdpa) * 1.02"; then FIN+=(SOUP_VERIFY_ATTN=32,2,1,-1); NAME+=-v2d; fi
if gt "$(gpm h38-spec4 S3)" "$(gpm h33-sdpa S3) * 1.02"; then
  FIN+=("SPEC_CONFIG=$EAGLE,\"num_speculative_tokens_per_batch_size\":[[1,1,4],[2,4096,3]]}"); NAME+=-spec4
fi
log "final: $NAME (${FIN[*]})"
bash $CFG $NAME "${FIN[@]}";                                                              row $NAME
log "NIGHT E DONE"
