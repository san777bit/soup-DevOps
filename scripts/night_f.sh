#!/usr/bin/env bash
# Night block F (2026-12-04): repeat H37 against H33 (S1,S4, alternating), then a full run with quality if H37 wins
# both pairs. h37-v2d vs h33-sdpa in block E: S1 91.5 vs 90.5, S4 85.5 vs 82.5 (below the 2 % weighted bar).
# Log: /kaggle/working/runs/night_f.log, "NIGHT F DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_f.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
gt() { python -c "import sys; sys.exit(0 if $1 > $2 else 1)"; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4); $(grep -o 'SCORE.*\|quality: [0-9.]*' $R/$1/score.txt | tr '\n' ' ')"; }
v14() { python -c "print(max($(gpm $1 S1),.01)**.35*max($(gpm $1 S4),.01)**.2)"; }
CFG=scripts/configs/gptq8_eagle3_gate2.sh
COMMON=(ROUTER_LONG_ORDER=sjf SOUP_PREFILL_SDPA=1)
V2D=SOUP_VERIFY_ATTN=32,2,1,-1
bash $CFG r2-h33 SCENARIOS=S1,S4 QUALITY=0 "${COMMON[@]}";        row r2-h33
bash $CFG r2-h37 SCENARIOS=S1,S4 QUALITY=0 "${COMMON[@]}" $V2D;   row r2-h37
if gt "$(v14 r2-h37)" "$(v14 r2-h33)" && gt "$(v14 h37-v2d)" "$(v14 h33-sdpa)"; then
  log "H37 wins both pairs: full run"
  bash $CFG final-sdpa-v2d "${COMMON[@]}" $V2D;                    row final-sdpa-v2d
else
  log "H37 not confirmed"
fi
log "NIGHT F DONE"
