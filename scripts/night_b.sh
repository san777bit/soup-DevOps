#!/usr/bin/env bash
# Night block B (2026-12-04): H33 prefill attention through torch SDPA (scripts/patch_triton_prefill_tile.py).
#   h33-sdpa  SOUP_PREFILL_SDPA=1, full run with quality (S3,S1,S2,S4)
#   b-ref     submitted config again, S1,S2,S4 (pairs with a-ref from block A: drift inside the session)
# Log: /kaggle/working/runs/night_b.log, "NIGHT B DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_b.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4); $(grep -o 'SCORE.*\|quality: [0-9.]*' $R/$1/score.txt | tr '\n' ' ')"; }
CFG=scripts/configs/gptq8_eagle3_gate2.sh
SJF=ROUTER_LONG_ORDER=sjf
pgrep -f 'scripts/sample[r].sh' > /dev/null || setsid nohup bash scripts/sampler.sh "$R/sampler.log" > /dev/null 2>&1 < /dev/null &

for t in ${RUNS:-h33-sdpa b-ref}; do
  case $t in
    h33-sdpa) bash $CFG $t $SJF SOUP_PREFILL_SDPA=1 ;;
    b-ref)    bash $CFG $t SCENARIOS=S1,S2,S4 QUALITY=0 $SJF ;;
    *)        bash $CFG $t $SJF ${EXTRA:-} ;;
  esac
  row $t
done
log "NIGHT B DONE"
