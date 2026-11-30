#!/usr/bin/env bash
# Bonus 30B tuning (~1.5 GPU hours). Reference: q30b-eagle3-gate2 = +19.1 (S1 78.0, S3 14.0, S4 86.0 good/min).
#   a. EAGLE3 with 2 draft tokens                                   S3,S1,S4
#   b. dynamic speculation: 3 tokens at batch 1-4, 2 at 5-16, 1 above  S3,S1,S4
#   c. 3 tokens + --enable-expert-parallel (if the flag exists)       S3,S1,S4
#   then the best of {reference, a, b, c} as a full run with quality.
# Progress: bash scripts/status.sh ; log: /kaggle/working/runs/q30b_tune.log, "Q30B TUNE DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/q30b_tune.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
CFG=scripts/configs/q30b_gate2.sh
EAGLE=(DRAFT_REPO=RedHatAI/Qwen3-30B-A3B-speculator.eagle3 DRAFT_REV=6afc5aa2477b923467fb9a8d906782b984a9a6ba
       DRAFT_DIR=/tmp/models/eagle3-30b)
spec() { echo "SPEC_CONFIG={\"method\":\"eagle3\",\"model\":\"{DRAFT_DIR}\",\"num_speculative_tokens\":$1$2}"; }
gpm() { grep -oE "^$2: [0-9.]+ good/min" "$R/$1/score.txt" 2>/dev/null | grep -oE "[0-9.]+ good" | grep -oE "[0-9.]+" || echo 0; }
val() { python -c "print(max($(gpm $1 S1),.01)**.35*max($(gpm $1 S3),.01)**.2*max($(gpm $1 S4),.01)**.2)"; }

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub > /dev/null 2>&1

declare -A ARGS
ARGS[t30-spec2]="$(spec 2 '')"
ARGS[t30-dyn]="$(spec 3 ',"num_speculative_tokens_per_batch_size":[[1,4,3],[5,16,2],[17,4096,1]]')"
bash $CFG t30-spec2 SCENARIOS=S3,S1,S4 QUALITY=0 "${EAGLE[@]}" "${ARGS[t30-spec2]}"
bash $CFG t30-dyn SCENARIOS=S3,S1,S4 QUALITY=0 "${EAGLE[@]}" "${ARGS[t30-dyn]}"
if vllm serve --help=all 2>/dev/null | grep -q -- "--enable-expert-parallel"; then
  ARGS[t30-ep]="$(spec 3 '')"
  bash $CFG t30-ep SCENARIOS=S3,S1,S4 QUALITY=0 "${EAGLE[@]}" "${ARGS[t30-ep]}" "VLLM_EXTRA_ARGS=--enable-expert-parallel"
else
  log "no --enable-expert-parallel flag in this vLLM"
fi

best=ref; best_v=$(python -c "print(78.0**.35*14.0**.2*86.0**.2)")
for t in t30-spec2 t30-dyn t30-ep; do
  [ -f "$R/$t/score.txt" ] || continue
  v=$(val $t); log "$t: S1 $(gpm $t S1), S3 $(gpm $t S3), S4 $(gpm $t S4) (value $v vs best $best_v)"
  python -c "import sys; sys.exit(0 if $v > $best_v * 1.02 else 1)" && { best=$t; best_v=$v; }
done
log "best: $best"
case "$best" in
  ref) bash $CFG t30-best-ref "${EAGLE[@]}" "$(spec 3 '')" ;;
  t30-ep) bash $CFG t30-best-ep "${EAGLE[@]}" "${ARGS[t30-ep]}" "VLLM_EXTRA_ARGS=--enable-expert-parallel" ;;
  *) bash $CFG "t30-best-${best#t30-}" "${EAGLE[@]}" "${ARGS[$best]}" ;;
esac
log "$(tail -n 1 "$R/summary.log")"
log "Q30B TUNE DONE"
