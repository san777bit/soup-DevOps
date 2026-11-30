#!/usr/bin/env bash
# Tuning block on a fresh Kaggle T4 x2 session (~1 GPU hour), base = scripts/configs/fp16_eagle3_gate2.sh
# (+69.8: S1 90.5, S2 3.9, S3 6.6, S4 86.5 good/min).
#   0. setup: offline vLLM install from the wheels dataset, aiohttp/pyarrow/transformers
#   1. EAGLE3 num_speculative_tokens 4 and 5  -> S3 + S1
#   2. S2 with gate K=1, S2 with --max-num-batched-tokens 1024 (K=2)
#   3. full run (with quality) of the best combination
# Progress: bash scripts/status.sh ; summary: /kaggle/working/runs/summary.log ; "TUNE DONE" in runs/tune.log.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/tune.log"; }
CFG=scripts/configs/fp16_eagle3_gate2.sh
spec() { echo "SPEC_CONFIG={\"method\":\"eagle3\",\"model\":\"{DRAFT_DIR}\",\"num_speculative_tokens\":$1}"; }
# good/min of a scenario from a run's score.txt (0 if missing)
gpm() { grep -oE "^$2: [0-9.]+ good/min" "$R/$1/score.txt" 2>/dev/null | grep -oE "[0-9.]+ good" | grep -oE "[0-9.]+" || echo 0; }

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub > /dev/null 2>&1
python -c "import vllm; print('vllm', vllm.__version__)" | tee -a "$R/tune.log"

for n in 4 5; do
  bash $CFG "spec$n" SCENARIOS=S3,S1 QUALITY=0 "$(spec $n)"
done
bash $CFG s2-k1 SCENARIOS=S2 QUALITY=0 ROUTER_LONG_CONCURRENCY=1
bash $CFG s2-mnbt1k SCENARIOS=S2 QUALITY=0 "VLLM_EXTRA_ARGS=--max-num-batched-tokens 1024"

# choose: spec tokens by the weighted S3/S1 gain against the base run (S3 6.6, S1 90.5; weights 0.20/0.35)
best_n=3; best_v=$(python -c "print(6.6**0.2*90.5**0.35)")
for n in 4 5; do
  v=$(python -c "print(max($(gpm spec$n S3),0.01)**0.2*max($(gpm spec$n S1),0.01)**0.35)")
  python -c "import sys; sys.exit(0 if $v > $best_v * 1.02 else 1)" && { best_n=$n; best_v=$v; }
done
# S2: base K=2 gave 3.9
s2_args=(); s2_best=3.9; s2_tag=base
k1=$(gpm s2-k1 S2); m1=$(gpm s2-mnbt1k S2)
python -c "import sys; sys.exit(0 if $k1 > $s2_best else 1)" && { s2_args=(ROUTER_LONG_CONCURRENCY=1); s2_best=$k1; s2_tag=k1; }
python -c "import sys; sys.exit(0 if $m1 > $s2_best else 1)" && { s2_args=("VLLM_EXTRA_ARGS=--max-num-batched-tokens 1024"); s2_best=$m1; s2_tag=mnbt1k; }
log "choice: spec tokens $best_n; S2 $s2_tag ($s2_best good/min; k1 $k1, mnbt1k $m1)"

bash $CFG "best-spec${best_n}-s2${s2_tag}" "$(spec $best_n)" "${s2_args[@]}"
log "TUNE DONE"
