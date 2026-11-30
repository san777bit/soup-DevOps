#!/usr/bin/env bash
# H22 + H23 block (~2-2.5 GPU hours).
# H22: router long gate admits the shortest waiting long prompt first (ROUTER_LONG_ORDER=sjf) instead of FIFO.
# H23: 30B dynamic speculation schedule that drops draft tokens at a smaller batch size.
#   8B : own W8A16 + EAGLE3 3 tokens + gate K=2: S2 with FIFO and with SJF (paired, same session)
#   30B: gate K=2 + EAGLE3 + SJF, schedules B and C: S3,S1,S2,S4 (reference dyn A: S1 91.5, S3 13.6, S4 97.0, S2 4.0)
#   then full runs with quality: 8B best order, 30B best schedule/order.
# Log: /kaggle/working/runs/sjf.log, "SJF BLOCK DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/sjf.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
val() { python -c "print(max($(gpm $1 S1),.01)**.35*max($(gpm $1 S3),.01)**.2*max($(gpm $1 S4),.01)**.2)"; }
gt() { python -c "import sys; sys.exit(0 if $1 > $2 else 1)"; }

SCHED_A='[[1,4,3],[5,16,2],[17,4096,1]]'
SCHED_B='[[1,2,3],[3,8,2],[9,4096,1]]'
SCHED_C='[[1,1,3],[2,4,2],[5,4096,1]]'
spec() { echo "SPEC_CONFIG={\"method\":\"eagle3\",\"model\":\"{DRAFT_DIR}\",\"num_speculative_tokens\":3$1}"; }
dyn() { spec ",\"num_speculative_tokens_per_batch_size\":$1"; }
CFG30=scripts/configs/q30b_gate2.sh
E30=(DRAFT_REPO=RedHatAI/Qwen3-30B-A3B-speculator.eagle3 DRAFT_REV=6afc5aa2477b923467fb9a8d906782b984a9a6ba
     DRAFT_DIR=/tmp/models/eagle3-30b)

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub kaggle > /dev/null 2>&1

OWN=/tmp/models/own-w8a16
if [ ! -f "$OWN/config.json" ]; then
  python - <<EOF
import os, subprocess
from kaggle_secrets import UserSecretsClient
env = dict(os.environ, KAGGLE_API_TOKEN=UserSecretsClient().get_secret("KAGGLE_API_TOKEN"))
subprocess.run(["kaggle", "datasets", "download", "bidauletsanzhar/soup-qwen3-8b-w8a16", "-p", "$OWN", "--unzip", "-q"], env=env, check=True)
EOF
fi
log "own weights: $(du -sh "$OWN" 2>/dev/null | cut -f1)"
export OWN_W8A16_DIR=$OWN
CFG8=scripts/configs/own_w8a16_eagle3_gate2.sh

# ---- 8B: S2 FIFO vs SJF ----
bash $CFG8 h22-8b-fifo SCENARIOS=S2 QUALITY=0 ROUTER_LONG_ORDER=fifo
bash $CFG8 h22-8b-sjf SCENARIOS=S2 QUALITY=0 ROUTER_LONG_ORDER=sjf
f8=$(gpm h22-8b-fifo S2); s8=$(gpm h22-8b-sjf S2)
log "8B S2: fifo $f8, sjf $s8 good/min"

# ---- 30B: schedules B, C with SJF ----
bash $CFG30 h23-30b-B-sjf SCENARIOS=S3,S1,S2,S4 QUALITY=0 ROUTER_LONG_ORDER=sjf "${E30[@]}" "$(dyn "$SCHED_B")"
bash $CFG30 h23-30b-C-sjf SCENARIOS=S3,S1,S2,S4 QUALITY=0 ROUTER_LONG_ORDER=sjf "${E30[@]}" "$(dyn "$SCHED_C")"
best=A; best_v=$(python -c "print(91.5**.35*13.6**.2*97.0**.2)"); s2sum=0; s2n=0
for t in B C; do
  tag=h23-30b-$t-sjf; [ -f "$R/$tag/score.txt" ] || { log "$tag: no score"; continue; }
  v=$(val $tag); s2=$(gpm $tag S2)
  log "$tag: S1 $(gpm $tag S1), S2 $s2, S3 $(gpm $tag S3), S4 $(gpm $tag S4) (value $v vs best $best_v)"
  s2sum=$(python -c "print($s2sum + $s2)"); s2n=$((s2n + 1))
  gt "$v" "$best_v * 1.02" && { best=$t; best_v=$v; }
done
s2m=$(python -c "print($s2sum / max($s2n, 1))")
log "30B best schedule: $best; SJF S2 mean $s2m vs FIFO reference 4.0"

# ---- full runs with quality ----
if gt "$s8" "$f8 * 1.02"; then o8=sjf; else o8=fifo; fi
log "8B full: order $o8"
bash $CFG8 "h22-8b-full-$o8" ROUTER_LONG_ORDER=$o8
log "$(tail -n 1 "$R/summary.log")"

if gt "$s2m" "4.0 * 1.02"; then o30=sjf; else o30=fifo; fi
case $best in A) S=$SCHED_A ;; B) S=$SCHED_B ;; C) S=$SCHED_C ;; esac
log "30B full: schedule $best, order $o30"
bash $CFG30 "h23-30b-full-$best-$o30" ROUTER_LONG_ORDER=$o30 "${E30[@]}" "$(dyn "$S")"
log "$(tail -n 1 "$R/summary.log")"
log "SJF BLOCK DONE"
