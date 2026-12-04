#!/usr/bin/env bash
# Night block A (2026-12-04): engine/host knobs, outputs unchanged (same weights, EAGLE3 3 tokens, gate K=2 sjf).
#   a-ref        submitted config, S1,S2,S4 (paired reference), CPU/GPU-clock sampler running all block
#   h29-norouter loadgen straight to vLLM on :8000 (router moved to :8009), S1,S4: cost of the proxy hop
#   h30-exllama  VLLM_DISABLED_KERNELS=Marlin,Conch -> Exllama int8 kernel (dequant + cuBLAS for large M), S3,S1,S2,S4
#   h31-api2     --api-server-count 2 (frontend in two processes), S1,S4
# Log: /kaggle/working/runs/night_a.log, "NIGHT A DONE" at the end.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/night_a.log"; }
export HF_HOME=${HF_HOME:-/tmp/hf}
gpm() { awk -v s="$2" '$1 == s && $4 ~ /^[0-9.]+$/ {print $4; f=1; exit} END {if (!f) print 0}' "$R/$1/score.txt" 2>/dev/null \
        || echo 0; }
row() { log "$1: S1 $(gpm $1 S1), S2 $(gpm $1 S2), S3 $(gpm $1 S3), S4 $(gpm $1 S4); $(grep -o 'Using [A-Za-z0-9]*Kernel for mixed-precision' $R/$1/serve_logs/replica0.log 2>/dev/null | head -1)"; }

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub > /dev/null 2>&1
OWN=/tmp/models/own-w8a16
if [ ! -f "$OWN/config.json" ]; then
  if d=$(dirname "$(find /kaggle/input -path '*soup-qwen3-8b-w8a16*' -name config.json 2>/dev/null | head -1)") \
     && [ -f "$d/config.json" ]; then cp -r "$d" "$OWN"
  fi
fi
if [ -f "$OWN/config.json" ]; then
  export OWN_W8A16_DIR=$OWN; CFG=scripts/configs/own_w8a16_eagle3_gate2.sh
else  # weights dataset not attached: community GPTQ-Int8 from HF, same speed (H18); all comparisons are paired
  CFG=scripts/configs/gptq8_eagle3_gate2.sh
fi
log "weights: $CFG"
pgrep -f 'scripts/sample[r].sh' > /dev/null || setsid nohup bash scripts/sampler.sh "$R/sampler.log" > /dev/null 2>&1 < /dev/null &
SJF=ROUTER_LONG_ORDER=sjf

bash $CFG a-ref SCENARIOS=S1,S2,S4 QUALITY=0 $SJF;                                   row a-ref
bash $CFG h29-norouter SCENARIOS=S1,S4 QUALITY=0 $SJF BASE_PORT=8000 PORT=8009;      row h29-norouter
bash $CFG h30-exllama SCENARIOS=S3,S1,S2,S4 QUALITY=0 $SJF \
  VLLM_DISABLED_KERNELS=MarlinLinearKernel,ConchLinearKernel;                        row h30-exllama
bash $CFG h31-api2 SCENARIOS=S1,S4 QUALITY=0 $SJF "VLLM_EXTRA_ARGS=--api-server-count 2"; row h31-api2
log "NIGHT A DONE"
