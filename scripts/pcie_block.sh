#!/usr/bin/env bash
# PCIe / Turing tuning block (~1.5 GPU hours), base = scripts/configs/fp16_eagle3_gate2.sh.
#   0. setup + interconnect facts: nvidia-smi topo, CUDA P2P, GPU0->GPU1 copy bandwidth
#   1. base (same-session reference)               S1,S2
#   2. TP2 with NCCL only (--disable-custom-all-reduce)  S1,S2
#   3. FLEX_ATTENTION instead of TRITON_ATTN       S1,S2
#   4. PP2 (pipeline) without speculation          S3,S1,S2
#   5. PP2 + EAGLE3                                 S3,S1,S2
# Progress: bash scripts/status.sh ; summary: /kaggle/working/runs/summary.log ; "PCIE DONE" in runs/pcie.log.
set -u
cd "$(dirname "$0")/.." || exit 1
R=/kaggle/working/runs; mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/pcie.log"; }
CFG=scripts/configs/fp16_eagle3_gate2.sh

log "setup"
if ! python -c "import vllm" 2>/dev/null; then
  W=$(find /kaggle/input -name "vllm-0.34.0*.whl" | head -1)
  pip install -q --no-index --find-links "$(dirname "$W")" "vllm==0.34.0" aiohttp > /dev/null 2>&1
fi
pip install -q pyarrow transformers huggingface_hub > /dev/null 2>&1

{ echo "== nvidia-smi topo -m"; nvidia-smi topo -m
  python - <<'EOF'
import time, torch
print("CUDA P2P 0->1:", torch.cuda.can_device_access_peer(0, 1), " 1->0:", torch.cuda.can_device_access_peer(1, 0))
x = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda:0"); y = torch.empty_like(x, device="cuda:1")
for _ in range(3): y.copy_(x)
torch.cuda.synchronize(0); torch.cuda.synchronize(1); t = time.time()
for _ in range(10): y.copy_(x)
torch.cuda.synchronize(0); torch.cuda.synchronize(1)
print(f"GPU0->GPU1 copy: {10 * x.numel() / (time.time() - t) / 1e9:.1f} GB/s")
EOF
} > "$R/interconnect.txt" 2>&1
log "interconnect:"; sed 's/^/    /' "$R/interconnect.txt" >> "$R/pcie.log"

if vllm serve --help=all 2>/dev/null | grep -q -- "--attention-backend"; then
  FLEX=("VLLM_EXTRA_ARGS=--attention-backend FLEX_ATTENTION"); log "attention backend via CLI flag"
else
  FLEX=(VLLM_ATTENTION_BACKEND=FLEX_ATTENTION); log "attention backend via env VLLM_ATTENTION_BACKEND"
fi

bash $CFG pcie-base SCENARIOS=S1,S2 QUALITY=0
bash $CFG pcie-nccl SCENARIOS=S1,S2 QUALITY=0 "VLLM_EXTRA_ARGS=--disable-custom-all-reduce"
bash $CFG pcie-flex SCENARIOS=S1,S2 QUALITY=0 "${FLEX[@]}"
bash $CFG pcie-pp2 SCENARIOS=S3,S1,S2 QUALITY=0 PARALLEL=pp SPEC_CONFIG= DRAFT_REPO=
bash $CFG pcie-pp2-eagle3 SCENARIOS=S3,S1,S2 QUALITY=0 PARALLEL=pp

for t in pcie-base pcie-nccl pcie-flex pcie-pp2 pcie-pp2-eagle3; do
  b=$(grep -ohE "Using [A-Z_]+ attention backend" "$R/$t/serve_logs/replica0.log" 2>/dev/null | sort -u | tr '\n' ' ')
  log "$t: $(grep -hE '^S[1-3]:' "$R/$t/score.txt" 2>/dev/null | sed -E 's/ vs .*-> / /' | tr '\n' ' ') | $b"
done
log "PCIE DONE"
