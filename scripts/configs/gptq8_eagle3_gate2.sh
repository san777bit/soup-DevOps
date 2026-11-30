#!/usr/bin/env bash
# 8-bit weight-only (GPTQ-Int8, community quant of Qwen3-8B) + TP2 + EAGLE3 + router gate K=2.
# Same as fp16_eagle3_gate2.sh with other weights: half the bytes read per token, quality to be checked.
cd "$(dirname "$0")/../.." || exit 1
exec bash scripts/configs/fp16_eagle3_gate2.sh "${1:-gptq8-eagle3-gate2}" \
  MODEL_REPO=JunHowie/Qwen3-8B-GPTQ-Int8 MODEL_REV=e131f54dea2ba1f99bbee218f75548ed00646cb9 \
  MODEL_DIR=/tmp/models/Qwen3-8B-GPTQ-Int8 \
  "${@:2}"
