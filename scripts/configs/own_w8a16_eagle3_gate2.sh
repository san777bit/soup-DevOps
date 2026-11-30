#!/usr/bin/env bash
# Own W8A16 GPTQ weights (scripts/quantize_w8a16.py) + TP2 + EAGLE3 + router gate K=2.
# OWN_W8A16_DIR: the quantised model directory (local output or an attached weights dataset).
cd "$(dirname "$0")/../.." || exit 1
DIR="${OWN_W8A16_DIR:-/kaggle/working/weights/Qwen3-8B-W8A16}"
exec bash scripts/configs/fp16_eagle3_gate2.sh "${1:-own-w8a16-eagle3-gate2}" \
  MODEL_REPO=local MODEL_REV=local "MODEL_DIR=$DIR" \
  "${@:2}"
