#!/usr/bin/env bash
# Bonus model: official Qwen3-30B-A3B-GPTQ-Int4 (same weights as the kit's 30B baseline), TP2, router gate K=2.
# Compared against the kit's baseline_30b.json. Extra KEY=VAL after the tag override (e.g. the EAGLE3 config).
cd "$(dirname "$0")/../.." || exit 1
exec bash scripts/run_full.sh "${1:-q30b-gate2}" BASELINE=baseline_30b.json \
  SERVED_MODEL=qwen3-30b-a3b GPUS_PER_REPLICA=2 \
  MODEL_REPO=Qwen/Qwen3-30B-A3B-GPTQ-Int4 MODEL_REV=9b534e4318b7ebc3c961a839f13eb18b1833f441 \
  MODEL_DIR=/tmp/models/Qwen3-30B-A3B-GPTQ-Int4 \
  ROUTER_LONG_CHARS=8000 ROUTER_LONG_CONCURRENCY=2 \
  "${@:2}"
