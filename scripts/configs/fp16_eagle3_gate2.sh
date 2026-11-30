#!/usr/bin/env bash
# Candidate after block 2: fp16 weights (quality = baseline), TP2, EAGLE3 head, router long-prefill gate K=2.
cd "$(dirname "$0")/../.." || exit 1
exec bash scripts/run_full.sh "${1:-fp16-eagle3-gate2}" \
  GPUS_PER_REPLICA=2 \
  MODEL_REPO=Qwen/Qwen3-8B MODEL_REV=b968826d9c46dd6066d109eabc6255188de91218 MODEL_DIR=/tmp/models/Qwen3-8B \
  DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3 DRAFT_REV=08610ffa01dd9f16731fe8f627b85905b6aa51c4 \
  DRAFT_DIR=/tmp/models/eagle3 \
  'SPEC_CONFIG={"method":"eagle3","model":"{DRAFT_DIR}","num_speculative_tokens":3}' \
  ROUTER_LONG_CHARS=8000 ROUTER_LONG_CONCURRENCY=2 \
  "${@:2}"
