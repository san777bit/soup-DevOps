# Results log

All runs on Kaggle GPU T4 x2 (2× Tesla T4 15 GB, driver 580, Python 3.13, vLLM 0.34.0, torch 2.14 + CUDA 13.0),
attention backend TRITON_ATTN (FlashAttention 2 needs SM 8.0+). Contest kit loadgen/quality/score unless noted.
Baseline (kit baseline.json): S1 54.5, S2 3.3, S3 2.2, S4 55 good/min, quality 75.33%.

## 2026-11-29 / 30: day-1 matrix (own probes, `scripts/t4_matrix.py`)

Raw: `results/T4_MATRIX.md`, `results/t4_matrix.jsonl`, logs in `results/logs/`.
Probes: S3 = 3 sequential × 512 tokens; S1-like = 16 dialogs per GPU × 256 tokens; S2-like = 32 docs per GPU × ~3.5k tokens, 50 out.

| config | S3 TPOT ms | S1-like TPOT p50 ms / out tok/s | S2-like prefill tok/s | note |
|---|---|---|---|---|
| fp16 TP2 (baseline settings) | 33.1 | 129 / 211 (2 GPU) | 856 (2 GPU) | |
| AWQ, 1 GPU | 26.1 | 100 / 131 | 464 | |
| AWQ TP2 | 14.2 | 99 / 259 (2 GPU) | 858 (2 GPU) | TP beats DP on latency, equal throughput |
| AWQ, no CUDA graphs | 56.1 | 101 / 130 | 465 | CUDA graphs are essential |
| AWQ + EAGLE3 (3 spec tokens) | 16.5 | 61 / 171 | 472 | mean acceptance length ~2.5 |
| AWQ + Qwen3-0.6B draft | 21.6 | 145 / 85 | 340 | loses under load |
| AWQ + n-gram | 25.5 | 125 / 96 | 427 | nothing to copy in chat answers |
| AWQ + Qwen3-1.7B draft | — | — | — | KV cache 0.86 GiB < needed at max_len 8192 |
| AWQ + fp8 KV cache | — | — | — | not supported: Triton backend needs SM89+ |
| W4A16 (compressed-tensors) | 26.0 | 100 / 131 | 464 | same as AWQ |
| GPTQ int8 (community) | 34.9 | 110 / 119 | 420 | |
| W8A8 int8 (compressed-tensors) | 47.1 | 117 / 119 | 521 | CutlassInt8ScaledMM runs on SM75; slow decode, +12% prefill |

## 2026-11-30 night block (`scripts/night_block.sh`)

Matmul ceiling per T4 (4096×12288, M = 2048 / 8192): fp16 24–27 / 20–22 TFLOPS, int8 `torch._int_mm` 10–11 TOPS.
INT8 tensor cores do not beat fp16 here.

### TP2 AWQ + EAGLE3, full contest run — **SCORE +75.2**

| scenario | good/min | vs baseline | TTFT p50/p95 s | TPOT p50/p95 ms | GPU util |
|---|---|---|---|---|---|
| S1 | 85.0 | ×1.56 | 0.83 / 3.17 | 84 / 107 | 100 / 100 |
| S2 | 2.8 | ×0.85 | 149 / 263 | 1320 / 1596 | 97 / 97 |
| S3 | 12.4 | ×5.64 | 0.23 / 0.30 | 9 / 11 | 100 / 100 |
| S4 | 91.0 | ×1.65 | 0.76 / 1.32 | 85 / 135 | 99 / 99 |

Errors 0. Quality 72.33% vs 75.33%: passes exactly at the −3 pp margin, no headroom for the hidden 1000-task set.
S2 is below baseline: with 64 long prompts at once every decode step shares the GPU with prefill chunks
(TPOT 1.3 s), so all answers finish near the end (E2E p50 220 s vs threshold 207 s).

### S2-only variants

| variant | S2 good/min | vs baseline | E2E p50 s | quality |
|---|---|---|---|---|
| TP2 AWQ + EAGLE3, `--max-num-batched-tokens 8192` | 2.2 | ×0.67 | 242.5 | — |
| TP2 W8A8-INT8 (no spec) | 2.7 | ×0.82 | 221.1 | 74.33% |

Bigger prefill chunks make S2 worse (longer steps for the decoding requests).

## 2026-11-30 block 2 (`scripts/block2.sh`): router long-prefill gate

Gate: at most K requests whose last user message is ≥ 8000 chars run at once, FIFO, held to completion
(`ROUTER_LONG_CHARS=8000`). Generation is unchanged.

| TP2 AWQ + EAGLE3 | S2 good/min | vs baseline | E2E p50 s | S2 TPOT p50 ms |
|---|---|---|---|---|
| no gate (night) | 2.8 | ×0.85 | 219.8 | 1320 |
| gate K=1 | 4.2 | ×1.27 | 157.8 | 16 |
| gate K=2 | 4.4 | ×1.33 | 152.6 | 90 |

Full run with gate K=2: S1 ×1.56, S2 ×1.33, S3 ×5.64, S4 ×1.65, errors 0, GPU util 97–100 %.
Speed alone would give **≈ +96**, but **quality 71.33 % fails** (threshold 72.33 %); the night run of the same
config gave 72.33 %. AWQ quality is both below the margin and not stable between runs → AWQ is rejected.

TP2 **fp16 + EAGLE3: quality 75.67 %** (baseline 75.33 %), startup 368 s with weights from HF,
EAGLE3 mean acceptance length 2.54–2.57. Speed not measured yet: next candidate.

## 2026-11-30 05:24 — TP2 fp16 + EAGLE3 + router gate K=2, full run — **SCORE +69.8** (current best valid)

`scripts/configs/fp16_eagle3_gate2.sh`, raw: `results/runs/fp16-eagle3-gate2/`. Fresh session; startup 431 s
(fp16 weights downloaded from HF) after a 198 s offline vLLM install.

| scenario | good/min | vs baseline | TTFT p50/p95 s | TPOT p50/p95 ms | GPU util |
|---|---|---|---|---|---|
| S1 | 90.5 | ×1.66 | 0.81 / 1.75 | 79 / 106 | 100 / 100 |
| S2 | 3.9 | ×1.18 | 167 / 308 | 99 / 162 | 97 / 97 |
| S3 | 6.6 | ×3.00 | 0.25 / 0.31 | 18 / 20 | 100 / 100 |
| S4 | 86.5 | ×1.57 | 0.79 / 1.33 | 90 / 132 | 98 / 98 |

Errors 0, quality 75.33 % (= baseline). EAGLE3 mean acceptance length 2.40.
Against AWQ + EAGLE3 + gate: S3 TPOT 18 vs 9 ms (fp16 decode reads 2× the weights), S2 ×1.18 vs ×1.33,
S1/S4 about the same; but this one passes quality with the full 3 pp margin.

## 2026-11-30 11:20 — tuning block (`scripts/tune_block.sh`), fresh session

Raw: `results/tune_2026-11-30/`. Variants of fp16 + EAGLE3 + gate K=2, only the scenarios they affect.

| variant | scenarios | result | vs base (S1 90.5, S2 3.9, S3 6.6) |
|---|---|---|---|
| EAGLE3 4 spec tokens | S3, S1 | S3 6.4 (TPOT 18 ms), S1 69.0 (TPOT p50 99 ms), acceptance length 3.30 | S3 same, **S1 −24 %** |
| EAGLE3 5 spec tokens | S3, S1 | S3 6.2, S1 68.8, acceptance 3.06 | worse |
| gate K=1 | S2 | 3.6 | within noise, not better |
| `--max-num-batched-tokens 1024` | S2 | 3.8 | within noise, not better |
| **repeat of the base config** (full, quality) | all | **+67.5**: S1 88.5, S2 4.0, S3 6.4, S4 84.0; quality 76.0 % | run-to-run spread ≈ 3 points |

More draft tokens are accepted (3.3 vs 2.4) but the extra verification work costs more than it saves:
single-user TPOT does not move, batched decode in S1 slows down. 3 spec tokens and K=2 stay.

## 2026-11-30 12:53 — PCIe / Turing tuning block (`scripts/pcie_block.sh`), same session

Raw: `results/pcie_2026-11-30/`. Interconnect: `nvidia-smi topo -m` shows **PHB** (through the PCIe host bridge / CPU),
CUDA P2P available both ways, GPU0→GPU1 copy **9.9 GB/s**. vLLM picks the `CUSTOM` all-reduce, then `PYNCCL`
(NCCL 2.30.7); `SymmMem` is not available on SM 7.5.

| variant (fp16 + EAGLE3 + gate K=2 unless noted) | S1 good/min | S2 good/min | S3 good/min | vs base |
|---|---|---|---|---|
| **base** (TP2, custom all-reduce, TRITON_ATTN) | **88.75** (TPOT p50 80 ms) | **3.9** | (6.4–6.6 earlier) | — |
| NCCL only (`--disable-custom-all-reduce`) | 75.0 (TPOT p95 123 ms) | 3.9 | — | S1 −15 % |
| `--attention-backend FLEX_ATTENTION` | 40.75 (TPOT p50 128 ms) | 2.3 | — | S1 −54 %, S2 −41 % |
| PP2, no speculation | 35.75 (TPOT p50 182 ms) | 2.5 | 1.6 (TPOT 62 ms) | everything far worse |
| PP2 + EAGLE3 | — | — | — | does not start: 0.24 GiB left for KV cache |

All three engine defaults that matter here are already the best choice on this hardware: vLLM's custom all-reduce
over P2P beats NCCL, Triton attention beats Flex attention, tensor parallel beats pipeline parallel even for the
batched scenarios (with 2 stages the pipeline is half idle unless the batch is split into micro-batches,
and every token still crosses PCIe once per step).

## 2026-11-30 14:09 — TP2 GPTQ-Int8 + EAGLE3 + gate K=2, full run — **SCORE +82.6** (new best valid)

`scripts/configs/gptq8_eagle3_gate2.sh`, weights `JunHowie/Qwen3-8B-GPTQ-Int8` @ e131f54 (8-bit weight-only GPTQ of
Qwen3-8B), raw: `results/runs/gptq8-eagle3-gate2/`. Startup 330 s (weights from HF), KV cache 76,800 tokens
(fp16: 32,768), EAGLE3 mean acceptance length 2.30.

| scenario | good/min | vs baseline | TTFT p50/p95 s | TPOT p50/p95 ms | GPU util | fp16 run |
|---|---|---|---|---|---|---|
| S1 | 85.25 | ×1.56 | 0.88 / 1.97 | 82 / 113 | 100 / 100 | 88.5–90.5 |
| S2 | 4.2 | ×1.27 | 161 / 307 | 104 / 167 | 97 / 97 | 3.9–4.0 |
| S3 | 10.0 | ×4.55 | 0.25 / 0.35 | 11 / 13 | 100 / 100 | 6.4–6.6 |
| S4 | 83.0 | ×1.51 | 0.85 / 1.50 | 96 / 143 | 99 / 99 | 84–86.5 |

Errors 0, **quality 75.33 % = baseline**. Half the weight bytes per token: single-user TPOT 18 → 11 ms (S3 ×3 → ×4.6),
S2 a little better, S1/S4 within run-to-run noise of fp16.

## 2026-11-30 14:42 — own W8A16 GPTQ quantisation + full run — **SCORE +81.1**

`scripts/quantize_w8a16.py` (llm-compressor 0.15.0 GPTQModifier, scheme W8A16 = int8 weights, group 128, symmetric,
lm_head fp16, dampening 0.05), base Qwen/Qwen3-8B @ b968826, calibration 256 dialogs from ultrachat_200k
**train_sft** @ 8049631 rendered with the Qwen3 chat template (thinking off), max 2048 tokens. 42 min on the T4 session,
8.9 GB. vLLM serves it with `MarlinLinearKernel` (CompressedTensorsWNA16), KV cache 76,800 tokens, same as GPTQ-Int8.
Raw: `results/runs/own-w8a16-eagle3-gate2/` (incl. `weights_SOURCE.json`, quantisation log).

| scenario | good/min | vs baseline | TPOT p50/p95 ms | JunHowie GPTQ-Int8 run |
|---|---|---|---|---|
| S1 | 86.0 | ×1.58 | 80 / 110 | 85.25 |
| S2 | 4.0 | ×1.21 | 105 / 167 | 4.2 |
| S3 | 10.0 | ×4.55 | 11 / 13 | 10.0 |
| S4 | 83.5 | ×1.52 | 97 / 143 | 83.0 |

Errors 0, quality **74.67 %** (JunHowie 75.33 %, baseline 75.33 %, threshold 72.33 %): 2 of 300 public tasks
difference, within noise; 2.3 pp margin left. Speed identical to the community weights (same kernel and format class).

Published 2026-11-30 (re-quantised with the same script and seed on a fresh session, 40 min) as public Kaggle Datasets
`bidauletsanzhar/soup-qwen3-8b-w8a16` (9.5 GB, incl. `SOURCE.json`, `recipe.yaml`, the script) and
`bidauletsanzhar/soup-qwen3-8b-eagle3`; both download anonymously (HTTP 302).

## 2026-11-30 17:45 — bonus model Qwen3-30B-A3B-GPTQ-Int4 (`scripts/q30b_block.sh`)

Same official weights as the kit's 30B baseline, TP2, compared with `baseline_30b.json`
(S1 73.75, S2 2.7, S3 11, S4 82.5 good/min; its quality is not measured on the current public set yet).
Raw: `results/q30b_2026-11-30/`.

| variant | S1 | S2 | S3 | S4 | quality | SCORE |
|---|---|---|---|---|---|---|
| gate K=2 | 71.75 (×0.97) | 4.2 (**×1.56**) | 10.8 (×0.98) | 81.0 (×0.98) | 80.33 % | +9.8 |
| gate K=2 + EAGLE3 (RedHatAI/Qwen3-30B-A3B-speculator.eagle3 @ 6afc5aa, 3 tokens) | 78.0 (×1.06) | 4.0 (×1.48) | 14.0 (×1.27) | 86.0 (×1.04) | 78.67 % | **+19.1** |

Errors 0, GPU util 97–100 %. KV cache 73.7k tokens (49.2k with the head). EAGLE3 mean acceptance length 2.29
(per position 0.68 / 0.42 / 0.29) — like on 8B, but verifying draft tokens is costlier on the MoE (more experts
activated per step), so S3 TPOT only 10 → 8 ms. The gate transfers fully (S2 ×1.5). +19.1 is below the +20 bonus bar
and within run-to-run noise of it: not enough yet.

## 2026-11-30 18:42 — 30B tuning (`scripts/q30b_tune.sh`), same session

| variant (gate K=2 + EAGLE3) | S1 | S3 | S4 | full run |
|---|---|---|---|---|
| 3 tokens (reference) | 78.0 | 14.0 | 86.0 | +19.1, quality 78.67 % |
| 2 tokens | 77.0 | 14.2 | 87.0 | — |
| 3 tokens + `--enable-expert-parallel` | 78.75 | 13.4 | 86.0 | — |
| **dynamic: `num_speculative_tokens_per_batch_size` [[1,4,3],[5,16,2],[17,4096,1]]** | **91.5** | 13.6 | **97.0** | **+28.7**: S1 ×1.23, S2 ×1.48, S3 ×1.27, S4 ×1.18; quality **77.0 %** |

Dynamic speculation keeps 3 draft tokens for a single user and drops to 1 under load (mean acceptance 2.02):
S1/S4 +17–13 % with S3 unchanged. **But quality falls**: per-task comparison with the no-speculation run on the same
weights (80.33 %): 12 answers flip, **11 right → wrong, 1 wrong → right**; 125 of 300 answer texts differ;
CRUXEval 83 → 75 %, GSM8K 91 → 91 %, TriviaQA 67 → 65 %. Fixed 3 tokens: 78.67 %. On 8B, EAGLE3 did not lower quality
(fp16 75.33–76.0 % vs baseline 75.33 %). The asymmetry does not look like fp16 noise, so on the 30B MoE the
speculative path is not behaving like plain greedy decoding here. With the kit's rule (−3 pp of the baseline
measured in the same session, ≈ 80.3 % for these weights) 77.0 % would fail and 78.67 % would pass. Unresolved.

## 2026-11-30 20:04 — quality diagnosis (`scripts/diag_block.sh`)

Raw: `results/diag_2026-12-01/`. 30B quality twice per config, compared task by task with all earlier 30B runs:

| config | quality runs | mean |
|---|---|---|
| no speculation | 80.33, 78.33, 79.67 % | 79.44 % |
| EAGLE3, 3 tokens | 78.67, 78.00, 78.67 % | 78.44 % |
| EAGLE3, dynamic schedule | 77.00, 79.67, 79.33 % | 78.67 % |

| pair | flipped tasks (worse / better) | answer texts that differ |
|---|---|---|
| no spec run 1 → no spec run 2 | 12 (4 / 8) | 130 of 300 |
| no spec (first) → no spec run 1 | 12 (9 / 3) | 129 |
| dynamic run 1 → dynamic run 2 | 9 (5 / 4) | 124 |
| no spec run 1 → dynamic run 1 | 8 (2 / 6) | 119 |

**The 30B baseline engine itself is not deterministic** at temperature 0 (batch-dependent fp16 numerics in the MoE /
TP2 path): two runs without speculation differ in 130 of 300 answer texts and swing 2 pp in accuracy, and the
9:3 skew between two no-speculation runs shows that the 11:1 skew seen before was noise. Speculation changes the
mean by −0.8 to −1.0 pp, inside that spread. Quality risk for the bonus: the same-session baseline quality is itself
noisy by ±1 pp on 300 tasks (less on the hidden 1000).

8B, own W8A16 + EAGLE3 **dynamic** schedule + gate, full run (weights downloaded from the public dataset):
**+79.8**, S1 82.75, S2 4.1, S3 10.0, S4 84.0, quality 74.67 % — no gain over the fixed 3 tokens (+81.1: S1 86.0,
S4 83.5); on the dense 8B verification is cheap enough that fewer draft tokens under load do not pay off.

**Router bug found here**: one S4 request got HTTP 500 (errors E = 0.2 %). Cause: aiohttp reused a pooled
keep-alive connection that vLLM (uvicorn, 5 s idle timeout) was closing → `ServerDisconnectedError` before any
response, and the router only retried on connection-refused. Fixed: such requests are sent again (nothing reached
the client yet; generation is deterministic), idle upstream connections are dropped after 2 s, and a client closing
after `[DONE]` is no longer logged as an error (~1,480 such harmless tracebacks across the runs above).
Covered by two new router tests (15 in total).

## 2026-12-01 21:14 — H22 shortest-first long gate, H23 30B schedule (`scripts/sjf_block.sh`)

Raw: `results/sjf_2026-12-01/`. ~1.8 GPU hours, one session.

**H22.** The router long-prefill gate (K=2, ≥ 8000 chars) admitted waiting long prompts FIFO. In S2 all 64 arrive
at once with one E2E deadline (207 s), so the order only decides *which* answers make it in time. New option
`--long-order sjf` / `ROUTER_LONG_ORDER=sjf`: among waiting long prompts the one with the shortest new input
(last user message, chars) goes first, ties by arrival. Only admission order changes; the request body and the
generation are untouched (scheduler change, allowed by the rules). Default stays `fifo`. Tests: 17 pass
(shortest waiter first, a cancelled waiter does not leak a slot).

| run | S2 good / 64 | S2 good/min | TTFT p50 s | E2E p50 s |
|---|---|---|---|---|
| 8B own W8A16 + EAGLE3 3 tok, FIFO (paired) | 39 | 3.9 | 163.6 | 169.0 |
| 8B same, **SJF** (paired) | 42 | **4.2** | 153.6 | 160.0 |
| 8B same, SJF, full run | 43 | **4.3** | 151.9 | 153.5 |
| 30B dyn A, FIFO (reference, 2026-11-30) | 40 | 4.0 | 167.9 | 173.4 |
| 30B dyn B, SJF | 43 | 4.3 | 146.6 | 148.2 |
| 30B dyn C, SJF | 44 | 4.4 | 146.3 | 148.1 |
| 30B dyn A, SJF, full run | 44 | **4.4** | 146.7 | 148.4 |

SJF adds 3–4 good S2 answers out of 64 on both models (8B ×1.21 → ×1.30, 30B ×1.48 → ×1.63); S1/S3/S4 do not pass
the gate and are unchanged.

**H23.** 30B dynamic schedules that drop draft tokens earlier, all with SJF, S3,S1,S2,S4 without quality:

| schedule `num_speculative_tokens_per_batch_size` | S1 | S3 | S4 |
|---|---|---|---|
| A `[[1,4,3],[5,16,2],[17,4096,1]]` (reference) | 91.5 | 13.6 | 97.0 |
| B `[[1,2,3],[3,8,2],[9,4096,1]]` | 91.5 | 13.6 | 98.0 |
| C `[[1,1,3],[2,4,2],[5,4096,1]]` | 91.5 | 13.6 | 98.0 |

Identical within noise: S1/S4 run at batch well above 16, where all three schedules already use 1 token, and S3 is
batch 1 (3 tokens). Schedule A kept. **Negative.**

Full runs with quality:

| config | S1 | S2 | S3 | S4 | quality | SCORE | previous |
|---|---|---|---|---|---|---|---|
| 8B own W8A16 + EAGLE3 3 tok + gate K=2 **SJF** | 85.5 (×1.57) | 4.3 (×1.30) | 10.0 (×4.55) | 83.5 (×1.52) | 76.3 % (base 75.3 %) | **+84.1** | +81.1 (FIFO) |
| 30B GPTQ-Int4 + EAGLE3 dyn A + gate K=2 **SJF** | 89.5 (×1.21) | 4.4 (×1.63) | 14.0 (×1.27) | 98.0 (×1.19) | 78.33 % | **+31.3** | +28.7 (FIFO) |

Errors 0 in all runs. 30B quality 78.33 % is inside its own no-speculation spread (78.33–80.33 %).

## 2026-12-01 — public submission notebook (`bidauletsanzhar/soup-qwen3-8b-inference-2xt4`), batch run v2

Clean Kaggle batch session, GPU T4 x2, inputs attached as in the submission; `bash soup/server/launch.sh` with defaults.

Version 1 **failed the start limit**: vLLM read the 8.9 GB checkpoint straight from the dataset mount (GCS FUSE,
no prefetch because the file is larger than the 5.6 GB of free RAM) and was still at 0 % of the shard after 900 s.
Fix (`server/stage_weights.py`, c5cc291): copy the weight folders to local disk in 8 threads with 64 MiB reads,
in the background while vLLM installs: 8.9 GiB in 64 s (143 MiB/s), EAGLE3 1.9 GiB in 15 s, fully hidden.

Version 2: ready at **632 s of the notebook** (limit 900 s): clone 12 s, pip from the wheels dataset 299 s,
engine start (compile, CUDA graphs) 321 s.

| S1 | S2 | S3 | S4 | quality | errors | SCORE |
|---|---|---|---|---|---|---|
| 91.75 (×1.68) | 4.5 (×1.36) | 10.0 (×4.55) | 89.5 (×1.63) | 75.0 % (baseline 75.33 %) | 0 | **+93.5** |

GPU util 97–100 % on both cards in S1, S2, S4. Same config as the +84.1 run in the interactive session; the
difference (S1 85.5 → 91.75, S4 83.5 → 89.5) is session-to-session spread.

## 2026-12-01 — submission notebooks on the pinned tag `v1-final`, clean batch sessions

| notebook | ready (notebook time) | S1 | S2 | S3 | S4 | quality | errors | SCORE |
|---|---|---|---|---|---|---|---|---|
| 8B `soup-qwen3-8b-inference-2xt4` v3 | 671 s (pip 313 s, weight copy hidden, engine 342 s) | 83.75 (×1.54) | 4.2 (×1.27) | 9.8 (×4.45) | 82.0 (×1.49) | 75.67 % (baseline 75.33 %) | 0 | **+80.3** |
| 30B `soup-qwen3-30b-a3b-inference-2xt4` v1, vs `baseline_30b.json` | 704 s (pip 193 s, HF download 95 s, engine 407 s) | 90.5 (×1.23) | 4.3 (×1.59) | 14.0 (×1.27) | 97.5 (×1.18) | 78.33 % | 0 | **+30.9** |

Both under the 900 s start limit, GPU util 97–100 % in S1, S2, S4, gate order `sjf` confirmed in router stats.
8B over three clean/interactive runs of the same config: +84.1, +93.5, +80.3 (spread mostly S1/S4).
30B: +31.3 interactive, +30.9 clean: stable, bonus bar +20 passed in both.

## 2026-12-02 — safe block H24–H27 (`scripts/safe_block.sh`, raw: `results/safe_2026-12-02/`)

Scheduler/engine knobs only, outputs unchanged. Community GPTQ-Int8 weights (own W8A16 dataset not attached in
this session; same speed, H18), TP2 + EAGLE3 3 tokens + gate K=2 shortest first. All rows from one session.

| run | change | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| safe-ref | submitted config | 86.0 | 4.3 | — | 84.0 |
| h24-mnbt4096 | `--max-num-batched-tokens 4096` | 86.75 | 4.3 | — | 84.5 |
| h25-k3 | gate K=3 | — | 4.3 | — | — |
| h25-k1 | gate K=1 | — | 4.1 | — | — |
| h26-dyn | spec `[[1,16,3],[17,4096,2]]` | 81.0 | — | — | 87.0 |
| h27-suffix | `{"method":"suffix","num_speculative_tokens":8,"suffix_decoding_max_cached_requests":0}` | — | — | 6.6 (TPOT 20 ms) | — |

All four negative or noise; the submitted config stays. The planned final full run was stopped to save quota
(no config changed).

## 2026-12-02 — H28 DFlash drafter (`scripts/dflash_block.sh`, `dflash_block2.sh`, `dflash_diag.py`, raw: `results/dflash_2026-12-02/`)

Measurement only. Organisers allow any lossless draft method; this head is not served because its training data
(paper: Nemotron Post-Training V2 + CodeAlpaca) has no stated splits or decontamination against GSM8K/TriviaQA/CRUXEval.
Target: community GPTQ-Int8, TP2, gate K=2 sjf.

| run | spec | S3 good/min | TPOT p50/p95 ms | acceptance length | quality |
|---|---|---|---|---|---|
| h28-plain | none | 5.4 | — | — | 75.0 % |
| h28-dflash15 | DFlash 15, unpatched | 3.0 (15 req in 320 s) | — | 1.00 | 75.0 % (= greedy, nothing accepted) |
| diag tp2-eager, offline, unpatched | DFlash 15 | — | — | 1.00 (0 of 15300 drafted tokens) | — |
| diag tp2-eager, offline, patched | DFlash 15 | — | — | 2.87 | — |
| h28p-dflash15 | DFlash 15, patched | 9.0 | 13 / 18 | 3.85 | 75.33 % |
| h28p-dflash7 | DFlash 7, patched | 9.2 | 12 / 16 | 2.98 | — |
| reference (earlier sessions) | EAGLE3 3 | 9.8–10.0 | 11 / 14 | 2.5–3.0 | 75.0–76.3 % |

Root cause of 1.00: `hidden_norm(fc(concat(5 target hidden states)))` in fp16; Qwen3's large activations push `fc`
to inf (draft weights themselves are small, max |w| 6.6). Fix: divide each input row by max/64 before `fc`; RMSNorm
removes the scale. Even fixed, acceptance stays at 3.85 (paper 6.5 in bf16), and verifying 16 tokens per step costs
more than EAGLE3's 4, so S3 does not improve; S1/S4 (batch 32–64) were not run. Diff vs plain greedy over the 300
quality tasks: same verdict 299/300, identical answer tails 270/300 (fp16 numerical noise of batched verification).


## 2026-12-04 night — H29–H38: Turing attention (`scripts/night_a.sh` … `night_e.sh`, raw: `results/night_2026-12-04/`)

One Kaggle session, community GPTQ-Int8 weights (own W8A16 dataset not attached; same speed, H18), TP2 + EAGLE3 3 tokens,
gate K=2 shortest first unless stated. All rows below are from this session (it was slower than earlier ones:
reference S1 81–83 instead of 85–92).

### Diagnosis

- `scripts/sampler.sh` (top + nvidia-smi every 10 s): in S1/S2/S4 both T4 sit at the 70 W cap (throttle reason
  `SW power cap`, SM clock 1.2–1.36 of 1.59 GHz); CPU ~20 % idle, router ~1.5 % of a core. GPU-bound, not CPU-bound.
- `scripts/prefill_probe.py` (random-token prompts straight to vLLM, no prefix-cache hits):

| probe | tokens/s |
|---|---|
| prefill, 1 × 3500-token prompt | 780 |
| prefill, 7 × 500-token prompts (same linear work) | 1516 |
| decode 32 × 128 tokens at 300-token context | 408 |
| decode 32 × 128 tokens at 1500-token context | 235 |

  Same matmul work, half the speed with long prompts: attention is ~half of long-prompt prefill and ~40 % of
  decode at S1 context lengths.
- `scripts/attn_bench.py` (vLLM's Triton `unified_attention` alone, one T4, TP2 shapes 16 q / 4 kv heads): a 2048-token
  prefill chunk at 3500 context takes 57–59 ms per layer (~0.7 TFLOPS; ×36 layers ≈ 2 s per chunk). Torch SDPA
  (memory-efficient CUTLASS kernel, works on SM75) on the same chunk after gathering the paged KV: 6.9 ms (×8.3),
  max abs diff 1.2e-4. Larger Triton query tiles (`BLOCK_M` 64/128) are 4× slower on Turing (probe `p-tile-64-32-4-1`:
  prefill 196 tok/s).

### Scored runs

| run | change | S1 | S2 | S3 | S4 | quality | SCORE |
|---|---|---|---|---|---|---|---|
| a-ref | submitted config | 81.0 | 4.2 | — | 82.5 | — | — |
| b-ref | submitted config, 90 min later | 83.0 | 4.2 | — | 81.5 | — | — |
| h29-norouter | loadgen → vLLM directly (router on another port) | 83.5 | — | — | 82.5 | — | — |
| h30-exllama | `VLLM_DISABLED_KERNELS=MarlinLinearKernel,ConchLinearKernel` → Exllama int8 GEMM | 68.0 | 4.3 | 8.2 | 66.0 | — | — |
| h31-api2 | `--api-server-count 2` | 84.5 | — | — | 81.5 | — | — |
| **h33-sdpa** | **prefill attention through torch SDPA (`SOUP_PREFILL_SDPA=1`)** | **90.5** | **6.4** | **10.0** | **82.5** | **74.7 %** | **+106.9** |
| h34-vsdpa | + decode/verify attention as one batched SDPA (`SOUP_VERIFY_SDPA=1`), needs `cudagraph_mode` PIECEWISE | 78.5 | — | 6.2 | 73.0 | — | — |
| h34-pw | H33 + PIECEWISE only (control) | 91.25 | — | 6.4 | 82.5 | — | — |
| h35-api2 | H33 + `--api-server-count 2` | 89.5 | — | — | 83.0 | — | — |
| h36-direct | H33, no router (so no long gate) | 91.0 | 6.4 | — | 82.0 | — | — |
| h37-v2d | H33 + `SOUP_VERIFY_ATTN=32,2,1,-1` (Triton verify launch for > 32 requests) | 91.5 | — | — | 85.5 | — | — |
| h38-spec4 | H33 + 4 draft tokens at batch 1 (`[[1,1,4],[2,4096,3]]`) | — | — | 10.0 | — | — | — |
| final-sdpa | H33, full run | 90.25 | 6.4 | 10.0 | 81.5 | 74.7 % | +106.2 |
| r2-h33 | H33 again (pair 2) | 90.5 | — | — | 82.0 | — | — |
| r2-h37 | H37 again (pair 2) | 90.75 | — | — | 85.5 | — | — |
| **final-sdpa-v2d** | **H33 + H37, full run** | **90.75** | **6.4** | **10.0** | **85.0** | **74.7 %** | **+108.3** |

All runs 0 errors; GPU util in S1/S2/S4 92–95 % with SDPA (97–99 % before: same work done faster, more host time per
step), both cards. Startup unchanged (patch is pure Python: 105–112 s warm, the compile cache does not depend on it).

README numbering vs run tags: H29 = h29-norouter, H30 = h30-exllama, H31 = h31-api2 and h35-api2, H32 = p-tile-*,
H33 = h33-sdpa / final-sdpa, H34 = h34-vsdpa / h34-pw, H35 = h36-direct, H36 = `attn_bench.py verify`, H37 = h37-v2d /
r2-h37 / final-sdpa-v2d, H38 = h38-spec4.

Not tested: own W8A16 weights with H33/H37 (dataset not attached; attention is independent of the weight format),
30B bonus model with H33 (same Triton attention path, likely S2 gain too).

### Block G (`scripts/night_g.sh`, raw: `results/night_2026-12-04/block_g/`): cold start and hidden-split quality

Quality on `quality.py --split hidden --seed 0` (1000 tasks: 400 GSM8K, 300 CRUXEval, 300 TriviaQA), all in one session:

| run | server | ready | acc | gsm8k | cruxeval | triviaqa |
|---|---|---|---|---|---|---|
| cold | ours (GPTQ-Int8 + EAGLE3 + SDPA + 2D verify), vLLM reinstalled, caches removed | 281 s | **75.8 %** | 95.0 | 65.3 | 60.7 |
| q-nosdpa | same, stock Triton attention | 110 s (warm) | 75.8 % | 95.0 | 65.7 | 60.3 |
| q-base | kit baseline (fp16, TP2, engine defaults) | | **76.0 %** | 95.0 | 66.3 | 60.3 |
| q-fp16 | fp16 weights + EAGLE3 + SDPA + 2D verify | 267 s | 76.0 % | 95.0 | 66.3 | 60.3 |

Paired per task: ours vs baseline −0.2 pp (6 vs 8 discordant tasks, SE 0.37 pp), so the margin to the −3 pp limit is
≈ 2.8 pp. SDPA vs stock attention 0.0 pp (5 vs 5). fp16 + our engine = baseline (1 vs 1): the whole −0.2 pp is Int8
weights, inside noise; fp16 would cost speed (2× weight reads) for no measurable margin, not pursued.

Cold start: 281 s from `bash server/launch.sh` (wheel install 20 s here because the dependencies were already
installed, patch < 1 s, engine with empty torch.compile / Triton caches 261 s). The clean notebook earlier measured
clone 12 s + pip 299–313 s + engine 321–342 s = 632–671 s; the SDPA patch adds no compile work, so ≈ 11 min of 15.

### Public notebook on `v2-sdpa`, clean batch session (2026-12-04) — **SCORE +109.7**

Weights copied from the attached datasets in parallel with the package install (W8A16 8.90 GiB in 43 s), install +
patch 240 s, engine ready at 552 s (`time` of the launch cell 9 min 12 s). Own W8A16 weights + SDPA prefill + 2D verify.

| | good/min | ×baseline | TTFT p50/p95, s | TPOT p50/p95, ms | GPU0 / GPU1 |
|---|---|---|---|---|---|
| S1 | 91.5 | ×1.68 | 0.80 / 1.71 | 78 / 105 | 94 / 94 % |
| S2 | 6.4 | ×1.94 | 84.5 / 163.1 | 60 / 88 | 92 / 92 % |
| S3 | 10.0 | ×4.55 | 0.24 / 0.32 | 11 / 14 | 99 / 99 % |
| S4 | 86.5 | ×1.57 | 0.84 / 1.41 | 91 / 135 | 93 / 94 % |

Errors 0 %, quality 75.7 % vs 75.3 % baseline (passes), SCORE +109.7.
