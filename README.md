# Qwen3-8B inference on 2× T4: tensor-parallel vLLM + EAGLE3 behind a scheduling router

Solution for the Soup DevOps contest "Inference on two GPUs" (Kaggle GPU T4 x2).
## Solution

```bash
bash server/launch.sh                          # Qwen3-8B, served as qwen3-8b on :8000
PRESET=qwen3-30b-a3b bash server/launch.sh     # bonus model, served as qwen3-30b-a3b
```

Public notebook: [bidauletsanzhar/soup-qwen3-8b-inference-2xt4](https://www.kaggle.com/code/bidauletsanzhar/soup-qwen3-8b-inference-2xt4) (`notebooks/solution.ipynb`); bonus model: [bidauletsanzhar/soup-qwen3-30b-a3b-inference-2xt4](https://www.kaggle.com/code/bidauletsanzhar/soup-qwen3-30b-a3b-inference-2xt4) (`notebooks/solution_30b.ipynb`, weights from HF). The 8B notebook clones the tag `v2-sdpa` (submitted version), the bonus one `v1-final` (GPU T4 x2; inputs: the contest kit, the vLLM wheels dataset and the two public
weight datasets below). Defaults of `server/launch.sh` (`PRESET=qwen3-8b`):

- **Weights:** own W8A16 GPTQ of Qwen3-8B (int8 weights, fp16 activations, Marlin kernel), from the attached public
  dataset `bidauletsanzhar/soup-qwen3-8b-w8a16`; if it is not attached, the community GPTQ-Int8 from HF (H18, +82.6).
- **Engine:** vLLM 0.34.0, one tensor-parallel replica over both T4 (TP2), CUDA graphs, prefix caching.
- **Speculative decoding:** EAGLE3 head, 3 draft tokens, lossless verification by Qwen3-8B.
- **Attention on Turing** (H33, H37): T4 has no FlashAttention and vLLM's Triton kernel reaches ~0.7 TFLOPS on long
  prefills, so steps with more than 64 new tokens per sequence run exact attention through torch SDPA
  (memory-efficient kernel, x6-8 faster); verify batches above 32 requests use a smaller Triton tile.
  `scripts/patch_triton_prefill_tile.py` applies this to the installed vLLM at start; the kernel choice depends only
  on the batch shape, never on the request's parameters.
- **Router** (`server/router.py`): long-prefill gate — at most 2 requests with a new input ≥ 8000 chars run at once,
  waiting ones admitted shortest first (H9, H22). Only the order of admission changes, never the request or
  the generation parameters.

| run (full, kit loadgen + quality, one Kaggle session) | S1 | S2 | S3 | S4 | quality | errors | SCORE |
|---|---|---|---|---|---|---|---|
| **Qwen3-8B, public notebook on tag `v2-sdpa` (submitted), clean batch session (ready at 552 s)** | 91.5 (×1.68) | 6.4 (×1.94) | 10.0 (×4.55) | 86.5 (×1.57) | 75.7 % (baseline 75.3 %) | 0 | **+109.7** |
| Qwen3-8B, public notebook on tag `v1-final`, clean batch session (ready at 671 s) | 83.75 (×1.54) | 4.2 (×1.27) | 9.8 (×4.45) | 82.0 (×1.49) | 75.67 % | 0 | **+80.3** |
| Qwen3-30B-A3B, public bonus notebook on `v1-final`, clean batch session (ready at 704 s) | 90.5 (×1.23) | 4.3 (×1.59) | 14.0 (×1.27) | 97.5 (×1.18) | 78.33 % | 0 | **+30.9** |
| Qwen3-8B, public notebook, clean batch session (ready at 632 s) | 91.75 (×1.68) | 4.5 (×1.36) | 10.0 (×4.55) | 89.5 (×1.63) | 75.0 % (baseline 75.33 %) | 0 | **+93.5** |
| Qwen3-8B, `PRESET=qwen3-8b` | 85.5 (×1.57) | 4.3 (×1.30) | 10.0 (×4.55) | 83.5 (×1.52) | 76.3 % (baseline 75.3 %) | 0 | **+84.1** |
| Qwen3-30B-A3B vs `baseline_30b.json`, `PRESET=qwen3-30b-a3b` | 89.5 (×1.21) | 4.4 (×1.63) | 14.0 (×1.27) | 98.0 (×1.19) | 78.33 % | 0 | **+31.3** |

Both GPUs 97–100 % busy in S1, S2, S4. Run-to-run spread between sessions is about ±3 points (S3 up to ±25 %).
30B quality is inside its own no-speculation spread (78.33–80.33 %, the 30B engine is not deterministic, see H21).
Raw logs: `results/sjf_2026-12-01/`.

## Approach

```
loadgen -> :8000 router (aiohttp) -- long-prefill gate: <= K requests with a long new input at once, shortest first
                                  -- (data-parallel mode: prefix affinity + least-loaded over replicas)
           :8001 vLLM, tensor parallel over GPU 0 + GPU 1, EAGLE3 speculative decoding
```

The first plan was two independent replicas (one quantised model per T4), assuming the PCIe all-reduce of
tensor parallelism would dominate. Measurements refuted it (H1): on T4 one TP2 replica has the same throughput
and half the per-token latency. EAGLE3 (lossless verification by Qwen3-8B) cuts single-user TPOT to ~9 ms and
also speeds up batched decode. The router gate fixes the 64-long-prompt burst, where every decode step otherwise
shares the GPUs with someone's prefill and all answers finish near the end. The DP mode stays in the router and
`server/launch.sh` (`GPUS_PER_REPLICA=1`).

## Repository

| Path | What |
|---|---|
| `server/router.py` | OpenAI-compatible router: affinity, load balancing, admission (429), streaming passthrough |
| `server/launch.sh` | Single-command start: install, weights, engine (TP2 by default), router; `PRESET` = qwen3-8b / qwen3-30b-a3b / none |
| `scripts/configs/`, `scripts/*_block.sh` | Experiment configs and measurement blocks run on Kaggle (`scripts/run_full.sh`) |
| `scripts/t4_matrix.py` | Day-1 matrix: which engine configs run on Turing, speed probes, greedy-equivalence check |
| `notebooks/` | Kaggle notebooks: wheel/weight preparation, matrix run |
| `tests/` | Router tests against a mock engine, router overhead bench |
| `results/` | Measurement logs and tables |

Run tests locally: `pip install aiohttp pytest pytest-asyncio && pytest`.

## Hypotheses

| # | Hypothesis | Expectation | Result | Numbers |
|---|---|---|---|---|
| H1 | DP2 + INT4 (AWQ) instead of TP2 fp16 | S2 ×1.8+, S1/S4 ×1.5+ | **refuted** | AWQ DP2 ≈ TP2 in throughput (S1-like 262 vs 259 tok/s, prefill ~930 vs 858 tok/s) but TP2 halves S3 TPOT (26 → 14 ms); PCIe all-reduce is not the bottleneck on T4 |
| H2 | INT8 weights instead of INT4 | quality closer to fp16, faster prefill | partly | W8A8 quality 74.3 % vs AWQ 71.3–72.3 %; prefill +12 % on one GPU, but decode 47 ms vs 26 ms; T4 int8 matmul 10–11 TOPS < fp16 20–27 TFLOPS |
| H3 | Prefix-affinity routing per dialog | higher prefix-cache hit rate, lower TTFT in S1/S4 | moot | needed only for DP; with one TP2 replica the prefix cache is shared |
| H4 | Speculative decoding: EAGLE3 head, 0.6B/1.7B draft, n-gram | S3 TPOT −30..50% | **confirmed (EAGLE3)** | AWQ 1 GPU: 26 → 16.5 ms and S1-like 131 → 171 tok/s; full run TP2: S3 TPOT 9 ms, S3 ×5.6; 0.6B draft and n-gram lose under load; 1.7B draft does not fit |
| H5 | Speculation only at low load | S3 gains, S1/S4 do not lose | not needed | EAGLE3 also speeds up S1 (16 dialogs per GPU) |
| H6 | FP8 KV cache | more KV slots, bigger batches | **not possible** | Triton backend: fp8 KV needs SM89+ |
| H7 | Chunked-prefill budget tuning | TPOT within thresholds under prefill load | negative | `--max-num-batched-tokens 8192`: S2 ×0.85 → ×0.67 (no gate); 1024 with gate: S2 3.8 vs 3.9 good/min (noise) |
| H8 | Queue limit + 429 | protects TPOT of admitted requests at the S4 peak | pending | S4 already ×1.65 with 0 errors |
| H9 | Router long-prefill gate (≤ K long prompts at once, FIFO) | S2 answers finish one by one, not all at the end | **confirmed** | AWQ: S2 ×0.85 → ×1.27 (K=1) / ×1.33 (K=2); fp16: K=2 3.9–4.0, K=1 3.6 good/min; S1/S3/S4 unchanged |
| H10 | CUDA graphs on/off | lower TPOT at small batch | confirmed | eager mode: S3 TPOT 26 → 56 ms |
| H11 | TP2 INT4 for the single-user case | lower TPOT than one card | confirmed | 26.1 → 14.2 ms |
| H12 | Bonus: Qwen3-30B-A3B GPTQ-Int4 | +15 | **confirmed** | see H20, H21, H22: +31.3 against `baseline_30b.json` |
| H13 | AWQ keeps quality within −3 pp | pass the quality gate | **refuted** | 72.33 % then 71.33 % (threshold 72.33 %), not stable between runs; fp16 + EAGLE3 75.33–76.0 % |
| H14 | More EAGLE3 draft tokens (4–5 instead of 3) | lower TPOT | **refuted** | acceptance length 2.4 → 3.3 (4) / 3.1 (5), but S3 TPOT unchanged (18 ms) and S1 90.5 → 69 good/min |
| H15 | NCCL instead of vLLM custom all-reduce over PCIe (PHB, P2P on, 9.9 GB/s) | less PCIe overhead | **refuted** | S1 88.75 → 75.0 good/min, S2 unchanged |
| H16 | FLEX_ATTENTION instead of TRITON_ATTN on Turing | faster attention | **refuted** | S1 88.75 → 40.75, S2 3.9 → 2.3 |
| H17 | Pipeline parallel (PP2) for batched throughput | higher S1/S2 | **refuted** | no spec: S1 35.75, S2 2.5, S3 1.6 good/min (TPOT 62 ms); PP2 + EAGLE3 does not fit (0.24 GiB KV) |
| H18 | 8-bit weight-only (GPTQ-Int8) keeps fp16 quality and halves bytes per token | quality = fp16, S3 faster | **confirmed** | quality 75.33 %; S3 TPOT 18 → 11 ms (×4.55), KV cache 32.8k → 76.8k tokens; **SCORE +82.6** |
| H20 | Bonus 30B-A3B: router gate + EAGLE3 reach +20 against the 30B baseline | ≥ +20 | **not yet** | gate only +9.8 (S2 ×1.56); gate + EAGLE3 **+19.1** (S1 ×1.06, S2 ×1.48, S3 ×1.27, S4 ×1.04); MoE makes draft verification costly |
| H21 | Dynamic speculation by batch size (3 tokens at batch ≤ 4, 2 at 5–16, 1 above) | S3 kept, S1/S4 up | **confirmed on 30B, not on 8B** | 30B: S1 78 → 91.5, S4 86 → 97, S3 same, **+28.7**; quality 77.0 / 79.67 / 79.33 % vs 80.33 / 78.33 / 79.67 % without speculation — the 30B engine is itself non-deterministic (130 of 300 answers differ between two plain runs). 8B: +79.8 vs +81.1 with fixed 3 tokens |
| H19 | Own reproducible W8A16 GPTQ (llm-compressor, ultrachat train_sft calibration) matches the community int8 | same speed and quality | **confirmed** | 42 min on T4; Marlin kernel; S1 86.0, S2 4.0, S3 10.0, S4 83.5 good/min; quality 74.67 %; **SCORE +81.1** |
| H22 | Router long gate admits the shortest waiting long prompt first (`ROUTER_LONG_ORDER=sjf`) instead of FIFO | more S2 answers inside the 207 s deadline | **confirmed** | 8B paired S2 3.9 → 4.2 (full 4.3, ×1.30), 30B S2 4.0 → 4.3–4.4 (×1.63); S1/S3/S4 unchanged; full runs: 8B **+84.1** (quality 76.3 %), 30B **+31.3** (quality 78.33 %) |
| H23 | 30B dynamic schedule dropping draft tokens earlier (`[[1,2,3],[3,8,2],[9,4096,1]]`, `[[1,1,3],[2,4,2],[5,4096,1]]`) | higher S1/S4 | **negative** | S1 91.5 / S3 13.6 / S4 98 for both vs 91.5 / 13.6 / 97 with `[[1,4,3],[5,16,2],[17,4096,1]]`: S1/S4 batches are above 16 anyway |
| H24 | `--max-num-batched-tokens 4096` (with 3 draft tokens the engine caps the step budget at 2048) | faster prefill under S1/S2 load | **negative** | paired, same session: S1 86.0 → 86.75, S2 4.3 → 4.3, S4 84.0 → 84.5 good/min (noise) |
| H25 | Wider or narrower long gate with shortest first (K=3, K=1 instead of K=2) | more S2 answers in 207 s | **negative** | S2 K=2 4.3, K=3 4.3, K=1 4.1 good/min |
| H26 | 8B: 3 draft tokens up to batch 16, 2 above | S1/S4 up (less wasted verification) | **negative** | S1 86.0 → 81.0, S4 84.0 → 87.0 good/min; weighted S1+S4 −1.4 % |
| H27 | Suffix speculation inside one request (no cross-request corpus, 8 tokens) instead of EAGLE3 | S3 up on repetitive ignore_eos tails | **negative** | S3 6.6 vs 9.8–10.0 good/min, TPOT 20 ms vs 11 ms, acceptance length 1.2–2.1 |
| H28 | DFlash block-diffusion drafter ([z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) @ 9b41424, vLLM `method: dflash`) instead of EAGLE3, measured only (training data per paper: Nemotron Post-Training V2 + CodeAlpaca, splits not stated, so not served) | S3 ×8+ (paper: acceptance length 6.5, ×4.9 on H200) | **negative on T4** | as shipped: acceptance length 1.00 (every draft rejected): the drafter's `fc` over 5 target hidden states overflows in fp16 (T4 has no bf16). With a per-row scale before `fc`, cancelled by the following RMSNorm (`scripts/patch_dflash_fp16.py`): acceptance 3.85 (15 tokens) / 2.98 (7), S3 9.0 / 9.2 good/min, TPOT 13 / 12 ms vs EAGLE3 9.8–10.0 good/min, 11 ms. Lossless check vs plain greedy: quality 75.33 vs 75.0 %, same verdict on 299/300 tasks, identical answer tails 270/300 (fp16 batch noise) |
| H29 | Loadgen straight to vLLM, no router hop (S1/S4 do not need the gate) | S1/S4 +3–5 % if the proxy costs CPU | **noise** | router uses ~1.5 % of a core (`scripts/sampler.sh`); S1 81.0 → 83.5, S4 82.5 → 82.5; repeat of the reference 90 min later gave S1 83.0 |
| H30 | Exllama int8 GEMM (dequant + cuBLAS for large M) instead of Marlin (`VLLM_DISABLED_KERNELS`) | faster prefill (S2) | **refuted** | S2 4.2 → 4.3, but S1 81 → 68, S3 10 → 8.2 (TPOT 11 → 14 ms), S4 82.5 → 66 |
| H31 | Two API-server processes (`--api-server-count 2`) | less frontend CPU contention on 4 vCPUs | **noise** | S1 81 → 84.5, S4 82.5 → 81.5; on top of H33: S1 90.5 → 89.5, S4 82.5 → 83.0. The GPUs are at the 70 W power cap in S1/S2/S4 (SM clock 1.2–1.36 of 1.59 GHz), CPU ~20 % idle |
| H32 | Larger Triton attention query tile for prefill on Turing (`BLOCK_M` 64–128 instead of 16) | faster long prefill | **refuted** | probe: 3500-token prefill 780 → 196 tok/s with `BLOCK_M=64, TILE=32` |
| H33 | **Prefill attention through torch SDPA** (memory-efficient CUTLASS kernel, runs on SM75 tensor cores) instead of the Triton kernel, `scripts/patch_triton_prefill_tile.py`, `SOUP_PREFILL_SDPA=1`. Diagnosis first: the same matmul work runs at 780 tok/s as one 3500-token prompt vs 1516 tok/s as 7 × 500 tokens; Triton `unified_attention` takes 57 ms per layer for a 2048-token chunk at 3500 context (~0.7 TFLOPS) | S2 to its ×1.94 ceiling | **confirmed** | kernel: ×6.2–8.6 (57 → 6.9 ms per layer), max abs diff 1.2e-4. Same session: S1 81–83 → 90.5, S2 4.2 → **6.4** (all 64 inside 207 s, E2E p50 152 → 87 s), S3 10.0, S4 82.5; quality 74.7 %; **SCORE +106.9**, repeat full run **+106.2** |
| H34 | Decode / EAGLE3-verify attention as one batched SDPA call (paged KV gathered, 4 query heads per KV head folded into the query length), `SOUP_VERIFY_SDPA=1` | S1/S4 +10 % (kernel ×1.7 at equal contexts) | **refuted** | needs eager attention (`cudagraph_mode` PIECEWISE); with ragged S1 contexts the padded gather eats the gain (bench ×1.15): S1 90.5 → 78.5, S3 10.0 → 6.2. Control, PIECEWISE alone: S1 91.25, S4 82.5, S3 6.4 (FULL decode graphs matter only at batch 1) |
| H35 | Without the router gate once prefill is fast (H33, loadgen straight to vLLM; run `h36-direct`) | gate no longer needed | **confirmed, no gain** | S1 91.0, S2 6.4, S4 82.0 vs 90.5 / 6.4 / 82.5 with the gate; kept for robustness |
| H36 | Triton launch tuning for decode/verify (`SOUP_VERIFY_ATTN` = KV tile, warps, stages, 2D/3D) | lower decode attention time | see H37 | `scripts/attn_bench.py`, best of 3 × 50 launches: all configs within ±5 % of the default for ≤ 32 requests (split-KV launch); KV tile 32 / 2 warps / 1 stage ×1.16–1.25 for 48–64 requests (2D launch); earlier ×2 "gains" were T4 clock noise |
| H37 | H33 + `SOUP_VERIFY_ATTN=32,2,1,-1` (only batches that take the 2D launch, > 32 requests: the S4 peak) | S4 +3–5 % | **confirmed** | two alternating pairs: S4 82.5 → 85.5 and 82.0 → 85.5, S1 90.5 → 91.5 / 90.5 → 90.75; full run with quality: S1 90.75, S2 6.4, S3 10.0, S4 85.0, quality 74.7 %, **SCORE +108.3** |
| H38 | 4 EAGLE3 draft tokens at batch 1, 3 above (`[[1,1,4],[2,4096,3]]`) | S3 +5 % | **negative** | S3 10.0 vs 10.0 good/min |

**Submitted config (tag `v2-sdpa`): own W8A16 + TP2 + EAGLE3 (3 tokens) + gate K=2 shortest first + SDPA prefill (H33)
+ 2D verify launch (H37) — SCORE +108.3** in the night session (see Solution). Previous tag `v1-final`: +84.1.
Path there: TP2 fp16 + EAGLE3 + gate +69.8 / +67.5 → community GPTQ-Int8 +82.6 → own W8A16 +81.1 → + shortest-first gate +84.1.
TP2 AWQ + EAGLE3 + gate was faster (≈ +96 by speed) but failed the quality gate. Details and raw logs: `RESULTS.md`, `results/`.

**Night 2026-12-04 (tag `v2-sdpa`): + SDPA prefill attention (H33) + 2D verify launch (H37) —
SCORE +106.9 / +106.2 / +108.3** in three full runs of one session whose reference config scored ~+80
(S2 at its ×1.94 ceiling, quality 74.7 %). `server/launch.sh` (`PRESET=qwen3-8b`) now sets `SOUP_PREFILL_SDPA=1`
and `SOUP_VERIFY_ATTN=32,2,1,-1`, which apply `scripts/patch_triton_prefill_tile.py` to the installed vLLM at start.
Final-size quality check (hidden split, 1000 tasks, same session as the kit's baseline server): 75.8 % vs 76.0 %
(−0.2 pp, paired SE 0.37 pp; limit −3 pp); SDPA on/off 75.8 / 75.8 %. Cold start (vLLM uninstalled, compile caches
removed): ready in 281 s. Raw logs: `results/night_2026-12-04/`.

Router overhead (mock engine, 64 streams × 300 tokens, Windows laptop): +~30 ms TTFT, no TPOT change.

## Weights

**Served weights** (public Kaggle Datasets, used by the launch command without signing in):

| Role | Kaggle Dataset | Made from | License |
|---|---|---|---|
| Main model, W8A16 GPTQ (int8 weights, group 128, symmetric, lm_head fp16) | [bidauletsanzhar/soup-qwen3-8b-w8a16](https://www.kaggle.com/datasets/bidauletsanzhar/soup-qwen3-8b-w8a16) | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) @ b968826 by `scripts/quantize_w8a16.py` (copied into the dataset with `SOURCE.json`) | Apache-2.0 |
| EAGLE3 head (speculative decoding) | [bidauletsanzhar/soup-qwen3-8b-eagle3](https://www.kaggle.com/datasets/bidauletsanzhar/soup-qwen3-8b-eagle3) | copy of [RedHatAI/Qwen3-8B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) @ 08610ff | Apache-2.0 |
| Bonus model (`PRESET=qwen3-30b-a3b`), downloaded from HF without sign-in | — | official [Qwen/Qwen3-30B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4) @ 9b534e4 (same weights as the kit's 30B baseline) | Apache-2.0 |
| Bonus EAGLE3 head | — | [RedHatAI/Qwen3-30B-A3B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.eagle3) @ 6afc5aa | Apache-2.0 |

Quantisation: llm-compressor 0.15.0 `GPTQModifier(scheme="W8A16", ignore=["lm_head"], dampening_frac=0.05)`,
calibration on 256 dialogs of [ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
**train_sft** @ 8049631 (shuffle seed 0, Qwen3 chat template with thinking off, ≤ 2048 tokens), 40–42 min on a
Kaggle T4. Reproduce: `scripts/quant_publish.sh` (quantise + publish) or the commands in the script docstring.

Also measured (not served): [Qwen/Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) @ 4da05a8 (fails quality),
[JunHowie/Qwen3-8B-GPTQ-Int8](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8) @ e131f54 (+82.6, same speed as ours; the launch fallback when the W8A16 dataset is not attached),
drafts [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) @ c1899de and [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) @ 70d244c.

EAGLE3 head provenance: trained by Red Hat with [speculators](https://github.com/vllm-project/speculators)
on ShareGPT_Vicuna_unfiltered and ultrachat_200k (model card). The speculators data config uses the
`train_sft` split of ultrachat_200k and `train` of ShareGPT, not the contest's evaluation data.
Verification is standard lossless rejection sampling (Qwen3-8B checks every token); quality with EAGLE3 equals
the baseline (75.33–76.0 % with fp16 weights).

## Third-party code

| Project | Use | License |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | inference engine | Apache-2.0 |
| [aiohttp](https://github.com/aio-libs/aiohttp) | router HTTP server/client | Apache-2.0 |
| Contest kit (loadgen, quality, score) | measurement | organisers' |

## License

Apache-2.0, see `LICENSE`.
