# Qwen3-8B inference on 2× T4: data-parallel replicas behind a prefix-affinity router

Solution for the Soup DevOps contest "Inference on two GPUs" (Kaggle GPU T4 x2).
Status: **work in progress**. The hypothesis table below is filled in as measurements arrive.

## Approach

```
loadgen -> :8000 router (aiohttp)  -- prefix affinity (system prompt + first user turn) -> replica
                                    -- least-loaded for new dialogs, optional 429 + Retry-After
           :8001 vLLM replica, GPU 0 (Qwen3-8B, quantised to fit one T4)
           :8002 vLLM replica, GPU 1
```

Why: the T4s have no NVLink, so tensor parallelism pays a PCIe all-reduce on every layer.
Two independent replicas double prefill/decode throughput and keep both cards busy; a 4- or 8-bit
model fits one card with room for KV cache and also reads less memory per token (single-user latency).

## Repository

| Path | What |
|---|---|
| `server/router.py` | OpenAI-compatible router: affinity, load balancing, admission (429), streaming passthrough |
| `server/launch.sh` | Single-command start: install, weights, two replicas, router |
| `scripts/t4_matrix.py` | Day-1 matrix: which engine configs run on Turing, speed probes, greedy-equivalence check |
| `notebooks/` | Kaggle notebooks: wheel/weight preparation, matrix run |
| `tests/` | Router tests against a mock engine, router overhead bench |
| `results/` | Measurement logs and tables |

Run tests locally: `pip install aiohttp pytest pytest-asyncio && pytest`.

## Hypotheses

| # | Hypothesis | Expectation | Result | Numbers |
|---|---|---|---|---|
| H1 | DP2 + INT4 (AWQ) instead of TP2 fp16 | S2 ×1.8+, S1/S4 ×1.5+ | pending | |
| H2 | INT8 weights instead of INT4 | quality closer to fp16, faster prefill | pending | |
| H3 | Prefix-affinity routing per dialog | higher prefix-cache hit rate, lower TTFT in S1/S4 | pending | |
| H4 | Speculative decoding: EAGLE3 head, 0.6B/1.7B draft, n-gram | S3 TPOT −30..50% | pending | |
| H5 | Speculation only at low load | S3 gains, S1/S4 do not lose | pending | |
| H6 | FP8 KV cache | more KV slots, bigger batches | pending | |
| H7 | Chunked-prefill budget tuning | TPOT within thresholds under prefill load | pending | |
| H8 | Queue limit + 429 | protects TPOT of admitted requests at the S4 peak | pending | |
| H9 | Even S2 split, FIFO per replica | all 64 within the S2 threshold | pending | |
| H10 | CUDA graphs on/off | lower TPOT at small batch | pending | |
| H11 | TP2 INT4 for the single-user case | lower TPOT than one card | pending | |
| H12 | Bonus: Qwen3-30B-A3B GPTQ-Int4 | +15 | pending | |

Router overhead (mock engine, 64 streams × 300 tokens, Windows laptop): +~30 ms TTFT, no TPOT change.

## Weights

| Role | Source | Revision | License |
|---|---|---|---|
| Main model candidates | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen/Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) | b968826, 4da05a8 | Apache-2.0 |
| EAGLE3 head (speculative decoding) | [RedHatAI/Qwen3-8B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) | 08610ff | Apache-2.0 |
| Draft models | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | c1899de, 70d244c | Apache-2.0 |

EAGLE3 head provenance: trained by Red Hat with [speculators](https://github.com/vllm-project/speculators)
on ShareGPT_Vicuna_unfiltered and ultrachat_200k (model card). The speculators data config uses the
`train_sft` split of ultrachat_200k and `train` of ShareGPT, not the contest's evaluation data.
Verification is standard lossless rejection sampling; `scripts/t4_matrix.py` checks that greedy output
with speculation matches greedy output without it.

The final weight set will be published as a public Kaggle Dataset; the preparation notebook is in `notebooks/`.

## Third-party code

| Project | Use | License |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | inference engine | Apache-2.0 |
| [aiohttp](https://github.com/aio-libs/aiohttp) | router HTTP server/client | Apache-2.0 |
| Contest kit (loadgen, quality, score) | measurement | organisers' |

## License

Apache-2.0, see `LICENSE`.
