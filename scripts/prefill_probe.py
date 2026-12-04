"""Where does prefill/decode time go on 2x T4? Timed probes against a running vLLM (no router, no gate).

Prompts are random token ids (unique per request, so the prefix cache never hits); only shapes matter.
  P-long : N requests x 3500 prompt tokens, 1 output token   (linear work + long attention)
  P-short: 7N requests x 500 prompt tokens, 1 output token   (same linear work, ~1/7 of the attention)
  D-ctxS : 32 requests, 300-token prompts, 128 output tokens (ignore_eos)  -> decode tok/s at short context
  D-ctxL : 32 requests, 1500-token prompts, 128 output tokens              -> decode tok/s at S1-like context
If P-long takes much longer than P-short, attention (Triton, Turing) is a large share of prefill.

  python scripts/prefill_probe.py --url http://127.0.0.1:8001 --model qwen3-8b --tag ref
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import aiohttp


async def one(s: aiohttp.ClientSession, url: str, model: str, ids: list[int], out: int) -> float:
    t = time.perf_counter()
    body = {"model": model, "prompt": ids, "max_tokens": out, "temperature": 0, "ignore_eos": True}
    async with s.post(url + "/v1/completions", json=body) as r:
        js = await r.json()
        assert r.status == 200, js
        assert js["usage"]["completion_tokens"] == out, js["usage"]
    return time.perf_counter() - t


async def batch(s, url, model, n, plen, out, rng) -> float:
    prompts = [[rng.randrange(1000, 30000) for _ in range(plen)] for _ in range(n)]
    t = time.perf_counter()
    await asyncio.gather(*[one(s, url, model, p, out) for p in prompts])
    return time.perf_counter() - t


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = random.Random(0)
    res: dict[str, float] = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        await batch(s, a.url, a.model, 4, 600, 8, rng)  # warm-up
        for n in (1, 4):
            tl = await batch(s, a.url, a.model, n, 3500, 1, rng)
            ts = await batch(s, a.url, a.model, 7 * n, 500, 1, rng)
            res[f"P-long x{n} s"] = round(tl, 3)
            res[f"P-short x{7 * n} s"] = round(ts, 3)
            res[f"prefill tok/s long x{n}"] = round(n * 3500 / tl)
            res[f"prefill tok/s short x{7 * n}"] = round(7 * n * 500 / ts)
        for name, plen in (("D-ctxS", 300), ("D-ctxL", 1500)):
            prompts = [[rng.randrange(1000, 30000) for _ in range(plen)] for _ in range(32)]
            # first pass fills the prefix cache, the second one is (almost) pure decode
            await asyncio.gather(*[one(s, a.url, a.model, p, 1) for p in prompts])
            t = time.perf_counter()
            await asyncio.gather(*[one(s, a.url, a.model, p, 128) for p in prompts])
            t = time.perf_counter() - t
            res[f"{name} 32x128 s"] = round(t, 3)
            res[f"{name} tok/s"] = round(32 * 128 / t)
    line = json.dumps({"tag": a.tag, **res})
    print(line)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    asyncio.run(main())
