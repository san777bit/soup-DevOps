"""Router overhead bench: N concurrent streams through the router vs directly to a mock.

python tests/bench_router.py --clients 64 --tokens 300 --tpot 0.02
Starts two mock backends and the router as subprocesses, prints TTFT/TPOT p50/p95 for both paths.
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp.test_utils import unused_port

ROOT = Path(__file__).resolve().parents[1]


async def one(s, url, i, n):
    body = {"model": "qwen3-8b", "messages": [{"role": "system", "content": "sys"},
                                              {"role": "user", "content": f"dialog {i}"}],
            "max_tokens": n, "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = last = None
    async with s.post(url + "/v1/chat/completions", json=body) as r:
        async for _ in r.content.iter_any():
            now = time.perf_counter()
            first = first or now
            last = now
    return first - t0, (last - first) / (n - 1)


async def run(url, clients, n):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        res = await asyncio.gather(*(one(s, url, i, n) for i in range(clients)))
    ttft = sorted(r[0] for r in res)
    tpot = sorted(r[1] for r in res)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    return (f"TTFT p50 {statistics.median(ttft)*1000:.1f} ms p95 {q(ttft, .95)*1000:.1f} ms | "
            f"TPOT p50 {statistics.median(tpot)*1000:.2f} ms p95 {q(tpot, .95)*1000:.2f} ms")


async def wait_up(url):
    async with aiohttp.ClientSession() as s:
        for _ in range(200):
            try:
                async with s.get(url + "/health") as r:
                    if r.status == 200:
                        return
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(0.1)
    raise RuntimeError(f"{url} did not come up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--tpot", type=float, default=0.02)
    a = ap.parse_args()
    ports = [unused_port(), unused_port()]
    rport = unused_port()
    procs = [subprocess.Popen([sys.executable, str(ROOT / "tests/mock_backend.py"), "--port", str(p),
                               "--tpot", str(a.tpot), "--ttft", "0"]) for p in ports]
    backends = ",".join(f"http://127.0.0.1:{p}" for p in ports)
    procs.append(subprocess.Popen([sys.executable, str(ROOT / "server/router.py"), "--port", str(rport),
                                   "--backends", backends], stderr=subprocess.DEVNULL))
    try:
        asyncio.run(wait_up(f"http://127.0.0.1:{rport}"))
        half = a.clients // 2
        print(f"mock tpot {a.tpot*1000:.0f} ms, {a.clients} clients x {a.tokens} tokens")
        print("direct (2 mocks):", asyncio.run(_direct(ports, half, a.tokens)))
        print("via router      :", asyncio.run(run(f"http://127.0.0.1:{rport}", a.clients, a.tokens)))
    finally:
        for p in procs:
            p.terminate()


async def _direct(ports, half, n):
    r = await asyncio.gather(run(f"http://127.0.0.1:{ports[0]}", half, n),
                             run(f"http://127.0.0.1:{ports[1]}", half, n))
    return r[0]


if __name__ == "__main__":
    main()
