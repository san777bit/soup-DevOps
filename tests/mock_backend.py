"""Fake vLLM-like OpenAI server for testing the router without a GPU.

Streams max_tokens tokens with a fixed delay, ends with a usage chunk and [DONE].
Run standalone:  python tests/mock_backend.py --port 8001 --tpot 0.02
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web


class MockBackend:
    def __init__(self, name: str, tpot: float = 0.01, ttft: float = 0.0):
        self.name = name
        self.tpot = tpot
        self.ttft = ttft
        self.inflight = 0
        self.max_inflight_seen = 0
        self.served = 0
        self.aborted = 0
        self.seen_bodies: list[dict] = []

    def app(self) -> web.Application:
        app = web.Application()
        async def health(_: web.Request) -> web.Response:
            return web.Response(text="")

        async def models(_: web.Request) -> web.Response:
            return web.json_response({"object": "list", "data": [{"id": "qwen3-8b", "object": "model"}]})

        app.router.add_get("/health", health)
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", self.complete)
        app.router.add_post("/v1/completions", self.complete)
        return app

    async def complete(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.seen_bodies.append(body)
        n = int(body.get("max_tokens", 16))
        chat = request.path.endswith("chat/completions")
        prompt_tokens = len(json.dumps(body.get("messages", body.get("prompt", ""))).split())
        self.inflight += 1
        self.max_inflight_seen = max(self.max_inflight_seen, self.inflight)
        try:
            if not body.get("stream"):
                await asyncio.sleep(self.ttft + self.tpot * n)
                text = "".join(f"t{i} " for i in range(n))
                choice = {"index": 0, "finish_reason": "length"}
                choice.update({"message": {"role": "assistant", "content": text}} if chat else {"text": text})
                self.served += 1
                return web.json_response({
                    "id": "x", "object": "chat.completion", "created": int(time.time()), "model": "qwen3-8b",
                    "choices": [choice], "backend": self.name,
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n,
                              "total_tokens": prompt_tokens + n}})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8"})
            await resp.prepare(request)
            await asyncio.sleep(self.ttft)
            try:
                for i in range(n):
                    delta = {"delta": {"content": f"t{i} "}} if chat else {"text": f"t{i} "}
                    chunk = {"id": "x", "object": "chat.completion.chunk", "model": "qwen3-8b",
                             "choices": [{"index": 0, **delta, "finish_reason": None}]}
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    await asyncio.sleep(self.tpot)
                usage = {"id": "x", "object": "chat.completion.chunk", "model": "qwen3-8b", "choices": [],
                         "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n,
                                   "total_tokens": prompt_tokens + n}}
                await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError):
                self.aborted += 1
                raise
            self.served += 1
            return resp
        finally:
            self.inflight -= 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--tpot", type=float, default=0.02)
    ap.add_argument("--ttft", type=float, default=0.05)
    a = ap.parse_args()
    web.run_app(MockBackend(f"mock{a.port}", a.tpot, a.ttft).app(), host="127.0.0.1", port=a.port,
                access_log=None)
