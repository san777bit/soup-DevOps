"""OpenAI-compatible router in front of N engine replicas (one per GPU).

- Prefix affinity: requests of one dialog (same system prompt + first user message)
  stick to the same replica so its prefix cache is reused.
- Load balance: a new dialog goes to the least loaded replica; a sticky dialog moves
  away only when its replica is ahead of the least loaded one by more than --slack.
- Admission: optional per-replica in-flight limit; when all replicas are full the
  router answers 429 with Retry-After (not an error for the load generator).
- Streaming is passed through chunk by chunk, request bodies are forwarded unchanged.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import heapq
import itertools
import json
import logging
import os
import time
from collections import OrderedDict

from aiohttp import ClientConnectorError, ClientSession, ClientTimeout, ServerDisconnectedError, TCPConnector, web


class UpstreamGone(Exception):
    """The engine closed a pooled keep-alive connection before answering: nothing reached the client yet,
    so the request can be sent again (generation is deterministic at temperature 0)."""

log = logging.getLogger("router")

SERVED_MODEL = os.environ.get("SERVED_MODEL", "qwen3-8b")
HEALTH_TASK = web.AppKey("health_task", asyncio.Task)


class Backend:
    __slots__ = ("idx", "url", "inflight", "healthy", "fails", "total", "errors")

    def __init__(self, idx: int, url: str):
        self.idx = idx
        self.url = url.rstrip("/")
        self.inflight = 0
        self.healthy = False
        self.fails = 0
        self.total = 0
        self.errors = 0


def affinity_key(body: dict) -> str | None:
    """System prompt + first user message for chat; prompt head for completions."""
    parts: list[str] = []
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if not isinstance(content, str):
                content = json.dumps(content, sort_keys=True, ensure_ascii=False)
            if role == "system":
                parts.append("s:" + content)
            elif role == "user":
                parts.append("u:" + content)
                break
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            parts.append("p:" + prompt[:4096])
    if not parts:
        return None
    return hashlib.blake2b("\x00".join(parts).encode(), digest_size=16).hexdigest()


def new_input_chars(body: dict) -> int:
    """Length of the part of the prompt that is not already in the prefix cache: the last user message
    (earlier turns of a dialog were prefilled before) or the whole completions prompt."""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                return len(c) if isinstance(c, str) else len(json.dumps(c))
        return 0
    prompt = body.get("prompt")
    return len(prompt) if isinstance(prompt, str) else 0


class LongGate:
    """At most `limit` holders at once. Waiters are admitted in arrival order (fifo) or shortest new input
    first (sjf, ties by arrival). Only the admission order changes, never the request itself."""

    def __init__(self, limit: int, order: str = "fifo"):
        if order not in ("fifo", "sjf"):
            raise ValueError(f"unknown long order {order!r}")
        self.free = max(1, limit)
        self.order = order
        self.heap: list[tuple[int, int, asyncio.Future]] = []
        self.seq = itertools.count()

    @property
    def waiting(self) -> int:
        return len(self.heap)

    async def acquire(self, size: int) -> None:
        if self.free > 0 and not self.heap:
            self.free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self.heap, (size if self.order == "sjf" else 0, next(self.seq), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():  # slot was handed over just before the cancel: pass it on
                self.release()
            else:
                self.heap = [e for e in self.heap if e[2] is not fut]
                heapq.heapify(self.heap)
            raise

    def release(self) -> None:
        while self.heap:
            _, _, fut = heapq.heappop(self.heap)
            if not fut.done():
                fut.set_result(None)  # the slot goes straight to the waiter
                return
        self.free += 1


class Router:
    def __init__(self, urls: list[str], slack: int, max_inflight: int, retry_after: int,
                 sticky_cap: int = 100_000, long_chars: int = 0, long_concurrency: int = 1,
                 long_order: str = "fifo"):
        self.backends = [Backend(i, u) for i, u in enumerate(urls)]
        self.slack = slack
        self.max_inflight = max_inflight  # 0 = unlimited
        self.retry_after = retry_after
        self.sticky: OrderedDict[str, int] = OrderedDict()
        self.sticky_cap = sticky_cap
        self.rejected = 0
        self.sticky_hits = 0
        self.sticky_moves = 0
        # Long-prefill gate: at most `long_concurrency` requests with a long new input run at once (FIFO, or
        # shortest new input first with long_order="sjf"), each held until its answer is complete.
        # A burst of long prompts then finishes one after another instead of all at the end (their decode steps no longer share every step with others' prefill).
        self.long_chars = long_chars  # 0 = gate off
        self.long_gate = LongGate(long_concurrency, long_order)
        self.long_total = 0
        self.resends = 0  # requests sent again after a stale keep-alive connection
        self.session: ClientSession | None = None

    # ---------- scheduling ----------
    def _full(self, b: Backend) -> bool:
        return self.max_inflight > 0 and b.inflight >= self.max_inflight

    def pick(self, key: str | None, exclude: set[int]) -> Backend | None:
        """Choose a backend and reserve a slot on it (synchronously, no await)."""
        cands = [b for b in self.backends if b.idx not in exclude and b.healthy]
        if not cands:  # nothing known healthy (startup / health glitch): try anyway
            cands = [b for b in self.backends if b.idx not in exclude]
        if not cands:
            return None
        least = min(cands, key=lambda b: (b.inflight, b.total))
        chosen = least
        if key is not None:
            idx = self.sticky.get(key)
            if idx is not None:
                b = self.backends[idx]
                if b in cands and not self._full(b) and b.inflight - least.inflight <= self.slack:
                    chosen = b
                    self.sticky_hits += 1
                else:
                    self.sticky_moves += 1
            self.sticky[key] = chosen.idx
            self.sticky.move_to_end(key)
            if len(self.sticky) > self.sticky_cap:
                self.sticky.popitem(last=False)
        if self._full(chosen):
            return None
        chosen.inflight += 1
        chosen.total += 1
        return chosen

    # ---------- handlers ----------
    def _too_busy(self) -> web.Response:
        self.rejected += 1
        return web.json_response(
            {"error": {"message": "server busy, retry later", "type": "rate_limit", "code": 429}},
            status=429, headers={"Retry-After": str(self.retry_after)})

    async def proxy_post(self, request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        size = new_input_chars(body) if self.long_chars else 0
        if self.long_chars and size >= self.long_chars:
            self.long_total += 1
            await self.long_gate.acquire(size)
            try:
                return await self._route(request, body, raw)
            finally:
                self.long_gate.release()
        return await self._route(request, body, raw)

    async def _route(self, request: web.Request, body: dict, raw: bytes) -> web.StreamResponse:
        key = affinity_key(body)
        path = request.path_qs
        tried: set[int] = set()
        resends = 0
        while True:
            b = self.pick(key, tried)
            if b is None:
                if tried:
                    return web.json_response(
                        {"error": {"message": "no backend available", "code": 503}}, status=503)
                return self._too_busy()
            try:
                return await self._forward(request, b, path, raw)
            except ClientConnectorError as e:  # nothing sent to the client yet: try another replica
                log.warning("backend %s unreachable: %s", b.url, e)
                b.healthy = False
                b.errors += 1
                tried.add(b.idx)
            except UpstreamGone:  # stale keep-alive connection: send again, same replica is fine
                self.resends += 1
                resends += 1
                if resends > 3:
                    return web.json_response(
                        {"error": {"message": "backend keeps disconnecting", "code": 502}}, status=502)
            finally:
                b.inflight -= 1

    async def _forward(self, request: web.Request, b: Backend, path: str, raw: bytes) -> web.StreamResponse:
        assert self.session is not None
        try:
            ctx = await self.session.post(b.url + path, data=raw, headers={"Content-Type": "application/json"})
        except ServerDisconnectedError as e:  # before any response: safe to resend
            raise UpstreamGone() from e
        async with ctx as r:
            ctype = r.headers.get("Content-Type", "application/json")
            if ctype.startswith("text/event-stream"):
                resp = web.StreamResponse(status=r.status, headers={
                    "Content-Type": ctype, "Cache-Control": "no-cache", "X-Backend": str(b.idx)})
                await resp.prepare(request)
                try:
                    async for chunk in r.content.iter_any():
                        await resp.write(chunk)
                except (ConnectionResetError, asyncio.CancelledError):
                    # client went away: drop the upstream connection so the engine aborts the request
                    r.close()
                    raise
                try:
                    await resp.write_eof()
                except ConnectionResetError:
                    pass  # the client already got [DONE] and closed: the answer is complete
                return resp
            data = await r.read()
            headers = {"X-Backend": str(b.idx)}
            if "Retry-After" in r.headers:
                headers["Retry-After"] = r.headers["Retry-After"]
            return web.Response(body=data, status=r.status, content_type=ctype.split(";")[0],
                                headers=headers)

    async def health(self, request: web.Request) -> web.Response:
        ok = all(b.healthy for b in self.backends)
        return web.json_response({"status": "ok" if ok else "starting",
                                  "backends": [b.healthy for b in self.backends]},
                                 status=200 if ok else 503)

    async def models(self, request: web.Request) -> web.Response:
        assert self.session is not None
        for b in self.backends:
            if not b.healthy:
                continue
            try:
                async with self.session.get(b.url + "/v1/models", timeout=ClientTimeout(total=5)) as r:
                    if r.status == 200:
                        return web.Response(body=await r.read(), content_type="application/json")
            except Exception:  # noqa: BLE001 - fall through to the static answer
                pass
        return web.json_response({"object": "list", "data": [
            {"id": SERVED_MODEL, "object": "model", "created": int(time.time()), "owned_by": "router"}]})

    async def stats(self, request: web.Request) -> web.Response:
        return web.json_response({
            "backends": [{"url": b.url, "healthy": b.healthy, "inflight": b.inflight,
                          "total": b.total, "errors": b.errors} for b in self.backends],
            "sticky_size": len(self.sticky), "sticky_hits": self.sticky_hits,
            "sticky_moves": self.sticky_moves, "rejected_429": self.rejected,
            "long_gate": {"chars": self.long_chars, "order": self.long_gate.order, "total": self.long_total,
                          "waiting": self.long_gate.waiting},
            "resends_after_disconnect": self.resends})

    # ---------- lifecycle ----------
    async def health_loop(self, interval: float = 2.0, fail_limit: int = 3) -> None:
        assert self.session is not None
        while True:
            for b in self.backends:
                try:
                    async with self.session.get(b.url + "/health", timeout=ClientTimeout(total=5)) as r:
                        good = r.status == 200
                except ClientConnectorError:
                    good, b.fails = False, fail_limit  # refused: down right now
                except Exception:  # noqa: BLE001 - busy engine may answer slowly
                    good = False
                if good:
                    if not b.healthy:
                        log.info("backend %s healthy", b.url)
                    b.healthy, b.fails = True, 0
                else:
                    b.fails += 1
                    if b.fails >= fail_limit and b.healthy:
                        log.warning("backend %s unhealthy", b.url)
                        b.healthy = False
            await asyncio.sleep(interval)

    async def on_startup(self, app: web.Application) -> None:
        # keep idle upstream connections shorter than the engine does (uvicorn closes them after 5 s),
        # so a request is rarely sent into a connection the engine is closing
        self.session = ClientSession(connector=TCPConnector(limit=0, ttl_dns_cache=None, keepalive_timeout=2.0),
                                     timeout=ClientTimeout(total=None, sock_connect=5),
                                     auto_decompress=False)
        app[HEALTH_TASK] = asyncio.create_task(self.health_loop())

    async def on_cleanup(self, app: web.Application) -> None:
        app[HEALTH_TASK].cancel()
        if self.session:
            await self.session.close()


def build_app(router: Router) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", router.proxy_post)
    app.router.add_post("/v1/completions", router.proxy_post)
    app.router.add_get("/v1/models", router.models)
    app.router.add_get("/health", router.health)
    app.router.add_get("/router/stats", router.stats)
    app.on_startup.append(router.on_startup)
    app.on_cleanup.append(router.on_cleanup)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--backends", default=os.environ.get(
        "BACKENDS", "http://127.0.0.1:8001,http://127.0.0.1:8002"))
    ap.add_argument("--slack", type=int, default=int(os.environ.get("ROUTER_SLACK", 4)),
                    help="how far a sticky replica may be ahead of the least loaded one")
    ap.add_argument("--max-inflight", type=int, default=int(os.environ.get("ROUTER_MAX_INFLIGHT", 0)),
                    help="per-replica in-flight limit, 0 = unlimited (no 429)")
    ap.add_argument("--retry-after", type=int, default=1)
    ap.add_argument("--long-chars", type=int, default=int(os.environ.get("ROUTER_LONG_CHARS", 0)),
                    help="new-input length (chars) from which a request goes through the long-prefill gate; 0 = off")
    ap.add_argument("--long-concurrency", type=int,
                    default=int(os.environ.get("ROUTER_LONG_CONCURRENCY", 1)),
                    help="how many long-input requests may run at once")
    ap.add_argument("--long-order", choices=("fifo", "sjf"), default=os.environ.get("ROUTER_LONG_ORDER", "fifo"),
                    help="admission order of waiting long-input requests: arrival or shortest new input first")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        import uvloop  # type: ignore[import-not-found]
        uvloop.install()
    except ImportError:
        pass
    router = Router([u for u in args.backends.split(",") if u], args.slack, args.max_inflight,
                    args.retry_after, long_chars=args.long_chars, long_concurrency=args.long_concurrency,
                    long_order=args.long_order)
    web.run_app(build_app(router), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
