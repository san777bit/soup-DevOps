from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import unused_port

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tests"))

from mock_backend import MockBackend  # noqa: E402
from router import Router, affinity_key, build_app, new_input_chars  # noqa: E402

SYS = {"role": "system", "content": "You are a plumber assistant."}


async def _serve(app: web.Application, port: int) -> web.AppRunner:
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner


class Env:
    def __init__(self, mocks, router, url, runners):
        self.mocks, self.router, self.url, self.runners = mocks, router, url, runners


@pytest.fixture
async def make_env():
    envs: list[Env] = []

    async def _make(n=2, tpot=0.01, slack=4, max_inflight=0, dead=(), long_chars=0, long_conc=1,
                    long_order="fifo"):
        mocks, runners, urls = [], [], []
        for i in range(n):
            port = unused_port()
            urls.append(f"http://127.0.0.1:{port}")
            m = MockBackend(f"m{i}", tpot=tpot)
            mocks.append(m)
            if i not in dead:
                runners.append(await _serve(m.app(), port))
        router = Router(urls, slack=slack, max_inflight=max_inflight, retry_after=1,
                        long_chars=long_chars, long_concurrency=long_conc, long_order=long_order)
        rport = unused_port()
        runners.append(await _serve(build_app(router), rport))
        env = Env(mocks, router, f"http://127.0.0.1:{rport}", runners)
        envs.append(env)
        # wait for the health loop to see live backends
        for _ in range(100):
            if all(b.healthy for i, b in enumerate(router.backends) if i not in dead):
                break
            await asyncio.sleep(0.05)
        return env

    yield _make
    for env in envs:
        for r in env.runners:
            await r.cleanup()


def chat_body(msgs, n=8, stream=True):
    return {"model": "qwen3-8b", "messages": msgs, "max_tokens": n, "temperature": 0, "ignore_eos": True,
            "stream": stream, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}


async def stream_chat(s: aiohttp.ClientSession, url: str, msgs, n=8):
    """Returns (backend idx, text, usage, ttft, total)."""
    t0 = time.perf_counter()
    first = None
    text, usage = "", None
    async with s.post(url + "/v1/chat/completions", json=chat_body(msgs, n)) as r:
        assert r.status == 200, await r.text()
        backend = int(r.headers["X-Backend"])
        buf = b""
        async for chunk in r.content.iter_any():
            if first is None:
                first = time.perf_counter() - t0
            buf += chunk
            while b"\n\n" in buf:
                ev, buf = buf.split(b"\n\n", 1)
                data = ev.decode().removeprefix("data: ")
                if data == "[DONE]":
                    continue
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for c in obj["choices"]:
                    text += c["delta"].get("content", "")
    return backend, text, usage, first, time.perf_counter() - t0


# ---------------- unit ----------------

def test_affinity_key_stable_across_turns():
    u1 = {"role": "user", "content": "q1"}
    k1 = affinity_key({"messages": [SYS, u1]})
    k2 = affinity_key({"messages": [SYS, u1, {"role": "assistant", "content": "a1"},
                                    {"role": "user", "content": "q2"}]})
    k3 = affinity_key({"messages": [SYS, {"role": "user", "content": "other"}]})
    assert k1 == k2 != k3
    assert affinity_key({"prompt": "abc"}) == affinity_key({"prompt": "abc"})
    assert affinity_key({}) is None


# ---------------- integration ----------------

async def test_health_and_models(make_env):
    env = await make_env()
    async with aiohttp.ClientSession() as s:
        async with s.get(env.url + "/health") as r:
            assert r.status == 200
        async with s.get(env.url + "/v1/models") as r:
            assert (await r.json())["data"][0]["id"] == "qwen3-8b"


async def test_health_503_when_replica_down(make_env):
    env = await make_env(dead=(1,))
    async with aiohttp.ClientSession() as s:
        async with s.get(env.url + "/health") as r:
            assert r.status == 503


async def test_stream_is_incremental_and_complete(make_env):
    env = await make_env(tpot=0.05)
    async with aiohttp.ClientSession() as s:
        _, text, usage, ttft, total = await stream_chat(s, env.url, [SYS, {"role": "user", "content": "hi"}], n=20)
    assert text == "".join(f"t{i} " for i in range(20))
    assert usage["completion_tokens"] == 20
    assert ttft < 0.3 and total > 0.9  # first token long before the end: no buffering


async def test_body_forwarded_unchanged(make_env):
    env = await make_env()
    body = chat_body([SYS, {"role": "user", "content": "x"}], n=3)
    async with aiohttp.ClientSession() as s:
        async with s.post(env.url + "/v1/chat/completions", json=body) as r:
            await r.read()
    seen = [b for m in env.mocks for b in m.seen_bodies]
    assert seen == [body]


async def test_non_stream_and_completions(make_env):
    env = await make_env()
    async with aiohttp.ClientSession() as s:
        async with s.post(env.url + "/v1/chat/completions",
                          json=chat_body([{"role": "user", "content": "2+2"}], n=5, stream=False)) as r:
            j = await r.json()
            assert r.status == 200 and j["usage"]["completion_tokens"] == 5
        async with s.post(env.url + "/v1/completions",
                          json={"model": "qwen3-8b", "prompt": "abc", "max_tokens": 4}) as r:
            assert (await r.json())["choices"][0]["text"].count("t") == 4


async def test_dialog_sticks_and_dialogs_spread(make_env):
    env = await make_env()
    async with aiohttp.ClientSession() as s:
        async def dialog(cid):
            hist = [SYS, {"role": "user", "content": f"first question of {cid}"}]
            used = set()
            for turn in range(4):
                b, text, *_ = await stream_chat(s, env.url, hist, n=5)
                used.add(b)
                hist += [{"role": "assistant", "content": text}, {"role": "user", "content": f"turn {turn}"}]
            return used
        results = await asyncio.gather(*(dialog(c) for c in range(16)))
    assert all(len(u) == 1 for u in results), results  # each dialog stays on one replica
    per = [sum(1 for u in results if i in u) for i in (0, 1)]
    assert min(per) >= 5, per  # dialogs are spread over both replicas
    assert env.router.sticky_hits >= 16 * 3


async def test_sticky_moves_when_replica_overloaded(make_env):
    env = await make_env(slack=2)
    r = env.router
    key = affinity_key({"messages": [SYS, {"role": "user", "content": "q"}]})
    b = r.pick(key, set()); b.inflight -= 1
    home = b.idx
    r.backends[home].inflight = 10  # pretend the home replica is busy
    b2 = r.pick(key, set())
    assert b2.idx != home
    assert r.sticky[key] == b2.idx


async def test_429_when_full(make_env):
    env = await make_env(tpot=0.05, max_inflight=1)
    async with aiohttp.ClientSession() as s:
        long = [asyncio.create_task(stream_chat(s, env.url, [{"role": "user", "content": f"u{i}"}], n=20))
                for i in range(2)]
        await asyncio.sleep(0.2)
        async with s.post(env.url + "/v1/chat/completions",
                          json=chat_body([{"role": "user", "content": "late"}])) as r:
            assert r.status == 429
            assert r.headers["Retry-After"] == "1"
        await asyncio.gather(*long)
    assert max(m.max_inflight_seen for m in env.mocks) == 1


async def test_failover_to_live_replica(make_env):
    env = await make_env(dead=(0,))
    env.router.backends[0].healthy = True  # router does not know yet that replica 0 is down
    async with aiohttp.ClientSession() as s:
        for i in range(4):
            b, text, usage, *_ = await stream_chat(s, env.url, [{"role": "user", "content": f"q{i}"}], n=3)
            assert b == 1 and usage["completion_tokens"] == 3
    assert env.router.backends[0].healthy is False


def test_new_input_chars_is_last_user_message():
    hist = [SYS, {"role": "user", "content": "x" * 3000}, {"role": "assistant", "content": "y" * 5000},
            {"role": "user", "content": "short"}]
    assert new_input_chars({"messages": hist}) == 5
    assert new_input_chars({"messages": [{"role": "user", "content": "d" * 9000}]}) == 9000
    assert new_input_chars({"prompt": "abc"}) == 3
    assert new_input_chars({}) == 0


async def test_long_gate_serialises_long_requests_fifo(make_env):
    env = await make_env(n=1, tpot=0.02, long_chars=1000, long_conc=1)
    done: list[tuple[str, float]] = []
    async with aiohttp.ClientSession() as s:
        async def one(tag, content, n):
            t0 = time.perf_counter()
            await stream_chat(s, env.url, [{"role": "user", "content": content}], n=n)
            done.append((tag, time.perf_counter() - t0))
        longs = []
        for i in range(4):  # arrive in a known order
            longs.append(asyncio.create_task(one(f"L{i}", f"{i}" + "d" * 2000, 30)))
            await asyncio.sleep(0.05)
        short = asyncio.create_task(one("S", "hi", 3))
        await asyncio.gather(*longs, short)
    order = [t for t, _ in done]
    assert order[0] == "S"                        # short request bypasses the queue
    assert order[1:] == ["L0", "L1", "L2", "L3"]  # long ones complete one by one, FIFO
    assert env.mocks[0].max_inflight_seen == 2    # one long + the short at most
    assert env.router.long_total == 4 and env.router.long_gate.waiting == 0


async def test_long_gate_sjf_admits_shortest_waiting_first(make_env):
    env = await make_env(n=1, tpot=0.02, long_chars=1000, long_conc=1, long_order="sjf")
    done: list[str] = []
    async with aiohttp.ClientSession() as s:
        async def one(tag, content, n):
            await stream_chat(s, env.url, [{"role": "user", "content": content}], n=n)
            done.append(tag)
        first = asyncio.create_task(one("A", "a" * 1500, 30))  # takes the only slot
        await asyncio.sleep(0.1)
        big = asyncio.create_task(one("B", "b" * 3000, 5))      # waits, arrived first
        await asyncio.sleep(0.05)
        small = asyncio.create_task(one("C", "c" * 2000, 5))    # waits, arrived later but shorter
        await asyncio.gather(first, big, small)
    assert done == ["A", "C", "B"]
    assert env.router.long_gate.waiting == 0 and env.router.long_gate.free == 1


async def test_long_gate_cancelled_waiter_does_not_leak_slot():
    from router import LongGate
    g = LongGate(1, "sjf")
    await g.acquire(10)
    w = asyncio.create_task(g.acquire(20))
    await asyncio.sleep(0)
    w.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w
    g.release()
    assert g.free == 1 and g.waiting == 0
    await asyncio.wait_for(g.acquire(5), 1)


async def test_resend_after_stale_keepalive_disconnect(make_env):
    """The engine closing a pooled connection just as it is reused must not become an HTTP 500."""
    from aiohttp import ServerDisconnectedError
    env = await make_env(n=1)
    real_post = env.router.session.post
    calls = {"n": 0}

    def flaky_post(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            async def boom():
                raise ServerDisconnectedError()
            return boom()
        return real_post(*a, **kw)

    env.router.session.post = flaky_post
    async with aiohttp.ClientSession() as s:
        b, text, usage, *_ = await stream_chat(s, env.url, [{"role": "user", "content": "x"}], n=5)
    assert usage["completion_tokens"] == 5
    assert env.router.resends == 1
    assert all(x.inflight == 0 for x in env.router.backends)


async def test_client_closing_after_done_is_not_an_error(make_env, caplog):
    env = await make_env(n=1)
    async with aiohttp.ClientSession() as s:
        for i in range(5):  # read until [DONE], then drop the connection like loadgen does
            r = await s.post(env.url + "/v1/chat/completions", json=chat_body([{"role": "user", "content": f"q{i}"}], n=3))
            while True:
                line = await r.content.readline()
                if not line or line.strip() == b"data: [DONE]":
                    break
            r.close()
    await asyncio.sleep(0.2)
    assert not [rec for rec in caplog.records if "Error handling request" in rec.getMessage()]


async def test_client_disconnect_aborts_upstream(make_env):
    env = await make_env(tpot=0.05)
    async with aiohttp.ClientSession() as s:
        r = await s.post(env.url + "/v1/chat/completions", json=chat_body([{"role": "user", "content": "x"}], n=200))
        await r.content.readany()
        r.close()
    for _ in range(40):
        if sum(m.aborted for m in env.mocks) == 1:
            break
        await asyncio.sleep(0.05)
    assert sum(m.aborted for m in env.mocks) == 1
    assert all(b.inflight == 0 for b in env.router.backends)
