"""Run code on a remote Jupyter server (a Kaggle session exposed via "Kaggle Jupyter Server").

The server address is read from $KAGGLE_JUPYTER_URL or from ~/.kaggle/jupyter_url.txt (one line, the URL as
shown by Kaggle, may contain ?token=...). An optional token can also come from $KAGGLE_JUPYTER_TOKEN.
The token is never printed.

  python scripts/kjupyter.py ping
  python scripts/kjupyter.py sh "nvidia-smi; df -h /kaggle/working"
  python scripts/kjupyter.py exec -f some_script.py --timeout 600
  python scripts/kjupyter.py put local.txt /kaggle/working/remote.txt
  python scripts/kjupyter.py get /kaggle/working/out/run.json results/run.json

One kernel is reused between calls (its id is cached in ~/.kaggle/jupyter_kernel.json), so state such as
imports or background processes persists. Long jobs: start them in the background with `sh "setsid nohup ... &"`
and poll with short `sh` calls instead of holding one call open for 25 minutes.
`get` is paced to ~0.5 MB/s (Jupyter output rate limit): fine for logs and result archives, not for weights.
From Git Bash on Windows set MSYS_NO_PATHCONV=1, otherwise arguments like /kaggle/working are rewritten.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import aiohttp

HOME = Path.home() / ".kaggle"
URL_FILE = HOME / "jupyter_url.txt"
KERNEL_FILE = HOME / "jupyter_kernel.json"


# ---------------------------------------------------------------- config
def pick_url(text: str) -> str:
    """Kaggle shows 'Colab Compatible URL: ...' and 'VSCode Compatible URL: .../proxy' (token in the path).
    The VSCode one is a plain Jupyter server root, so prefer it; otherwise take the first URL in the text."""
    urls = re.findall(r"https?://\S+", text)
    for line in text.splitlines():
        if line.lower().startswith("vscode") and re.search(r"https?://\S+", line):
            return re.search(r"https?://\S+", line).group(0)
    return urls[0] if urls else text.strip()


def server() -> tuple[str, str | None]:
    raw = os.environ.get("KAGGLE_JUPYTER_URL") or (URL_FILE.read_text() if URL_FILE.exists() else "")
    raw = pick_url(raw)
    if not raw:
        sys.exit(f"no server: set KAGGLE_JUPYTER_URL or put the URL into {URL_FILE}")
    u = urlsplit(raw)
    q = parse_qs(u.query)
    token = os.environ.get("KAGGLE_JUPYTER_TOKEN") or (q.pop("token", [None])[0])
    path = u.path
    for suffix in ("/lab", "/tree", "/notebooks"):  # UI pages -> server root
        if suffix in path:
            path = path[: path.index(suffix)]
    base = urlunsplit((u.scheme, u.netloc, path.rstrip("/"), urlencode(q, doseq=True), ""))
    return base, token


def api(base: str, path: str, token: str | None = None, ws: bool = False, extra: dict | None = None) -> str:
    u = urlsplit(base)
    q = parse_qs(u.query)
    if extra:
        q.update({k: [v] for k, v in extra.items()})
    if ws and token:
        q["token"] = [token]  # some proxies drop headers on websocket upgrade
    scheme = {"http": "ws", "https": "wss"}[u.scheme] if ws else u.scheme
    return urlunsplit((scheme, u.netloc, u.path + path, urlencode(q, doseq=True), ""))


def headers(token: str | None) -> dict:
    return {"Authorization": f"token {token}"} if token else {}


# ---------------------------------------------------------------- kernel
async def get_kernel(s: aiohttp.ClientSession, base: str, token: str | None, new: bool) -> str:
    cache = json.loads(KERNEL_FILE.read_text()) if KERNEL_FILE.exists() else {}
    kid = None if new else cache.get(base)
    if kid:
        async with s.get(api(base, f"/api/kernels/{kid}"), headers=headers(token)) as r:
            if r.status == 200:
                return kid
    async with s.post(api(base, "/api/kernels"), headers=headers(token), json={"name": "python3"}) as r:
        if r.status not in (200, 201):
            sys.exit(f"cannot start kernel: HTTP {r.status} {(await r.text())[:300]}")
        kid = (await r.json())["id"]
    HOME.mkdir(exist_ok=True)
    cache[base] = kid
    KERNEL_FILE.write_text(json.dumps(cache))
    return kid


def _msg(code: str, session: str) -> dict:
    mid = uuid.uuid4().hex
    return {"header": {"msg_id": mid, "username": "agent", "session": session, "msg_type": "execute_request",
                       "version": "5.3", "date": datetime.now(timezone.utc).isoformat()},
            "parent_header": {}, "metadata": {}, "channel": "shell",
            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                        "allow_stdin": False, "stop_on_error": True}}


async def execute(code: str, timeout: float, new_kernel: bool = False, sink: list[str] | None = None) -> int:
    """Run code in the cached kernel, stream its output; with `sink`, stdout is collected instead of printed."""
    base, token = server()
    async with aiohttp.ClientSession() as s:
        kid = await get_kernel(s, base, token, new_kernel)
        session = uuid.uuid4().hex
        url = api(base, f"/api/kernels/{kid}/channels", token, ws=True, extra={"session_id": session})
        async with s.ws_connect(url, headers=headers(token), max_msg_size=0, heartbeat=30) as ws:
            m = _msg(code, session)
            await ws.send_str(json.dumps(m))
            rc = 0
            try:
                async with asyncio.timeout(timeout):
                    async for raw in ws:
                        if raw.type != aiohttp.WSMsgType.TEXT:
                            continue
                        msg = json.loads(raw.data)
                        if msg.get("parent_header", {}).get("msg_id") != m["header"]["msg_id"]:
                            continue
                        t, c = msg["header"]["msg_type"], msg["content"]
                        if t == "stream" and sink is not None and c["name"] == "stdout":
                            sink.append(c["text"])
                        elif t == "stream":
                            (sys.stderr if c["name"] == "stderr" else sys.stdout).write(c["text"])
                            sys.stdout.flush()
                        elif t in ("execute_result", "display_data"):
                            print(c.get("data", {}).get("text/plain", ""), flush=True)
                        elif t == "error":
                            rc = 1
                            print(f"{c['ename']}: {c['evalue']}", file=sys.stderr)
                        elif t == "status" and c.get("execution_state") == "idle":
                            break
            except TimeoutError:
                print(f"\n[kjupyter] timeout after {timeout}s; the code keeps running in the kernel. "
                      "Interrupt with: kjupyter.py interrupt", file=sys.stderr)
                return 124
            return rc


async def interrupt() -> None:
    base, token = server()
    async with aiohttp.ClientSession() as s:
        kid = await get_kernel(s, base, token, False)
        async with s.post(api(base, f"/api/kernels/{kid}/interrupt"), headers=headers(token)) as r:
            print("interrupt:", r.status)


def sh_code(cmd: str) -> str:
    """Python run inside the kernel: stream a bash command line by line, then print its exit code."""
    return ("import subprocess, sys\n"
            f"_p = subprocess.Popen({cmd!r}, shell=True, executable='/bin/bash', stdout=subprocess.PIPE,\n"
            "                      stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "for _l in _p.stdout:\n"
            "    print(_l, end='', flush=True)\n"
            "_rc = _p.wait()\n"
            "if _rc: raise SystemExit(f'exit code {_rc}')\n")


# ---------------------------------------------------------------- files
# Files go through the kernel itself, so remote paths are real paths on the session machine
# (e.g. /kaggle/working/x), independent of the Jupyter server's root directory.
async def put(local: str, remote: str) -> int:
    b64 = base64.b64encode(Path(local).read_bytes()).decode()
    code = ("import base64, os\n"
            f"_p = {remote!r}\n"
            "os.makedirs(os.path.dirname(os.path.abspath(_p)), exist_ok=True)\n"
            f"open(_p, 'wb').write(base64.b64decode({b64!r}))\n"
            "print(_p, os.path.getsize(_p), 'bytes')\n")
    return await execute(code, timeout=600)


async def get(remote: str, local: str) -> int:
    # chunked and paced: Jupyter drops iopub output above ~1 MB/s (iopub_data_rate_limit)
    code = ("import base64, time\n"
            f"with open({remote!r}, 'rb') as _f:\n"
            "    while True:\n"
            "        _c = _f.read(393216)\n"
            "        if not _c: break\n"
            "        print(base64.b64encode(_c).decode(), flush=True)\n"
            "        time.sleep(0.8)\n")
    out: list[str] = []
    rc = await execute(code, timeout=600, sink=out)
    if rc:
        return rc
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    Path(local).write_bytes(b"".join(base64.b64decode(line) for line in "".join(out).split()))
    print(f"get {remote} -> {local}: {Path(local).stat().st_size} bytes")
    return 0


async def ping() -> None:
    base, token = server()
    u = urlsplit(base)
    print("server:", f"{u.scheme}://{u.netloc}", "(token set)" if token else "(no token)")
    async with aiohttp.ClientSession() as s:
        for path in ("/api", "/api/status", "/api/kernels"):
            async with s.get(api(base, path), headers=headers(token)) as r:
                print(f"GET {path}: HTTP {r.status} {(await r.text())[:200]}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # remote output is UTF-8 (progress bars etc.), Windows consoles are not
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    sub.add_parser("interrupt")
    e = sub.add_parser("exec")
    e.add_argument("code", nargs="?")
    e.add_argument("-f", "--file")
    e.add_argument("--timeout", type=float, default=600)
    e.add_argument("--new-kernel", action="store_true")
    h = sub.add_parser("sh")
    h.add_argument("command")
    h.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("put")
    p.add_argument("local")
    p.add_argument("remote")
    g = sub.add_parser("get")
    g.add_argument("remote")
    g.add_argument("local")
    a = ap.parse_args()

    if a.cmd == "ping":
        asyncio.run(ping())
    elif a.cmd == "interrupt":
        asyncio.run(interrupt())
    elif a.cmd == "exec":
        code = Path(a.file).read_text(encoding="utf-8") if a.file else a.code
        if not code:
            sys.exit("exec: give code or -f file")
        sys.exit(asyncio.run(execute(code, a.timeout, a.new_kernel)))
    elif a.cmd == "sh":
        sys.exit(asyncio.run(execute(sh_code(a.command), a.timeout)))
    elif a.cmd == "put":
        sys.exit(asyncio.run(put(a.local, a.remote)))
    elif a.cmd == "get":
        sys.exit(asyncio.run(get(a.remote, a.local)))


if __name__ == "__main__":
    main()
