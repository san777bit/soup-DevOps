"""Day-1 check matrix on Kaggle GPU T4 x2: which engine configs start on Turing and how fast they are.

For each config: download pinned weights, start `vllm serve`, record startup time, the engine's own
log lines about backends/kernels/KV cache, API compliance (ignore_eos, usage, thinking off),
GPU memory, then three short probes that mirror the contest scenarios, and optionally the kit's
quality check. Results are appended to results/t4_matrix.jsonl after every config (a crashed
session keeps what finished) and rendered to results/T4_MATRIX.md.

  python scripts/t4_matrix.py --list
  python scripts/t4_matrix.py --only fp16-tp2,awq,awq-kv8
  python scripts/t4_matrix.py --quality --kit /kaggle/input/devops-contest-inference-2xt4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
SERVED = "qwen3-8b"

# Pinned revisions (checked on huggingface.co 2026-11-29).
BASE = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")  # same as the kit baseline
AWQ = ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79")
W4A16 = ("RedHatAI/Qwen3-8B-quantized.w4a16", "32527053243a382bc56e941c964fc516a5014d39")
GPTQ8 = ("JunHowie/Qwen3-8B-GPTQ-Int8", "e131f54dea2ba1f99bbee218f75548ed00646cb9")
W8A8 = ("nm-testing/Qwen3-8B-W8A8-INT8", "a3789cefd35d6d17869a4adc117975045b232f88")
DRAFT06 = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
DRAFT17 = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
EAGLE3 = ("RedHatAI/Qwen3-8B-speculator.eagle3", "08610ffa01dd9f16731fe8f627b85905b6aa51c4")


@dataclass
class Cfg:
    name: str
    model: tuple[str, str]
    gpus: int = 1
    args: list[str] = field(default_factory=list)
    spec: dict | None = None             # --speculative-config; "model" may be a (repo, rev) tuple
    env: dict = field(default_factory=dict)
    note: str = ""


CONFIGS = [
    Cfg("fp16-tp2", BASE, gpus=2, args=["--tensor-parallel-size", "2"], note="kit baseline settings"),
    Cfg("awq", AWQ, note="official 4-bit AWQ, one GPU"),
    Cfg("awq-kv8", AWQ, args=["--kv-cache-dtype", "fp8"], note="fp8 KV cache on Turing?"),
    Cfg("awq-eager", AWQ, args=["--enforce-eager"], note="cost of no CUDA graphs"),
    Cfg("awq-tp2", AWQ, gpus=2, args=["--tensor-parallel-size", "2"], note="S3 latency vs single GPU"),
    Cfg("awq-ngram", AWQ, spec={"method": "ngram", "num_speculative_tokens": 4,
                                "prompt_lookup_max": 4, "prompt_lookup_min": 2}),
    Cfg("awq-draft06", AWQ, spec={"model": DRAFT06, "num_speculative_tokens": 4}),
    Cfg("awq-draft17", AWQ, spec={"model": DRAFT17, "num_speculative_tokens": 4}),
    Cfg("awq-eagle3", AWQ, spec={"method": "eagle3", "model": EAGLE3, "num_speculative_tokens": 3},
        note="allowed by organisers (lossless verification, head trained on ShareGPT + ultrachat train_sft)"),
    Cfg("w4a16", W4A16, note="compressed-tensors GPTQ int4"),
    Cfg("gptq8", GPTQ8, note="community GPTQ int8"),
    Cfg("w8a8", W8A8, note="int8 activations: INT8 tensor cores on SM75?"),
]

LOG_RE = re.compile(r"(?i)(attention|backend|kv cache|quantiz|marlin|awq|gptq|machete|exllama|kernel|"
                    r"cuda ?graph|speculat|accept|draft|eagle|ngram|not supported|unsupported|fallback|"
                    r"error|traceback|memory)")

WORDS = ("time year people way day man thing woman life child world school state family student group "
         "country problem hand part place case week company system program question work government "
         "number night point home water room mother area money story fact month lot right study book "
         "eye job word business issue side kind head house service friend father power hour game line "
         "end member law car city community name president team minute idea kid body information back "
         "parent face others level office door health person art war history party result change morning "
         "reason research girl guy moment air teacher force education report pipe valve heater drain").split()

S3_PROMPTS = [
    "Explain in detail how a home water heater works, its main parts, and the most common failures.",
    "Write a step-by-step guide to replacing a leaking kitchen faucet, including tools and safety tips.",
    "Compare copper, PEX and PVC pipes for residential plumbing: cost, durability, installation, risks.",
]


# ---------------------------------------------------------------- helpers
def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_mem_used() -> list[int]:
    out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return [int(x) for x in out.split()] if out else []


class UtilSampler:
    """Average nvidia-smi utilization per GPU while a probe runs."""

    def __init__(self):
        self.samples: list[list[int]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            out = sh(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
            if out:
                self.samples.append([int(x) for x in out.split()])
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def avg(self) -> list[float]:
        if not self.samples:
            return []
        return [round(statistics.mean(s[i] for s in self.samples), 1) for i in range(len(self.samples[0]))]


def download(repo_rev: tuple[str, str], models_dir: Path, dry: bool) -> str:
    repo, rev = repo_rev
    if dry:
        return repo
    from huggingface_hub import snapshot_download
    dst = models_dir / repo.replace("/", "__")
    snapshot_download(repo, revision=rev, local_dir=str(dst),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.py", "*.jinja"])
    return str(dst)


def doc(rng: random.Random, words: int) -> str:
    out, line = [], []
    for _ in range(words):
        line.append(rng.choice(WORDS))
        if len(line) >= rng.randint(8, 16):
            out.append(" ".join(line).capitalize() + ".")
            line = []
    return " ".join(out)


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


# ---------------------------------------------------------------- client
async def request(s: aiohttp.ClientSession, url: str, messages=None, prompt=None, max_tokens=64,
                  stream=True, ignore_eos=True) -> dict:
    body: dict = {"model": SERVED, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": ignore_eos,
                  "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    if messages is not None:
        body["messages"] = messages
        body["chat_template_kwargs"] = {"enable_thinking": False}
        path = "/v1/chat/completions"
    else:
        body["prompt"] = prompt
        path = "/v1/completions"
    t0 = time.perf_counter()
    res = {"status": None, "text": "", "usage": None, "ttft": None, "tpot": None, "total": None}
    async with s.post(url + path, json=body) as r:
        res["status"] = r.status
        if r.status != 200:
            res["text"] = (await r.text())[:500]
            return res
        if not stream:
            j = await r.json()
            c = j["choices"][0]
            res["text"] = c.get("message", {}).get("content") or c.get("text") or ""
            res["usage"] = j.get("usage")
            res["total"] = time.perf_counter() - t0
            return res
        first = last = None
        buf = b""
        async for chunk in r.content.iter_any():
            buf += chunk
            while b"\n\n" in buf:
                ev, buf = buf.split(b"\n\n", 1)
                data = ev.decode(errors="replace").removeprefix("data: ").strip()
                if not data or data == "[DONE]":
                    continue
                obj = json.loads(data)
                if obj.get("usage"):
                    res["usage"] = obj["usage"]
                for c in obj.get("choices", []):
                    piece = (c.get("delta") or {}).get("content") or c.get("text") or ""
                    if piece:
                        now = time.perf_counter()
                        first = first or now
                        last = now
                        res["text"] += piece
    res["total"] = time.perf_counter() - t0
    if first:
        res["ttft"] = first - t0
        n = (res["usage"] or {}).get("completion_tokens") or 0
        if n > 1:
            res["tpot"] = (last - first) / (n - 1)
    return res


async def api_checks(url: str) -> dict:
    out = {}
    async with aiohttp.ClientSession() as s:
        msgs = [{"role": "user", "content": "Name three uses of copper."}]
        r = await request(s, url, msgs, max_tokens=64, stream=False)
        out["chat_nonstream_64"] = r["status"] == 200 and (r["usage"] or {}).get("completion_tokens") == 64
        out["no_think_tag"] = "<think>" not in r["text"]
        r = await request(s, url, msgs, max_tokens=64, stream=True)
        out["chat_stream_usage_64"] = r["status"] == 200 and (r["usage"] or {}).get("completion_tokens") == 64
        r = await request(s, url, prompt="The capital of France is", max_tokens=32, stream=True)
        out["completions_stream_32"] = r["status"] == 200 and (r["usage"] or {}).get("completion_tokens") == 32
        async with s.get(url + "/v1/models") as m:
            out["models_lists_name"] = m.status == 200 and SERVED in await m.text()
    return out


async def probe_s3(url: str) -> dict:
    """Single user, sequential, 512 tokens out."""
    ttft, tpot, texts = [], [], []
    async with aiohttp.ClientSession() as s:
        for p in S3_PROMPTS:
            r = await request(s, url, [{"role": "user", "content": p}], max_tokens=512)
            texts.append(r["text"])
            if r["ttft"] is not None:
                ttft.append(r["ttft"])
            if r["tpot"] is not None:
                tpot.append(r["tpot"])
    return {"s3_ttft_s": statistics.median(ttft) if ttft else None,
            "s3_tpot_ms": statistics.median(tpot) * 1000 if tpot else None,
            "s3_texts": texts}  # greedy outputs: spec configs must match the plain config


def greedy_match(texts: list[str], ref: list[str]) -> float | None:
    """Mean share of the reference answer reproduced before the first differing character."""
    if not texts or not ref or len(texts) != len(ref):
        return None
    shares = []
    for a, b in zip(texts, ref):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        shares.append(n / max(1, len(b)))
    return statistics.mean(shares)


async def probe_prefill(url: str, n: int) -> dict:
    """S2-like: n requests at once, ~3.5k-token documents, 50 tokens out. Time until all done."""
    rng = random.Random(2)
    docs = [doc(rng, 2700) for _ in range(n)]
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        rs = await asyncio.gather(*(request(s, url, [{"role": "user", "content": d + "\n\nSummarize the text."}],
                                            max_tokens=50) for d in docs))
    ok = [r for r in rs if r["status"] == 200 and (r["usage"] or {}).get("completion_tokens") == 50]
    ptoks = [r["usage"]["prompt_tokens"] for r in ok]
    done = [r["total"] for r in ok]
    return {"s2_n": n, "s2_ok": len(ok), "s2_prompt_tok_avg": round(statistics.mean(ptoks)) if ptoks else None,
            "s2_all_done_s": round(time.perf_counter() - t0, 1), "s2_p50_done_s": pct(done, 0.5),
            "s2_prefill_tok_s": round(sum(ptoks) / (time.perf_counter() - t0)) if ptoks else None}


async def probe_decode(url: str, n: int) -> dict:
    """S1-like: n concurrent dialogs, ~1k-token prompt, 256 tokens out."""
    rng = random.Random(3)
    sys_p = "You are a helpful assistant for home plumbing questions. " + doc(rng, 300)
    reqs = [[{"role": "system", "content": sys_p}, {"role": "user", "content": doc(rng, 450) + " What should I do?"}]
            for _ in range(n)]
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        rs = await asyncio.gather(*(request(s, url, m, max_tokens=256) for m in reqs))
    wall = time.perf_counter() - t0
    ok = [r for r in rs if r["tpot"] is not None]
    tp = [r["tpot"] * 1000 for r in ok]
    return {"s1_n": n, "s1_ok": len(ok), "s1_ttft_p95_s": pct([r["ttft"] for r in ok], 0.95),
            "s1_tpot_p50_ms": pct(tp, 0.5), "s1_tpot_p95_ms": pct(tp, 0.95),
            "s1_out_tok_s": round(sum((r["usage"] or {}).get("completion_tokens", 0) for r in ok) / wall)}


# ---------------------------------------------------------------- server lifecycle
def start_server(cfg: Cfg, model_path: str, spec: dict | None, port: int, log_path: Path, vllm_bin: str):
    cmd = vllm_bin.split() + ["serve", model_path, "--served-model-name", SERVED, "--host", "127.0.0.1",
                              "--port", str(port), "--dtype", "half", "--max-model-len", "8192",
                              "--gpu-memory-utilization", "0.90"] + cfg.args
    if spec:
        cmd += ["--speculative-config", json.dumps(spec)]
    env = dict(os.environ, **cfg.env)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(cfg.gpus))
    f = open(log_path, "w")
    f.write("CMD: " + " ".join(cmd) + "\n")
    f.flush()
    kw = {"start_new_session": True} if os.name == "posix" else {}
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, **kw), cmd


def stop_server(p: subprocess.Popen) -> None:
    if p.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGTERM)
            else:
                p.terminate()
            p.wait(60)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
    for _ in range(60):  # wait until the GPUs are free again
        mem = gpu_mem_used()
        if not mem or max(mem) < 1000:
            break
        time.sleep(1)


async def wait_ready(url: str, p: subprocess.Popen, timeout: float) -> bool:
    t0 = time.time()
    async with aiohttp.ClientSession() as s:
        while time.time() - t0 < timeout:
            if p.poll() is not None:
                return False
            try:
                async with s.get(url + "/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return True
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(2)
    return False


def log_highlights(log_path: Path, limit: int = 60) -> list[str]:
    seen, out = set(), []
    for line in log_path.read_text(errors="replace").splitlines():
        line = re.sub(r"^(INFO|WARNING|ERROR|DEBUG) \S+ \S+ ", r"\1 ", line.strip())
        if LOG_RE.search(line) and line not in seen:
            seen.add(line)
            out.append(line[:300])
    return out[:limit]


def run_quality(kit: Path, url: str, out: Path) -> dict:
    t0 = time.time()
    p = subprocess.run([sys.executable, str(kit / "quality.py"), "--url", url, "--model", SERVED,
                        "--out", str(out)], cwd=kit, capture_output=True, text=True)
    res: dict = {"quality_s": round(time.time() - t0)}
    if p.returncode != 0:
        res["quality_error"] = p.stderr[-800:]
        return res
    try:
        j = json.loads(out.read_text())
        res["quality"] = {k: v for k, v in j.items() if isinstance(v, (int, float))}
    except (OSError, ValueError) as e:
        res["quality_error"] = str(e)
    res["quality_stdout"] = p.stdout[-600:]
    return res


# ---------------------------------------------------------------- report
def render(jsonl: Path, md: Path) -> None:
    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    f = lambda v, d=1: "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))  # noqa: E731
    # reference greedy output per weights: the latest single-GPU run of the same model without spec/flags
    refs = {tuple(r["cfg"]["model"]): r.get("s3_texts") for r in rows
            if r.get("s3_texts") and not r["cfg"].get("spec") and not r["cfg"].get("args")}
    lines = ["# T4 matrix", "",
             "| config | start s | API | GPU mem MB | S3 TTFT s | S3 TPOT ms | greedy match | S2 all done s (n) | "
             "S2 prefill tok/s | S1 TPOT p50/p95 ms | S1 out tok/s | GPU util % | quality | error |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gm = None
        if r["cfg"].get("spec") or r["cfg"].get("args"):
            gm = greedy_match(r.get("s3_texts") or [], refs.get(tuple(r["cfg"]["model"])) or [])
        api = r.get("api") or {}
        api_s = "ok" if api and all(api.values()) else ",".join(k for k, v in api.items() if not v) or ""
        q = r.get("quality") or {}
        lines.append("| " + " | ".join([
            r["name"], f(r.get("startup_s"), 0), api_s, ",".join(map(str, r.get("gpu_mem_mb") or [])),
            f(r.get("s3_ttft_s"), 2), f(r.get("s3_tpot_ms")), f(gm, 2),
            f"{f(r.get('s2_all_done_s'))} ({r.get('s2_ok', '')}/{r.get('s2_n', '')})" if "s2_n" in r else "",
            f(r.get("s2_prefill_tok_s")),
            f"{f(r.get('s1_tpot_p50_ms'))}/{f(r.get('s1_tpot_p95_ms'))}" if "s1_n" in r else "",
            f(r.get("s1_out_tok_s")), ",".join(map(str, r.get("util_s1") or [])),
            ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in q.items()),
            (r.get("error") or "")[:120].replace("|", "/").replace("\n", " ")]) + " |")
    lines += ["", "greedy match: share of the plain config's temperature=0 answers reproduced before the first "
              "difference (1.00 = identical). Spec decoding must be lossless; small drift late in the answer "
              "can be fp16 noise from different batch shapes, an early split is a red flag.",
              "", "Engine log highlights per config are in t4_matrix.jsonl (`log`) and logs/<config>.log."]
    md.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated config names")
    ap.add_argument("--skip", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quality", action="store_true", help="run the kit quality check per config (~5 min each)")
    ap.add_argument("--kit", default="/kaggle/input/devops-contest-inference-2xt4")
    ap.add_argument("--models-dir", default="/tmp/models")
    ap.add_argument("--keep-weights", action="store_true", help="do not delete weights after their last config")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--ready-timeout", type=float, default=1200)
    ap.add_argument("--vllm-bin", default=os.environ.get("VLLM_BIN", "vllm"))
    ap.add_argument("--dry-models", action="store_true", help="do not download, pass repo ids (local test)")
    ap.add_argument("--s2-per-gpu", type=int, default=32)
    ap.add_argument("--s1-per-gpu", type=int, default=16)
    a = ap.parse_args()

    if a.list:
        for c in CONFIGS:
            print(f"{c.name:14s} gpus={c.gpus} {c.model[0]} {' '.join(c.args)} {'spec' if c.spec else ''} {c.note}")
        return
    names = a.only.split(",") if a.only else [c.name for c in CONFIGS]
    unknown = set(names) - {c.name for c in CONFIGS}
    if unknown:
        sys.exit(f"unknown configs: {unknown}")
    todo = [c for c in CONFIGS if c.name in names and c.name not in a.skip.split(",")]

    out_dir = Path(a.out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    jsonl, md = out_dir / "t4_matrix.jsonl", out_dir / "T4_MATRIX.md"
    models_dir = Path(a.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    def repos(c: Cfg) -> set[tuple[str, str]]:
        r = {c.model}
        if c.spec and isinstance(c.spec.get("model"), tuple):
            r.add(c.spec["model"])
        return r
    last_use = {rr: i for i, c in enumerate(todo) for rr in repos(c)}

    env_info = {"nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"]).strip(),
                "vllm": sh([sys.executable, "-c", "import vllm; print(vllm.__version__)"]).strip(),
                "torch": sh([sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda)"]).strip()}
    print("env:", env_info, flush=True)

    url = f"http://127.0.0.1:{a.port}"
    for i, c in enumerate(todo):
        rec: dict = {"name": c.name, "cfg": {**asdict(c), "model": list(c.model)}, "env": env_info,
                     "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"\n=== [{i+1}/{len(todo)}] {c.name}: {c.note}", flush=True)
        p = None
        try:
            t0 = time.time()
            model_path = download(c.model, models_dir, a.dry_models)
            spec = None
            if c.spec:
                spec = dict(c.spec)
                if isinstance(spec.get("model"), tuple):
                    spec["model"] = download(spec["model"], models_dir, a.dry_models)
            rec["download_s"] = round(time.time() - t0)
            log_path = out_dir / "logs" / f"{c.name}.log"
            t1 = time.time()
            p, cmd = start_server(c, model_path, spec, a.port, log_path, a.vllm_bin)
            rec["cmd"] = " ".join(cmd)
            ready = asyncio.run(wait_ready(url, p, a.ready_timeout))
            rec["startup_s"] = round(time.time() - t1)
            if not ready:
                rec["error"] = "did not start: " + " | ".join(
                    log_path.read_text(errors="replace").splitlines()[-15:])
                continue
            rec["gpu_mem_mb"] = gpu_mem_used()
            rec["api"] = asyncio.run(api_checks(url))
            print("  api:", rec["api"], flush=True)
            rec.update(asyncio.run(probe_s3(url)))
            print(f"  S3: ttft {rec['s3_ttft_s']} s, tpot {rec['s3_tpot_ms']} ms", flush=True)
            with UtilSampler() as u:
                rec.update(asyncio.run(probe_decode(url, a.s1_per_gpu * c.gpus)))
            rec["util_s1"] = u.avg()
            print(f"  S1-like: {rec['s1_tpot_p50_ms']} ms p50, {rec['s1_out_tok_s']} tok/s", flush=True)
            rec.update(asyncio.run(probe_prefill(url, a.s2_per_gpu * c.gpus)))
            print(f"  S2-like: all {rec['s2_n']} done in {rec['s2_all_done_s']} s", flush=True)
            if a.quality:
                rec.update(run_quality(Path(a.kit), url, out_dir / f"quality_{c.name}.json"))
                print("  quality:", rec.get("quality") or rec.get("quality_error"), flush=True)
        except Exception as e:  # noqa: BLE001 - record and go on to the next config
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            if p is not None:
                stop_server(p)
                rec["log"] = log_highlights(out_dir / "logs" / f"{c.name}.log")
            with jsonl.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            render(jsonl, md)
            if not a.keep_weights and not a.dry_models:
                for rr in repos(c):
                    if last_use[rr] == i:
                        shutil.rmtree(models_dir / rr[0].replace("/", "__"), ignore_errors=True)
            if rec.get("error"):
                print("  ERROR:", rec["error"][:400], flush=True)
    print(f"\nreport: {md}")


if __name__ == "__main__":
    main()
