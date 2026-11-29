"""Stand-in for `vllm serve <model> ... --port P` that runs the mock backend (local tests only)."""
import sys
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mock_backend import MockBackend  # noqa: E402

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
print("INFO fake vllm: Using MOCK attention backend; KV cache size: 0 tokens; args:", args, flush=True)
web.run_app(MockBackend("fake", tpot=0.03, ttft=0.02).app(), host="127.0.0.1", port=port, access_log=None)
