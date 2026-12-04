"""Generate the Kaggle notebooks in notebooks/ from plain cell lists (keeps .ipynb diffs reviewable here).

python scripts/make_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/san777bit/soup-DevOps.git"
SOLUTION_TAG = "v2-sdpa"  # git tag that the public solution notebook runs
SOLUTION_TAG_30B = "v1-final"  # the bonus notebook stays on its submitted tag

FIND_WHEELS = 'WHEELS=$(dirname "$(find /kaggle/input -name "vllm-0.34.0*.whl" 2>/dev/null | head -1)" 2>/dev/null || true)'
FIND_KIT = 'KIT=$(dirname "$(find /kaggle/input -name quality.py 2>/dev/null | head -1)")'


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}}


PREPARE_WHEELS = [
    ("markdown", """
# Prepare offline wheels for vLLM 0.34.0

Settings: Internet On. GPU is not needed (CPU session saves quota) except for the last cell.
After **Save Version → Save & Run All**, publish the notebook output `/kaggle/working/wheels` as a
**public Dataset** (for example `soup-vllm-wheels`). Keep the notebook environment pinned: the final
run must use the same Python version as these wheels.
"""),
    ("code", """
%%bash
set -euo pipefail
python --version
mkdir -p /kaggle/working/wheels
time pip download -q "vllm==0.34.0" aiohttp -d /kaggle/working/wheels
cd /kaggle/working/wheels
# build wheels for anything that came as an sdist, so the offline install never compiles
for f in $(ls | grep -vE '\\.whl$' || true); do pip wheel -q --no-deps -w . "$f" && rm -f "$f"; done
ls | wc -l; du -sh .
ls | grep -vE '\\.whl$' || echo "all files are wheels"
"""),
    ("code", """
%%bash
# offline install timing (this is what the launch command pays on every start)
time pip install -q --no-index --find-links /kaggle/working/wheels "vllm==0.34.0" aiohttp
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
"""),
]

PREPARE_WEIGHTS = [
    ("markdown", """
# Prepare weights

Downloads pinned revisions into `/kaggle/working/weights/<name>`. Publish the output as a **public
Dataset** (for example `soup-qwen3-8b-weights`). `/kaggle/working` holds about 20 GB, so pick only the
formats chosen after the day-1 matrix. GPU is not needed.
"""),
    ("code", """
import os, time
from huggingface_hub import snapshot_download

MODELS = {  # name: (repo, revision); chosen after the 2026-11-30 runs (GPTQ-Int8 + EAGLE3: +82.6)
    "Qwen3-8B-GPTQ-Int8": ("JunHowie/Qwen3-8B-GPTQ-Int8", "e131f54dea2ba1f99bbee218f75548ed00646cb9"),
    "Qwen3-8B-eagle3": ("RedHatAI/Qwen3-8B-speculator.eagle3", "08610ffa01dd9f16731fe8f627b85905b6aa51c4"),
}
for name, (repo, rev) in MODELS.items():
    t = time.time()
    snapshot_download(repo, revision=rev, local_dir=f"/kaggle/working/weights/{name}",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.py", "*.jinja"])
    with open(f"/kaggle/working/weights/{name}/SOURCE.txt", "w") as f:
        f.write(f"https://huggingface.co/{repo} revision {rev}\\n")
    print(name, f"{time.time() - t:.0f}s")
"""),
    ("code", "!du -sh /kaggle/working/weights/*"),
]

DAY1 = [
    ("markdown", f"""
# Day 1: T4 check matrix

Settings: **GPU T4 x2**, Internet On. Inputs: the contest kit dataset; optionally the wheels dataset.
Budget: ~1.5 GPU hours for all configs without quality. Results: `/kaggle/working/t4_results.tgz`.
"""),
    ("code", f"""
%%bash
set -euo pipefail
cd /kaggle/working
[ -d soup ] || git clone --depth 1 {REPO_URL} soup
{FIND_WHEELS}
if [ -n "$WHEELS" ] && [ "$WHEELS" != "." ]; then
  echo "offline install from $WHEELS"; time pip install -q --no-index --find-links "$WHEELS" "vllm==0.34.0" aiohttp
else
  echo "PyPI install"; time pip install -q "vllm==0.34.0" aiohttp
fi
pip install -q pyarrow transformers huggingface_hub
nvidia-smi --query-gpu=name,memory.total --format=csv
python soup/scripts/t4_matrix.py --list
"""),
    ("code", """
%%bash
cd /kaggle/working/soup
python scripts/t4_matrix.py --only fp16-tp2,awq,w4a16,gptq8,w8a8,awq-kv8,awq-tp2,awq-eager,awq-ngram,awq-draft06,awq-draft17,awq-eagle3 \\
  2>&1 | tee results/matrix_run1.txt
"""),
    ("code", f"""
%%bash
# quality for the configs that started (edit the list after reading the table above)
cd /kaggle/working/soup
{FIND_KIT}
python scripts/t4_matrix.py --only fp16-tp2,awq --quality --kit "$KIT" 2>&1 | tee results/matrix_run2.txt
"""),
    ("code", """
%%bash
cd /kaggle/working/soup && cat results/T4_MATRIX.md && tar czf /kaggle/working/t4_results.tgz results
"""),
]


FULL_RUN = [
    ("markdown", """
# Full contest run of one configuration

Settings: **GPU T4 x2**, Internet On. Inputs: contest kit, vLLM wheels dataset, `bidauletsanzhar/soup-qwen3-8b-w8a16`,
`bidauletsanzhar/soup-qwen3-8b-eagle3` (all public). The server itself is one command: `bash soup/server/launch.sh`.
One run ≈ 10 min start + 5 min quality + 25 min loadgen. Results go to `/kaggle/working/out/<TAG>` and
`/kaggle/working/<TAG>.tgz`; copy them into `results/` of the repository.
Edit the configuration cell, then Run All. To try another variant in the same session: run the last
cell (stops replicas, router and the GPU logger), change `TAG` and the config, run from the config cell again.
"""),
    ("code", f"""
%%bash
set -euo pipefail
cd /kaggle/working
[ -d soup ] && git -C soup pull -q || git clone -q --depth 1 {REPO_URL} soup
git -C soup log --oneline -1
pip install -q pyarrow transformers huggingface_hub aiohttp
"""),
    ("code", """
# ---- configuration of this run: everything is passed to server/launch.sh and router.py as env vars ----
CFG = {
    "TAG": "solution-8b",
    # the submitted solution is the default of server/launch.sh (PRESET=qwen3-8b): own W8A16 GPTQ
    # (attached dataset bidauletsanzhar/soup-qwen3-8b-w8a16) + TP2 + EAGLE3 + router long gate K=2, shortest first.
    # Bonus model: "PRESET": "qwen3-30b-a3b". Any launch.sh / router env var added here overrides the preset.
    "PRESET": "qwen3-8b",
}
with open("/kaggle/working/run.env", "w") as f:
    for k, v in CFG.items():
        f.write(f"{k}='{v}'\\n")
print(open("/kaggle/working/run.env").read())
"""),
    ("code", """
%%bash
# start: install (offline if a wheels dataset is attached), weights, two replicas, router. Prints the start time.
set -a; source /kaggle/working/run.env; set +a
mkdir -p /kaggle/working/out/$TAG
time bash /kaggle/working/soup/server/launch.sh 2>&1 | tee /kaggle/working/out/$TAG/launch.txt
"""),
    ("code", f"""
%%bash
set -a; source /kaggle/working/run.env; set +a
cd /kaggle/working/out/$TAG
{FIND_KIT}
setsid nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \\
  --format=csv,noheader,nounits -l 1 > gpu.csv 2>/dev/null &
time python "$KIT/quality.py" --out quality.json 2>&1 | tail -5
"""),
    ("code", f"""
%%bash
# ~25 min: S3, S1, S2, S4. Every loadgen line gets a unix timestamp so GPU load can be split by scenario.
set -a; source /kaggle/working/run.env; set +a
cd /kaggle/working/out/$TAG
{FIND_KIT}
python -u "$KIT/loadgen.py" --out run.json 2>&1 | while IFS= read -r l; do printf '%s %s\\n' "$(date +%s.%N)" "$l"; done | tee loadgen.log
"""),
    ("code", f"""
%%bash
set -a; source /kaggle/working/run.env; set +a
cd /kaggle/working/out/$TAG
{FIND_KIT}
python "$KIT/score.py" --run run.json --quality quality.json | tee score.txt
python /kaggle/working/soup/scripts/gpu_util.py --smi gpu.csv --log loadgen.log --json gpu_util.json | tee -a score.txt
curl -s localhost:8000/router/stats > router_stats.json; cat router_stats.json; echo
cp /kaggle/working/run.env . ; cp -r /tmp/serve_logs ./serve_logs 2>/dev/null || true
cd /kaggle/working/out && tar czf /kaggle/working/$TAG.tgz $TAG && ls -la /kaggle/working/$TAG.tgz
"""),
    ("code", """
%%bash
# stop everything before the next variant
pkill -f "vllm serve" || true; pkill -f "server/router.py" || true; pkill -f "nvidia-smi --query-gpu" || true
sleep 15; nvidia-smi --query-gpu=index,memory.used --format=csv
"""),
]


SOLUTION = [
    ("markdown", f"""
# Qwen3-8B on 2× T4: TP2 vLLM + own W8A16 + EAGLE3 + SDPA prefill attention behind a scheduling router

Soup DevOps contest "Inference on two GPUs". Code, hypotheses table and logs: {REPO_URL.removesuffix(".git")}

Settings: **GPU T4 x2**, Internet On. Inputs (all public): the contest kit, `bidauletsanzhar/soup-vllm-wheels`,
`bidauletsanzhar/soup-qwen3-8b-w8a16`, `bidauletsanzhar/soup-qwen3-8b-eagle3`.

**The server starts with one command:** `bash soup/server/launch.sh` → OpenAI-compatible API on `http://localhost:8000`,
model `qwen3-8b`. Bonus model: `PRESET=qwen3-30b-a3b bash soup/server/launch.sh` (model `qwen3-30b-a3b`).

Turing (T4) has no FlashAttention: prefill attention runs through torch SDPA (memory-efficient kernel, exact
attention, ×6–8 faster than the Triton kernel on SM75), verify batches above 32 requests use a tuned Triton launch.

The cells after the start run the kit's quality check, load generator (S3, S1, S2, S4) and scoring.
"""),
    ("code", f"""
%%bash
cd /kaggle/working
rm -rf soup; git clone -q --depth 1 --branch {SOLUTION_TAG} {REPO_URL} soup  # pinned submitted version
git -C soup log --oneline -1
"""),
    ("code", """
%%bash
# the single launch command: packages from the wheels dataset, weights, TP2 engine with EAGLE3, router
time bash /kaggle/working/soup/server/launch.sh
"""),
    ("code", f"""
%%bash
mkdir -p /kaggle/working/out && cd /kaggle/working/out
pip install -q pyarrow transformers > /dev/null 2>&1
{FIND_KIT}
setsid nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \\
  --format=csv,noheader,nounits -l 1 > gpu.csv 2>/dev/null &
time python "$KIT/quality.py" --out quality.json 2>&1 | tail -5
"""),
    ("code", f"""
%%bash
# ~25 min: S3, S1, S2, S4
cd /kaggle/working/out
{FIND_KIT}
python -u "$KIT/loadgen.py" --out run.json 2>&1 | while IFS= read -r l; do printf '%s %s\\n' "$(date +%s.%N)" "$l"; done | tee loadgen.log
"""),
    ("code", f"""
%%bash
cd /kaggle/working/out
{FIND_KIT}
python "$KIT/score.py" --run run.json --quality quality.json | tee score.txt
python /kaggle/working/soup/scripts/gpu_util.py --smi gpu.csv --log loadgen.log --json gpu_util.json | tee -a score.txt
curl -s localhost:8000/router/stats > router_stats.json; cat router_stats.json; echo
cp -r /tmp/serve_logs ./serve_logs 2>/dev/null || true
pkill -f "vllm serve"; pkill -f server/router.py; pkill -f "nvidia-smi --query-gpu"; true
"""),
]


M30 = "qwen3-30b-a3b"
_R30 = [  # the same notebook for the bonus model: preset, served name, 30B baseline
    ("# Qwen3-8B on 2× T4: TP2 vLLM + own W8A16 + EAGLE3 + SDPA prefill attention behind a scheduling router",
     "# Bonus: Qwen3-30B-A3B on 2× T4: TP2 vLLM GPTQ-Int4 + EAGLE3 behind a scheduling router"),
    ("**The server starts with one command:** `bash soup/server/launch.sh`",
     "**This notebook runs the bonus model.** Main model: `bash soup/server/launch.sh`"),
    (f"--branch {SOLUTION_TAG}", f"--branch {SOLUTION_TAG_30B}"),
    ("Turing (T4) has no FlashAttention: prefill attention runs through torch SDPA (memory-efficient kernel, exact\n"
     "attention, ×6–8 faster than the Triton kernel on SM75), verify batches above 32 requests use a tuned Triton launch.\n\n", ""),
    ("time bash /kaggle/working/soup/server/launch.sh", f"time PRESET={M30} bash /kaggle/working/soup/server/launch.sh"),
    ('quality.py" --out quality.json', f'quality.py" --model {M30} --out quality.json'),
    ('loadgen.py" --out run.json', f'loadgen.py" --model {M30} --out run.json'),
    ("score.py\" --run run.json", "score.py\" --run run.json --baseline \"$KIT/baseline_30b.json\""),
]


def solution_30b():
    out = []
    for kind, src in SOLUTION:
        for a, b in _R30:
            src = src.replace(a, b)
        out.append((kind, src))
    return out


def main():
    for name, cells in [("prepare_wheels", PREPARE_WHEELS), ("prepare_weights", PREPARE_WEIGHTS),
                        ("day1_t4_matrix", DAY1), ("full_run", FULL_RUN), ("solution", SOLUTION), ("solution_30b", solution_30b())]:
        p = ROOT / "notebooks" / f"{name}.ipynb"
        p.write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
