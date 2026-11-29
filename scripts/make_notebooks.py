"""Generate the Kaggle notebooks in notebooks/ from plain cell lists (keeps .ipynb diffs reviewable here).

python scripts/make_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/OWNER/soup-devops-inference.git"  # set after the repo is created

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

MODELS = {  # name: (repo, revision); edit after the day-1 matrix
    "Qwen3-8B-AWQ": ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"),
    "Qwen3-8B-eagle3": ("RedHatAI/Qwen3-8B-speculator.eagle3", "08610ffa01dd9f16731fe8f627b85905b6aa51c4"),
}
for name, (repo, rev) in MODELS.items():
    t = time.time()
    snapshot_download(repo, revision=rev, local_dir=f"/kaggle/working/weights/{name}",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.py"])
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


def main():
    for name, cells in [("prepare_wheels", PREPARE_WHEELS), ("prepare_weights", PREPARE_WEIGHTS),
                        ("day1_t4_matrix", DAY1)]:
        p = ROOT / "notebooks" / f"{name}.ipynb"
        p.write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
