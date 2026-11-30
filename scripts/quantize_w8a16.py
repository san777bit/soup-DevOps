"""Own GPTQ quantisation of Qwen3-8B to W8A16: 8-bit int weights, group 128, symmetric, fp16 activations,
lm_head kept in fp16. Same scheme as the community JunHowie/Qwen3-8B-GPTQ-Int8, made reproducible here.

Calibration data: HuggingFaceH4/ultrachat_200k, split train_sft only (a general chat corpus the organisers
explicitly allow; the contest evaluates on ultrachat test_sft, GovReport test, GSM8K test, CRUXEval and TriviaQA
validation, none of which is used). Conversations are rendered with the Qwen3 chat template, thinking off,
as the server sees them.

Tools: llm-compressor 0.15.0 + compressed-tensors 0.20.1 (installed into a separate --target dir so the
serving vLLM keeps its own compressed-tensors):
  pip install --target /tmp/qlib --no-deps llmcompressor==0.15.0 compressed-tensors==0.20.1 auto-round nvidia-ml-py
  PYTHONPATH=/tmp/qlib python scripts/quantize_w8a16.py --model /tmp/models/Qwen3-8B --out /kaggle/working/weights/Qwen3-8B-W8A16
Base model: Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 (the kit baseline revision).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

CALIB_REPO = "HuggingFaceH4/ultrachat_200k"
CALIB_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"
CALIB_SPLIT = "train_sft"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local fp16 Qwen3-8B directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--dampening", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16)

    ds = load_dataset(CALIB_REPO, split=CALIB_SPLIT, revision=CALIB_REV)
    ds = ds.shuffle(seed=a.seed).select(range(a.samples))

    def render(ex):
        text = tok.apply_chat_template(ex["messages"], tokenize=False, enable_thinking=False)
        return tok(text, max_length=a.seq, truncation=True, add_special_tokens=False)

    ds = ds.map(render, remove_columns=ds.column_names)
    print(f"calibration: {len(ds)} samples, {sum(len(x) for x in ds['input_ids'])} tokens", flush=True)

    recipe = GPTQModifier(targets="Linear", scheme="W8A16", ignore=["lm_head"], dampening_frac=a.dampening)
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.seq, num_calibration_samples=a.samples)

    out = Path(a.out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    (out / "SOURCE.json").write_text(json.dumps({
        "base_model": "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
        "method": "GPTQ (llm-compressor 0.15.0 GPTQModifier), scheme W8A16: int8 weights, group 128, symmetric",
        "ignore": ["lm_head"], "dampening_frac": a.dampening,
        "calibration": {"dataset": f"{CALIB_REPO}@{CALIB_REV}", "split": CALIB_SPLIT, "samples": a.samples,
                        "max_seq_len": a.seq, "shuffle_seed": a.seed, "chat_template": "Qwen3, enable_thinking=False"},
        "script": "scripts/quantize_w8a16.py", "minutes": round((time.time() - t0) / 60, 1),
    }, indent=1))
    print(f"saved {out} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
