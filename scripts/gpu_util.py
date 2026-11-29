"""Average GPU utilisation per load scenario (the contest requires >= 50% on each card in S1, S2, S4).

Inputs:
  --smi  CSV from: nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1
  --log  loadgen stdout with a unix timestamp prepended to every line ("<ts> <line>"); scenario windows are
         taken from the "== S1: window 240 s" lines.

python scripts/gpu_util.py --smi gpu.csv --log loadgen.log [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime

REQUIRED = {"S1": 50.0, "S2": 50.0, "S4": 50.0}  # S3: the second card may idle


def read_smi(path: str) -> list[tuple[float, int, float]]:
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue  # header or garbage
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((ts, int(parts[1]), float(parts[2])))
        except ValueError:
            continue
    return rows


def read_windows(path: str) -> dict[str, tuple[float, float]]:
    win = {}
    pat = re.compile(r"^(\d+(?:\.\d+)?)\s+== (S\d): window (\d+(?:\.\d+)?) s")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = pat.match(line.strip())
        if m:
            t0 = float(m.group(1))
            win[m.group(2)] = (t0, t0 + float(m.group(3)))
    return win


def summarize(smi, windows) -> dict:
    out = {}
    for sc, (a, b) in windows.items():
        per: dict[int, list[float]] = {}
        for ts, idx, u in smi:
            if a <= ts <= b:
                per.setdefault(idx, []).append(u)
        avg = {i: round(sum(v) / len(v), 1) for i, v in sorted(per.items())}
        need = REQUIRED.get(sc)
        out[sc] = {"avg_util": avg, "samples": sum(len(v) for v in per.values()),
                   "required": need, "pass": None if need is None or not avg else all(x >= need for x in avg.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smi", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = summarize(read_smi(a.smi), read_windows(a.log))
    for sc, r in res.items():
        flag = "" if r["pass"] is None else ("ok" if r["pass"] else "FAIL (<50% on a card)")
        print(f"{sc}: " + ", ".join(f"GPU{i} {u:.0f}%" for i, u in r["avg_util"].items()) + f"  {flag}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
