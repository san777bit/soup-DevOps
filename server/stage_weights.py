"""Copy a model folder from a slow mount (Kaggle Datasets are GCS FUSE) to local disk, fast.

vLLM memory-maps safetensors and reads them in small random pieces; on the FUSE mount an 8.9 GB checkpoint then
loads for 10+ minutes. Big sequential reads in several threads at once copy the same file in about a minute.
Usage: python stage_weights.py SRC DST [threads]. Writes DST/.staged when complete (a rerun then does nothing).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

CHUNK = 64 << 20


def copy_range(src: str, dst: str, off: int, n: int) -> None:
    with open(src, "rb", buffering=0) as fi, open(dst, "r+b", buffering=0) as fo:
        fi.seek(off)
        fo.seek(off)
        end = off + n
        while off < end:
            buf = fi.read(min(CHUNK, end - off))
            if not buf:
                raise IOError(f"short read in {src} at {off}")
            fo.write(buf)
            off += len(buf)


def stage(src: str, dst: str, threads: int = 8) -> None:
    if os.path.exists(os.path.join(dst, ".staged")):
        return
    t0, total, jobs = time.time(), 0, []
    with ThreadPoolExecutor(threads) as ex:
        for root, _, files in os.walk(src):
            out_dir = os.path.join(dst, os.path.relpath(root, src))
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                s, d = os.path.join(root, f), os.path.join(out_dir, f)
                size = os.path.getsize(s)
                total += size
                with open(d, "wb") as fo:
                    fo.truncate(size)
                for off in range(0, size, CHUNK):
                    jobs.append(ex.submit(copy_range, s, d, off, min(CHUNK, size - off)))
        for j in jobs:
            j.result()
    open(os.path.join(dst, ".staged"), "w").close()
    dt = time.time() - t0
    print(f"staged {src} -> {dst}: {total / 2**30:.2f} GiB in {dt:.0f}s ({total / 2**20 / max(dt, 1e-3):.0f} MiB/s)")


if __name__ == "__main__":
    stage(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
