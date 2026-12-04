"""Micro-benchmark of vLLM's Triton unified attention on one T4 at Qwen3-8B TP2 shapes (16 query heads, 4 KV heads,
head 128, fp16, paged KV with 16-token blocks). Needs scripts/patch_triton_prefill_tile.py applied; launch configs
are set through the module globals the patch adds (same as SOUP_PREFILL_ATTN / SOUP_VERIFY_ATTN at serve time).
Checks every config's output against the default launch (max abs diff).

  python scripts/attn_bench.py prefill "16,32,0,0" "32,32,0,0" ...
  python scripts/attn_bench.py verify "16,0,0,0" "32,0,0,1" ...
"""
from __future__ import annotations

import sys

import torch

import vllm.v1.attention.ops.triton_unified_attention as tua

HQ, HKV, D, BS = 16, 4, 128, 16
dev = "cuda"


def make_case(q_lens: list[int], ctx_lens: list[int]):
    g = torch.Generator(device=dev).manual_seed(0)
    nblk_per = [(c + BS - 1) // BS for c in ctx_lens]
    nblocks = sum(nblk_per) + 8
    k = torch.randn(nblocks, BS, HKV, D, device=dev, dtype=torch.float16, generator=g)
    v = torch.randn(nblocks, BS, HKV, D, device=dev, dtype=torch.float16, generator=g)
    perm = torch.randperm(nblocks, device=dev, generator=g)
    maxb = max(nblk_per)
    bt = torch.zeros(len(ctx_lens), maxb, dtype=torch.int32, device=dev)
    o = 0
    for i, n in enumerate(nblk_per):
        bt[i, :n] = perm[o:o + n]
        o += n
    T = sum(q_lens)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.float16, generator=g)
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    seqused = torch.tensor(ctx_lens, dtype=torch.int32, device=dev)
    seg = 16
    segm_out = torch.empty(T, HQ, seg, 128, dtype=torch.float32, device=dev)
    segm_max = torch.empty(T, HQ, seg, dtype=torch.float32, device=dev)
    segm_exp = torch.empty(T, HQ, seg, dtype=torch.float32, device=dev)
    return dict(q=q, k=k, v=v, cu_seqlens_q=cu, max_seqlen_q=max(q_lens), seqused_k=seqused,
                max_seqlen_k=max(ctx_lens), softmax_scale=D ** -0.5, causal=True, window_size=(-1, -1),
                block_table=bt, softcap=0, q_descale=None, k_descale=None, v_descale=None,
                seq_threshold_3D=32, num_par_softmax_segments=seg, softmax_segm_output=segm_out,
                softmax_segm_max=segm_max, softmax_segm_expsum=segm_exp)


def run(case, reps=50, rounds=3) -> tuple[float, torch.Tensor]:
    """Best of `rounds` timings of `reps` back-to-back launches (T4 clocks wander under its 70 W cap)."""
    out = torch.empty_like(case["q"])
    tua.unified_attention(out=out, **case)  # compile
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            tua.unified_attention(out=out, **case)
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best, out.clone()


CASES = {
    "prefill": {"chunk2048@3500": ([2048], [3500]), "chunk2048@2048": ([2048], [2048]),
                "2x1452+decode": ([1452, 596] + [4] * 2, [3500, 3500, 3000, 3000])},
    "verify": {"32x4@1500": ([4] * 32, [1500] * 32), "64x4@800": ([4] * 64, [800] * 64),
               "16x4@1000": ([4] * 16, [1000] * 16), "1x4@800": ([4], [800]), "48x4@1200": ([4] * 48, [1200] * 48),
               "32x4@500": ([4] * 32, [500] * 32)},
}


def main() -> None:
    kind, cfgs = sys.argv[1], sys.argv[2:]
    if kind in ("sdpa", "vsdpa"):  # Triton vs SDPA prefill (SOUP_PREFILL_SDPA=1) / uniform verify (SOUP_VERIFY_SDPA=1)
        flag = "_SOUP_SDPA" if kind == "sdpa" else "_SOUP_VSDPA"
        cases = ({**CASES["prefill"], "mixed 30x4+2048": ([4] * 30 + [2048], [1500] * 30 + [3500])}
                 if kind == "sdpa" else {**CASES["verify"], "32x1@1500": ([1] * 32, [1500] * 32),
                                         "ragged 32x4@300-2000": ([4] * 32, [300 + 53 * i for i in range(32)])})
        for name, (ql, cl) in cases.items():
            case = make_case(ql, cl)
            setattr(tua, flag, False)
            t0, ref = run(case)
            setattr(tua, flag, True)
            t1, o = run(case)
            setattr(tua, flag, False)
            print(f"sdpa {name}: triton {t0:.3f} ms, sdpa {t1:.3f} ms (x{t0 / t1:.2f}), "
                  f"max diff {(o - ref).abs().max().item():.1e}, mean |ref| {ref.abs().mean().item():.2f}", flush=True)
        return
    for name, (ql, cl) in CASES[kind].items():
        case = make_case(ql, cl)
        tua._SOUP_PREFILL, tua._SOUP_VERIFY = (), ()
        t0, ref = run(case)
        line = [f"{kind} {name}: default {t0:.3f} ms"]
        for c in cfgs:
            t = tuple(int(x) for x in c.split(","))
            if kind == "prefill":
                tua._SOUP_PREFILL = t
            else:
                tua._SOUP_VERIFY = t
            try:
                ms, o = run(case)
                line.append(f"{c}: {ms:.3f} ms (x{t0 / ms:.2f}, diff {(o - ref).abs().max().item():.1e})")
            except Exception as ex:  # noqa: BLE001 - e.g. Triton out of shared memory
                line.append(f"{c}: FAILED {type(ex).__name__}: {str(ex)[:80]}")
            tua._SOUP_PREFILL, tua._SOUP_VERIFY = (), ()
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()
