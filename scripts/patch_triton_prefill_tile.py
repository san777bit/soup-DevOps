"""Patch vLLM 0.34 TRITON_ATTN unified attention: larger query tile for prefill on Turing (H32).

On CUDA the kernel always uses BLOCK_M = 16 rows (Qwen3-8B: 4 query heads per KV head -> BLOCK_Q = 4 query tokens)
and a 32-token KV tile. For a 3.5k-token prefill every program then re-reads the whole KV prefix for only 4 query
positions. With SOUP_PREFILL_ATTN="BLOCK_M,TILE,WARPS,STAGES" (e.g. "32,32,0,0"; 0 = Triton default) batches whose longest query is
above 64 tokens (real prefill chunks; decode/verify steps have 1-4 query tokens and keep the default launch) use
the given tile. Exact attention either way: only the tiling (summation order inside the online softmax) changes,
like any batch-shape change. Unset or empty env -> unchanged behaviour.

SOUP_VERIFY_ATTN="TILE,WARPS,STAGES[,FORCE_2D]" does the same for decode/verify steps (<= 64 query tokens per
request; EAGLE3 verify has 4): KV tile, warps and stages of the 2D or split-KV (3D) launch, optionally forcing 2D.

  python scripts/patch_triton_prefill_tile.py [file]       (idempotent; default: the installed vLLM module)
"""
import importlib.util
import pathlib
import sys

if len(sys.argv) > 1:  # explicit file (test on a copy)
    path = pathlib.Path(sys.argv[1])
else:
    path = pathlib.Path(importlib.util.find_spec("vllm.v1.attention.ops.triton_unified_attention").origin)
src = path.read_text()
MARK = "# soup: prefill tile override"
head_old = "def unified_attention(\n"
head_new = (
    f"{MARK} (scripts/patch_triton_prefill_tile.py)\n"
    "import os as _soup_os\n"
    "_SOUP_PREFILL = tuple(int(x) for x in _soup_os.environ.get('SOUP_PREFILL_ATTN', '').split(',') if x.strip())\n"
    "\n\n"
    "def unified_attention(\n"
)
body_old = "    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs\n\n    sliding_window_val"
body_new = (
    "    _soup_prefill = bool(_SOUP_PREFILL) and max_seqlen_q > 64 and _SOUP_PREFILL[0] % num_queries_per_kv == 0\n"
    "    if _soup_prefill:\n"
    "        BLOCK_M = _SOUP_PREFILL[0]\n"
    "        BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
    "        launch_num_warps, launch_num_stages = _SOUP_PREFILL[2] or None, _SOUP_PREFILL[3] or None\n"
    "    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs\n\n    sliding_window_val"
)
tile_old = "    # USE_TD requires BLOCK_SIZE % TILE_SIZE == 0"
tile_new = (
    "    if _soup_prefill:\n"
    "        TILE_SIZE_PREFILL = _SOUP_PREFILL[1]\n\n"
    "    # USE_TD requires BLOCK_SIZE % TILE_SIZE == 0"
)
MARK2 = "# soup: verify tile override"
verify_old = "    # The kernel signature is the same for 2D and 3D"
verify_new = (
    f"    {MARK2}: SOUP_VERIFY_ATTN=TILE,WARPS,STAGES,MODE for steps with <= 64 query tokens per request;\n"
    "    # MODE 1 = force the 2D launch, -1 = override only batches that take the 2D launch anyway, 0 = both\n"
    "    _soup_v = _SOUP_VERIFY\n"
    "    if _soup_v and max_seqlen_q <= 64 and not (len(_soup_v) > 3 and _soup_v[3] < 0 and use_3d):\n"
    "        if len(_soup_v) > 3 and _soup_v[3] > 0:\n"
    "            use_3d = False\n"
    "        if use_3d:\n"
    "            TILE_SIZE_DECODE = _soup_v[0]\n"
    "        else:\n"
    "            TILE_SIZE_PREFILL = _soup_v[0]\n"
    "        launch_num_warps, launch_num_stages = _soup_v[1] or None, _soup_v[2] or None\n"
    "\n"
    "    # The kernel signature is the same for 2D and 3D"
)
if MARK not in src:
    for old in (head_old, body_old, tile_old):
        if src.count(old) != 1:
            sys.exit(f"pattern found {src.count(old)} times (need 1) in {path}: {old[:60]!r}")
    src = src.replace(head_old, head_new, 1).replace(body_old, body_new, 1).replace(tile_old, tile_new, 1)
if MARK2 not in src:
    if src.count(verify_old) != 1:
        sys.exit(f"pattern found {src.count(verify_old)} times (need 1) in {path}: {verify_old!r}")
    verify_head = (
        "import os as _soup_os2\n"
        "_SOUP_VERIFY = tuple(int(x) for x in _soup_os2.environ.get('SOUP_VERIFY_ATTN', '').split(',') if x.strip())\n"
        "\n\n"
    )
    src = src.replace(verify_old, verify_new, 1).replace(head_old, verify_head + head_old, 1)
MARK3 = "# soup: prefill attention through SDPA"
SDPA_BLOCK = '''

# soup: prefill attention through SDPA (scripts/patch_triton_prefill_tile.py, H33)
# With SOUP_PREFILL_SDPA=1, requests whose chunk in this step has more than 64 query tokens (prefill) are computed by
# torch scaled_dot_product_attention (memory-efficient CUTLASS kernel, runs on Turing tensor cores) over their
# paged KV gathered to a contiguous tensor, with the same bottom-right causal mask; all other requests of the step
# (decode / EAGLE3 verify, <= 64 tokens) still go through the Triton kernel. Exact attention in both paths.
import os as _soup_os3

import torch.nn.functional as _soup_F
from torch.nn.attention import SDPBackend as _SoupBE
from torch.nn.attention import sdpa_kernel as _soup_sdpa_kernel

_SOUP_SDPA = _soup_os3.environ.get("SOUP_PREFILL_SDPA", "") == "1"
_SOUP_SDPA_MIN_Q = int(_soup_os3.environ.get("SOUP_PREFILL_SDPA_MIN_Q", "64"))
_soup_orig_unified_attention = unified_attention


def _soup_sdpa_ok(kw) -> bool:
    return (
        kw["max_seqlen_q"] > _SOUP_SDPA_MIN_Q
        and kw.get("causal") is True
        and kw["window_size"][0] < 0
        and not kw.get("softcap")
        and kw.get("alibi_slopes") is None
        and kw.get("sinks") is None
        and kw.get("qq_bias") is None
        and kw.get("output_scale") is None
        and kw.get("mm_prefix_range") is None
        and kw.get("rswa_prefix_lens") is None
        and kw.get("chunk_lookback", -1) < 0
        and kw.get("kv_quant_mode", KVQuantMode.NONE) == KVQuantMode.NONE
        and kw["k"].dtype == kw["q"].dtype
    )


_SOUP_VSDPA = _soup_os3.environ.get("SOUP_VERIFY_SDPA", "") == "1"
_SOUP_VSDPA_MIN_SEQS = int(_soup_os3.environ.get("SOUP_VERIFY_SDPA_MIN_SEQS", "8"))


def _soup_uniform_sdpa(kw) -> bool:
    """H34: a step where every request has the same small number of query tokens (decode, EAGLE3 verify, drafter
    steps) as ONE batched SDPA call: paged KV gathered to [B, L, Hkv, D] (L = max context, no host sync), the
    Hq/Hkv query heads of each KV head folded into the query length (no KV repeat), mask = causal + context
    length of each request. Needs eager attention (cudagraph_mode PIECEWISE): L changes every step."""
    q, k = kw["q"], kw["k"]
    n = kw["cu_seqlens_q"].shape[0] - 1
    mq = kw["max_seqlen_q"]
    if n < _SOUP_VSDPA_MIN_SEQS or mq > 16 or q.shape[0] != n * mq or torch.cuda.is_current_stream_capturing():
        return False
    bs, hkv, hd = k.shape[1], k.shape[2], k.shape[3]
    hq = q.shape[1]
    rep = hq // hkv
    nb = (kw["max_seqlen_k"] + bs - 1) // bs
    blk = kw["block_table"][:n, :nb].long()
    kk = kw["k"][blk].view(n, nb * bs, hkv, hd).transpose(1, 2)
    vv = kw["v"][blk].view(n, nb * bs, hkv, hd).transpose(1, 2)
    used = kw["seqused_k"][:n].long()
    pos = used[:, None] - mq + torch.arange(mq, device=q.device)[None, :]                    # [n, mq]
    mask = torch.arange(nb * bs, device=q.device)[None, None, :] <= pos[:, :, None]          # [n, mq, L]
    mask = mask[:, None, :, None, :].expand(n, 1, mq, rep, nb * bs).reshape(n, 1, mq * rep, nb * bs)
    qq = q.view(n, mq, hkv, rep, hd).permute(0, 2, 1, 3, 4).reshape(n, hkv, mq * rep, hd)
    with _soup_sdpa_kernel([_SoupBE.EFFICIENT_ATTENTION, _SoupBE.MATH]):
        o = _soup_F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=kw["softmax_scale"])
    kw["out"][: n * mq] = o.view(n, hkv, mq, rep, hd).permute(0, 2, 1, 3, 4).reshape(n * mq, hq, hd)
    return True


def unified_attention(*args, **kw):
    if not args and _SOUP_VSDPA and kw["max_seqlen_q"] <= 16 and _soup_sdpa_ok({**kw, "max_seqlen_q": 10**9}) \
            and _soup_uniform_sdpa(kw):
        return None
    if args or not _SOUP_SDPA or not _soup_sdpa_ok(kw):
        return _soup_orig_unified_attention(*args, **kw)
    q, k, v, out = kw["q"], kw["k"], kw["v"], kw["out"]
    cu = kw["cu_seqlens_q"].tolist()
    n = len(cu) - 1
    used = kw["seqused_k"][:n].tolist()
    bt = kw["block_table"]
    bs, hkv, hd = k.shape[1], k.shape[2], k.shape[3]
    rep = q.shape[1] // hkv
    long_i = [i for i in range(n) if cu[i + 1] - cu[i] > _SOUP_SDPA_MIN_Q]
    short_i = [i for i in range(n) if 0 < cu[i + 1] - cu[i] <= _SOUP_SDPA_MIN_Q]
    with _soup_sdpa_kernel([_SoupBE.EFFICIENT_ATTENTION, _SoupBE.MATH]):
        for i in long_i:
            s, e, cl = cu[i], cu[i + 1], used[i]
            ql = e - s
            blk = bt[i, : (cl + bs - 1) // bs].long()
            kk = k[blk].reshape(-1, hkv, hd)[:cl]
            vv = v[blk].reshape(-1, hkv, hd)[:cl]
            if rep > 1:
                kk = kk.repeat_interleave(rep, dim=1)
                vv = vv.repeat_interleave(rep, dim=1)
            pos_q = torch.arange(cl - ql, cl, device=q.device)
            mask = torch.arange(cl, device=q.device)[None, :] <= pos_q[:, None]
            o = _soup_F.scaled_dot_product_attention(
                q[s:e].transpose(0, 1).unsqueeze(0), kk.transpose(0, 1).unsqueeze(0),
                vv.transpose(0, 1).unsqueeze(0), attn_mask=mask, scale=kw["softmax_scale"])
            out[s:e] = o[0].transpose(0, 1)
    if short_i:
        idx = torch.cat([torch.arange(cu[i], cu[i + 1]) for i in short_i]).to(q.device)
        lens = [cu[i + 1] - cu[i] for i in short_i]
        sub_cu = [0]
        for x in lens:
            sub_cu.append(sub_cu[-1] + x)
        sel = torch.tensor(short_i, device=q.device)
        kw2 = dict(kw)
        kw2.update(
            q=q[idx], out=torch.empty((len(idx),) + tuple(out.shape[1:]), dtype=out.dtype, device=out.device),
            cu_seqlens_q=torch.tensor(sub_cu, dtype=kw["cu_seqlens_q"].dtype, device=q.device),
            max_seqlen_q=max(lens), seqused_k=kw["seqused_k"][sel], block_table=bt[sel],
            max_seqlen_k=max(used[i] for i in short_i))
        _soup_orig_unified_attention(**kw2)
        out[idx] = kw2["out"]
'''
if MARK3 not in src:
    src = src.rstrip("\n") + "\n" + SDPA_BLOCK
path.write_text(src)
print(f"patched (prefill/verify tile overrides + prefill SDPA): {path}")
