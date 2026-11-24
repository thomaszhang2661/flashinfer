"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Experimental SM90 NVFP4 paged decode (flashinfer/experimental/sm90_nvfp4_decode).

- layout: the page-local position tables are permutations, and the reference packer inverts the unpacker (CPU,
  no kernels);
- append: codes and E4M3 scale bytes are bit-identical to the stable
  ``nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`` (NHD, 64-token pages) after undoing the layout, for
  bulk (prefill-like) and token-by-token (decode-like) writes, fp16 and bf16, int32 and int64 slots, padding slots;
  split calls equal one call; append then decode;
- decode: caches written by the reference packer (``layout.quantize`` + ``layout.pack_pages``), against an FP32
  reference over the dequantized cache, with ragged lengths, shuffled pages, poisoned (0xFF = NaN-scale) bytes past
  every sequence end, G = 4 and 8, several split counts; LSE in base 2;
- CUDA Graph capture and replay with a caller-owned workspace;
- rejected inputs (unsupported head ratio, head dim, dtypes, cache shape, global scales).
"""

import math

import pytest
import torch

from flashinfer.experimental.sm90_nvfp4_decode import layout

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires an SM90 (sm_90a) GPU",
)

PAGE = layout.PAGE_SIZE
D = layout.HEAD_DIM


# ---------------------------------------------------------------------------------------------------------------
# helpers


def _pool(num_pages, num_kv_heads, device, fill=0xFF):
    return torch.full(
        (num_pages, num_kv_heads, layout.PAGE_BYTES),
        fill,
        dtype=torch.uint8,
        device=device,
    )


def _ragged(lens, num_pages_extra=5, seed=0, device="cuda"):
    """Shuffled page assignment: block_tables [B, max_pages] int32, slot_mapping of every token (request-major)."""
    g = torch.Generator().manual_seed(seed)
    npg = [(L + PAGE - 1) // PAGE for L in lens]
    total = sum(npg)
    num_pages = total + num_pages_extra
    perm = torch.randperm(num_pages, generator=g)[:total]
    bt = torch.zeros(len(lens), max(npg), dtype=torch.int32)
    slots, k = [], 0
    for b, (n, L) in enumerate(zip(npg, lens, strict=False)):
        ids = perm[k : k + n]
        k += n
        bt[b, :n] = ids.to(torch.int32)
        pos = torch.arange(L)
        slots.append(ids[pos // PAGE] * PAGE + pos % PAGE)
    return num_pages, bt.to(device), torch.cat(slots).to(device)


def _global_scale(x):
    """A global decode scale as a runtime would calibrate it: amax / (448 * 6)."""
    return float(x.abs().amax().float().item()) / (448.0 * 6.0)


def _nhd_codes(packed):
    """Stable NHD packed cache [..., 64] uint8 (low nibble = even dim) -> codes [..., 128] uint8."""
    lo, hi = packed & 0xF, packed >> 4
    return torch.stack([lo, hi], -1).reshape(*packed.shape[:-1], D)


def _write_cache(num_pages, num_kv_heads, slots, key, value, k_scale, v_scale):
    """Reference write path (no kernels): ``layout.quantize`` per token, placed by slot, ``layout.pack_pages``.
    Slots never written get codes 15 and scale bytes 0xFF, the bytes of a 0xFF-filled pool (NaN scales)."""
    dev = key.device
    kc = torch.full(
        (num_pages, num_kv_heads, PAGE, D), 15, dtype=torch.uint8, device=dev
    )
    vc = kc.clone()
    ks = torch.full(
        (num_pages, num_kv_heads, PAGE, D // 16), 0xFF, dtype=torch.uint8, device=dev
    )
    vs = ks.clone()
    p, o = slots.long() // PAGE, slots.long() % PAGE
    kc[p, :, o], ks[p, :, o] = layout.quantize(key, k_scale)
    vc[p, :, o], vs[p, :, o] = layout.quantize(value, v_scale)
    return layout.pack_pages(kc, ks, vc, vs)


def _reference(q, kv_cache, block_tables, seq_lens, k_scale, v_scale, sm_scale):
    """FP32 attention over the dequantized cache, q rounded to fp16 as the kernel uses it.
    Returns out [B, HQ, 128] fp32 and lse [B, HQ] (base 2)."""
    kc, ks, vc, vs = layout.unpack_pages(kv_cache)
    K = layout.dequantize(kc, ks, k_scale)  # [P, H, 64, 128]
    V = layout.dequantize(vc, vs, v_scale)
    B, HQ, _ = q.shape
    H = kv_cache.shape[1]
    G = HQ // H
    outs, lses = [], []
    for b in range(B):
        L = int(seq_lens[b])
        pages = block_tables[b, : (L + PAGE - 1) // PAGE].long()
        k = K[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :L]
        v = V[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :L]
        qb = q[b].half().float().view(H, G, D)
        s = torch.einsum("hgd,hsd->hgs", qb, k) * sm_scale
        outs.append(
            torch.einsum("hgs,hsd->hgd", torch.softmax(s, -1), v).reshape(HQ, D)
        )
        lses.append((torch.logsumexp(s, -1) / math.log(2.0)).reshape(HQ))
    return torch.stack(outs), torch.stack(lses)


# ---------------------------------------------------------------------------------------------------------------
# layout (CPU)


def test_page_tables_are_permutations():
    tab = layout.page_tables("cpu").long()
    assert tab.numel() == layout.TABLE_SIZE
    kword, kbits, vword, vbits, kspos, vspos = layout._split_tables(tab)
    # K: the 128 dims x 4 bits of one token cover the 16 words x 32 bits of its row exactly once
    kpos = torch.stack(
        [kword * 32 + ((kbits >> (5 * i)) & 31) for i in range(4)], -1
    ).flatten()
    assert torch.equal(kpos.sort().values, torch.arange(16 * 32))
    # V: the 64 tokens x 128 dims x 4 bits of a page cover its 1024 words x 32 bits exactly once
    vpos = torch.stack(
        [vword * 32 + ((vbits >> (5 * i)) & 31) for i in range(4)], -1
    ).flatten()
    assert torch.equal(vpos.sort().values, torch.arange(1024 * 32))
    for pos in (kspos, vspos):
        assert torch.equal(pos.sort().values, torch.arange(PAGE * 8))


def test_pack_pages_inverts_unpack_pages():
    g = torch.Generator().manual_seed(4)
    P, H = 3, 2
    kc, vc = (
        torch.randint(0, 16, (P, H, PAGE, D), generator=g, dtype=torch.uint8)
        for _ in range(2)
    )
    ks, vs = (
        torch.randint(0, 256, (P, H, PAGE, D // 16), generator=g, dtype=torch.uint8)
        for _ in range(2)
    )
    pages = layout.pack_pages(kc, ks, vc, vs)
    for got, want in zip(layout.unpack_pages(pages), (kc, ks, vc, vs), strict=False):
        assert torch.equal(got, want)
    # all-15 codes and 0xFF scales are exactly the bytes of an unwritten 0xFF pool
    full = torch.full_like(kc, 15), torch.full_like(ks, 0xFF)
    assert torch.equal(
        layout.pack_pages(full[0], full[1], full[0], full[1]), _pool(P, H, "cpu")
    )


def test_quantize_matches_the_nvfp4_rule():
    # global scale 1 and group amax 6 give sf = e4m3(6 / 6) = 1, so the codes round x itself; ties go to even codes
    x = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            0.26,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            5.1,
            6.0,
            -6.0,
            -0.5,
            0.74,
            1.0,
        ]
    )
    x = torch.cat([x, torch.zeros(D - 16)]).view(1, D)
    codes, sf = layout.quantize(x, 1.0)
    assert (
        sf[0, 0].item()
        == torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
    )
    vals = layout.dequantize(codes, sf, 1.0)[0, :16]
    want = torch.tensor([0, -0.0, 0, 0.5, 1, 1, 2, 2, 4, 4, 6, 6, -6, -0.5, 0.5, 1])
    assert torch.equal(vals, want), vals
    assert torch.signbit(vals[1]) and codes[0, 1].item() == 8  # signed zero kept
    # all-zero group: sf = 0, codes 0
    assert int(sf[0, 1]) == 0 and codes[0, 16:].eq(0).all()


# ---------------------------------------------------------------------------------------------------------------
# append


@requires_sm90
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["bulk", "token_by_token"])
def test_append_bit_exact_vs_stable_nvfp4_append(dtype, slot_dtype, mode):
    from flashinfer.page import (
        nvfp4_quantize_append_paged_kv_cache_with_slot_mapping,
        sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping,
    )

    torch.manual_seed(0)
    dev = "cuda"
    H = 8
    lens = [1, 63, 64, 65, 200, 777]
    num_pages, bt, slots = _ragged(lens, device=dev)
    N = slots.numel()
    key = (torch.randn(N, H, D, device=dev) * 3).to(dtype)
    value = torch.randn(N, H, D, device=dev).to(dtype)
    key[::17] = 0  # all-zero blocks (sf = 0)
    key[1::29, :, :16] *= 1e-3  # small blocks (E4M3 subnormal scales)
    k_scale, v_scale = _global_scale(key), _global_scale(value)
    slots = slots.to(slot_dtype)
    # padding rows (negative slots) are ignored
    padded = torch.cat([slots, torch.full((3,), -1, dtype=slot_dtype, device=dev)])
    key_p = torch.cat([key, key[:3]])
    value_p = torch.cat([value, value[:3]])

    ours = _pool(num_pages, H, dev, fill=0)
    if mode == "bulk":
        sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            key_p, value_p, padded, ours, k_scale, v_scale
        )
    else:  # one row per call: the V words are shared with neighbours, written with atomics
        for i in range(N):
            sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
                key[i : i + 1],
                value[i : i + 1],
                slots[i : i + 1],
                ours,
                k_scale,
                v_scale,
            )

    k_nhd = torch.zeros(num_pages, PAGE, H, D // 2, dtype=torch.uint8, device=dev)
    v_nhd = torch.zeros_like(k_nhd)
    ks_nhd = torch.zeros(
        num_pages, PAGE, H, D // 16, dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    vs_nhd = torch.zeros_like(ks_nhd)
    nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        key_p,
        value_p,
        padded,
        (k_nhd, v_nhd),
        (ks_nhd, vs_nhd),
        k_scale,
        v_scale,
        kv_layout="NHD",
    )

    kc, ks, vc, vs = layout.unpack_pages(ours)  # [P, H, 64, .]
    s = slots.long()
    p, o = s // PAGE, s % PAGE
    assert torch.equal(kc[p, :, o], _nhd_codes(k_nhd[p, o]))
    assert torch.equal(vc[p, :, o], _nhd_codes(v_nhd[p, o]))
    assert torch.equal(ks[p, :, o], ks_nhd[p, o].view(torch.uint8))
    assert torch.equal(vs[p, :, o], vs_nhd[p, o].view(torch.uint8))


@requires_sm90
def test_append_split_calls_match_one_call():
    """Writing a page's tokens in two interleaved calls gives the same bytes as one call."""
    from flashinfer.page import (
        sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping as append,
    )

    torch.manual_seed(1)
    dev, H = "cuda", 4
    key = torch.randn(PAGE * 2, H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    slots = torch.arange(PAGE * 2, device=dev, dtype=torch.int64)
    one = _pool(2, H, dev, fill=0)
    append(key, value, slots, one, 0.01, 0.01)
    two = _pool(2, H, dev, fill=0)
    even, odd = slots[0::2], slots[1::2]
    append(key[0::2], value[0::2], even, two, 0.01, 0.01)
    append(key[1::2], value[1::2], odd, two, 0.01, 0.01)
    assert torch.equal(one, two)


@requires_sm90
@pytest.mark.parametrize("G", [4, 8])
def test_append_then_decode(G):
    """The write path of a server: the append kernel fills the cache, the decode reads it."""
    from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache
    from flashinfer.page import (
        sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping,
    )

    torch.manual_seed(5)
    dev, H = "cuda", 2
    lens = [64, 65, 1000]
    num_pages, bt, slots = _ragged(lens, device=dev)
    key = torch.randn(slots.numel(), H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    k_scale, v_scale = _global_scale(key), _global_scale(value)
    cache = _pool(num_pages, H, dev, fill=0xFF)
    sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        key, value, slots, cache, k_scale, v_scale
    )
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(len(lens), H * G, D, device=dev, dtype=torch.bfloat16)
    out = sm90_nvfp4_batch_decode_with_kv_cache(
        q, cache, None, bt, seq_lens, k_scale, v_scale
    )
    ref, _ = _reference(q, cache, bt, seq_lens, k_scale, v_scale, 1.0 / math.sqrt(D))
    assert ((out.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


# ---------------------------------------------------------------------------------------------------------------
# decode


@requires_sm90
@pytest.mark.parametrize("G", [4, 8])
@pytest.mark.parametrize(
    "lens",
    [[1], [17], [300], [64, 65, 1000], [4096, 1, 257, 63], [16384]],
)
@pytest.mark.parametrize("num_splits", [None, 1, 3])
def test_decode_vs_reference(G, lens, num_splits):
    from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache

    torch.manual_seed(2)
    dev, H = "cuda", 2
    B = len(lens)
    num_pages, bt, slots = _ragged(lens, device=dev)
    N = slots.numel()
    key = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    k_scale, v_scale = _global_scale(key), _global_scale(value)
    # bytes past each sequence end stay 0xFF (NaN scales)
    cache = _write_cache(num_pages, H, slots, key, value, k_scale, v_scale)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(B, H * G, D, device=dev, dtype=torch.bfloat16)
    sm_scale = 1.0 / math.sqrt(D)

    out, lse = sm90_nvfp4_batch_decode_with_kv_cache(
        q,
        cache,
        None,
        bt,
        seq_lens,
        k_scale,
        v_scale,
        num_splits=num_splits,
        return_lse=True,
    )
    ref, ref_lse = _reference(q, cache, bt, seq_lens, k_scale, v_scale, sm_scale)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    for b in range(B):
        err = ((out[b].float() - ref[b]).abs().max() / ref[b].abs().max()).item()
        assert err < 1e-2, f"request {b} (len {lens[b]}): max err {err:.3e}"
    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=1e-3)


@requires_sm90
def test_decode_cuda_graph_replay():
    from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache
    from flashinfer.experimental.sm90_nvfp4_decode.backend import workspace_size

    torch.manual_seed(3)
    dev, H, G = "cuda", 8, 4
    lens = [500, 2000, 64, 1]
    num_pages, bt, slots = _ragged(lens, device=dev)
    key = torch.randn(slots.numel(), H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    cache = _write_cache(num_pages, H, slots, key, value, 0.003, 0.003)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(len(lens), H * G, D, device=dev, dtype=torch.bfloat16)
    splits = 4
    ws = torch.empty(
        workspace_size(len(lens), H, G, splits), dtype=torch.uint8, device=dev
    )
    out = torch.empty_like(q)

    def run():
        sm90_nvfp4_batch_decode_with_kv_cache(
            q, cache, ws, bt, seq_lens, 0.003, 0.003, num_splits=splits, out=out
        )

    run()  # JIT build and warm-up outside capture
    expected = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    # new lengths, same graph
    seq_lens.copy_(torch.tensor([1, 1000, 64, 1], dtype=torch.int32))
    graph.replay()
    ref, _ = _reference(q, cache, bt, seq_lens, 0.003, 0.003, 1.0 / math.sqrt(D))
    assert ((out.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


# ---------------------------------------------------------------------------------------------------------------
# rejected inputs


@requires_sm90
@pytest.mark.parametrize(
    "case",
    [
        "group_2",
        "group_16",
        "fp16_query",
        "head_dim_64",
        "cache_bytes",
        "block_table_int64",
    ],
)
def test_decode_rejects_unsupported(case):
    from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache

    dev, H = "cuda", 2
    G = {"group_2": 2, "group_16": 16}.get(case, 4)
    d = 64 if case == "head_dim_64" else D
    q = torch.randn(
        1,
        H * G,
        d,
        device=dev,
        dtype=torch.float16 if case == "fp16_query" else torch.bfloat16,
    )
    cache = _pool(1, H, dev)
    if case == "cache_bytes":
        cache = cache[..., :8704].contiguous()
    bt = torch.zeros(
        1,
        1,
        dtype=torch.int64 if case == "block_table_int64" else torch.int32,
        device=dev,
    )
    seq_lens = torch.ones(1, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError):
        sm90_nvfp4_batch_decode_with_kv_cache(q, cache, None, bt, seq_lens, 1.0, 1.0)


@requires_sm90
@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_decode_rejects_bad_global_scale(bad_scale):
    from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache

    dev, H = "cuda", 2
    q = torch.randn(1, H * 4, D, device=dev, dtype=torch.bfloat16)
    bt = torch.zeros(1, 1, dtype=torch.int32, device=dev)
    seq_lens = torch.ones(1, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError):
        sm90_nvfp4_batch_decode_with_kv_cache(
            q, _pool(1, H, dev), None, bt, seq_lens, bad_scale, 1.0
        )


@requires_sm90
@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_append_rejects_bad_global_scale(bad_scale):
    from flashinfer.page import (
        sm90_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping as append,
    )

    dev, H = "cuda", 2
    key = torch.randn(1, H, D, device=dev, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int64, device=dev)
    with pytest.raises(ValueError):
        append(key, key, slots, _pool(1, H, dev), bad_scale, 1.0)
