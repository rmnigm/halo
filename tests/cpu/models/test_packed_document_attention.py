"""Padding-free rows on ``sdpa_flex_sliding``: ``O(T)`` zero-sync ``PackedDocumentMask``, bucketed Q-tiled wide-head
varlen attention (causal and whole-document), zero cross-document leakage, and Gemma 4 packed parity."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Gemma4TextConfig, Gemma4TextModel
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from halo.data.collators.collator_rules import reject_dense_attention_rows
from halo.kernels import wide_head_tiled
from halo.kernels.wide_head_tiled import plan_document_buckets, wide_head_varlen_attention
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    PackedDocumentMask,
    build_packed_document_bounds,
    build_packed_document_mask,
    mask_documents,
    register_flex_sliding_attention,
    row_block_masks,
)
from tests.common.attention_stubs import causal_attention
from tests.common.flex_sliding import flex_sliding_on_cpu

LENGTHS = [5, 9, 3]


def _document_ids(lengths: list[int]) -> torch.Tensor:
    return torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])


def _document_mask(lengths: list[int], *, causal: bool, sliding_window: int | None = None) -> torch.Tensor:
    """``[1, 1, S, S]`` boolean mask keeping each token inside its document, optionally causal and/or windowed."""
    documents = _document_ids(lengths)
    seq = documents.numel()
    pos = torch.arange(seq)
    allowed = documents[:, None] == documents[None, :]
    if causal:
        allowed &= pos[None, :] <= pos[:, None]
        if sliding_window is not None:
            allowed &= (pos[:, None] - pos[None, :]) < sliding_window
    elif sliding_window is not None:
        allowed &= (pos[:, None] - pos[None, :]).abs() < sliding_window
    return allowed[None, None]


def _eager_attention(query, key, value, mask, scaling):
    """``[B, S, H, D]`` eager GQA attention under a boolean ``[B, 1, S, S]`` mask."""
    group = query.shape[1] // key.shape[1]
    k_rep, v_rep = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
    scores = (query @ k_rep.transpose(-1, -2)) * scaling
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return (scores.softmax(dim=-1) @ v_rep).transpose(1, 2)


class _AllocationAndSyncGuard(TorchDispatchMode):
    """Records peak single-tensor element count and raises if any scalar host sync op runs inside the block."""

    def __init__(self, *, max_numel: int, forbid_sync: bool = True) -> None:
        self.max_numel = max_numel
        self.forbid_sync = forbid_sync
        self.peak_numel = 0
        self.sync_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if self.forbid_sync and ("_local_scalar_dense" in name or "aten.nonzero" in name):
            self.sync_ops.append(name)
        out = func(*args, **kwargs)
        tensors = (out,) if isinstance(out, torch.Tensor) else (out if isinstance(out, (tuple, list)) else ())
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                self.peak_numel = max(self.peak_numel, tensor.numel())
                if tensor.numel() > self.max_numel:
                    raise AssertionError(
                        f"Allocated tensor with {tensor.numel()} elements (shape {tuple(tensor.shape)}) > "
                        f"O(T) budget {self.max_numel} in {name}"
                    )
        return out


@pytest.mark.parametrize("causal", [True, False])
def test_mask_documents_reads_packed_documents(causal: bool):
    mask = _document_mask(LENGTHS, causal=causal)
    documents = mask_documents(mask)
    assert documents is not None
    assert documents.cu_seqlens.tolist() == [0, 5, 14, 17]
    assert documents.max_len == 9
    assert documents.causal is causal
    assert mask_documents(mask) is documents  # cached on the mask


def test_mask_documents_offsets_each_batch_row():
    mask = torch.cat([_document_mask([4, 4], causal=True), _document_mask([2, 6], causal=True)])
    documents = mask_documents(mask)
    assert documents is not None
    assert documents.cu_seqlens.tolist() == [0, 4, 8, 10, 16]
    assert documents.max_len == 6


def test_mask_documents_refuses_rows_mixing_kinds():
    mask = torch.cat([_document_mask([4, 4], causal=True), _document_mask([4, 4], causal=False)])
    assert mask_documents(mask) is None


@pytest.mark.parametrize("kind", ["sliding_window", "right_padding", "cross_document_leak"])
def test_mask_documents_refuses_non_document_masks(kind: str):
    seq = 8
    positions = torch.arange(seq)
    if kind == "sliding_window":
        allowed = (positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < 3)
    elif kind == "right_padding":
        allowed = (positions[None] <= positions[:, None]) & (positions[None] < 6)
    else:
        allowed = _document_mask([4, 4], causal=False)[0, 0].clone()
        allowed[5, 2] = True
        allowed[5, :2] = True
        allowed[5, 3] = True
    assert mask_documents(allowed[None, None]) is None


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("sliding_window", [None, 4])
@pytest.mark.parametrize("use_cu_seqlens", [True, False])
def test_packed_document_mask_matches_dense_and_block_mask(
    causal: bool, sliding_window: int | None, use_cu_seqlens: bool
):
    lengths = [5, 9, 3, 1, 7]
    seq = sum(lengths)
    pos_ids = torch.cat([torch.arange(n) for n in lengths])[None]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    doc_start, doc_end = build_packed_document_bounds(
        pos_ids, batch_size=1, seq_len=seq, device=pos_ids.device, cu_seqlens=cu if use_cu_seqlens else None
    )
    packed_mask = build_packed_document_mask(
        doc_start,
        doc_end,
        causal=causal,
        sliding_window=sliding_window,
        cu_seqlens=cu if use_cu_seqlens else None,
        max_len=max(lengths) if use_cu_seqlens else None,
    )
    expected_dense = _document_mask(lengths, causal=causal, sliding_window=sliding_window)
    assert torch.equal(packed_mask.to_dense(), expected_dense)

    docs = mask_documents(packed_mask)
    if sliding_window is None:
        assert docs is not None
        assert docs.cu_seqlens.tolist() == cu.tolist()
        assert docs.max_len == max(lengths)
        assert docs.causal is causal
    else:
        assert docs is None

    # BlockMask built from O(T) PackedDocumentMask matches the dense-scanned BlockMask bitwise.
    (bm_compact,) = row_block_masks(packed_mask)
    (bm_dense,) = row_block_masks(expected_dense.clone())
    assert torch.equal(bm_compact.kv_num_blocks, bm_dense.kv_num_blocks)
    assert torch.equal(bm_compact.kv_indices, bm_dense.kv_indices)
    assert torch.equal(bm_compact.full_kv_num_blocks, bm_dense.full_kv_num_blocks)
    assert torch.equal(bm_compact.full_kv_indices, bm_dense.full_kv_indices)


def test_packed_mask_construction_is_o_t_and_zero_sync():
    """Building PackedDocumentMask, SWA BlockMask, and MaskDocuments from cu_seq_lens_q allocates O(T) only
    (never [T, T]) and triggers zero scalar host syncs."""
    lengths = [512, 1024, 384, 768, 128, 1280]  # T = 4096 -> [T, T] would be 16,777,216 elements
    seq = sum(lengths)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    pos_ids = torch.cat([torch.arange(n) for n in lengths])[None]
    budget = 64 * seq  # generous O(T) ceiling, 64x smaller than T^2

    with _AllocationAndSyncGuard(max_numel=budget, forbid_sync=True) as guard:
        doc_start, doc_end = build_packed_document_bounds(
            pos_ids, batch_size=1, seq_len=seq, device=pos_ids.device, cu_seqlens=cu
        )
        full_mask = build_packed_document_mask(
            doc_start, doc_end, causal=False, sliding_window=None, cu_seqlens=cu, max_len=max(lengths)
        )
        sliding_mask = build_packed_document_mask(
            doc_start, doc_end, causal=True, sliding_window=512, cu_seqlens=cu, max_len=max(lengths)
        )
        bm = row_block_masks(sliding_mask)
        docs = mask_documents(full_mask)

    assert not guard.sync_ops, f"Unexpected host sync ops: {guard.sync_ops}"
    assert guard.peak_numel <= budget
    assert bm is not None and len(bm) == 1
    assert docs is not None and docs.max_len == 1280 and not docs.causal


def test_bidirectional_hook_on_sdpa_flex_sliding_allocates_o_t_and_zero_sync():
    """The bidirectional pre-hook on ``sdpa_flex_sliding`` attaches O(T) ``PackedDocumentMask`` entries with zero
    ``[T, T]`` allocation and zero host syncs."""
    model = _tiny_gemma4(register_flex_sliding_attention())
    apply_bidirectional_attention(model, attention_mode="noncausal_full_attention")
    lengths = [256, 384, 192, 192]  # T = 1024 -> T^2 = 1,048,576
    seq = sum(lengths)
    kwargs = _packed_kwargs(lengths)
    ids = torch.randint(3, 128, (1, seq))
    captured: dict[str, object] = {}

    def capture_mask(module, args, call_kwargs):
        captured["mask"] = call_kwargs.get("attention_mask")
        raise StopIteration

    # Register a second pre-hook after the bidirectional hook to capture the produced mask before model layers run.
    handle = model.register_forward_pre_hook(capture_mask, with_kwargs=True)
    try:
        with _AllocationAndSyncGuard(max_numel=64 * seq, forbid_sync=True) as guard:
            with pytest.raises(StopIteration):
                model(input_ids=ids, use_cache=False, **kwargs)
    finally:
        handle.remove()

    assert not guard.sync_ops, f"Unexpected host sync ops in bidirectional hook: {guard.sync_ops}"
    mask_dict = captured["mask"]
    assert isinstance(mask_dict, dict)
    assert isinstance(mask_dict["full_attention"], PackedDocumentMask)
    assert isinstance(mask_dict["sliding_attention"], PackedDocumentMask)
    assert mask_dict["full_attention"].causal is False
    assert mask_dict["full_attention"].sliding_window is None
    assert mask_dict["sliding_attention"].causal is True
    assert mask_dict["sliding_attention"].sliding_window == model.config.sliding_window


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("use_packed_mask", [True, False])
def test_wide_head_packed_row_runs_per_document_varlen(causal: bool, use_packed_mask: bool):
    """Wide-head packed rows run bucketed Q-tiled varlen attention (both causal and non-causal, via PackedDocumentMask
    or dense 4-D mask past budget) and match eager attention forward and backward."""
    heads, kv_heads, dim, scaling = 4, 2, 512, 0.05
    lengths = [19, 7, 33, 1, 14]
    seq = sum(lengths)
    gen = torch.Generator().manual_seed(3)
    base = [torch.randn(1, h, seq, dim, generator=gen) for h in (heads, kv_heads, kv_heads)]
    grad_out = torch.randn(1, seq, heads, dim, generator=gen)
    dense_mask = _document_mask(lengths, causal=causal)
    if use_packed_mask:
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
        doc_start, doc_end = build_packed_document_bounds(
            None, batch_size=1, seq_len=seq, device=base[0].device, cu_seqlens=cu
        )
        attn_mask: torch.Tensor | PackedDocumentMask = build_packed_document_mask(
            doc_start, doc_end, causal=causal, sliding_window=None, cu_seqlens=cu, max_len=max(lengths)
        )
    else:
        attn_mask = dense_mask
    module = causal_attention(heads=heads, kv_heads=kv_heads, head_dim=dim, scaling=scaling, sliding_window=None)
    module.is_causal = causal

    got = [t.clone().requires_grad_(True) for t in base]
    ref = [t.clone().requires_grad_(True) for t in base]
    calls = []
    orig = sdpa_flex_sliding.wide_head_varlen_attention

    def spy(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "wide_head_varlen_attention", spy),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),  # any SDPA fallback raises KeyError
    ):
        out, _ = flex_sliding_on_cpu(module, *got, attn_mask, scaling=scaling)
    out.backward(grad_out)
    expected = _eager_attention(*ref, dense_mask, scaling)
    expected.backward(grad_out)

    assert calls == [1], "must dispatch to bucketed wide_head_varlen_attention"
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.grad, r.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "rows",
    [
        [[64]],  # single aligned doc (identity fast path)
        [[21]],  # single unaligned doc
        [[70, 13, 35, 1, 22]],  # ragged multi-doc across multiple buckets
        [[25, 7], [12, 20]],  # B=2 with differing per-row splits
    ],
    ids=["single_aligned", "single_unaligned", "ragged_multi_doc", "multi_row_batch"],
)
def test_wide_head_varlen_attention_parity_and_q_tiling(causal: bool, rows: list[list[int]]):
    """Exact FP32 fwd + bwd parity vs eager across single doc, ragged multi-doc, multi-row batch, and forced
    multi-tile Q-tiling."""
    batch, seq = len(rows), sum(rows[0])
    heads, kv_heads, dim, scale = 8, 2, 64, 0.125
    gen = torch.Generator().manual_seed(17 + batch + seq)
    base = [torch.randn(batch, h, seq, dim, generator=gen) for h in (heads, kv_heads, kv_heads)]
    grad_out = torch.randn(batch, seq, heads, dim, generator=gen)
    dense_mask = torch.cat([_document_mask(r, causal=causal) for r in rows], dim=0)
    cu = [0]
    for r in rows:
        for length in r:
            cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)

    ref = [t.clone().requires_grad_(True) for t in base]
    expected = _eager_attention(*ref, dense_mask, scale)
    expected.backward(grad_out)

    # Force multi-tile Q-tiling (q_tile=16) so documents > 16 tokens exercise multi-tile dK/dV accumulation.
    got = [t.clone().requires_grad_(True) for t in base]
    with (
        patch.object(wide_head_tiled, "TILE_SCORES_BUDGET_BYTES", 1),
        patch.object(wide_head_tiled, "_MIN_Q_TILE", 16),
    ):
        out = wide_head_varlen_attention(*got, cu_seqlens, scale, causal=causal)
    out.backward(grad_out)

    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.grad, r.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("causal", [True, False])
def test_wide_head_varlen_k_eq_v_and_partial_grads(causal: bool):
    """Handles Gemma 4's k_eq_v sharing and partial requires_grad flags (including frozen K/V and no_grad)."""
    lengths = [18, 9, 27]
    seq = sum(lengths)
    cu = torch.tensor([0, 18, 27, 54], dtype=torch.int32)
    mask = _document_mask(lengths, causal=causal)
    gen = torch.Generator().manual_seed(99)
    q0 = torch.randn(1, 8, seq, 32, generator=gen)
    kv0 = torch.randn(1, 2, seq, 32, generator=gen)
    grad_out = torch.randn(1, seq, 8, 32, generator=gen)

    # k is v (shared tensor)
    q_got, kv_got = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True)
    q_ref, kv_ref = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True)
    out = wide_head_varlen_attention(q_got, kv_got, kv_got, cu, 0.25, causal=causal)
    out.backward(grad_out)
    ref_out = _eager_attention(q_ref, kv_ref, kv_ref, mask, 0.25)
    ref_out.backward(grad_out)
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(q_got.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(kv_got.grad, kv_ref.grad, atol=1e-4, rtol=1e-4)

    # Partial requires_grad combinations
    for flags in ((True, False, False), (False, True, False), (False, False, True), (False, False, False)):
        q = q0.clone().requires_grad_(flags[0])
        k = kv0.clone().requires_grad_(flags[1])
        v = torch.randn_like(kv0).requires_grad_(flags[2])
        res = wide_head_varlen_attention(q, k, v, cu, 0.25, causal=causal)
        if any(flags):
            res.backward(grad_out)
            ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_(f) for t, f in zip((q, k, v), flags, strict=True))
            _eager_attention(ref_q, ref_k, ref_v, mask, 0.25).backward(grad_out)
            for got_t, ref_t, flag in zip((q, k, v), (ref_q, ref_k, ref_v), flags, strict=True):
                if flag:
                    torch.testing.assert_close(got_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4)
                else:
                    assert got_t.grad is None
        else:
            assert not res.requires_grad


@pytest.mark.parametrize("causal", [True, False])
def test_wide_head_varlen_zero_cross_document_leak_fwd_and_bwd(causal: bool):
    """Perturbing doc 0's Q/K/V and grad_out must leave all other documents bitwise identical in fwd and bwd."""
    lengths = [23, 19, 31]
    first, seq = lengths[0], sum(lengths)
    cu = torch.tensor([0, 23, 42, 73], dtype=torch.int32)
    gen = torch.Generator().manual_seed(42)
    q = torch.randn(1, 8, seq, 64, generator=gen)
    k = torch.randn(1, 2, seq, 64, generator=gen)
    v = torch.randn(1, 2, seq, 64, generator=gen)
    grad_out = torch.randn(1, seq, 8, 64, generator=gen)

    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q, k, v))
    out1 = wide_head_varlen_attention(q1, k1, v1, cu, 0.125, causal=causal)
    out1.backward(grad_out)

    q2, k2, v2 = (t.clone() for t in (q, k, v))
    q2[:, :, :first] += 3.5
    k2[:, :, :first] -= 2.5
    v2[:, :, :first] *= -4.0
    grad_out2 = grad_out.clone()
    grad_out2[:, :first] += 5.0
    q2.requires_grad_(True)
    k2.requires_grad_(True)
    v2.requires_grad_(True)
    out2 = wide_head_varlen_attention(q2, k2, v2, cu, 0.125, causal=causal)
    out2.backward(grad_out2)

    assert not torch.equal(out1[:, :first], out2[:, :first]), "premise: doc 0 output must move"
    assert torch.equal(out1[:, first:], out2[:, first:]), "cross-document forward leak"
    assert torch.equal(q1.grad[:, :, first:], q2.grad[:, :, first:]), "cross-document dQ leak"
    assert torch.equal(k1.grad[:, :, first:], k2.grad[:, :, first:]), "cross-document dK leak"
    assert torch.equal(v1.grad[:, :, first:], v2.grad[:, :, first:]), "cross-document dV leak"


def test_plan_document_buckets_validates_and_identifies_uniform():
    uniform = plan_document_buckets(torch.tensor([0, 32, 64], dtype=torch.int32), batch_size=2, seq_len=32)
    assert len(uniform) == 1 and uniform[0].is_identity and uniform[0].padded_len == 32

    with pytest.raises(ValueError, match="non-decreasing starting at 0"):
        plan_document_buckets(torch.tensor([1, 10], dtype=torch.int32), batch_size=1, seq_len=10)
    with pytest.raises(ValueError, match="expected batch_size"):
        plan_document_buckets(torch.tensor([0, 8], dtype=torch.int32), batch_size=1, seq_len=10)


def test_flex_sliding_mask_causal_packed_allocates_o_t():
    """Standard causal ``sdpa_flex_sliding`` mask builders return O(T) ``PackedDocumentMask`` without ``[T, T]``."""
    model = _tiny_gemma4(register_flex_sliding_attention())
    lengths = [256, 384, 192, 192]  # T = 1024 -> T^2 = 1,048,576
    seq = sum(lengths)
    embeds = torch.empty((1, seq, 16))
    pos_ids = torch.cat([torch.arange(n) for n in lengths])[None]
    with _AllocationAndSyncGuard(max_numel=64 * seq, forbid_sync=False) as guard:
        full_m = create_causal_mask(model.config, embeds, None, cache=None, position_ids=pos_ids)
        sw_m = create_sliding_window_causal_mask(model.config, embeds, None, cache=None, position_ids=pos_ids)
        single_sw = create_sliding_window_causal_mask(
            model.config, embeds, None, cache=None, position_ids=torch.arange(seq)[None]
        )
    assert guard.peak_numel <= 64 * seq
    assert isinstance(full_m, PackedDocumentMask) and full_m.causal and full_m.sliding_window is None
    assert isinstance(sw_m, PackedDocumentMask) and sw_m.causal and sw_m.sliding_window == model.config.sliding_window
    assert isinstance(single_sw, PackedDocumentMask) and single_sw.sliding_window == model.config.sliding_window
    assert torch.equal(full_m.to_dense(), _document_mask(lengths, causal=True))
    assert torch.equal(
        sw_m.to_dense(), _document_mask(lengths, causal=True, sliding_window=model.config.sliding_window)
    )


def test_bucket_plan_is_cached_across_global_layers():
    """All global layers sharing one ``PackedDocumentMask`` reuse the same cached bucket plan (one host read)."""
    lengths = [24, 13, 31]
    seq = sum(lengths)
    cu = torch.tensor([0, 24, 37, 68], dtype=torch.int32)
    doc_start, doc_end = build_packed_document_bounds(None, batch_size=1, seq_len=seq, device=cu.device, cu_seqlens=cu)
    packed_mask = build_packed_document_mask(
        doc_start, doc_end, causal=False, sliding_window=None, cu_seqlens=cu, max_len=31
    )
    module = causal_attention(heads=4, kv_heads=2, head_dim=512, scaling=0.05, sliding_window=None)
    module.is_causal = False
    q = torch.randn(1, 4, seq, 512)
    k = torch.randn(1, 2, seq, 512)
    v = torch.randn(1, 2, seq, 512)
    plan_calls = []
    orig_plan = sdpa_flex_sliding.plan_document_buckets

    def spy_plan(*args, **kwargs):
        plan_calls.append(1)
        return orig_plan(*args, **kwargs)

    with (
        patch.object(sdpa_flex_sliding, "plan_document_buckets", spy_plan),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),
    ):
        for _ in range(5):
            flex_sliding_on_cpu(module, q, k, v, packed_mask, scaling=0.05)
    assert len(plan_calls) == 1, f"expected 1 bucket plan across 5 layers, got {len(plan_calls)}"


@pytest.mark.parametrize("causal", [True, False])
def test_unmasked_wide_head_past_budget_runs_varlen_identity_path(causal: bool):
    """Unmasked wide-head global calls past ``MATMUL_GLOBAL_BUDGET_BYTES`` use Q-tiled varlen attention (zero SM80
    SDPA fallback) and match eager attention forward and backward."""
    heads, kv_heads, seq, dim, scale = 4, 2, 32, 512, 0.05
    gen = torch.Generator().manual_seed(11)
    base = [torch.randn(2, h, seq, dim, generator=gen) for h in (heads, kv_heads, kv_heads)]
    grad_out = torch.randn(2, seq, heads, dim, generator=gen)
    module = causal_attention(heads=heads, kv_heads=kv_heads, head_dim=dim, scaling=scale, sliding_window=None)
    module.is_causal = causal

    got = [t.clone().requires_grad_(True) for t in base]
    ref = [t.clone().requires_grad_(True) for t in base]
    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),
    ):
        out, _ = flex_sliding_on_cpu(module, *got, None, scaling=scale, is_causal=causal)
    out.backward(grad_out)

    mask = torch.ones(2, 1, seq, seq, dtype=torch.bool)
    if causal:
        mask = mask.tril()
    expected = _eager_attention(*ref, mask, scale)
    expected.backward(grad_out)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.grad, r.grad, atol=1e-4, rtol=1e-4)


def _tiny_gemma4(attn_implementation: str) -> Gemma4TextModel:
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        sliding_window=4,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        attn_implementation=attn_implementation,
    )
    torch.manual_seed(0)
    return Gemma4TextModel(cfg).eval()


def _packed_kwargs(lengths: list[int]) -> dict[str, torch.Tensor | int]:
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return {
        "position_ids": torch.cat([torch.arange(n) for n in lengths])[None],
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max(lengths),
        "max_length_k": max(lengths),
    }


@pytest.mark.parametrize("attention_mode", [None, "noncausal_full_attention", "bidirectional"])
@pytest.mark.parametrize("with_cu_seq_lens", [True, False])
def test_padding_free_row_matches_documents_run_alone(attention_mode: str | None, with_cu_seq_lens: bool):
    """A padding-free row of documents gives every token the hidden state its document gets alone, on every layer
    type and attention mode: no token attends across a document boundary. Training forwards run without a cache, which
    transformers' own causal masks need to read documents off position_ids."""
    model = _tiny_gemma4(register_flex_sliding_attention())
    if attention_mode is not None:
        apply_bidirectional_attention(model, attention_mode=attention_mode)
    ids = torch.randint(3, 128, (sum(LENGTHS),), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        alone = torch.cat(
            [
                model(
                    input_ids=doc[None], attention_mask=torch.ones(1, len(doc), dtype=torch.long), use_cache=False
                ).last_hidden_state[0]
                for doc in ids.split(LENGTHS)
            ]
        )
        kwargs = _packed_kwargs(LENGTHS)
        if not with_cu_seq_lens:
            kwargs = {"position_ids": kwargs["position_ids"]}
        packed = model(input_ids=ids[None], use_cache=False, **kwargs).last_hidden_state[0]
    torch.testing.assert_close(packed, alone, atol=1e-5, rtol=1e-5)


def test_bidirectional_hook_preserves_padded_2d_mask_compatibility():
    """Non-packed padded 2-D attention masks still produce exact per-row padded outputs on ``sdpa_flex_sliding``."""
    model = _tiny_gemma4(register_flex_sliding_attention())
    apply_bidirectional_attention(model, attention_mode="noncausal_full_attention")
    ids = torch.randint(3, 128, (2, 10), generator=torch.Generator().manual_seed(5))
    pad_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        batched = model(input_ids=ids, attention_mask=pad_mask, use_cache=False).last_hidden_state
        row0 = model(
            input_ids=ids[:1, :7], attention_mask=torch.ones(1, 7, dtype=torch.long), use_cache=False
        ).last_hidden_state
        row1 = model(
            input_ids=ids[1:, :10], attention_mask=torch.ones(1, 10, dtype=torch.long), use_cache=False
        ).last_hidden_state
    torch.testing.assert_close(batched[0, :7], row0[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched[1, :10], row1[0], atol=1e-5, rtol=1e-5)


def test_bidirectional_hook_refuses_packed_rows_on_eager():
    model = _tiny_gemma4("eager")
    apply_bidirectional_attention(model, attention_mode="noncausal_full_attention")
    ids = torch.randint(3, 128, (1, sum(LENGTHS)))
    with pytest.raises(ValueError, match="cannot isolate packed cu_seq_lens_q"):
        model(input_ids=ids, use_cache=False, **_packed_kwargs(LENGTHS))


def test_padding_free_rows_admitted_on_sdpa_flex_sliding():
    """``sdpa_flex_sliding`` serves padding-free rows of a family whose masks follow position_ids; plain SDPA does
    not."""
    config = _tiny_gemma4("eager").config
    reject_dense_attention_rows(config, SDPA_FLEX_SLIDING, padding_free=True, packing=False)
    with pytest.raises(ValueError, match="padding_free requires a varlen attention kernel"):
        reject_dense_attention_rows(config, "sdpa", padding_free=True, packing=False)


def _fake_fa2_varlen_factory(recorded: list[dict[str, object]]):
    """Exact eager per-document causal sliding-window stand-in for FA2 ``flash_attn_varlen_func``."""

    def fake_fa2_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
    ):
        recorded.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "q_ptr": q.data_ptr(),
                "k_ptr": k.data_ptr(),
                "v_ptr": v.data_ptr(),
                "q_last_stride": q.stride(-1),
                "k_last_stride": k.stride(-1),
                "v_last_stride": v.stride(-1),
                "cu_dtype": cu_seqlens_q.dtype,
                "cu_contig": cu_seqlens_q.is_contiguous(),
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "dropout_p": dropout_p,
                "softmax_scale": softmax_scale,
                "causal": causal,
                "window_size": window_size,
                "deterministic": deterministic,
            }
        )
        assert torch.equal(cu_seqlens_q, cu_seqlens_k)
        assert max_seqlen_q == max_seqlen_k
        if causal:
            assert window_size[1] == 0 and window_size[0] >= 0
        else:
            assert window_size[0] >= 0 and window_size[1] == window_size[0]
        q_p, k_p, v_p = (t.as_subclass(torch.Tensor) for t in (q, k, v))
        group = q_p.shape[1] // k_p.shape[1]
        window = window_size[0] + 1
        scale = q_p.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        outs = []
        cu_list = cu_seqlens_q.tolist()
        for start, end in zip(cu_list[:-1], cu_list[1:], strict=True):
            n = end - start
            qd = q_p[start:end].transpose(0, 1).float()
            kd = k_p[start:end].transpose(0, 1).repeat_interleave(group, dim=0).float()
            vd = v_p[start:end].transpose(0, 1).repeat_interleave(group, dim=0).float()
            pos = torch.arange(n)
            if causal:
                allowed = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < window)
            else:
                allowed = (pos[:, None] - pos[None, :]).abs() < window
            scores = (qd @ kd.transpose(-1, -2)) * scale
            scores = scores.masked_fill(~allowed[None], float("-inf"))
            out_d = (scores.softmax(dim=-1) @ vd).to(q_p.dtype).transpose(0, 1)
            outs.append(out_d)
        return torch.cat(outs, dim=0)

    return fake_fa2_varlen


@pytest.mark.parametrize(
    ("rows", "heads", "kv_heads", "dim", "window", "dtype"),
    [
        ([[19, 7, 33, 1, 14]], 16, 2, 256, 8, torch.bfloat16),
        ([[16, 12], [20, 8]], 8, 4, 64, 6, torch.float16),
    ],
    ids=["b1_gqa_d256_bf16_zero_copy", "b2_gqa_d64_fp16"],
)
def test_fa2_varlen_sliding_dispatch_strided_zero_copy_and_parity(
    rows: list[list[int]], heads: int, kv_heads: int, dim: int, window: int, dtype: torch.dtype
):
    """Packed causal SWA dispatches to FA2 ``flash_attn_varlen_func`` with zero-copy strided Q/K/V on ``B == 1``,
    ``window_size=(W-1, 0)``, zero host syncs when ``cu_seqlens`` is attached, and exact fwd/bwd parity."""
    batch, seq = len(rows), sum(rows[0])
    scaling = dim**-0.5
    gen = torch.Generator().manual_seed(23 + batch)
    base = [torch.randn(batch, h, seq, dim, generator=gen, dtype=dtype) for h in (heads, kv_heads, kv_heads)]
    grad_out = torch.randn(batch, seq, heads, dim, generator=gen, dtype=dtype)

    dense_mask = torch.cat([_document_mask(r, causal=True, sliding_window=window) for r in rows], dim=0)
    cu_vals = [0]
    for r in rows:
        for length in r:
            cu_vals.append(cu_vals[-1] + length)
    cu = torch.tensor(cu_vals, dtype=torch.int32)
    max_len = max(length for r in rows for length in r)
    pos_ids = torch.stack([torch.cat([torch.arange(n) for n in r]) for r in rows])
    doc_start, doc_end = build_packed_document_bounds(
        pos_ids, batch_size=batch, seq_len=seq, device=base[0].device, cu_seqlens=cu if batch == 1 else None
    )
    packed_mask = build_packed_document_mask(
        doc_start, doc_end, causal=True, sliding_window=window, cu_seqlens=cu, max_len=max_len
    )
    module = causal_attention(heads=heads, kv_heads=kv_heads, head_dim=dim, scaling=scaling, sliding_window=window)

    got = [t.clone().requires_grad_(True) for t in base]
    ref = [t.float().clone().requires_grad_(True) for t in base]
    recorded: list[dict[str, object]] = []
    with (
        patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: _fake_fa2_varlen_factory(recorded)),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),
    ):
        out, _ = flex_sliding_on_cpu(module, *got, packed_mask, scaling=scaling, sliding_window=window)
    out.backward(grad_out)

    expected = _eager_attention(*ref, dense_mask, scaling)
    expected.backward(grad_out.float())

    assert len(recorded) == 1
    rec = recorded[0]
    assert rec["q_shape"] == (batch * seq, heads, dim)
    assert rec["k_shape"] == (batch * seq, kv_heads, dim)
    assert rec["v_shape"] == (batch * seq, kv_heads, dim)
    assert rec["q_last_stride"] == rec["k_last_stride"] == rec["v_last_stride"] == 1
    if batch == 1:
        assert rec["q_ptr"] == got[0].data_ptr(), "B=1 Q must be zero-copy strided"
        assert rec["k_ptr"] == got[1].data_ptr(), "B=1 K must be zero-copy strided"
        assert rec["v_ptr"] == got[2].data_ptr(), "B=1 V must be zero-copy strided"
    assert rec["cu_dtype"] == torch.int32 and rec["cu_contig"] is True
    assert rec["max_seqlen_q"] == max_len
    assert rec["causal"] is True and rec["window_size"] == (window - 1, 0)
    assert rec["softmax_scale"] == scaling

    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.float(), expected, atol=atol, rtol=atol)
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.grad.float(), r.grad, atol=atol, rtol=atol)


def test_fa2_varlen_sliding_fallback_gates():
    """FA2 varlen SWA declines unsupported dtypes, widths, non-causal masks, dense masks, and missing ``flash_attn``."""
    lengths = [16, 16]
    seq = sum(lengths)
    cu = torch.tensor([0, 16, 32], dtype=torch.int32)
    doc_start, doc_end = build_packed_document_bounds(None, batch_size=1, seq_len=seq, device=cu.device, cu_seqlens=cu)
    sw_mask = build_packed_document_mask(doc_start, doc_end, causal=True, sliding_window=8, cu_seqlens=cu, max_len=16)
    noncausal_mask = build_packed_document_mask(
        doc_start, doc_end, causal=False, sliding_window=8, cu_seqlens=cu, max_len=16
    )
    global_mask = build_packed_document_mask(
        doc_start, doc_end, causal=True, sliding_window=None, cu_seqlens=cu, max_len=16
    )

    q_bf16 = torch.randn(1, 8, seq, 256, dtype=torch.bfloat16)
    k_bf16 = torch.randn(1, 2, seq, 256, dtype=torch.bfloat16)
    v_bf16 = torch.randn(1, 2, seq, 256, dtype=torch.bfloat16)
    sentinel = object()

    with patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: None):
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask, 8, True)

    with patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: sentinel):
        assert sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask, 8, True)
        assert sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask, None, True)
        # FP32 without autocast stays off FA2; under bf16 autocast it is eligible.
        q_fp32, k_fp32, v_fp32 = q_bf16.float(), k_bf16.float(), v_bf16.float()
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_fp32, k_fp32, v_fp32, sw_mask, 8, True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert sdpa_flex_sliding._fa2_sliding_serves(q_fp32, k_fp32, v_fp32, sw_mask, 8, True)
        # Matched bidirectional non-causal SWA is accepted; mismatched causality, global, dense 4-D, etc. decline.
        assert sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, noncausal_mask, 8, False)
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, noncausal_mask, 8, True)
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask, 8, False)
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, global_mask, None, True)
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask.to_dense(), 8, True)
        assert not sdpa_flex_sliding._fa2_sliding_serves(q_bf16, k_bf16, v_bf16, sw_mask, 16, True)
        assert not sdpa_flex_sliding._fa2_sliding_serves(
            torch.randn(1, 8, seq, 512, dtype=torch.bfloat16),
            torch.randn(1, 2, seq, 512, dtype=torch.bfloat16),
            torch.randn(1, 2, seq, 512, dtype=torch.bfloat16),
            sw_mask,
            8,
            True,
        )
        assert not sdpa_flex_sliding._fa2_sliding_serves(
            torch.randn(1, 8, seq, 20, dtype=torch.bfloat16),
            torch.randn(1, 2, seq, 20, dtype=torch.bfloat16),
            torch.randn(1, 2, seq, 20, dtype=torch.bfloat16),
            sw_mask,
            8,
            True,
        )
        assert not sdpa_flex_sliding._fa2_sliding_serves(
            q_bf16, k_bf16, torch.randn(1, 2, seq, 128, dtype=torch.bfloat16), sw_mask, 8, True
        )


def test_bidirectional_sliding_packed_dispatches_fa2_and_flex_without_to_dense():
    """Full ``attention_mode='bidirectional'`` on sliding layers dispatches ``PackedDocumentMask`` to FA2 varlen
    (``causal=False, window_size=(W-1, W-1)``) or FlexAttention via ``intervals()`` with ZERO ``.to_dense()``."""
    lengths = [64, 52, 28]
    seq = sum(lengths)  # 144 > _TILE=128 so FlexAttention fallback is also eligible
    heads, kv_heads, dim, window = 8, 2, 64, 8
    scaling = dim**-0.5
    cu = torch.tensor([0, 64, 116, 144], dtype=torch.int32)
    doc_start, doc_end = build_packed_document_bounds(None, batch_size=1, seq_len=seq, device=cu.device, cu_seqlens=cu)
    packed_mask = build_packed_document_mask(
        doc_start, doc_end, causal=False, sliding_window=window, cu_seqlens=cu, max_len=max(lengths)
    )
    dense_ref = _document_mask(lengths, causal=False, sliding_window=window)

    gen = torch.Generator().manual_seed(77)
    base = [torch.randn(1, h, seq, dim, generator=gen, dtype=torch.bfloat16) for h in (heads, kv_heads, kv_heads)]
    grad_out = torch.randn(1, seq, heads, dim, generator=gen, dtype=torch.bfloat16)
    module = causal_attention(heads=heads, kv_heads=kv_heads, head_dim=dim, scaling=scaling, sliding_window=window)
    module.is_causal = False

    def _forbid_to_dense(self):
        raise AssertionError("PackedDocumentMask.to_dense() must not be called in bidirectional sliding mode")

    # 1. FA2 varlen bidirectional SWA path
    got = [t.clone().requires_grad_(True) for t in base]
    ref = [t.float().clone().requires_grad_(True) for t in base]
    recorded: list[dict[str, object]] = []
    with (
        patch.object(PackedDocumentMask, "to_dense", _forbid_to_dense),
        patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: _fake_fa2_varlen_factory(recorded)),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),
    ):
        out, _ = flex_sliding_on_cpu(module, *got, packed_mask, scaling=scaling, sliding_window=window)
    out.backward(grad_out)
    expected = _eager_attention(*ref, dense_ref, scaling)
    expected.backward(grad_out.float())

    assert len(recorded) == 1
    assert recorded[0]["causal"] is False
    assert recorded[0]["window_size"] == (window - 1, window - 1)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.grad.float(), r.grad, atol=2e-2, rtol=2e-2)

    # 2. FlexAttention fallback when FA2 is unavailable: still zero .to_dense() and zero SDPA fallback.
    flex_calls: list[int] = []

    def _fake_block_sparse(q, k, v, block_masks, scale_arg):
        flex_calls.append(len(block_masks))
        return torch.zeros((q.shape[0], q.shape[2], q.shape[1], v.shape[3]), dtype=q.dtype)

    with (
        patch.object(PackedDocumentMask, "to_dense", _forbid_to_dense),
        patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: None),
        patch.object(sdpa_flex_sliding, "_block_sparse_attention", _fake_block_sparse),
        patch.object(sdpa_flex_sliding, "ALL_ATTENTION_FUNCTIONS", {}),
    ):
        flex_sliding_on_cpu(module, *base, packed_mask, scaling=scaling, sliding_window=window)
    assert flex_calls == [1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
