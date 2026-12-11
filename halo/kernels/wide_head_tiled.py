"""Bucketed Q-tiled Tensor-Core GQA attention for wide-head layers (``head_dim > 256``), both causal and non-causal
varlen documents. Keeps transient score memory bounded, aligns every GEMM operand to multiples of 16, saves only
``O(S)`` log-sum-exp state, and provides exact PyTorch fallbacks off CUDA and for fp64."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32, gemm_dtype, to_autocast_dtype, wide_dtype

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Transient fp32 score buffer budget per Q-tile (256 MiB; backward holds ~3x alongside upstream/probs/d_scores).
TILE_SCORES_BUDGET_BYTES = 256 * 2**20
# Pad bucket lengths and Q-tiles to 16 (>= GEMM_ALIGNMENT=8) for Blackwell 2-CTA Tensor-Core alignment.
_BUCKET_ALIGNMENT = 16
# Merge documents into the same bucket while length >= 70% of padded bucket length, or when padded length <= 128.
_MIN_FILL_RATIO = 0.70
_SMALL_BUCKET_CEIL = 128
# Cap padded tokens per bucket so even high-batch buckets keep healthy Q-tile sizes (>= 128).
_MAX_BUCKET_TOKENS = 32768
_MIN_Q_TILE = 64
_MAX_Q_TILE = 1024
_FP32_BYTES = 4

_SUPPORTED_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FWD_LAUNCH_BUCKETS: tuple[tuple[int, int], ...] = (
    (512, 4),
    (1024, 8),
    (4096, 8),
)
_BWD_BLOCK_K = 2048
_BWD_NUM_WARPS = 8
_DELTA_BLOCK_D = 512
_DELTA_NUM_WARPS = 4
_COPY_BLOCK_D = 512
_COPY_NUM_WARPS = 4
_SCALAR_BLOCK_T = 256
_SCALAR_NUM_WARPS = 4
_WARM_SIDE = 16


def _triton_jit(*args, **kwargs):
    if _HAS_TRITON:
        return triton.jit(*args, **kwargs)
    return args[0] if (args and callable(args[0]) and not kwargs) else (lambda fn: fn)


def _can_run_triton(*tensors: torch.Tensor) -> bool:
    return _HAS_TRITON and all(
        t.device.type == "cuda" and type(t) is torch.Tensor and t.dtype in _SUPPORTED_TRITON_DTYPES for t in tensors
    )


def _align_up(value: int, alignment: int = _BUCKET_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _fwd_launch_config(k_len: int) -> tuple[int, int]:
    if k_len <= 512:
        return _FWD_LAUNCH_BUCKETS[0]
    if k_len <= 1024:
        return _FWD_LAUNCH_BUCKETS[1]
    return _FWD_LAUNCH_BUCKETS[2]


@dataclass(frozen=True)
class DocumentBucket:
    """A length-matched group of packed documents sharing one padded ``bmm`` batch."""

    doc_starts: torch.Tensor  # [G] int32 on device (flat offsets in [0, B * S))
    doc_lens: torch.Tensor  # [G] int32 on device
    padded_len: int  # multiple of _BUCKET_ALIGNMENT
    num_docs: int
    is_identity: bool = False  # True when the bucket is the full unpadded [B, H, S, D] tensor as-is


@_triton_jit(
    do_not_specialize=["heads", "q_len", "dim", "sg_b", "sg_q", "sg_h", "so_b", "so_q", "so_h"],
    do_not_specialize_on_alignment=["grad_ptr", "out_ptr", "delta_ptr"],
)
def _attention_bshd_delta_kernel(
    grad_ptr,
    out_ptr,
    delta_ptr,
    heads,
    q_len,
    dim,
    sg_b,
    sg_q,
    sg_h,
    so_b,
    so_q,
    so_h,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % heads
    bq = pid // heads
    q = bq % q_len
    b = bq // q_len
    grad_base = b * sg_b + q * sg_q + h * sg_h
    out_base = b * so_b + q * so_q + h * so_h
    delta_offset = (b * heads + h) * q_len + q
    if dim <= BLOCK_D:
        d = tl.arange(0, BLOCK_D)
        mask = d < dim
        g = tl.load(grad_ptr + grad_base + d, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + out_base + d, mask=mask, other=0.0).to(tl.float32)
        acc = tl.sum(g * o, axis=0)
    else:
        acc = tl.full([], 0.0, tl.float32)
        for d_start in range(0, dim, BLOCK_D):
            d = d_start + tl.arange(0, BLOCK_D)
            mask = d < dim
            g = tl.load(grad_ptr + grad_base + d, mask=mask, other=0.0).to(tl.float32)
            o = tl.load(out_ptr + out_base + d, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(g * o, axis=0)
    tl.store(delta_ptr + delta_offset, acc)


@_triton_jit(
    do_not_specialize=["heads", "seq_len", "tile_len", "q_start", "dim", "sb", "sh", "ss"],
    do_not_specialize_on_alignment=["src_ptr", "dst_ptr", "doc_starts_ptr", "doc_lens_ptr"],
)
def _bucket_gather_kernel(
    src_ptr,
    dst_ptr,
    doc_starts_ptr,
    doc_lens_ptr,
    heads,
    seq_len,
    tile_len,
    q_start,
    dim,
    sb,
    sh,
    ss,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    local_pos = (pid % tile_len).to(tl.int32)
    gh = (pid // tile_len).to(tl.int32)
    h = gh % heads
    g = gh // heads
    doc_len = tl.load(doc_lens_ptr + g).to(tl.int32)
    pos = q_start + local_pos
    dst_base = pid * dim
    if pos < doc_len:
        flat_tok = tl.load(doc_starts_ptr + g).to(tl.int64) + pos.to(tl.int64)
        b = flat_tok // seq_len
        s = flat_tok % seq_len
        src_base = b * sb + h.to(tl.int64) * sh + s * ss
        if dim <= BLOCK_D:
            d = tl.arange(0, BLOCK_D)
            mask = d < dim
            val = tl.load(src_ptr + src_base + d, mask=mask, other=0.0)
            tl.store(dst_ptr + dst_base + d, val.to(dst_ptr.dtype.element_ty), mask=mask)
        else:
            for d_start in range(0, dim, BLOCK_D):
                d = d_start + tl.arange(0, BLOCK_D)
                mask = d < dim
                val = tl.load(src_ptr + src_base + d, mask=mask, other=0.0)
                tl.store(dst_ptr + dst_base + d, val.to(dst_ptr.dtype.element_ty), mask=mask)
    else:
        zeros = tl.zeros((BLOCK_D,), dtype=dst_ptr.dtype.element_ty)
        if dim <= BLOCK_D:
            d = tl.arange(0, BLOCK_D)
            tl.store(dst_ptr + dst_base + d, zeros, mask=d < dim)
        else:
            for d_start in range(0, dim, BLOCK_D):
                d = d_start + tl.arange(0, BLOCK_D)
                tl.store(dst_ptr + dst_base + d, zeros, mask=d < dim)


@_triton_jit(
    do_not_specialize=["heads", "seq_len", "tile_len", "q_start", "dim", "db", "dh", "ds"],
    do_not_specialize_on_alignment=["src_ptr", "dst_ptr", "doc_starts_ptr", "doc_lens_ptr"],
)
def _bucket_scatter_kernel(
    src_ptr,
    dst_ptr,
    doc_starts_ptr,
    doc_lens_ptr,
    heads,
    seq_len,
    tile_len,
    q_start,
    dim,
    db,
    dh,
    ds,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    local_pos = (pid % tile_len).to(tl.int32)
    gh = (pid // tile_len).to(tl.int32)
    h = gh % heads
    g = gh // heads
    doc_len = tl.load(doc_lens_ptr + g).to(tl.int32)
    pos = q_start + local_pos
    if pos < doc_len:
        flat_tok = tl.load(doc_starts_ptr + g).to(tl.int64) + pos.to(tl.int64)
        b = flat_tok // seq_len
        s = flat_tok % seq_len
        src_base = pid * dim
        dst_base = b * db + h.to(tl.int64) * dh + s * ds
        if dim <= BLOCK_D:
            d = tl.arange(0, BLOCK_D)
            mask = d < dim
            val = tl.load(src_ptr + src_base + d, mask=mask, other=0.0)
            tl.store(dst_ptr + dst_base + d, val.to(dst_ptr.dtype.element_ty), mask=mask)
        else:
            for d_start in range(0, dim, BLOCK_D):
                d = d_start + tl.arange(0, BLOCK_D)
                mask = d < dim
                val = tl.load(src_ptr + src_base + d, mask=mask, other=0.0)
                tl.store(dst_ptr + dst_base + d, val.to(dst_ptr.dtype.element_ty), mask=mask)


@_triton_jit(
    do_not_specialize=["heads", "seq_len", "tile_len", "q_start"],
    do_not_specialize_on_alignment=["src_ptr", "dst_ptr", "doc_starts_ptr", "doc_lens_ptr"],
)
def _bucket_gather_scalar_kernel(
    src_ptr,
    dst_ptr,
    doc_starts_ptr,
    doc_lens_ptr,
    heads,
    seq_len,
    tile_len,
    q_start,
    BLOCK_T: tl.constexpr,
):
    gh = tl.program_id(0).to(tl.int64)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_tile = t_off < tile_len
    h = gh % heads
    g = gh // heads
    doc_len = tl.load(doc_lens_ptr + g).to(tl.int32)
    pos = q_start + t_off
    valid = in_tile & (pos < doc_len)
    doc_start = tl.load(doc_starts_ptr + g).to(tl.int64)
    flat_tok = doc_start + pos.to(tl.int64)
    b = flat_tok // seq_len
    s = flat_tok % seq_len
    src_idx = (b * heads + h) * seq_len + s
    val = tl.load(src_ptr + src_idx, mask=valid, other=0.0)
    tl.store(dst_ptr + gh * tile_len + t_off, val, mask=in_tile)


@_triton_jit(
    do_not_specialize=["heads", "seq_len", "tile_len", "q_start"],
    do_not_specialize_on_alignment=["src_ptr", "dst_ptr", "doc_starts_ptr", "doc_lens_ptr"],
)
def _bucket_scatter_scalar_kernel(
    src_ptr,
    dst_ptr,
    doc_starts_ptr,
    doc_lens_ptr,
    heads,
    seq_len,
    tile_len,
    q_start,
    BLOCK_T: tl.constexpr,
):
    gh = tl.program_id(0).to(tl.int64)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_tile = t_off < tile_len
    h = gh % heads
    g = gh // heads
    doc_len = tl.load(doc_lens_ptr + g).to(tl.int32)
    pos = q_start + t_off
    valid = in_tile & (pos < doc_len)
    doc_start = tl.load(doc_starts_ptr + g).to(tl.int64)
    flat_tok = doc_start + pos.to(tl.int64)
    b = flat_tok // seq_len
    s = flat_tok % seq_len
    dst_idx = (b * heads + h) * seq_len + s
    val = tl.load(src_ptr + gh * tile_len + t_off, mask=valid, other=0.0)
    tl.store(dst_ptr + dst_idx, val, mask=valid)


@_triton_jit(
    do_not_specialize=["heads", "q_tile", "k_len", "q_start"],
    do_not_specialize_on_alignment=["doc_lens_ptr"],
)
def _varlen_tiled_softmax_forward_kernel(
    scores_ptr,
    doc_lens_ptr,
    probs_ptr,
    lse_ptr,
    heads,
    q_tile,
    k_len,
    q_start,
    scale,
    CAUSAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q_idx = (row % q_tile).to(tl.int32)
    gh = (row // q_tile).to(tl.int32)
    doc_idx = gh // heads
    q_abs = q_start + q_idx
    doc_len = tl.load(doc_lens_ptr + doc_idx).to(tl.int32)
    if q_abs >= doc_len:
        hi = -1
    elif CAUSAL:
        hi = tl.minimum(q_abs, k_len - 1)
    else:
        hi = tl.minimum(doc_len - 1, k_len - 1)
    base = row * k_len

    if hi < 0:
        tl.store(lse_ptr + row, 0.0)
        zeros = tl.zeros((BLOCK_K,), dtype=probs_ptr.dtype.element_ty)
        for start in range(0, k_len, BLOCK_K):
            k = start + tl.arange(0, BLOCK_K)
            tl.store(probs_ptr + base + k, zeros, mask=k < k_len)
    elif k_len <= BLOCK_K:
        k = tl.arange(0, BLOCK_K)
        in_bounds = k < k_len
        allowed = k <= hi
        raw = tl.load(scores_ptr + base + k, mask=allowed, other=0.0).to(tl.float32)
        s = tl.where(allowed, raw * scale, float("-inf"))
        row_max = tl.max(s, axis=0)
        finite_max = row_max > float("-inf")
        safe_max = tl.where(finite_max, row_max, 0.0)
        exp_s = tl.where(allowed & finite_max, tl.exp(tl.where(allowed, s - safe_max, float("-inf"))), 0.0)
        row_sum = tl.sum(exp_s, axis=0)
        valid_row = row_sum > 0.0
        safe_sum = tl.where(valid_row, row_sum, 1.0)
        lse = tl.where(valid_row, safe_max + tl.log(safe_sum), 0.0)
        tl.store(lse_ptr + row, lse)
        p = tl.where(allowed & valid_row, exp_s / safe_sum, 0.0)
        tl.store(probs_ptr + base + k, p.to(probs_ptr.dtype.element_ty), mask=in_bounds)
    else:
        end_k = hi + 1
        row_max = tl.full([], float("-inf"), tl.float32)
        row_sum = tl.full([], 0.0, tl.float32)
        for start in range(0, end_k, BLOCK_K):
            k = start + tl.arange(0, BLOCK_K)
            allowed = k <= hi
            raw = tl.load(scores_ptr + base + k, mask=allowed, other=0.0).to(tl.float32)
            s = tl.where(allowed, raw * scale, float("-inf"))
            block_max = tl.max(s, axis=0)
            new_max = tl.maximum(row_max, block_max)
            finite_max = new_max > float("-inf")
            safe_max = tl.where(finite_max, new_max, 0.0)
            decay = tl.where(row_max > float("-inf"), tl.exp(row_max - safe_max), 0.0)
            exp_s = tl.where(
                finite_max, tl.where(allowed, tl.exp(tl.where(allowed, s - safe_max, float("-inf"))), 0.0), 0.0
            )
            row_sum = row_sum * decay + tl.sum(exp_s, axis=0)
            row_max = new_max

        valid_row = tl.where(row_max > float("-inf"), row_sum > 0.0, False)
        safe_sum = tl.where(valid_row, row_sum, 1.0)
        lse = tl.where(valid_row, row_max + tl.log(safe_sum), 0.0)
        tl.store(lse_ptr + row, lse)

        zeros = tl.zeros((BLOCK_K,), dtype=probs_ptr.dtype.element_ty)
        for start in range(0, k_len, BLOCK_K):
            k = start + tl.arange(0, BLOCK_K)
            in_bounds = k < k_len
            if start > hi:
                tl.store(probs_ptr + base + k, zeros, mask=in_bounds)
            else:
                allowed = k <= hi
                raw = tl.load(scores_ptr + base + k, mask=allowed, other=0.0).to(tl.float32)
                p = tl.where(
                    valid_row, tl.where(allowed, tl.exp(tl.where(allowed, raw * scale - lse, float("-inf"))), 0.0), 0.0
                )
                tl.store(probs_ptr + base + k, p.to(probs_ptr.dtype.element_ty), mask=in_bounds)


@_triton_jit(
    do_not_specialize=["heads", "q_tile", "k_len", "q_start", "lse_stride", "delta_stride"],
    do_not_specialize_on_alignment=["doc_lens_ptr", "lse_ptr", "delta_ptr"],
)
def _varlen_tiled_softmax_backward_kernel(
    scores_ptr,
    upstream_ptr,
    lse_ptr,
    delta_ptr,
    doc_lens_ptr,
    probs_ptr,
    d_scores_ptr,
    heads,
    q_tile,
    k_len,
    q_start,
    lse_stride,
    delta_stride,
    scale,
    CAUSAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_K
    k = col_start + tl.arange(0, BLOCK_K)
    in_bounds = k < k_len
    gh = (row // q_tile).to(tl.int32)
    q_idx = (row % q_tile).to(tl.int32)
    doc_idx = gh // heads
    q_abs = q_start + q_idx
    doc_len = tl.load(doc_lens_ptr + doc_idx).to(tl.int32)
    if q_abs >= doc_len:
        hi = -1
    elif CAUSAL:
        hi = tl.minimum(q_abs, k_len - 1)
    else:
        hi = tl.minimum(doc_len - 1, k_len - 1)
    offsets = row * k_len + k

    if hi < 0 or col_start > hi:
        if probs_ptr is not None:
            tl.store(probs_ptr + offsets, tl.zeros((BLOCK_K,), dtype=probs_ptr.dtype.element_ty), mask=in_bounds)
        if d_scores_ptr is not None:
            tl.store(d_scores_ptr + offsets, tl.zeros((BLOCK_K,), dtype=d_scores_ptr.dtype.element_ty), mask=in_bounds)
    else:
        allowed = k <= hi
        lse = tl.load(lse_ptr + gh.to(tl.int64) * lse_stride + q_idx).to(tl.float32)
        raw = tl.load(scores_ptr + offsets, mask=allowed, other=0.0).to(tl.float32)
        probs = tl.where(allowed, tl.exp(tl.where(allowed, raw * scale - lse, float("-inf"))), 0.0)
        if probs_ptr is not None:
            tl.store(probs_ptr + offsets, probs.to(probs_ptr.dtype.element_ty), mask=in_bounds)
        if d_scores_ptr is not None:
            delta = tl.load(delta_ptr + gh.to(tl.int64) * delta_stride + q_idx).to(tl.float32)
            upstream = tl.load(upstream_ptr + offsets, mask=allowed, other=0.0).to(tl.float32)
            d_scores = tl.where(allowed, probs * (upstream - delta) * scale, 0.0)
            tl.store(d_scores_ptr + offsets, d_scores.to(d_scores_ptr.dtype.element_ty), mask=in_bounds)


def _attention_bshd_delta(grad: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    batch, q_len, heads, dim = grad.shape
    if not _can_run_triton(grad, out):
        compute_dtype = torch.promote_types(torch.promote_types(grad.dtype, out.dtype), torch.float32)
        return (grad.to(compute_dtype) * out.to(compute_dtype)).sum(dim=-1).transpose(1, 2).contiguous()
    delta = torch.empty((batch, heads, q_len), dtype=torch.float32, device=grad.device)
    total = batch * q_len * heads
    if total == 0:
        return delta
    grad_v = grad if grad.stride(-1) == 1 else grad.contiguous()
    out_v = out if out.stride(-1) == 1 else out.contiguous()
    _attention_bshd_delta_kernel[(total,)](
        grad_v,
        out_v,
        delta,
        heads,
        q_len,
        dim,
        grad_v.stride(0),
        grad_v.stride(1),
        grad_v.stride(2),
        out_v.stride(0),
        out_v.stride(1),
        out_v.stride(2),
        BLOCK_D=_DELTA_BLOCK_D,
        num_warps=_DELTA_NUM_WARPS,
    )
    return delta


def _bucket_gather(
    src: torch.Tensor,
    bucket: DocumentBucket,
    *,
    q_start: int,
    tile_len: int,
    bshd: bool = False,
) -> torch.Tensor:
    """Gather ``[G, H, tile_len, D]`` from ``[B, H, S, D]`` (or ``[B, S, H, D]`` when ``bshd=True``), zero-padded."""
    if bshd:
        batch, seq_len, heads, dim = src.shape
        sb, sh, ss = src.stride(0), src.stride(2), src.stride(1)
    else:
        batch, heads, seq_len, dim = src.shape
        sb, sh, ss = src.stride(0), src.stride(1), src.stride(2)
    if bucket.is_identity and not bshd:
        return src[:, :, q_start : q_start + tile_len, :].contiguous()
    if bucket.is_identity and bshd:
        return src[:, q_start : q_start + tile_len, :, :].transpose(1, 2).contiguous()
    dst = torch.empty((bucket.num_docs, heads, tile_len, dim), dtype=src.dtype, device=src.device)
    if _can_run_triton(src, dst):
        src_v = src if src.stride(-1) == 1 else src.contiguous()
        if bshd:
            sb, sh, ss = src_v.stride(0), src_v.stride(2), src_v.stride(1)
        else:
            sb, sh, ss = src_v.stride(0), src_v.stride(1), src_v.stride(2)
        _bucket_gather_kernel[(bucket.num_docs * heads * tile_len,)](
            src_v,
            dst,
            bucket.doc_starts,
            bucket.doc_lens,
            heads,
            seq_len,
            tile_len,
            q_start,
            dim,
            sb,
            sh,
            ss,
            BLOCK_D=_COPY_BLOCK_D,
            num_warps=_COPY_NUM_WARPS,
        )
        return dst
    flat = (
        src.reshape(batch * seq_len, heads, dim) if bshd else src.transpose(1, 2).reshape(batch * seq_len, heads, dim)
    )
    dst.zero_()
    starts = bucket.doc_starts.tolist()
    lens = bucket.doc_lens.tolist()
    for g, (start, length) in enumerate(zip(starts, lens, strict=True)):
        valid = min(tile_len, max(0, length - q_start))
        if valid > 0:
            dst[g, :, :valid, :] = flat[start + q_start : start + q_start + valid].transpose(0, 1)
    return dst


def _bucket_scatter(
    src: torch.Tensor,
    dst: torch.Tensor,
    bucket: DocumentBucket,
    *,
    q_start: int,
    bshd: bool = False,
) -> None:
    """Scatter valid document positions of ``[G, H, tile_len, D]`` into ``[B, H, S, D]`` (or ``[B, S, H, D]``)."""
    tile_len = src.shape[2]
    if bshd:
        batch, seq_len, heads, dim = dst.shape
    else:
        batch, heads, seq_len, dim = dst.shape
    if bucket.is_identity:
        cast = src.to(dst.dtype)
        if bshd:
            dst[:, q_start : q_start + tile_len, :, :] = cast.transpose(1, 2)
        else:
            dst[:, :, q_start : q_start + tile_len, :] = cast
        return
    if _can_run_triton(src, dst):
        assert dst.stride(-1) == 1, (
            f"_bucket_scatter requires contiguous trailing dim, got stride(-1)={dst.stride(-1)}"
        )
        src_v = src.contiguous()
        if bshd:
            db, dh, ds = dst.stride(0), dst.stride(2), dst.stride(1)
        else:
            db, dh, ds = dst.stride(0), dst.stride(1), dst.stride(2)
        _bucket_scatter_kernel[(bucket.num_docs * heads * tile_len,)](
            src_v,
            dst,
            bucket.doc_starts,
            bucket.doc_lens,
            heads,
            seq_len,
            tile_len,
            q_start,
            dim,
            db,
            dh,
            ds,
            BLOCK_D=_COPY_BLOCK_D,
            num_warps=_COPY_NUM_WARPS,
        )
        return
    starts = bucket.doc_starts.tolist()
    lens = bucket.doc_lens.tolist()
    for g, (start, length) in enumerate(zip(starts, lens, strict=True)):
        valid = min(tile_len, max(0, length - q_start))
        if valid <= 0:
            continue
        flat_start = start + q_start
        b = flat_start // seq_len
        s = flat_start % seq_len
        chunk = src[g, :, :valid, :].to(dst.dtype)
        if bshd:
            dst[b, s : s + valid, :, :] = chunk.transpose(0, 1)
        else:
            dst[b, :, s : s + valid, :] = chunk


def _bucket_gather_scalar(src: torch.Tensor, bucket: DocumentBucket, *, q_start: int, tile_len: int) -> torch.Tensor:
    """Gather ``[G, H, tile_len]`` from ``[B, H, S]``."""
    batch, heads, seq_len = src.shape
    if bucket.is_identity:
        return src[:, :, q_start : q_start + tile_len].contiguous()
    dst = torch.empty((bucket.num_docs, heads, tile_len), dtype=src.dtype, device=src.device)
    if _can_run_triton(src, dst):
        src_v = src.contiguous()
        _bucket_gather_scalar_kernel[(bucket.num_docs * heads, triton.cdiv(tile_len, _SCALAR_BLOCK_T))](
            src_v,
            dst,
            bucket.doc_starts,
            bucket.doc_lens,
            heads,
            seq_len,
            tile_len,
            q_start,
            BLOCK_T=_SCALAR_BLOCK_T,
            num_warps=_SCALAR_NUM_WARPS,
        )
        return dst
    dst.zero_()
    starts = bucket.doc_starts.tolist()
    lens = bucket.doc_lens.tolist()
    for g, (start, length) in enumerate(zip(starts, lens, strict=True)):
        valid = min(tile_len, max(0, length - q_start))
        if valid > 0:
            flat_start = start + q_start
            b = flat_start // seq_len
            s = flat_start % seq_len
            dst[g, :, :valid] = src[b, :, s : s + valid]
    return dst


def _bucket_scatter_scalar(src: torch.Tensor, dst: torch.Tensor, bucket: DocumentBucket, *, q_start: int) -> None:
    """Scatter valid document positions of ``[G, H, tile_len]`` into ``[B, H, S]``."""
    tile_len = src.shape[2]
    _, heads, seq_len = dst.shape
    if bucket.is_identity:
        dst[:, :, q_start : q_start + tile_len] = src
        return
    if _can_run_triton(src, dst):
        assert dst.stride(-1) == 1, (
            f"_bucket_scatter_scalar requires contiguous trailing dim, got stride(-1)={dst.stride(-1)}"
        )
        src_v = src.contiguous()
        _bucket_scatter_scalar_kernel[(bucket.num_docs * heads, triton.cdiv(tile_len, _SCALAR_BLOCK_T))](
            src_v,
            dst,
            bucket.doc_starts,
            bucket.doc_lens,
            heads,
            seq_len,
            tile_len,
            q_start,
            BLOCK_T=_SCALAR_BLOCK_T,
            num_warps=_SCALAR_NUM_WARPS,
        )
        return
    starts = bucket.doc_starts.tolist()
    lens = bucket.doc_lens.tolist()
    for g, (start, length) in enumerate(zip(starts, lens, strict=True)):
        valid = min(tile_len, max(0, length - q_start))
        if valid > 0:
            flat_start = start + q_start
            b = flat_start // seq_len
            s = flat_start % seq_len
            dst[b, :, s : s + valid] = src[g, :, :valid]


def _allowed_bucket_mask(
    doc_lens: torch.Tensor,
    q_tile: int,
    k_len: int,
    q_start: int,
    causal: bool,
) -> torch.Tensor:
    q_abs = torch.arange(q_start, q_start + q_tile, device=doc_lens.device, dtype=torch.int32)[None, :, None]
    k_pos = torch.arange(k_len, device=doc_lens.device, dtype=torch.int32)[None, None, :]
    lens = doc_lens[:, None, None]
    valid_q = q_abs < lens
    if causal:
        return valid_q & (k_pos <= q_abs)
    return valid_q & (k_pos < lens)


def _varlen_softmax_forward(
    scores: torch.Tensor,
    doc_lens: torch.Tensor,
    *,
    heads: int,
    q_start: int,
    scale: float,
    causal: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked softmax over ``[G * H, q_tile, k_len]`` scores, returning ``(probs, lse)``."""
    gh, q_tile, k_len = scores.shape
    if _can_run_triton(scores):
        scores_c = scores.contiguous()
        probs = torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        lse = torch.empty((gh, q_tile), dtype=torch.float32, device=scores.device)
        block_k, num_warps = _fwd_launch_config(k_len)
        _varlen_tiled_softmax_forward_kernel[(gh * q_tile,)](
            scores_c,
            doc_lens,
            probs,
            lse,
            heads,
            q_tile,
            k_len,
            q_start,
            scale,
            CAUSAL=causal,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
        return probs, lse
    compute_dtype = torch.promote_types(scores.dtype, torch.float32)
    num_docs = doc_lens.shape[0]
    allowed = _allowed_bucket_mask(doc_lens, q_tile, k_len, q_start, causal)[:, None, :, :]
    scaled = scores.view(num_docs, heads, q_tile, k_len).to(compute_dtype) * scale
    has_keys = allowed.any(dim=-1)
    masked = scaled.masked_fill(~allowed, float("-inf"))
    row_max = masked.amax(dim=-1)
    finite_max = has_keys & (row_max > float("-inf"))
    safe_max = torch.where(finite_max, row_max, 0.0)
    exp_scores = torch.where(
        allowed & finite_max.unsqueeze(-1),
        torch.exp(torch.where(allowed, scaled - safe_max.unsqueeze(-1), float("-inf"))),
        0.0,
    )
    row_sum = exp_scores.sum(dim=-1)
    valid = finite_max & (row_sum > 0.0)
    lse = torch.where(valid, safe_max + torch.log(row_sum.clamp_min(1e-38)), 0.0)
    probs = torch.where(allowed & valid.unsqueeze(-1), exp_scores / row_sum.unsqueeze(-1).clamp_min(1e-38), 0.0)
    return probs.to(out_dtype).view(gh, q_tile, k_len), lse.view(gh, q_tile)


def _varlen_softmax_backward(
    scores: torch.Tensor,
    upstream_scores: torch.Tensor | None,
    lse: torch.Tensor,
    delta: torch.Tensor | None,
    doc_lens: torch.Tensor,
    *,
    heads: int,
    q_start: int,
    scale: float,
    causal: bool,
    writes_probs: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    gh, q_tile, k_len = scores.shape
    if not writes_probs and upstream_scores is None:
        return None, None
    if _can_run_triton(scores):
        scores_c = scores.contiguous()
        upstream_c = None if upstream_scores is None else upstream_scores.contiguous()
        lse_v = lse if lse.stride(1) == 1 else lse.contiguous()
        lse_stride = lse_v.stride(0)
        if delta is None:
            delta_v = None
            delta_stride = 0
        else:
            delta_v = delta if delta.stride(1) == 1 else delta.contiguous()
            delta_stride = delta_v.stride(0)
        probs = torch.empty(scores.shape, dtype=out_dtype, device=scores.device) if writes_probs else None
        d_scores = (
            None if upstream_scores is None else torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        )
        _varlen_tiled_softmax_backward_kernel[(gh * q_tile, triton.cdiv(k_len, _BWD_BLOCK_K))](
            scores_c,
            upstream_c,
            lse_v,
            delta_v,
            doc_lens,
            probs,
            d_scores,
            heads,
            q_tile,
            k_len,
            q_start,
            lse_stride,
            delta_stride,
            scale,
            CAUSAL=causal,
            BLOCK_K=_BWD_BLOCK_K,
            num_warps=_BWD_NUM_WARPS,
        )
        return probs, d_scores
    compute_dtype = torch.promote_types(scores.dtype, torch.float32)
    num_docs = doc_lens.shape[0]
    allowed = _allowed_bucket_mask(doc_lens, q_tile, k_len, q_start, causal)[:, None, :, :]
    scaled = scores.view(num_docs, heads, q_tile, k_len).to(compute_dtype) * scale
    lse_w = lse.view(num_docs, heads, q_tile).to(compute_dtype).unsqueeze(-1)
    probs_wide = torch.where(allowed, torch.exp(torch.where(allowed, scaled - lse_w, float("-inf"))), 0.0)
    probs = probs_wide.to(out_dtype).view(gh, q_tile, k_len) if writes_probs else None
    d_scores = None
    if upstream_scores is not None:
        assert delta is not None
        delta_w = delta.view(num_docs, heads, q_tile).to(compute_dtype).unsqueeze(-1)
        up_w = upstream_scores.view(num_docs, heads, q_tile, k_len).to(compute_dtype)
        d_scores = (
            torch.where(allowed, probs_wide * (up_w - delta_w) * scale, 0.0).to(out_dtype).view(gh, q_tile, k_len)
        )
    return probs, d_scores


def _choose_q_tile_size(num_docs: int, heads: int, padded_len: int) -> int:
    max_by_budget = TILE_SCORES_BUDGET_BYTES // max(1, num_docs * heads * padded_len * _FP32_BYTES)
    if max_by_budget >= padded_len and padded_len <= _MAX_Q_TILE:
        return padded_len
    clamped = max(_MIN_Q_TILE, min(_MAX_Q_TILE, max_by_budget))
    aligned = (clamped // _BUCKET_ALIGNMENT) * _BUCKET_ALIGNMENT
    return min(padded_len, max(_BUCKET_ALIGNMENT, aligned))


def _bucket_tile_softmax_backward(
    q_g: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    do_g: torch.Tensor,
    lse_tile: torch.Tensor,
    delta_tile: torch.Tensor | None,
    doc_lens: torch.Tensor,
    *,
    num_docs: int,
    heads: int,
    tile_len: int,
    k_end: int,
    q_start: int,
    scale: float,
    causal: bool,
    needs_scores_grad: bool,
    needs_value_grad: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Own stack frame so transient fp32 score tensors are freed before the backward GEMMs run."""
    gh = num_docs * heads
    scores = bmm_fp32(q_g, k_g.transpose(1, 2)).view(gh, tile_len, k_end)
    upstream_scores = bmm_fp32(do_g, v_g.transpose(1, 2)).view(gh, tile_len, k_end) if needs_scores_grad else None
    return _varlen_softmax_backward(
        scores,
        upstream_scores,
        lse_tile,
        delta_tile,
        doc_lens,
        heads=heads,
        q_start=q_start,
        scale=scale,
        causal=causal,
        writes_probs=needs_value_grad,
        out_dtype=out_dtype,
    )


def plan_document_buckets(
    cu_seqlens: torch.Tensor,
    *,
    batch_size: int = 1,
    seq_len: int = 0,
) -> tuple[DocumentBucket, ...]:
    """Group ``cu_seqlens`` documents by length into 16-aligned buckets. One host read of ``cu_seqlens`` and one
    device upload of the packed bucket metadata, cached across layers by callers."""
    bounds = cu_seqlens.tolist()
    if len(bounds) < 2 or bounds[0] != 0 or any(b < a for a, b in zip(bounds[:-1], bounds[1:], strict=True)):
        raise ValueError(f"cu_seqlens must be non-decreasing starting at 0, got {bounds[:8]}")
    if seq_len > 0 and bounds[-1] != batch_size * seq_len:
        raise ValueError(f"cu_seqlens ends at {bounds[-1]}, expected batch_size * seq_len = {batch_size * seq_len}")
    device = cu_seqlens.device
    docs = [(start, end - start) for start, end in zip(bounds[:-1], bounds[1:], strict=True) if end > start]
    if not docs:
        return ()

    # Fast path: every batch row is a single already-aligned document (zero gather/scatter copies).
    if (
        seq_len > 0
        and len(docs) == batch_size
        and seq_len % _BUCKET_ALIGNMENT == 0
        and all(start == idx * seq_len and length == seq_len for idx, (start, length) in enumerate(docs))
    ):
        starts_t = torch.arange(0, batch_size * seq_len, seq_len, dtype=torch.int32, device=device)
        lens_t = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        return (DocumentBucket(starts_t, lens_t, seq_len, batch_size, is_identity=True),)

    docs.sort(key=lambda item: item[1], reverse=True)
    raw_groups: list[tuple[int, list[int], list[int]]] = []
    cur_pad = 0
    cur_starts: list[int] = []
    cur_lens: list[int] = []
    for start, length in docs:
        if not cur_starts:
            cur_pad = _align_up(length)
            cur_starts = [start]
            cur_lens = [length]
            continue
        fits_ratio = cur_pad <= _SMALL_BUCKET_CEIL or length >= int(_MIN_FILL_RATIO * cur_pad)
        fits_tokens = (len(cur_starts) + 1) * cur_pad <= _MAX_BUCKET_TOKENS
        if fits_ratio and fits_tokens:
            cur_starts.append(start)
            cur_lens.append(length)
        else:
            raw_groups.append((cur_pad, cur_starts, cur_lens))
            cur_pad = _align_up(length)
            cur_starts = [start]
            cur_lens = [length]
    if cur_starts:
        raw_groups.append((cur_pad, cur_starts, cur_lens))

    # One contiguous H2D upload for all buckets' metadata.
    flat_starts = [s for _, starts, _ in raw_groups for s in starts]
    flat_lens = [n for _, _, lens in raw_groups for n in lens]
    meta = torch.tensor([flat_starts, flat_lens], dtype=torch.int32).to(device=device, non_blocking=True)
    all_starts, all_lens = meta[0], meta[1]

    buckets: list[DocumentBucket] = []
    offset = 0
    for padded_len, starts, _ in raw_groups:
        count = len(starts)
        buckets.append(
            DocumentBucket(
                doc_starts=all_starts[offset : offset + count],
                doc_lens=all_lens[offset : offset + count],
                padded_len=padded_len,
                num_docs=count,
            )
        )
        offset += count
    return tuple(buckets)


class _WideHeadVarlenAttention(torch.autograd.Function):
    """Bucketed Q-tiled Tensor-Core GQA varlen attention saving only ``(query, key, value, out, lse)``."""

    @staticmethod
    def forward(ctx, query, key, value, scale: float, causal: bool, buckets: tuple[DocumentBucket, ...]):
        batch, heads, seq_len, head_dim = query.shape
        kv_heads, v_dim = key.shape[1], value.shape[3]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])
        out = torch.empty((batch, seq_len, heads, v_dim), dtype=value.dtype, device=value.device)
        lse = (
            torch.empty((batch, heads, seq_len), dtype=wide_dtype(query.dtype), device=query.device)
            if records_grad
            else None
        )

        for bucket in buckets:
            g_count, padded_len = bucket.num_docs, bucket.padded_len
            tile_size = _choose_q_tile_size(g_count, heads, padded_len)
            k_b = _bucket_gather(key, bucket, q_start=0, tile_len=padded_len).reshape(
                g_count * kv_heads, padded_len, head_dim
            )
            v_b = _bucket_gather(value, bucket, q_start=0, tile_len=padded_len).reshape(
                g_count * kv_heads, padded_len, v_dim
            )
            for q_start in range(0, padded_len, tile_size):
                q_end = min(q_start + tile_size, padded_len)
                tile_len = q_end - q_start
                k_end = min(padded_len, _align_up(q_end)) if causal else padded_len
                q_tile = _bucket_gather(query, bucket, q_start=q_start, tile_len=tile_len)
                q_g = q_tile.reshape(g_count * kv_heads, group * tile_len, head_dim)
                k_g = k_b[:, :k_end, :]
                v_g = v_b[:, :k_end, :]
                scores = bmm_fp32(q_g, k_g.transpose(1, 2)).view(g_count * heads, tile_len, k_end)
                probs, lse_tile = _varlen_softmax_forward(
                    scores,
                    bucket.doc_lens,
                    heads=heads,
                    q_start=q_start,
                    scale=scale,
                    causal=causal,
                    out_dtype=value.dtype,
                )
                out_g = torch.bmm(probs.view(g_count * kv_heads, group * tile_len, k_end), v_g)
                _bucket_scatter(out_g.view(g_count, heads, tile_len, v_dim), out, bucket, q_start=q_start, bshd=True)
                if records_grad:
                    assert lse is not None
                    _bucket_scatter_scalar(lse_tile.view(g_count, heads, tile_len), lse, bucket, q_start=q_start)

        if records_grad:
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale = scale
            ctx.causal = causal
            ctx.buckets = buckets
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        scale, causal, buckets = ctx.scale, ctx.causal, ctx.buckets
        batch, heads, seq_len, head_dim = query.shape
        kv_heads, v_dim = key.shape[1], value.shape[3]
        group = heads // kv_heads
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        needs_scores_grad = needs_q or needs_k

        if not (needs_q or needs_k or needs_v):
            return None, None, None, None, None, None

        d_query = torch.empty_like(query, memory_format=torch.contiguous_format) if needs_q else None
        d_key = torch.empty_like(key, memory_format=torch.contiguous_format) if needs_k else None
        d_value = torch.empty_like(value, memory_format=torch.contiguous_format) if needs_v else None
        half_cuda = gemm_dtype(query) != torch.float32

        with torch.autocast(grad.device.type, enabled=False):
            grad_val = grad.to(value.dtype)
            delta = _attention_bshd_delta(grad_val, out) if needs_scores_grad else None

            for bucket in buckets:
                g_count, padded_len = bucket.num_docs, bucket.padded_len
                tile_size = _choose_q_tile_size(g_count, heads, padded_len)
                single_tile = tile_size >= padded_len
                k_b = _bucket_gather(key, bucket, q_start=0, tile_len=padded_len).reshape(
                    g_count * kv_heads, padded_len, head_dim
                )
                v_b = _bucket_gather(value, bucket, q_start=0, tile_len=padded_len).reshape(
                    g_count * kv_heads, padded_len, v_dim
                )
                d_key_b = (
                    None
                    if not needs_k or single_tile
                    else torch.zeros(
                        (g_count * kv_heads, padded_len, head_dim), dtype=wide_dtype(key.dtype), device=key.device
                    )
                )
                d_value_b = (
                    None
                    if not needs_v or single_tile
                    else torch.zeros(
                        (g_count * kv_heads, padded_len, v_dim), dtype=wide_dtype(value.dtype), device=value.device
                    )
                )

                for q_start in range(0, padded_len, tile_size):
                    q_end = min(q_start + tile_size, padded_len)
                    tile_len = q_end - q_start
                    k_end = min(padded_len, _align_up(q_end)) if causal else padded_len
                    q_g = _bucket_gather(query, bucket, q_start=q_start, tile_len=tile_len).reshape(
                        g_count * kv_heads, group * tile_len, head_dim
                    )
                    do_g = _bucket_gather(grad_val, bucket, q_start=q_start, tile_len=tile_len, bshd=True).reshape(
                        g_count * kv_heads, group * tile_len, v_dim
                    )
                    k_g = k_b[:, :k_end, :]
                    v_g = v_b[:, :k_end, :]
                    lse_tile = _bucket_gather_scalar(lse, bucket, q_start=q_start, tile_len=tile_len).view(
                        g_count * heads, tile_len
                    )
                    delta_tile = (
                        None
                        if delta is None
                        else _bucket_gather_scalar(delta, bucket, q_start=q_start, tile_len=tile_len).view(
                            g_count * heads, tile_len
                        )
                    )
                    probs, d_scores = _bucket_tile_softmax_backward(
                        q_g,
                        k_g,
                        v_g,
                        do_g,
                        lse_tile,
                        delta_tile,
                        bucket.doc_lens,
                        num_docs=g_count,
                        heads=heads,
                        tile_len=tile_len,
                        k_end=k_end,
                        q_start=q_start,
                        scale=scale,
                        causal=causal,
                        needs_scores_grad=needs_scores_grad,
                        needs_value_grad=needs_v,
                        out_dtype=query.dtype,
                    )
                    if needs_q:
                        assert d_query is not None and d_scores is not None
                        d_scores_g = d_scores.view(g_count * kv_heads, group * tile_len, k_end)
                        dq_tile = (
                            torch.bmm(d_scores_g, k_g)
                            if d_scores_g.dtype == k_g.dtype == query.dtype
                            else bmm_fp32(d_scores_g, k_g).to(query.dtype)
                        )
                        _bucket_scatter(
                            dq_tile.view(g_count, heads, tile_len, head_dim), d_query, bucket, q_start=q_start
                        )
                    if needs_k:
                        assert d_scores is not None
                        d_scores_g = d_scores.view(g_count * kv_heads, group * tile_len, k_end)
                        if single_tile:
                            d_key_b = (
                                torch.bmm(d_scores_g.transpose(1, 2), q_g)
                                if half_cuda and d_scores_g.dtype == q_g.dtype == key.dtype
                                else bmm_fp32(d_scores_g.transpose(1, 2), q_g)
                            )
                        else:
                            assert d_key_b is not None
                            bmm_fp32(d_scores_g.transpose(1, 2), q_g, out=d_key_b[:, :k_end])
                    if needs_v:
                        assert probs is not None
                        probs_g = probs.view(g_count * kv_heads, group * tile_len, k_end)
                        if single_tile:
                            d_value_b = (
                                torch.bmm(probs_g.transpose(1, 2), do_g)
                                if half_cuda and probs_g.dtype == do_g.dtype == value.dtype
                                else bmm_fp32(probs_g.transpose(1, 2), do_g)
                            )
                        else:
                            assert d_value_b is not None
                            bmm_fp32(probs_g.transpose(1, 2), do_g, out=d_value_b[:, :k_end])

                if needs_k:
                    assert d_key is not None and d_key_b is not None
                    _bucket_scatter(d_key_b.view(g_count, kv_heads, padded_len, head_dim), d_key, bucket, q_start=0)
                if needs_v:
                    assert d_value is not None and d_value_b is not None
                    _bucket_scatter(d_value_b.view(g_count, kv_heads, padded_len, v_dim), d_value, bucket, q_start=0)

        return d_query, d_key, d_value, None, None, None


def wide_head_varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    *,
    causal: bool,
    buckets: tuple[DocumentBucket, ...] | None = None,
) -> torch.Tensor:
    """Bucketed Q-tiled Tensor-Core GQA varlen attention on ``[B, H, S, D]`` / ``[B, kv_H, S, D]`` /
    ``[B, kv_H, S, Dv]``, returning ``[B, S, H, Dv]``. ``cu_seqlens`` holds int32 flattened document bounds over
    ``B * S`` tokens."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(f"query, key and value must be 4-D tensors, got {query.ndim}-D, {key.ndim}-D, {value.ndim}-D")
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        raise ValueError("query, key and value must share batch size")
    if query.shape[2] != key.shape[2] or query.shape[2] != value.shape[2]:
        raise ValueError("wide_head_varlen_attention requires equal query/key/value sequence lengths")
    if key.shape[1] != value.shape[1] or query.shape[1] % key.shape[1] != 0:
        raise ValueError(
            f"query heads ({query.shape[1]}) must be a multiple of KV heads ({key.shape[1]}, {value.shape[1]})"
        )
    if query.shape[2] == 0:
        return torch.empty((query.shape[0], 0, query.shape[1], value.shape[3]), dtype=value.dtype, device=value.device)
    if buckets is None:
        buckets = plan_document_buckets(cu_seqlens, batch_size=query.shape[0], seq_len=query.shape[2])
    query, key, value = to_autocast_dtype(query, key, value)
    if not (query.dtype == key.dtype == value.dtype):
        common = torch.promote_types(query.dtype, torch.promote_types(key.dtype, value.dtype))
        query, key, value = query.to(common), key.to(common), value.to(common)
    with torch.autocast(query.device.type, enabled=False):
        return _WideHeadVarlenAttention.apply(query, key, value, scale, causal, buckets)


def warm_wide_head_tiled_kernels(dtype: torch.dtype, device: torch.device) -> None:
    """Pre-compile every Triton kernel variant used by :func:`wide_head_varlen_attention` for ``dtype`` so no rank
    compiles a binary mid-step."""
    if not _HAS_TRITON or device.type != "cuda" or dtype not in _SUPPORTED_TRITON_DTYPES:
        return
    side = _WARM_SIDE
    bshd = torch.zeros((1, side, 1, side), dtype=dtype, device=device)
    bhsd = torch.zeros((1, 1, side, side), dtype=dtype, device=device)
    bhsd_f32 = torch.zeros((1, 1, side, side), dtype=torch.float32, device=device)
    lse_buf = torch.zeros((1, 1, side), dtype=torch.float32, device=device)
    starts = torch.zeros((1,), dtype=torch.int32, device=device)
    lens = torch.full((1,), side, dtype=torch.int32, device=device)
    bucket = DocumentBucket(doc_starts=starts, doc_lens=lens, padded_len=side, num_docs=1, is_identity=False)

    _attention_bshd_delta(bshd, bshd)
    _bucket_gather(bhsd, bucket, q_start=0, tile_len=side, bshd=False)
    _bucket_gather(bshd, bucket, q_start=0, tile_len=side, bshd=True)
    _bucket_scatter(bhsd, bhsd, bucket, q_start=0, bshd=False)
    _bucket_scatter(bhsd_f32, bhsd, bucket, q_start=0, bshd=False)
    _bucket_scatter(bhsd, bshd, bucket, q_start=0, bshd=True)
    _bucket_gather_scalar(lse_buf, bucket, q_start=0, tile_len=side)
    _bucket_scatter_scalar(lse_buf, lse_buf, bucket, q_start=0)

    scores = torch.zeros((1, side, side), dtype=torch.float32, device=device)
    probs = torch.empty((1, side, side), dtype=dtype, device=device)
    lse = torch.zeros((1, side), dtype=torch.float32, device=device)
    for causal in (True, False):
        for block_k, num_warps in _FWD_LAUNCH_BUCKETS:
            _varlen_tiled_softmax_forward_kernel[(side,)](
                scores,
                lens,
                probs,
                lse,
                1,
                side,
                side,
                0,
                1.0,
                CAUSAL=causal,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        for upstream, delta, writes_probs in (
            (scores, lse, True),
            (scores, lse, False),
            (None, None, True),
        ):
            _varlen_softmax_backward(
                scores,
                upstream,
                lse,
                delta,
                lens,
                heads=1,
                q_start=0,
                scale=1.0,
                causal=causal,
                writes_probs=writes_probs,
                out_dtype=dtype,
            )


__all__ = [
    "GEMM_ALIGNMENT",
    "TILE_SCORES_BUDGET_BYTES",
    "DocumentBucket",
    "plan_document_buckets",
    "warm_wide_head_tiled_kernels",
    "wide_head_varlen_attention",
]
