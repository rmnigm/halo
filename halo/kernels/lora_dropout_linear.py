"""Stateless 4-wide Philox-seeded fused Triton kernels for grouped LoRA ``dropout + lora_A`` forward, ``dW_A``
backward, and in-place ``dx_base += dropout_bwd(d_ha @ W_A)`` backward. Reads ``x`` and updates ``dx_base`` once
across 1..3 LoRA branches with 64-bit Philox offsets, no saved dropout mask, and no atomics."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_BRANCHES = 3
_MAX_RANK = 128
_MIN_DOT_DIM = 16
_DEFAULT_WARMUP_RANKS = (8, 16, 32, 64)
_DEFAULT_WARMUP_BRANCH_COUNTS = (1, 2, 3)
# CTA targets sized to deliver >= 2 full waves on H100 (132 SMs), B200 (148 SMs), and RTX PRO 6000 (188 SMs).
_FWD_TARGET_CTAS = 384
_FWD_MAX_SPLIT_K = 8
_DWA_TARGET_CTAS = 384
_DWA_MAX_SPLIT_M = 16
_MAX_SIGNED_I64 = (1 << 63) - 1
_UINT64_MASK = (1 << 64) - 1
_UINT64_MOD = 1 << 64
_INT64_SIGN_BIT = 1 << 63
_UINT32_MOD = 1 << 32
_INT32_SIGN_BIT = 1 << 31


def _triton_jit(*args, **kwargs):
    if _HAS_TRITON:
        return triton.jit(*args, **kwargs)
    if args and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _is_triton_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    knobs = getattr(triton, "knobs", None)
    runtime = getattr(knobs, "runtime", None)
    return bool(getattr(runtime, "interpret", False))


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t.data) is torch.Tensor


def _normalize_seed(seed: int) -> int:
    """Reinterpret any integer seed as signed int64 so all 64 bits reach ``tl.philox`` unchanged."""
    u64 = int(seed) & _UINT64_MASK
    return u64 - _UINT64_MOD if u64 >= _INT64_SIGN_BIT else u64


def _dropout_thresh_i32(p: float) -> int:
    """Signed int32 threshold ``t`` such that ``P(rand_i32 >= t) == 1 - p`` to 1/2^32 resolution."""
    if p <= 0.0:
        return -_INT32_SIGN_BIT
    u32 = min(int(round(p * _UINT32_MOD)), _UINT32_MOD - 1)
    return u32 - _INT32_SIGN_BIT


def _validate_probability(p: float) -> float:
    p_f = float(p)
    if not (0.0 <= p_f < 1.0):
        raise ValueError(f"dropout probability p must be in [0.0, 1.0), got {p}")
    return p_f


def _validate_branch_count(n: int, label: str) -> None:
    if not (1 <= n <= _MAX_BRANCHES):
        raise ValueError(f"{label}: expected 1..{_MAX_BRANCHES} LoRA branches, got {n}")


def _validate_triton_device(tensor: torch.Tensor, label: str) -> None:
    if not _HAS_TRITON:
        raise RuntimeError(f"{label}: Triton is not installed")
    if not tensor.is_cuda and not _is_triton_interpret():
        raise ValueError(f"{label}: expected CUDA tensor (or TRITON_INTERPRET=1), got {tensor.device}")
    if not _is_plain_tensor(tensor):
        raise ValueError(f"{label}: expected a plain torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"{label}: unsupported dtype {tensor.dtype}; expected one of {_SUPPORTED_DTYPES}")


def _ensure_row_major_2d(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim != 2:
        raise ValueError(f"{name}: expected 2D tensor, got shape {tuple(tensor.shape)}")
    return tensor if tensor.stride(1) == 1 else tensor.contiguous()


def _resolve_tile_config(
    max_r: int,
    num_branches: int,
    dtype: torch.dtype,
    *,
    is_dx: bool = False,
) -> tuple[int, int, int, int, int]:
    """Return ``(BM, BK, BLOCK_R, num_warps, num_stages)`` keeping SMEM well within SM120's 101 KB ceiling."""
    block_r = max(_MIN_DOT_DIM, triton.next_power_of_2(max(max_r, 1)))
    is_fp32 = dtype == torch.float32
    block_k = 32 if is_fp32 else 64
    block_m = 32 if (block_r > 64 or (is_fp32 and num_branches == _MAX_BRANCHES)) else 64
    if is_fp32:
        num_warps = 4
        num_stages = 1 if is_dx else 2
    else:
        num_warps = 8 if (num_branches == _MAX_BRANCHES and block_r >= 64) else 4
        # Keep multi-branch SMEM <= 41 KB so SM120 schedules >= 2 CTAs/SM; dx has no loop so needs 1 stage.
        num_stages = 1 if is_dx else (3 if num_branches == 1 else 2)
    return block_m, block_k, block_r, num_warps, num_stages


def _resolve_fwd_split_k(m: int, k: int, block_m: int, block_k: int) -> tuple[int, int]:
    """Return ``(split_k, k_tiles_per_split)``."""
    m_tiles = triton.cdiv(m, block_m)
    k_tiles = triton.cdiv(k, block_k)
    if m_tiles >= _FWD_TARGET_CTAS or k_tiles < 8:
        return 1, k_tiles
    split_k = min(_FWD_MAX_SPLIT_K, k_tiles // 4, triton.cdiv(_FWD_TARGET_CTAS, m_tiles))
    if split_k <= 1:
        return 1, k_tiles
    k_tiles_per_split = triton.cdiv(k_tiles, split_k)
    return triton.cdiv(k_tiles, k_tiles_per_split), k_tiles_per_split


def _resolve_dwa_split_m(m: int, k: int, block_m: int, block_k: int) -> tuple[int, int]:
    """Return ``(split_m, m_tiles_per_split)``."""
    m_tiles = triton.cdiv(m, block_m)
    k_tiles = triton.cdiv(k, block_k)
    if k_tiles >= _DWA_TARGET_CTAS or m_tiles < 4:
        return 1, m_tiles
    split_m = min(_DWA_MAX_SPLIT_M, m_tiles // 2, triton.cdiv(_DWA_TARGET_CTAS, k_tiles))
    if split_m <= 1:
        return 1, m_tiles
    m_tiles_per_split = triton.cdiv(m_tiles, split_m)
    return triton.cdiv(m_tiles, m_tiles_per_split), m_tiles_per_split


# --------------------------------------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit
def _philox_mask_4x(
    seed: tl.int64,
    offs_m_i64,
    k_tile_idx,
    quad_stride: tl.int32,
    row_offset: tl.int64,
    thresh_i32: tl.int32,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """4-wide Philox-4x32-10 keep mask for tile ``[BM, BK]`` (``BK % 4 == 0``), invariant to ``(BM, BK)``."""
    offs_q = k_tile_idx * (BK // 4) + tl.arange(0, BK // 4)
    philox_off = (offs_m_i64[:, None] + row_offset) * quad_stride + offs_q[None, :].to(tl.int64)
    r0, r1, r2, r3 = tl.randint4x(seed, philox_off)
    k0 = r0.to(tl.int32, bitcast=True) >= thresh_i32
    k1 = r1.to(tl.int32, bitcast=True) >= thresh_i32
    k2 = r2.to(tl.int32, bitcast=True) >= thresh_i32
    k3 = r3.to(tl.int32, bitcast=True) >= thresh_i32
    return tl.reshape(tl.join(tl.join(k0, k2), tl.join(k1, k3)), (BM, BK))


@_triton_jit(
    do_not_specialize=[
        "M",
        "quad_stride",
        "r0",
        "r1",
        "r2",
        "stride_h0s",
        "stride_h1s",
        "stride_h2s",
        "seed0",
        "seed1",
        "seed2",
        "row_offset",
        "thresh_i32",
        "inv_keep",
        "k_tiles_per_split",
    ]
)
def _lora_dropout_fwd_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    h0_ptr,
    h1_ptr,
    h2_ptr,
    M: tl.int32,
    K: tl.int32,
    quad_stride: tl.int32,
    r0: tl.int32,
    r1: tl.int32,
    r2: tl.int32,
    stride_xm,
    stride_w0r,
    stride_w1r,
    stride_w2r,
    stride_h0m,
    stride_h1m,
    stride_h2m,
    stride_h0s: tl.int64,
    stride_h1s: tl.int64,
    stride_h2s: tl.int64,
    seed0: tl.int64,
    seed1: tl.int64,
    seed2: tl.int64,
    row_offset: tl.int64,
    thresh_i32: tl.int32,
    inv_keep: tl.float32,
    k_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    HAS_SPLIT_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_m_i64 = offs_m.to(tl.int64)
    offs_r = tl.arange(0, BLOCK_R)
    offs_r_i64 = offs_r.to(tl.int64)
    if not EVEN_R:
        mask_r0 = offs_r < r0
        if NUM_BRANCHES >= 2:
            mask_r1 = offs_r < r1
        if NUM_BRANCHES >= 3:
            mask_r2 = offs_r < r2

    total_k_tiles = tl.cdiv(K, BK)
    if HAS_SPLIT_K:
        pid_k = tl.program_id(1)
        k_tile_start = pid_k * k_tiles_per_split
        n_k_tiles = tl.maximum(0, tl.minimum(k_tiles_per_split, total_k_tiles - k_tile_start))
    else:
        k_tile_start = 0
        n_k_tiles = total_k_tiles

    acc0 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    if NUM_BRANCHES >= 2:
        acc1 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    if NUM_BRANCHES >= 3:
        acc2 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)

    zero_x = tl.zeros((BM, BK), dtype=x_ptr.dtype.element_ty)

    for kt in range(0, n_k_tiles):
        k_tile_idx = k_tile_start + kt
        offs_k = k_tile_idx * BK + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(
            x_ptr + offs_m_i64[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        w0_mask = mask_k[None, :] if EVEN_R else (mask_r0[:, None] & mask_k[None, :])
        w0_tile = tl.load(
            w0_ptr + offs_r_i64[:, None] * stride_w0r + offs_k[None, :],
            mask=w0_mask,
            other=0.0,
        )
        x0 = (
            tl.where(
                _philox_mask_4x(seed0, offs_m_i64, k_tile_idx, quad_stride, row_offset, thresh_i32, BM, BK),
                x_tile,
                zero_x,
            )
            if HAS_DROPOUT
            else x_tile
        )
        acc0 = tl.dot(x0, tl.trans(w0_tile), acc0, input_precision="ieee")

        if NUM_BRANCHES >= 2:
            w1_mask = mask_k[None, :] if EVEN_R else (mask_r1[:, None] & mask_k[None, :])
            w1_tile = tl.load(
                w1_ptr + offs_r_i64[:, None] * stride_w1r + offs_k[None, :],
                mask=w1_mask,
                other=0.0,
            )
            x1 = (
                tl.where(
                    _philox_mask_4x(seed1, offs_m_i64, k_tile_idx, quad_stride, row_offset, thresh_i32, BM, BK),
                    x_tile,
                    zero_x,
                )
                if HAS_DROPOUT
                else x_tile
            )
            acc1 = tl.dot(x1, tl.trans(w1_tile), acc1, input_precision="ieee")

        if NUM_BRANCHES >= 3:
            w2_mask = mask_k[None, :] if EVEN_R else (mask_r2[:, None] & mask_k[None, :])
            w2_tile = tl.load(
                w2_ptr + offs_r_i64[:, None] * stride_w2r + offs_k[None, :],
                mask=w2_mask,
                other=0.0,
            )
            x2 = (
                tl.where(
                    _philox_mask_4x(seed2, offs_m_i64, k_tile_idx, quad_stride, row_offset, thresh_i32, BM, BK),
                    x_tile,
                    zero_x,
                )
                if HAS_DROPOUT
                else x_tile
            )
            acc2 = tl.dot(x2, tl.trans(w2_tile), acc2, input_precision="ieee")

    if HAS_DROPOUT:
        acc0 = acc0 * inv_keep
        if NUM_BRANCHES >= 2:
            acc1 = acc1 * inv_keep
        if NUM_BRANCHES >= 3:
            acc2 = acc2 * inv_keep

    out_dtype = h0_ptr.dtype.element_ty
    if HAS_SPLIT_K:
        pid_k_i64 = pid_k.to(tl.int64)
        h0_base = h0_ptr + pid_k_i64 * stride_h0s
    else:
        h0_base = h0_ptr
    tl.store(
        h0_base + offs_m_i64[:, None] * stride_h0m + offs_r[None, :],
        acc0.to(out_dtype),
        mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r0[None, :]),
    )

    if NUM_BRANCHES >= 2:
        h1_base = h1_ptr + pid_k_i64 * stride_h1s if HAS_SPLIT_K else h1_ptr
        tl.store(
            h1_base + offs_m_i64[:, None] * stride_h1m + offs_r[None, :],
            acc1.to(out_dtype),
            mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r1[None, :]),
        )

    if NUM_BRANCHES >= 3:
        h2_base = h2_ptr + pid_k_i64 * stride_h2s if HAS_SPLIT_K else h2_ptr
        tl.store(
            h2_base + offs_m_i64[:, None] * stride_h2m + offs_r[None, :],
            acc2.to(out_dtype),
            mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r2[None, :]),
        )


@_triton_jit(
    do_not_specialize=[
        "M",
        "quad_stride",
        "r0",
        "r1",
        "r2",
        "stride_dwa0s",
        "stride_dwa1s",
        "stride_dwa2s",
        "seed0",
        "seed1",
        "seed2",
        "row_offset",
        "thresh_i32",
        "inv_keep",
        "m_tiles_per_split",
    ]
)
def _lora_dropout_dwa_kernel(
    x_ptr,
    dha0_ptr,
    dha1_ptr,
    dha2_ptr,
    dwa0_ptr,
    dwa1_ptr,
    dwa2_ptr,
    M: tl.int32,
    K: tl.int32,
    quad_stride: tl.int32,
    r0: tl.int32,
    r1: tl.int32,
    r2: tl.int32,
    stride_xm,
    stride_dha0m,
    stride_dha1m,
    stride_dha2m,
    stride_dwa0r,
    stride_dwa1r,
    stride_dwa2r,
    stride_dwa0s: tl.int64,
    stride_dwa1s: tl.int64,
    stride_dwa2s: tl.int64,
    seed0: tl.int64,
    seed1: tl.int64,
    seed2: tl.int64,
    row_offset: tl.int64,
    thresh_i32: tl.int32,
    inv_keep: tl.float32,
    m_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    HAS_SPLIT_M: tl.constexpr,
    EVEN_R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0)
    offs_k = pid_k * BK + tl.arange(0, BK)
    mask_k = offs_k < K
    offs_r = tl.arange(0, BLOCK_R)
    offs_r_i64 = offs_r.to(tl.int64)
    if not EVEN_R:
        mask_r0 = offs_r < r0
        if NUM_BRANCHES >= 2:
            mask_r1 = offs_r < r1
        if NUM_BRANCHES >= 3:
            mask_r2 = offs_r < r2

    total_m_tiles = tl.cdiv(M, BM)
    if HAS_SPLIT_M:
        pid_s = tl.program_id(1)
        m_tile_start = pid_s * m_tiles_per_split
        n_m_tiles = tl.maximum(0, tl.minimum(m_tiles_per_split, total_m_tiles - m_tile_start))
    else:
        m_tile_start = 0
        n_m_tiles = total_m_tiles

    acc0 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    if NUM_BRANCHES >= 2:
        acc1 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    if NUM_BRANCHES >= 3:
        acc2 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)

    zero_x = tl.zeros((BM, BK), dtype=x_ptr.dtype.element_ty)

    for mt in range(0, n_m_tiles):
        offs_m = (m_tile_start + mt) * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_m_i64 = offs_m.to(tl.int64)
        x_tile = tl.load(
            x_ptr + offs_m_i64[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        dha0_mask = mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r0[None, :])
        dha0_tile = tl.load(
            dha0_ptr + offs_m_i64[:, None] * stride_dha0m + offs_r[None, :],
            mask=dha0_mask,
            other=0.0,
        )
        x0 = (
            tl.where(
                _philox_mask_4x(seed0, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
                x_tile,
                zero_x,
            )
            if HAS_DROPOUT
            else x_tile
        )
        acc0 = tl.dot(tl.trans(dha0_tile), x0, acc0, input_precision="ieee")

        if NUM_BRANCHES >= 2:
            dha1_mask = mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r1[None, :])
            dha1_tile = tl.load(
                dha1_ptr + offs_m_i64[:, None] * stride_dha1m + offs_r[None, :],
                mask=dha1_mask,
                other=0.0,
            )
            x1 = (
                tl.where(
                    _philox_mask_4x(seed1, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
                    x_tile,
                    zero_x,
                )
                if HAS_DROPOUT
                else x_tile
            )
            acc1 = tl.dot(tl.trans(dha1_tile), x1, acc1, input_precision="ieee")

        if NUM_BRANCHES >= 3:
            dha2_mask = mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r2[None, :])
            dha2_tile = tl.load(
                dha2_ptr + offs_m_i64[:, None] * stride_dha2m + offs_r[None, :],
                mask=dha2_mask,
                other=0.0,
            )
            x2 = (
                tl.where(
                    _philox_mask_4x(seed2, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
                    x_tile,
                    zero_x,
                )
                if HAS_DROPOUT
                else x_tile
            )
            acc2 = tl.dot(tl.trans(dha2_tile), x2, acc2, input_precision="ieee")

    if HAS_DROPOUT:
        acc0 = acc0 * inv_keep
        if NUM_BRANCHES >= 2:
            acc1 = acc1 * inv_keep
        if NUM_BRANCHES >= 3:
            acc2 = acc2 * inv_keep

    out_dtype = dwa0_ptr.dtype.element_ty
    if HAS_SPLIT_M:
        pid_s_i64 = pid_s.to(tl.int64)
        dwa0_base = dwa0_ptr + pid_s_i64 * stride_dwa0s
    else:
        dwa0_base = dwa0_ptr
    tl.store(
        dwa0_base + offs_r_i64[:, None] * stride_dwa0r + offs_k[None, :],
        acc0.to(out_dtype),
        mask=mask_k[None, :] if EVEN_R else (mask_r0[:, None] & mask_k[None, :]),
    )

    if NUM_BRANCHES >= 2:
        dwa1_base = dwa1_ptr + pid_s_i64 * stride_dwa1s if HAS_SPLIT_M else dwa1_ptr
        tl.store(
            dwa1_base + offs_r_i64[:, None] * stride_dwa1r + offs_k[None, :],
            acc1.to(out_dtype),
            mask=mask_k[None, :] if EVEN_R else (mask_r1[:, None] & mask_k[None, :]),
        )

    if NUM_BRANCHES >= 3:
        dwa2_base = dwa2_ptr + pid_s_i64 * stride_dwa2s if HAS_SPLIT_M else dwa2_ptr
        tl.store(
            dwa2_base + offs_r_i64[:, None] * stride_dwa2r + offs_k[None, :],
            acc2.to(out_dtype),
            mask=mask_k[None, :] if EVEN_R else (mask_r2[:, None] & mask_k[None, :]),
        )


@_triton_jit(
    do_not_specialize=[
        "M",
        "quad_stride",
        "r0",
        "r1",
        "r2",
        "seed0",
        "seed1",
        "seed2",
        "row_offset",
        "thresh_i32",
        "inv_keep",
    ]
)
def _lora_dropout_dx_kernel(
    dx_ptr,
    dha0_ptr,
    dha1_ptr,
    dha2_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    M: tl.int32,
    K: tl.int32,
    quad_stride: tl.int32,
    r0: tl.int32,
    r1: tl.int32,
    r2: tl.int32,
    stride_dxm,
    stride_dha0m,
    stride_dha1m,
    stride_dha2m,
    stride_w0r,
    stride_w1r,
    stride_w2r,
    seed0: tl.int64,
    seed1: tl.int64,
    seed2: tl.int64,
    row_offset: tl.int64,
    thresh_i32: tl.int32,
    inv_keep: tl.float32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    ACCUMULATE_DX: tl.constexpr,
    EVEN_R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_mk = mask_m[:, None] & mask_k[None, :]
    offs_m_i64 = offs_m.to(tl.int64)
    offs_r = tl.arange(0, BLOCK_R)
    offs_r_i64 = offs_r.to(tl.int64)
    if not EVEN_R:
        mask_r0 = offs_r < r0

    dha0 = tl.load(
        dha0_ptr + offs_m_i64[:, None] * stride_dha0m + offs_r[None, :],
        mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r0[None, :]),
        other=0.0,
    )
    w0 = tl.load(
        w0_ptr + offs_r_i64[:, None] * stride_w0r + offs_k[None, :],
        mask=mask_k[None, :] if EVEN_R else (mask_r0[:, None] & mask_k[None, :]),
        other=0.0,
    )
    if HAS_DROPOUT:
        dot0 = tl.dot(dha0, w0, out_dtype=tl.float32, input_precision="ieee")
        delta = tl.where(
            _philox_mask_4x(seed0, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
            dot0,
            0.0,
        )
    else:
        delta = tl.dot(dha0, w0, out_dtype=tl.float32, input_precision="ieee")

    if NUM_BRANCHES >= 2:
        if not EVEN_R:
            mask_r1 = offs_r < r1
        dha1 = tl.load(
            dha1_ptr + offs_m_i64[:, None] * stride_dha1m + offs_r[None, :],
            mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r1[None, :]),
            other=0.0,
        )
        w1 = tl.load(
            w1_ptr + offs_r_i64[:, None] * stride_w1r + offs_k[None, :],
            mask=mask_k[None, :] if EVEN_R else (mask_r1[:, None] & mask_k[None, :]),
            other=0.0,
        )
        if HAS_DROPOUT:
            dot1 = tl.dot(dha1, w1, out_dtype=tl.float32, input_precision="ieee")
            delta = delta + tl.where(
                _philox_mask_4x(seed1, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
                dot1,
                0.0,
            )
        else:
            delta = tl.dot(dha1, w1, delta, input_precision="ieee")

    if NUM_BRANCHES >= 3:
        if not EVEN_R:
            mask_r2 = offs_r < r2
        dha2 = tl.load(
            dha2_ptr + offs_m_i64[:, None] * stride_dha2m + offs_r[None, :],
            mask=mask_m[:, None] if EVEN_R else (mask_m[:, None] & mask_r2[None, :]),
            other=0.0,
        )
        w2 = tl.load(
            w2_ptr + offs_r_i64[:, None] * stride_w2r + offs_k[None, :],
            mask=mask_k[None, :] if EVEN_R else (mask_r2[:, None] & mask_k[None, :]),
            other=0.0,
        )
        if HAS_DROPOUT:
            dot2 = tl.dot(dha2, w2, out_dtype=tl.float32, input_precision="ieee")
            delta = delta + tl.where(
                _philox_mask_4x(seed2, offs_m_i64, pid_k, quad_stride, row_offset, thresh_i32, BM, BK),
                dot2,
                0.0,
            )
        else:
            delta = tl.dot(dha2, w2, delta, input_precision="ieee")

    if HAS_DROPOUT:
        delta = delta * inv_keep

    dx_ptrs = dx_ptr + offs_m_i64[:, None] * stride_dxm + offs_k[None, :]
    if ACCUMULATE_DX:
        dx_cur = tl.load(dx_ptrs, mask=mask_mk, other=0.0).to(tl.float32)
        out = dx_cur + delta
    else:
        out = delta
    tl.store(dx_ptrs, out.to(dx_ptr.dtype.element_ty), mask=mask_mk)


# --------------------------------------------------------------------------------------------------------------------
# Internal launch helpers
# --------------------------------------------------------------------------------------------------------------------


def _pad3(items: Sequence) -> tuple:
    if len(items) == 1:
        return (items[0], items[0], items[0])
    if len(items) == 2:
        return (items[0], items[1], items[0])
    return (items[0], items[1], items[2])


def _launch_fwd(
    x_2d: torch.Tensor,
    w_a_list: tuple[torch.Tensor, ...],
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    *,
    split_k_override: int | None = None,
) -> tuple[torch.Tensor, ...]:
    m, k = x_2d.shape
    num_branches = len(w_a_list)
    ranks = tuple(w.shape[0] for w in w_a_list)
    if m == 0:
        return tuple(torch.empty((0, r), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)
    if k == 0:
        return tuple(torch.zeros((m, r), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)

    block_m, block_k, block_r, num_warps, num_stages = _resolve_tile_config(max(ranks), num_branches, x_2d.dtype)
    even_r = all(r == block_r for r in ranks)
    k_tiles = triton.cdiv(k, block_k)
    if split_k_override is None:
        split_k, k_tiles_per_split = _resolve_fwd_split_k(m, k, block_m, block_k)
    elif split_k_override <= 1:
        split_k, k_tiles_per_split = 1, k_tiles
    else:
        split_k = split_k_override
        k_tiles_per_split = max(1, triton.cdiv(k_tiles, split_k))

    has_dropout = p > 0.0
    thresh_i32 = _dropout_thresh_i32(p)
    inv_keep = 1.0 / (1.0 - p) if has_dropout else 1.0
    has_split_k = split_k > 1
    quad_stride = (k + 3) // 4

    if has_split_k:
        bufs = tuple(torch.empty((split_k, m, r), device=x_2d.device, dtype=torch.float32) for r in ranks)
        h_strides_m = tuple(b.stride(1) for b in bufs)
        h_strides_s = tuple(b.stride(0) for b in bufs)
    else:
        bufs = tuple(torch.empty((m, r), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)
        h_strides_m = tuple(b.stride(0) for b in bufs)
        h_strides_s = (0,) * num_branches

    w0, w1, w2 = _pad3(w_a_list)
    h0, h1, h2 = _pad3(bufs)
    r0, r1, r2 = _pad3(ranks)
    sw0, sw1, sw2 = _pad3(tuple(w.stride(0) for w in w_a_list))
    shm0, shm1, shm2 = _pad3(h_strides_m)
    shs0, shs1, shs2 = _pad3(h_strides_s)
    s0, s1, s2 = _pad3(tuple(_normalize_seed(s) for s in seeds))

    grid = (triton.cdiv(m, block_m), split_k)
    _lora_dropout_fwd_kernel[grid](
        x_2d,
        w0,
        w1,
        w2,
        h0,
        h1,
        h2,
        m,
        k,
        quad_stride,
        r0,
        r1,
        r2,
        x_2d.stride(0),
        sw0,
        sw1,
        sw2,
        shm0,
        shm1,
        shm2,
        shs0,
        shs1,
        shs2,
        s0,
        s1,
        s2,
        row_offset,
        thresh_i32,
        inv_keep,
        k_tiles_per_split,
        NUM_BRANCHES=num_branches,
        HAS_DROPOUT=has_dropout,
        HAS_SPLIT_K=has_split_k,
        EVEN_R=even_r,
        BM=block_m,
        BK=block_k,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if has_split_k:
        return tuple(b.sum(dim=0).to(x_2d.dtype) for b in bufs)
    return bufs


def _launch_dwa(
    x_2d: torch.Tensor,
    d_ha_list: tuple[torch.Tensor, ...],
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    *,
    split_m_override: int | None = None,
) -> tuple[torch.Tensor, ...]:
    m, k = x_2d.shape
    num_branches = len(d_ha_list)
    ranks = tuple(d.shape[1] for d in d_ha_list)
    if k == 0:
        return tuple(torch.empty((r, 0), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)
    if m == 0:
        return tuple(torch.zeros((r, k), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)

    block_m, block_k, block_r, num_warps, num_stages = _resolve_tile_config(max(ranks), num_branches, x_2d.dtype)
    even_r = all(r == block_r for r in ranks)
    m_tiles = triton.cdiv(m, block_m)
    if split_m_override is None:
        split_m, m_tiles_per_split = _resolve_dwa_split_m(m, k, block_m, block_k)
    elif split_m_override <= 1:
        split_m, m_tiles_per_split = 1, m_tiles
    else:
        split_m = split_m_override
        m_tiles_per_split = max(1, triton.cdiv(m_tiles, split_m))

    has_dropout = p > 0.0
    thresh_i32 = _dropout_thresh_i32(p)
    inv_keep = 1.0 / (1.0 - p) if has_dropout else 1.0
    has_split_m = split_m > 1
    quad_stride = (k + 3) // 4

    if has_split_m:
        bufs = tuple(torch.empty((split_m, r, k), device=x_2d.device, dtype=torch.float32) for r in ranks)
        dwa_strides_r = tuple(b.stride(1) for b in bufs)
        dwa_strides_s = tuple(b.stride(0) for b in bufs)
    else:
        bufs = tuple(torch.empty((r, k), device=x_2d.device, dtype=x_2d.dtype) for r in ranks)
        dwa_strides_r = tuple(b.stride(0) for b in bufs)
        dwa_strides_s = (0,) * num_branches

    dha0, dha1, dha2 = _pad3(d_ha_list)
    dwa0, dwa1, dwa2 = _pad3(bufs)
    r0, r1, r2 = _pad3(ranks)
    sdha0, sdha1, sdha2 = _pad3(tuple(d.stride(0) for d in d_ha_list))
    sdwar0, sdwar1, sdwar2 = _pad3(dwa_strides_r)
    sdwas0, sdwas1, sdwas2 = _pad3(dwa_strides_s)
    s0, s1, s2 = _pad3(tuple(_normalize_seed(s) for s in seeds))

    grid = (triton.cdiv(k, block_k), split_m)
    _lora_dropout_dwa_kernel[grid](
        x_2d,
        dha0,
        dha1,
        dha2,
        dwa0,
        dwa1,
        dwa2,
        m,
        k,
        quad_stride,
        r0,
        r1,
        r2,
        x_2d.stride(0),
        sdha0,
        sdha1,
        sdha2,
        sdwar0,
        sdwar1,
        sdwar2,
        sdwas0,
        sdwas1,
        sdwas2,
        s0,
        s1,
        s2,
        row_offset,
        thresh_i32,
        inv_keep,
        m_tiles_per_split,
        NUM_BRANCHES=num_branches,
        HAS_DROPOUT=has_dropout,
        HAS_SPLIT_M=has_split_m,
        EVEN_R=even_r,
        BM=block_m,
        BK=block_k,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if has_split_m:
        return tuple(b.sum(dim=0).to(x_2d.dtype) for b in bufs)
    return bufs


def _launch_dx(
    dx_out: torch.Tensor,
    d_ha_list: tuple[torch.Tensor, ...],
    w_a_list: tuple[torch.Tensor, ...],
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    *,
    accumulate: bool,
) -> torch.Tensor:
    m, k = dx_out.shape
    if m == 0 or k == 0:
        return dx_out

    num_branches = len(w_a_list)
    ranks = tuple(w.shape[0] for w in w_a_list)
    block_m, block_k, block_r, num_warps, num_stages = _resolve_tile_config(
        max(ranks), num_branches, dx_out.dtype, is_dx=True
    )
    even_r = all(r == block_r for r in ranks)
    has_dropout = p > 0.0
    thresh_i32 = _dropout_thresh_i32(p)
    inv_keep = 1.0 / (1.0 - p) if has_dropout else 1.0
    quad_stride = (k + 3) // 4

    dha0, dha1, dha2 = _pad3(d_ha_list)
    w0, w1, w2 = _pad3(w_a_list)
    r0, r1, r2 = _pad3(ranks)
    sdha0, sdha1, sdha2 = _pad3(tuple(d.stride(0) for d in d_ha_list))
    sw0, sw1, sw2 = _pad3(tuple(w.stride(0) for w in w_a_list))
    s0, s1, s2 = _pad3(tuple(_normalize_seed(s) for s in seeds))

    grid = (triton.cdiv(m, block_m), triton.cdiv(k, block_k))
    _lora_dropout_dx_kernel[grid](
        dx_out,
        dha0,
        dha1,
        dha2,
        w0,
        w1,
        w2,
        m,
        k,
        quad_stride,
        r0,
        r1,
        r2,
        dx_out.stride(0),
        sdha0,
        sdha1,
        sdha2,
        sw0,
        sw1,
        sw2,
        s0,
        s1,
        s2,
        row_offset,
        thresh_i32,
        inv_keep,
        NUM_BRANCHES=num_branches,
        HAS_DROPOUT=has_dropout,
        ACCUMULATE_DX=accumulate,
        EVEN_R=even_r,
        BM=block_m,
        BK=block_k,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dx_out


# --------------------------------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------------------------------


def sample_lora_dropout_seeds(
    num_branches: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[int, ...]:
    """Draw ``num_branches`` 63-bit integer seeds on CPU without synchronizing the CUDA stream. Respects
    ``torch.manual_seed`` and PyTorch activation checkpointing's CPU RNG state preservation."""
    _validate_branch_count(num_branches, "sample_lora_dropout_seeds")
    raw = torch.randint(0, _MAX_SIGNED_I64, (num_branches,), dtype=torch.int64, device="cpu", generator=generator)
    return tuple(int(v) for v in raw.tolist())


def supports_fused_lora_dropout_linear(
    x_2d: torch.Tensor,
    w_a_list: Sequence[torch.Tensor],
    p: float = 0.0,
) -> bool:
    """True when ``(x_2d, w_a_list, p)`` can run on the fused CUDA Triton (or ``TRITON_INTERPRET=1``)
    ``dropout + lora_A`` kernels."""
    if not _HAS_TRITON or not (0.0 <= float(p) < 1.0):
        return False
    if not (1 <= len(w_a_list) <= _MAX_BRANCHES):
        return False
    interpret = _is_triton_interpret()
    if (
        (not x_2d.is_cuda and not interpret)
        or not _is_plain_tensor(x_2d)
        or x_2d.ndim != 2
        or x_2d.stride(1) != 1
        or x_2d.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    k = x_2d.shape[1]
    for w_a in w_a_list:
        if (
            (not w_a.is_cuda and not interpret)
            or not _is_plain_tensor(w_a)
            or w_a.device != x_2d.device
            or w_a.dtype != x_2d.dtype
            or w_a.ndim != 2
            or w_a.stride(1) != 1
            or w_a.shape[1] != k
            or not (1 <= w_a.shape[0] <= _MAX_RANK)
        ):
            return False
    return True


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Fused ``(dropout(x_2d, p, seed_i) @ w_a_i.T)`` across 1..3 branches, reading ``x_2d`` once."""
    p_f = _validate_probability(p)
    _validate_branch_count(len(w_a_list), "fused_dropout_lora_a_fwd")
    if len(seeds) != len(w_a_list):
        raise ValueError(f"fused_dropout_lora_a_fwd: got {len(seeds)} seeds for {len(w_a_list)} branches")
    _validate_triton_device(x_2d, "fused_dropout_lora_a_fwd")
    x_2d = _ensure_row_major_2d(x_2d, "x_2d")
    _, k = x_2d.shape
    checked_w: list[torch.Tensor] = []
    for idx, w_a in enumerate(w_a_list):
        _validate_triton_device(w_a, f"w_a[{idx}]")
        w_a = _ensure_row_major_2d(w_a, f"w_a[{idx}]")
        if w_a.device != x_2d.device or w_a.dtype != x_2d.dtype:
            raise ValueError(
                f"w_a[{idx}] ({w_a.device}, {w_a.dtype}) does not match x_2d ({x_2d.device}, {x_2d.dtype})"
            )
        if w_a.shape[1] != k:
            raise ValueError(f"w_a[{idx}] inner dim {w_a.shape[1]} does not match x_2d K={k}")
        if not (1 <= w_a.shape[0] <= _MAX_RANK):
            raise ValueError(f"w_a[{idx}] rank {w_a.shape[0]} outside supported 1..{_MAX_RANK}")
        checked_w.append(w_a)
    return _launch_fwd(x_2d, tuple(checked_w), p_f, tuple(seeds), int(row_offset))


def fused_dropout_lora_a_dwa(
    x_2d: torch.Tensor,
    d_ha_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Fused ``dW_A_i = d_ha_i.T @ dropout(x_2d, p, seed_i)`` across 1..3 branches using exact Philox replay."""
    p_f = _validate_probability(p)
    _validate_branch_count(len(d_ha_list), "fused_dropout_lora_a_dwa")
    if len(seeds) != len(d_ha_list):
        raise ValueError(f"fused_dropout_lora_a_dwa: got {len(seeds)} seeds for {len(d_ha_list)} branches")
    _validate_triton_device(x_2d, "fused_dropout_lora_a_dwa")
    x_2d = _ensure_row_major_2d(x_2d, "x_2d")
    m, _ = x_2d.shape
    checked_dha: list[torch.Tensor] = []
    for idx, d_ha in enumerate(d_ha_list):
        _validate_triton_device(d_ha, f"d_ha[{idx}]")
        d_ha = _ensure_row_major_2d(d_ha, f"d_ha[{idx}]")
        if d_ha.device != x_2d.device or d_ha.dtype != x_2d.dtype:
            raise ValueError(
                f"d_ha[{idx}] ({d_ha.device}, {d_ha.dtype}) does not match x_2d ({x_2d.device}, {x_2d.dtype})"
            )
        if d_ha.shape[0] != m:
            raise ValueError(f"d_ha[{idx}] row count {d_ha.shape[0]} does not match x_2d M={m}")
        if not (1 <= d_ha.shape[1] <= _MAX_RANK):
            raise ValueError(f"d_ha[{idx}] rank {d_ha.shape[1]} outside supported 1..{_MAX_RANK}")
        checked_dha.append(d_ha)
    return _launch_dwa(x_2d, tuple(checked_dha), p_f, tuple(seeds), int(row_offset))


def _validate_dx_inputs(
    dx_shape: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    seeds: Sequence[int],
    label: str,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    n = len(w_a_list)
    _validate_branch_count(n, label)
    if len(d_ha_list) != n or len(seeds) != n:
        raise ValueError(f"{label}: mismatched lengths d_ha={len(d_ha_list)}, w_a={n}, seeds={len(seeds)}")
    m, k = dx_shape
    checked_dha: list[torch.Tensor] = []
    checked_w: list[torch.Tensor] = []
    for idx, (d_ha, w_a) in enumerate(zip(d_ha_list, w_a_list, strict=True)):
        _validate_triton_device(d_ha, f"d_ha[{idx}]")
        _validate_triton_device(w_a, f"w_a[{idx}]")
        d_ha = _ensure_row_major_2d(d_ha, f"d_ha[{idx}]")
        w_a = _ensure_row_major_2d(w_a, f"w_a[{idx}]")
        if d_ha.device != device or d_ha.dtype != dtype or w_a.device != device or w_a.dtype != dtype:
            raise ValueError(f"{label}: branch {idx} device/dtype mismatch with ({device}, {dtype})")
        if d_ha.shape[0] != m or w_a.shape[1] != k or d_ha.shape[1] != w_a.shape[0]:
            raise ValueError(
                f"{label}: branch {idx} shapes d_ha={tuple(d_ha.shape)}, w_a={tuple(w_a.shape)} "
                f"incompatible with dx={dx_shape}"
            )
        if not (1 <= w_a.shape[0] <= _MAX_RANK):
            raise ValueError(f"{label}: branch {idx} rank {w_a.shape[0]} outside supported 1..{_MAX_RANK}")
        checked_dha.append(d_ha)
        checked_w.append(w_a)
    return tuple(checked_dha), tuple(checked_w)


def fused_add_dropout_lora_a_dx_(
    dx_base: torch.Tensor,
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
) -> torch.Tensor:
    """In-place ``dx_base += sum_i dropout_bwd(d_ha_i @ w_a_i, p, seed_i)`` in one read-modify-write pass."""
    p_f = _validate_probability(p)
    _validate_triton_device(dx_base, "fused_add_dropout_lora_a_dx_")
    if dx_base.ndim != 2 or dx_base.stride(1) != 1:
        raise ValueError(
            f"fused_add_dropout_lora_a_dx_: dx_base must be 2D with stride(1)==1, "
            f"got shape={tuple(dx_base.shape)}, stride={dx_base.stride()}"
        )
    checked_dha, checked_w = _validate_dx_inputs(
        (dx_base.shape[0], dx_base.shape[1]),
        dx_base.device,
        dx_base.dtype,
        d_ha_list,
        w_a_list,
        seeds,
        "fused_add_dropout_lora_a_dx_",
    )
    return _launch_dx(dx_base, checked_dha, checked_w, p_f, tuple(seeds), int(row_offset), accumulate=True)


def fused_dropout_lora_a_dx(
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
) -> torch.Tensor:
    """Out-of-place ``sum_i dropout_bwd(d_ha_i @ w_a_i, p, seed_i)`` without reading an initial ``dx_base``."""
    p_f = _validate_probability(p)
    _validate_branch_count(len(w_a_list), "fused_dropout_lora_a_dx")
    if not d_ha_list:
        raise ValueError("fused_dropout_lora_a_dx: empty d_ha_list")
    ref_dha, ref_w = d_ha_list[0], w_a_list[0]
    _validate_triton_device(ref_dha, "fused_dropout_lora_a_dx")
    m, k = ref_dha.shape[0], ref_w.shape[1]
    checked_dha, checked_w = _validate_dx_inputs(
        (m, k), ref_dha.device, ref_dha.dtype, d_ha_list, w_a_list, seeds, "fused_dropout_lora_a_dx"
    )
    dx = torch.empty((m, k), device=ref_dha.device, dtype=ref_dha.dtype)
    return _launch_dx(dx, checked_dha, checked_w, p_f, tuple(seeds), int(row_offset), accumulate=False)


class _FusedDropoutLoraAGroup(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        p: float,
        seeds: tuple[int, ...],
        row_offset: int,
        *w_a_list: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        outs = fused_dropout_lora_a_fwd(x_2d, w_a_list, p, seeds, row_offset=row_offset)
        need_x = any(w.requires_grad for w in w_a_list)
        need_w = x_2d.requires_grad
        saved: list[torch.Tensor] = []
        x_idx = None
        if need_x:
            x_idx = len(saved)
            saved.append(x_2d)
        w_indices: list[int | None] = []
        for w in w_a_list:
            if need_w:
                w_indices.append(len(saved))
                saved.append(w)
            else:
                w_indices.append(None)
        ctx.save_for_backward(*saved)
        ctx.p = p
        ctx.seeds = seeds
        ctx.row_offset = row_offset
        ctx.x_idx = x_idx
        ctx.w_indices = tuple(w_indices)
        ctx.num_branches = len(w_a_list)
        ctx.x_shape = x_2d.shape
        ctx.x_device = x_2d.device
        ctx.x_dtype = x_2d.dtype
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_h_list: torch.Tensor | None):
        saved = ctx.saved_tensors
        p: float = ctx.p
        seeds: tuple[int, ...] = ctx.seeds
        row_offset: int = ctx.row_offset
        num_branches: int = ctx.num_branches

        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx_dha: list[torch.Tensor] = []
            dx_w: list[torch.Tensor] = []
            dx_seeds: list[int] = []
            for idx in range(num_branches):
                g_h = grad_h_list[idx]
                w_idx = ctx.w_indices[idx]
                if g_h is not None and w_idx is not None:
                    dx_dha.append(g_h)
                    dx_w.append(saved[w_idx])
                    dx_seeds.append(seeds[idx])
            if dx_dha:
                dx = fused_dropout_lora_a_dx(dx_dha, dx_w, p, dx_seeds, row_offset=row_offset)
            else:
                dx = torch.zeros(ctx.x_shape, device=ctx.x_device, dtype=ctx.x_dtype)

        dwa_results: list[torch.Tensor | None] = [None] * num_branches
        dwa_indices: list[int] = []
        dwa_dha: list[torch.Tensor] = []
        dwa_seeds: list[int] = []
        for idx in range(num_branches):
            if ctx.needs_input_grad[4 + idx] and grad_h_list[idx] is not None:
                dwa_indices.append(idx)
                dwa_dha.append(grad_h_list[idx])
                dwa_seeds.append(seeds[idx])
        if dwa_indices:
            assert ctx.x_idx is not None
            x_2d = saved[ctx.x_idx]
            computed = fused_dropout_lora_a_dwa(x_2d, dwa_dha, p, dwa_seeds, row_offset=row_offset)
            for idx, grad_w in zip(dwa_indices, computed, strict=True):
                dwa_results[idx] = grad_w

        return dx, None, None, None, *dwa_results


def fused_dropout_lora_a_group(
    x_2d: torch.Tensor,
    w_a_list: Sequence[torch.Tensor],
    p: float = 0.0,
    training: bool = True,
    *,
    seeds: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    row_offset: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Differentiable grouped ``dropout + lora_A`` across 1..3 branches. Uses the stateless Philox Triton kernels on
    CUDA (or under ``TRITON_INTERPRET=1``) and falls back to eager ``F.dropout`` + ``F.linear`` elsewhere."""
    p_f = _validate_probability(p)
    eff_p = p_f if training else 0.0
    n = len(w_a_list)
    if n == 0:
        return ()

    if not supports_fused_lora_dropout_linear(x_2d, w_a_list, eff_p):
        return tuple(F.linear(F.dropout(x_2d, p=eff_p, training=eff_p > 0.0), w_a) for w_a in w_a_list)

    if seeds is None:
        eff_seeds = sample_lora_dropout_seeds(n, generator=generator) if eff_p > 0.0 else (0,) * n
    else:
        if len(seeds) != n:
            raise ValueError(f"fused_dropout_lora_a_group: got {len(seeds)} seeds for {n} branches")
        eff_seeds = tuple(int(s) for s in seeds)
    return _FusedDropoutLoraAGroup.apply(x_2d, eff_p, eff_seeds, int(row_offset), *w_a_list)


def warm_lora_dropout_linear(
    device: torch.device,
    dtype: torch.dtype,
    *,
    branch_counts: Sequence[int] = (1, 2, 3),
    ranks: Sequence[int] = (64,),
    dropout_modes: Sequence[bool] = (False, True),
    k_values: Sequence[int] = (64,),
) -> None:
    """Pre-compile every forward, ``dW_A`` (split and non-split), and in-place ``dx`` Triton kernel variant for
    ``device`` and ``dtype`` so no variant compiles mid-step. Rank-local."""
    if not _HAS_TRITON or dtype not in _SUPPORTED_DTYPES:
        return
    dev = torch.device(device)
    if dev.type != "cuda" and not _is_triton_interpret():
        return
    if dev.type == "cuda" and not torch.cuda.is_available():
        return

    for k in k_values:
        if k <= 0:
            continue
        x = torch.zeros((2, k), device=dev, dtype=dtype)
        dx = torch.zeros((2, k), device=dev, dtype=dtype)
        for r in ranks:
            if not (1 <= r <= _MAX_RANK):
                continue
            w = torch.zeros((r, k), device=dev, dtype=dtype)
            d_ha = torch.zeros((2, r), device=dev, dtype=dtype)
            for n_branches in branch_counts:
                if not (1 <= n_branches <= _MAX_BRANCHES):
                    continue
                w_tuple = (w,) * n_branches
                dha_tuple = (d_ha,) * n_branches
                for has_dropout in dropout_modes:
                    p = 0.05 if has_dropout else 0.0
                    seeds = tuple(range(1, n_branches + 1)) if has_dropout else (0,) * n_branches
                    for split_k in (1, 2):
                        _launch_fwd(x, w_tuple, p, seeds, 0, split_k_override=split_k)
                    for split_m in (1, 2):
                        _launch_dwa(x, dha_tuple, p, seeds, 0, split_m_override=split_m)
                    _launch_dx(dx, dha_tuple, w_tuple, p, seeds, 0, accumulate=True)


def warm_lora_dropout_kernels(model: nn.Module) -> None:
    """Pre-compile grouped LoRA ``dropout + lora_A`` Triton kernels for ``model``'s CUDA device, dtype, and LoRA
    shapes so no variant compiles mid-step. Rank-local."""
    if not _HAS_TRITON or not torch.cuda.is_available():
        return

    lora_child_ids: set[int] = set()
    for module in model.modules():
        for attr in ("lora_A", "lora_B"):
            sub = getattr(module, attr, None)
            if isinstance(sub, nn.ModuleDict):
                lora_child_ids.update(id(child) for child in sub.values())

    lora_device: torch.device | None = None
    lora_dtype: torch.dtype | None = None
    base_device: torch.device | None = None
    base_dtype: torch.dtype | None = None
    lora_ranks: set[int] = set()
    dropout_modes: set[bool] = set()
    base_unaligned_k = False
    lora_unaligned_k = False

    for module in model.modules():
        if type(module) is nn.Linear and module.bias is None and id(module) not in lora_child_ids:
            w = module.weight
            if w.is_cuda and w.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(w):
                if base_device is None or (base_dtype == torch.float32 and w.dtype != torch.float32):
                    base_device = w.device
                    base_dtype = w.dtype
                if module.in_features > 0 and module.in_features % 16 != 0:
                    base_unaligned_k = True

        lora_a_dict = getattr(module, "lora_A", None)
        lora_drop_dict = getattr(module, "lora_dropout", None)
        if isinstance(lora_a_dict, nn.ModuleDict):
            for adapter_name, lora_a in lora_a_dict.items():
                if type(lora_a) is nn.Linear and lora_a.bias is None:
                    w = lora_a.weight
                    if w.is_cuda and w.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(w):
                        if lora_device is None:
                            lora_device = w.device
                            lora_dtype = w.dtype
                        if 1 <= lora_a.out_features <= _MAX_RANK:
                            lora_ranks.add(int(lora_a.out_features))
                        if lora_a.in_features > 0 and lora_a.in_features % 16 != 0:
                            lora_unaligned_k = True
                        if isinstance(lora_drop_dict, nn.ModuleDict) and adapter_name in lora_drop_dict:
                            drop = lora_drop_dict[adapter_name]
                            dropout_modes.add(False)
                            if type(drop) is nn.Dropout and float(drop.p) > 0.0:
                                dropout_modes.add(True)

    # Prefer the base model's compute dtype (e.g. bf16) over PEFT's fp32 adapter storage dtype, because under bf16
    # autocast the fused LoRA kernel executes in the activation/base dtype.
    device = base_device if base_device is not None else lora_device
    dtype = base_dtype if base_dtype is not None else lora_dtype
    if device is None or dtype is None:
        return

    has_unaligned_k = lora_unaligned_k if lora_ranks else base_unaligned_k
    ranks = tuple(sorted(lora_ranks)) if lora_ranks else _DEFAULT_WARMUP_RANKS
    modes = tuple(sorted(dropout_modes)) if dropout_modes else (False, True)
    k_values = (64, 65) if has_unaligned_k else (64,)
    with torch.no_grad():
        warm_lora_dropout_linear(
            device,
            dtype,
            branch_counts=_DEFAULT_WARMUP_BRANCH_COUNTS,
            ranks=ranks,
            dropout_modes=modes,
            k_values=k_values,
        )
