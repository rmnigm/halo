"""Stateless 8-wide 16-bit Philox-4x32-7 fused Triton kernels for grouped LoRA ``dropout + lora_A`` forward, ``dW_A``
backward (with optional in-register ``X_TRANSFORM`` activation reconstruction), and in-place
``dx_base += dropout_bwd(d_ha @ W_A)`` backward. Reads ``x`` and updates ``dx_base`` once across 1..3 LoRA branches
with no saved dropout mask and no atomics."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

X_SRC_IDENTITY = 0
X_SRC_CENTERED_RMSNORM = 1
X_SRC_PACKED_SILU_MUL = 2
X_SRC_SIGMOID_MUL = 3
X_SRC_PACKED_SILU_MUL_FP8 = 4

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_BRANCHES = 3
_MAX_RANK = 128
_DEFAULT_WARMUP_RANKS = (8, 16, 32, 64)
_DEFAULT_WARMUP_BRANCH_COUNTS = (1, 2, 3)
_SPLIT_REDUCE_BLOCK = 1024
_DX_LARGE_M_THRESHOLD = 8192
_FWD_NO_SPLIT_M_THRESHOLD = 8192
_seed_scratch = torch.empty((_MAX_BRANCHES,), dtype=torch.int64, device="cpu")


def _is_triton_interpret() -> bool:
    return bool(getattr(getattr(getattr(triton, "knobs", None), "runtime", None), "interpret", False))


def is_plain_tensor(t: torch.Tensor) -> bool:
    """True when ``t`` is backed by a plain ``torch.Tensor`` (not a DTensor or tensor subclass)."""
    return type(t.data) is torch.Tensor


def try_view_2d_row_major(tensor: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy 2D view with ``stride(1) == 1``, or ``None`` if reshaping would allocate a copy."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim >= 1 and tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            return None
    return None


def as_2d_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Return a row-major 2D view of ``tensor``, copying only when reshaping is not zero-copy."""
    view = try_view_2d_row_major(tensor)
    return view if view is not None else tensor.contiguous().reshape(-1, tensor.shape[-1])


def _normalize_seed(seed: int) -> int:
    u64 = int(seed) & ((1 << 64) - 1)
    return u64 - (1 << 64) if u64 >= (1 << 63) else u64


def _dropout_thresh_u16(p: float) -> int:
    return 0 if p <= 0.0 else (65536 if p >= 1.0 else min(int(round(p * 65536)), 65535))


def _use_i64_philox_offset(m: int, k: int, block_m: int, block_k: int, row_offset: int) -> bool:
    if row_offset < 0:
        return True
    max_row = row_offset + triton.cdiv(m, block_m) * block_m
    return max_row * ((k + 7) // 8) + triton.cdiv(k, block_k) * (block_k // 8) >= (1 << 31)


def _validate_triton_tensor(tensor: torch.Tensor, label: str, *, dtypes: tuple[torch.dtype, ...] = SUPPORTED_DTYPES) -> None:
    if not tensor.is_cuda and not _is_triton_interpret():
        raise ValueError(f"{label}: expected CUDA tensor (or TRITON_INTERPRET=1), got {tensor.device}")
    if not is_plain_tensor(tensor):
        raise ValueError(f"{label}: expected a plain torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{label}: unsupported dtype {tensor.dtype}; expected one of {dtypes}")


def _ensure_row_major_2d(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim != 2:
        raise ValueError(f"{name}: expected 2D tensor, got shape {tuple(tensor.shape)}")
    return tensor if tensor.stride(1) == 1 else tensor.contiguous()


def _resolve_branch_scales(
    num_branches: int, p: float, scalings: Sequence[float] | None, label: str
) -> tuple[float, ...]:
    inv_keep = 1.0 / (1.0 - p) if p > 0.0 else 1.0
    if scalings is None:
        return (inv_keep,) * num_branches
    if len(scalings) != num_branches:
        raise ValueError(f"{label}: got {len(scalings)} scalings for {num_branches} branches")
    return tuple(inv_keep * float(s) for s in scalings)


@functools.lru_cache(maxsize=128)
def _resolve_tile_config(
    max_r: int,
    num_branches: int,
    dtype: torch.dtype,
    *,
    is_dx: bool = False,
    is_dwa: bool = False,
    x_transform: int = X_SRC_IDENTITY,
    large_m: bool = False,
) -> tuple[int, int, int, int, int]:
    """Return ``(BM, BK, BLOCK_R, num_warps, num_stages)`` within SM120's shared-memory and register limits."""
    block_r = max(16, triton.next_power_of_2(max(max_r, 1)))
    if block_r == 64 and dtype != torch.float32:
        if is_dx:
            if num_branches == 1:
                return 32, 128, block_r, 8, 2
            return (32, 128, block_r, 8, 1) if large_m else (64, 64, block_r, 4, 1)
        if is_dwa:
            stages = (
                1
                if x_transform == X_SRC_PACKED_SILU_MUL_FP8
                else (3 if num_branches == 1 and x_transform != X_SRC_SIGMOID_MUL else 2)
            )
            return 64, 32 if num_branches == 3 else 64, block_r, 4, stages
        return (32, 128, block_r, 4, 2) if num_branches == 1 else (64, 32, block_r, 4, 3)
    is_fwd = not is_dx and not is_dwa
    block_m = 32 if (block_r > 64 or num_branches >= 2) else 64
    if dtype == torch.float32:
        return block_m, 32, block_r, 4, 1 if is_dx else 2
    # fwd B=3 BLOCK_R>=64 uses BK=32 for 0 spills in 4 warps (2 CTAs/SM); fwd B=2 & dwa B=3 use 8 warps at BK=64.
    block_k = 32 if (is_fwd and num_branches == _MAX_BRANCHES and block_r >= 64) else 64
    use_8w = block_r >= 64 and ((is_fwd and num_branches == 2) or (is_dwa and num_branches == _MAX_BRANCHES))
    return block_m, block_k, block_r, 8 if use_8w else 4, 1 if is_dx else (3 if num_branches == 1 else 2)


def _resolve_split(
    outer_tiles: int, inner_tiles: int, target_ctas: int, max_splits: int, min_inner: int, min_per_split: int
) -> tuple[int, int]:
    if outer_tiles >= target_ctas or inner_tiles < min_inner:
        return 1, inner_tiles
    splits = min(max_splits, inner_tiles // min_per_split, triton.cdiv(target_ctas, outer_tiles))
    if splits <= 1:
        return 1, inner_tiles
    tps = triton.cdiv(inner_tiles, splits)
    return triton.cdiv(inner_tiles, tps), tps


@functools.lru_cache(maxsize=256)
def _resolve_fwd_split_k(m: int, k: int, block_m: int, block_k: int) -> tuple[int, int]:
    inner_tiles = triton.cdiv(k, block_k)
    if m >= _FWD_NO_SPLIT_M_THRESHOLD:
        return 1, inner_tiles
    return _resolve_split(triton.cdiv(m, block_m), inner_tiles, 256 if block_m >= 64 else 512, 8, 8, 4)


@functools.lru_cache(maxsize=256)
def _resolve_dwa_split_m(m: int, k: int, block_m: int, block_k: int) -> tuple[int, int]:
    return _resolve_split(triton.cdiv(k, block_k), triton.cdiv(m, block_m), 256, 16, 4, 2)


@triton.jit
def _philox_drop_8x(
    val,
    zero,
    seed: tl.int64,
    offs_m,
    k_tile,
    oct_stride: tl.int32,
    row_offset: tl.int64,
    thresh_u16: tl.int32,
    DROP: tl.constexpr,
    USE_I64: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    if not DROP:
        return val
    offs_o = k_tile * (BK // 8) + tl.arange(0, BK // 8)
    if USE_I64:
        p_off = (offs_m.to(tl.int64)[:, None] + row_offset) * oct_stride + offs_o[None, :].to(tl.int64)
    else:
        p_off = (offs_m[:, None] + row_offset.to(tl.int32)) * oct_stride + offs_o[None, :]
    r0, r1, r2, r3 = tl.randint4x(seed, p_off, n_rounds=7)
    u0, u1 = r0.to(tl.uint32, bitcast=True), r1.to(tl.uint32, bitcast=True)
    u2, u3 = r2.to(tl.uint32, bitcast=True), r3.to(tl.uint32, bitcast=True)
    b0 = tl.join(
        tl.join((u0 & 0xFFFF).to(tl.int32) >= thresh_u16, (u2 & 0xFFFF).to(tl.int32) >= thresh_u16),
        tl.join((u1 & 0xFFFF).to(tl.int32) >= thresh_u16, (u3 & 0xFFFF).to(tl.int32) >= thresh_u16),
    )
    b1 = tl.join(
        tl.join((u0 >> 16).to(tl.int32) >= thresh_u16, (u2 >> 16).to(tl.int32) >= thresh_u16),
        tl.join((u1 >> 16).to(tl.int32) >= thresh_u16, (u3 >> 16).to(tl.int32) >= thresh_u16),
    )
    return tl.where(tl.reshape(tl.join(b0, b1), (BM, BK)), val, zero)


@triton.jit
def _reduce_one_split_branch(in_ptr, out_ptr, n: tl.int64, num_splits: tl.int32, base: tl.int64, BLOCK: tl.constexpr):
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, num_splits):
        acc += tl.load(in_ptr + s * n + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["num_splits"])
def _grouped_split_reduce_cast_kernel(
    in0_ptr,
    in1_ptr,
    in2_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    n0: tl.int64,
    n1: tl.int64,
    n2: tl.int64,
    num_splits: tl.int32,
    NUM_BRANCHES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    base, pid_b = tl.program_id(0).to(tl.int64) * BLOCK, tl.program_id(1)
    if pid_b == 0:
        if base < n0:
            _reduce_one_split_branch(in0_ptr, out0_ptr, n0, num_splits, base, BLOCK)
    elif NUM_BRANCHES >= 2 and pid_b == 1:
        if base < n1:
            _reduce_one_split_branch(in1_ptr, out1_ptr, n1, num_splits, base, BLOCK)
    elif NUM_BRANCHES >= 3:  # noqa: SIM102
        if base < n2:
            _reduce_one_split_branch(in2_ptr, out2_ptr, n2, num_splits, base, BLOCK)


_COMMON_NO_SPEC = ("M", "oct_stride", "r0", "r1", "r2", "seed0", "seed1", "seed2", "row_offset", "thresh_u16")
_FWD_NO_SPEC = [*_COMMON_NO_SPEC, "inv_keep", "k_tiles_per_split"]
_DX_NO_SPEC = [*_COMMON_NO_SPEC, "scale0", "scale1", "scale2"]
_DWA_NO_SPEC = [*_DX_NO_SPEC, "m_tiles_per_split"]


@triton.jit(do_not_specialize=_FWD_NO_SPEC)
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
    oct_stride: tl.int32,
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
    seed0: tl.int64,
    seed1: tl.int64,
    seed2: tl.int64,
    row_offset: tl.int64,
    thresh_u16: tl.int32,
    inv_keep: tl.float32,
    k_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    HAS_SPLIT_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    USE_I64_OFFSET: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = (offs_m < M)[:, None]
    m64 = offs_m.to(tl.int64)[:, None]
    offs_r = tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    if not EVEN_R:
        mr0 = offs_r < r0
        if NUM_BRANCHES >= 2:
            mr1 = offs_r < r1
        if NUM_BRANCHES >= 3:
            mr2 = offs_r < r2

    total_k_tiles = tl.cdiv(K, BK)
    if HAS_SPLIT_K:
        pid_k = tl.program_id(1)
        k_tile_start = pid_k * k_tiles_per_split
        n_k_tiles = tl.maximum(0, tl.minimum(k_tiles_per_split, total_k_tiles - k_tile_start))
    else:
        k_tile_start, n_k_tiles = 0, total_k_tiles

    acc0 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    if NUM_BRANCHES >= 2:
        acc1 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    if NUM_BRANCHES >= 3:
        acc2 = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    z = tl.full((), 0.0, dtype=x_ptr.dtype.element_ty)
    os, ro, th = oct_stride, row_offset, thresh_u16

    for kt in range(0, n_k_tiles):
        ki = k_tile_start + kt
        ok = ki * BK + tl.arange(0, BK)
        k1, mk = ok[None, :], (ok < K)[None, :]
        xt = tl.load(x_ptr + m64 * stride_xm + k1, mask=mm & mk, other=0.0)

        w0 = tl.load(w0_ptr + r64 * stride_w0r + k1, mask=mk if EVEN_R else (mr0[:, None] & mk), other=0.0)
        x0 = _philox_drop_8x(xt, z, seed0, offs_m, ki, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
        acc0 = tl.dot(x0, tl.trans(w0), acc0, input_precision="ieee")
        if NUM_BRANCHES >= 2:
            w1 = tl.load(w1_ptr + r64 * stride_w1r + k1, mask=mk if EVEN_R else (mr1[:, None] & mk), other=0.0)
            x1 = _philox_drop_8x(xt, z, seed1, offs_m, ki, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            acc1 = tl.dot(x1, tl.trans(w1), acc1, input_precision="ieee")
        if NUM_BRANCHES >= 3:
            w2 = tl.load(w2_ptr + r64 * stride_w2r + k1, mask=mk if EVEN_R else (mr2[:, None] & mk), other=0.0)
            x2 = _philox_drop_8x(xt, z, seed2, offs_m, ki, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            acc2 = tl.dot(x2, tl.trans(w2), acc2, input_precision="ieee")

    if HAS_DROPOUT:
        acc0 = acc0 * inv_keep
        if NUM_BRANCHES >= 2:
            acc1 = acc1 * inv_keep
        if NUM_BRANCHES >= 3:
            acc2 = acc2 * inv_keep

    out_dt = h0_ptr.dtype.element_ty
    m_i64 = M.to(tl.int64)
    if HAS_SPLIT_K:
        pk64 = pid_k.to(tl.int64)
    h0_b = h0_ptr + pk64 * (m_i64 * stride_h0m) if HAS_SPLIT_K else h0_ptr
    tl.store(h0_b + m64 * stride_h0m + r_1, acc0.to(out_dt), mask=mm if EVEN_R else (mm & mr0[None, :]))
    if NUM_BRANCHES >= 2:
        h1_b = h1_ptr + pk64 * (m_i64 * stride_h1m) if HAS_SPLIT_K else h1_ptr
        tl.store(h1_b + m64 * stride_h1m + r_1, acc1.to(out_dt), mask=mm if EVEN_R else (mm & mr1[None, :]))
    if NUM_BRANCHES >= 3:
        h2_b = h2_ptr + pk64 * (m_i64 * stride_h2m) if HAS_SPLIT_K else h2_ptr
        tl.store(h2_b + m64 * stride_h2m + r_1, acc2.to(out_dt), mask=mm if EVEN_R else (mm & mr2[None, :]))


@triton.jit(do_not_specialize=_DWA_NO_SPEC)
def _lora_dropout_dwa_kernel(
    x_ptr,
    src1_ptr,
    src2_ptr,
    dha0_ptr,
    dha1_ptr,
    dha2_ptr,
    dwa0_ptr,
    dwa1_ptr,
    dwa2_ptr,
    M: tl.int32,
    K: tl.int32,
    oct_stride: tl.int32,
    r0: tl.int32,
    r1: tl.int32,
    r2: tl.int32,
    stride_xm,
    stride_src1m,
    stride_dha0m,
    stride_dha1m,
    stride_dha2m,
    stride_dwa0r,
    stride_dwa1r,
    stride_dwa2r,
    seed0: tl.int64,
    seed1: tl.int64,
    seed2: tl.int64,
    row_offset: tl.int64,
    thresh_u16: tl.int32,
    scale0: tl.float32,
    scale1: tl.float32,
    scale2: tl.float32,
    m_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    HAS_SPLIT_M: tl.constexpr,
    EVEN_R: tl.constexpr,
    USE_I64_OFFSET: tl.constexpr,
    X_TRANSFORM: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0)
    ok = pid_k * BK + tl.arange(0, BK)
    mask_k = ok < K
    k1, mk = ok[None, :], mask_k[None, :]
    offs_r = tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    if not EVEN_R:
        mr0 = offs_r < r0
        if NUM_BRANCHES >= 2:
            mr1 = offs_r < r1
        if NUM_BRANCHES >= 3:
            mr2 = offs_r < r2

    total_m_tiles = tl.cdiv(M, BM)
    if HAS_SPLIT_M:
        pid_s = tl.program_id(1)
        m_tile_start = pid_s * m_tiles_per_split
        n_m_tiles = tl.maximum(0, tl.minimum(m_tiles_per_split, total_m_tiles - m_tile_start))
    else:
        m_tile_start, n_m_tiles = 0, total_m_tiles

    acc0 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    if NUM_BRANCHES >= 2:
        acc1 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    if NUM_BRANCHES >= 3:
        acc2 = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    compute_dt = dha0_ptr.dtype.element_ty
    z = tl.full((), 0.0, dtype=compute_dt)
    os, ro, th = oct_stride, row_offset, thresh_u16
    if X_TRANSFORM == 1:
        one_plus_w = 1.0 + tl.load(src1_ptr + ok, mask=mask_k, other=0.0).to(tl.float32)

    for mt in range(0, n_m_tiles):
        om = (m_tile_start + mt) * BM + tl.arange(0, BM)
        mask_m = om < M
        mm, om64 = mask_m[:, None], om.to(tl.int64)
        m64, mask_mk = om64[:, None], mm & mk
        if X_TRANSFORM == 0:
            xt = tl.load(x_ptr + m64 * stride_xm + k1, mask=mask_mk, other=0.0)
        elif X_TRANSFORM == 1:
            ht = tl.load(x_ptr + m64 * stride_xm + k1, mask=mask_mk, other=0.0).to(tl.float32)
            rs = tl.load(src2_ptr + om64, mask=mask_m, other=0.0).to(tl.float32)
            xt = ((ht * rs[:, None]) * one_plus_w[None, :]).to(compute_dt)
        elif X_TRANSFORM == 2 or X_TRANSFORM == 4:
            rb = x_ptr + m64 * stride_xm
            gt = tl.load(rb + k1, mask=mask_mk, other=0.0).to(tl.float32)
            ut = tl.load(rb + (K + k1), mask=mask_mk, other=0.0).to(tl.float32)
            if X_TRANSFORM == 4:
                sg = tl.load(src1_ptr + om64 * 2, mask=mask_m, other=0.0)
                su = tl.load(src1_ptr + om64 * 2 + 1, mask=mask_m, other=0.0)
                gt = gt * sg[:, None]
                ut = ut * su[:, None]
            xt = (gt * tl.sigmoid(gt) * ut).to(compute_dt)
        else:
            at = tl.load(x_ptr + m64 * stride_xm + k1, mask=mask_mk, other=0.0).to(tl.float32)
            gt = tl.load(src1_ptr + m64 * stride_src1m + k1, mask=mask_mk, other=0.0).to(tl.float32)
            xt = (at * tl.sigmoid(gt)).to(compute_dt)

        d0 = tl.load(dha0_ptr + m64 * stride_dha0m + r_1, mask=mm if EVEN_R else (mm & mr0[None, :]), other=0.0)
        x0 = _philox_drop_8x(xt, z, seed0, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
        acc0 = tl.dot(tl.trans(d0), x0, acc0, input_precision="ieee")
        if NUM_BRANCHES >= 2:
            d1 = tl.load(dha1_ptr + m64 * stride_dha1m + r_1, mask=mm if EVEN_R else (mm & mr1[None, :]), other=0.0)
            x1 = _philox_drop_8x(xt, z, seed1, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            acc1 = tl.dot(tl.trans(d1), x1, acc1, input_precision="ieee")
        if NUM_BRANCHES >= 3:
            d2 = tl.load(dha2_ptr + m64 * stride_dha2m + r_1, mask=mm if EVEN_R else (mm & mr2[None, :]), other=0.0)
            x2 = _philox_drop_8x(xt, z, seed2, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            acc2 = tl.dot(tl.trans(d2), x2, acc2, input_precision="ieee")

    acc0 = acc0 * scale0
    if NUM_BRANCHES >= 2:
        acc1 = acc1 * scale1
    if NUM_BRANCHES >= 3:
        acc2 = acc2 * scale2

    out_dt = dwa0_ptr.dtype.element_ty
    if HAS_SPLIT_M:
        ps64 = pid_s.to(tl.int64)
    b0 = dwa0_ptr + ps64 * (r0.to(tl.int64) * stride_dwa0r) if HAS_SPLIT_M else dwa0_ptr
    tl.store(b0 + r64 * stride_dwa0r + k1, acc0.to(out_dt), mask=mk if EVEN_R else (mr0[:, None] & mk))
    if NUM_BRANCHES >= 2:
        b1 = dwa1_ptr + ps64 * (r1.to(tl.int64) * stride_dwa1r) if HAS_SPLIT_M else dwa1_ptr
        tl.store(b1 + r64 * stride_dwa1r + k1, acc1.to(out_dt), mask=mk if EVEN_R else (mr1[:, None] & mk))
    if NUM_BRANCHES >= 3:
        b2 = dwa2_ptr + ps64 * (r2.to(tl.int64) * stride_dwa2r) if HAS_SPLIT_M else dwa2_ptr
        tl.store(b2 + r64 * stride_dwa2r + k1, acc2.to(out_dt), mask=mk if EVEN_R else (mr2[:, None] & mk))


@triton.jit(do_not_specialize=_DX_NO_SPEC)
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
    oct_stride: tl.int32,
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
    thresh_u16: tl.int32,
    scale0: tl.float32,
    scale1: tl.float32,
    scale2: tl.float32,
    NUM_BRANCHES: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    ACCUMULATE_DX: tl.constexpr,
    EVEN_R: tl.constexpr,
    USE_I64_OFFSET: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m, pid_k = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    ok = pid_k * BK + tl.arange(0, BK)
    mm, mk, k1 = (om < M)[:, None], (ok < K)[None, :], ok[None, :]
    mask_mk = mm & mk
    m64, offs_r = om.to(tl.int64)[:, None], tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    os, ro, th = oct_stride, row_offset, thresh_u16
    if not EVEN_R:
        mr0 = offs_r < r0

    d0 = tl.load(dha0_ptr + m64 * stride_dha0m + r_1, mask=mm if EVEN_R else (mm & mr0[None, :]), other=0.0)
    w0 = tl.load(w0_ptr + r64 * stride_w0r + k1, mask=mk if EVEN_R else (mr0[:, None] & mk), other=0.0)
    dot0 = tl.dot(d0, w0, out_dtype=tl.float32, input_precision="ieee")
    delta = _philox_drop_8x(dot0, 0.0, seed0, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK) * scale0

    if NUM_BRANCHES >= 2:
        if not EVEN_R:
            mr1 = offs_r < r1
        d1 = tl.load(dha1_ptr + m64 * stride_dha1m + r_1, mask=mm if EVEN_R else (mm & mr1[None, :]), other=0.0)
        w1 = tl.load(w1_ptr + r64 * stride_w1r + k1, mask=mk if EVEN_R else (mr1[:, None] & mk), other=0.0)
        dot1 = tl.dot(d1, w1, out_dtype=tl.float32, input_precision="ieee")
        delta = (
            delta
            + _philox_drop_8x(dot1, 0.0, seed1, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK) * scale1
        )

    if NUM_BRANCHES >= 3:
        if not EVEN_R:
            mr2 = offs_r < r2
        d2 = tl.load(dha2_ptr + m64 * stride_dha2m + r_1, mask=mm if EVEN_R else (mm & mr2[None, :]), other=0.0)
        w2 = tl.load(w2_ptr + r64 * stride_w2r + k1, mask=mk if EVEN_R else (mr2[:, None] & mk), other=0.0)
        dot2 = tl.dot(d2, w2, out_dtype=tl.float32, input_precision="ieee")
        delta = (
            delta
            + _philox_drop_8x(dot2, 0.0, seed2, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK) * scale2
        )

    dx_ptrs = dx_ptr + m64 * stride_dxm + k1
    out = tl.load(dx_ptrs, mask=mask_mk, other=0.0).to(tl.float32) + delta if ACCUMULATE_DX else delta
    tl.store(dx_ptrs, out.to(dx_ptr.dtype.element_ty), mask=mask_mk)


def _pad3(items: Sequence) -> tuple:
    return (items[0], items[1] if len(items) > 1 else items[0], items[2] if len(items) > 2 else items[0])


def _reduce_split_buffers(bufs: tuple[torch.Tensor, ...], out_dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    num_branches = len(bufs)
    outs = tuple(torch.empty(b.shape[1:], device=b.device, dtype=out_dtype) for b in bufs)
    ns = tuple(o.numel() for o in outs)
    if max(ns) == 0:
        return outs
    args = (*_pad3(bufs), *_pad3(outs), *_pad3(ns), bufs[0].shape[0])
    _grouped_split_reduce_cast_kernel[(triton.cdiv(max(ns), _SPLIT_REDUCE_BLOCK), num_branches)](
        *args, NUM_BRANCHES=num_branches, BLOCK=_SPLIT_REDUCE_BLOCK, num_warps=4
    )
    return outs


def _common_launch_meta(
    m: int,
    k: int,
    ranks: tuple[int, ...],
    dtype: torch.dtype,
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    **flags,
):
    bm, bk, br, num_warps, num_stages = _resolve_tile_config(max(ranks), len(ranks), dtype, **flags)
    has_drop = p > 0.0
    shape_args = (m, k, (k + 7) // 8, *_pad3(ranks))
    drop_args = (*_pad3(tuple(_normalize_seed(s) for s in seeds)), row_offset, _dropout_thresh_u16(p))
    kw = {
        "NUM_BRANCHES": len(ranks),
        "HAS_DROPOUT": has_drop,
        "EVEN_R": all(r == br for r in ranks),
        "USE_I64_OFFSET": has_drop and _use_i64_philox_offset(m, k, bm, bk, row_offset),
        "BM": bm,
        "BK": bk,
        "BLOCK_R": br,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }
    return bm, bk, has_drop, shape_args, drop_args, kw


def _alloc_split_bufs(splits: int, shapes: Sequence[tuple[int, int]], dev: torch.device, dt: torch.dtype):
    return tuple(
        torch.empty((splits, *s), device=dev, dtype=torch.float32)
        if splits > 1
        else torch.empty(s, device=dev, dtype=dt)
        for s in shapes
    )


def _unpack_x_source(
    x_source: object,
    device: torch.device,
    m: int,
    *,
    expected_k: int | None = None,
    strict: bool,
) -> tuple[int, int, tuple[torch.Tensor, ...]] | None:
    """Validate and normalize an ``x_source`` tuple into ``(kind, K, saved_tensors)``."""

    def _fail(msg: str) -> None:
        if strict:
            raise ValueError(msg)
        return None

    def _ok_2d(
        t: object, name: str, cols: int | None = None, *, dtypes: tuple[torch.dtype, ...] = SUPPORTED_DTYPES
    ) -> torch.Tensor | None:
        if not isinstance(t, torch.Tensor) or not is_plain_tensor(t) or t.device != device or t.dtype not in dtypes:
            return _fail(f"{name}: expected plain tensor on {device} in {dtypes}")
        if (strict or t.dtype == torch.float8_e4m3fn) and not t.is_cuda and not _is_triton_interpret():
            return _fail(f"{name}: expected CUDA tensor (or TRITON_INTERPRET=1)")
        v = try_view_2d_row_major(t) if not strict else (_ensure_row_major_2d(t, name) if t.ndim == 2 else None)
        if v is None or v.shape[0] != m or (cols is not None and v.shape[1] != cols):
            return _fail(f"{name}: invalid 2D shape for M={m}, K={cols}")
        return v

    if not isinstance(x_source, tuple) or len(x_source) < 2:
        return _fail(f"invalid x_source {x_source!r}")
    kind = int(x_source[0])
    if kind == X_SRC_CENTERED_RMSNORM and len(x_source) == 4:
        h_2d = _ok_2d(x_source[1], "x_source.h", expected_k, dtypes=(*SUPPORTED_DTYPES, torch.float8_e4m3fn))
        w, rstd = x_source[2], x_source[3]
        if (
            h_2d is None
            or not isinstance(w, torch.Tensor)
            or not isinstance(rstd, torch.Tensor)
            or not is_plain_tensor(w)
            or not is_plain_tensor(rstd)
            or w.device != device
            or rstd.device != device
            or w.dtype not in SUPPORTED_DTYPES
            or rstd.dtype != torch.float32
        ):
            return _fail("X_SRC_CENTERED_RMSNORM: invalid w/rstd device or dtype")
        w_1d = w.contiguous() if strict else w
        rstd_1d = rstd.reshape(-1).contiguous() if strict else (rstd.view(m) if rstd.is_contiguous() and rstd.numel() == m else None)
        if rstd_1d is None or not w_1d.is_contiguous() or w_1d.shape != (h_2d.shape[1],) or rstd_1d.shape != (m,):
            return _fail("X_SRC_CENTERED_RMSNORM: invalid w/rstd shape or contiguity")
        return X_SRC_CENTERED_RMSNORM, h_2d.shape[1], (h_2d, w_1d, rstd_1d)
    if kind == X_SRC_PACKED_SILU_MUL and len(x_source) == 2:
        gu_2d = _ok_2d(x_source[1], "x_source.gate_up", None if expected_k is None else 2 * expected_k)
        if gu_2d is None or gu_2d.shape[1] % 2 != 0:
            return _fail("X_SRC_PACKED_SILU_MUL: invalid gate_up shape")
        return X_SRC_PACKED_SILU_MUL, gu_2d.shape[1] // 2, (gu_2d,)
    if kind == X_SRC_PACKED_SILU_MUL_FP8 and len(x_source) == 3:
        gu, scales = x_source[1], x_source[2]
        if (
            not isinstance(gu, torch.Tensor)
            or not isinstance(scales, torch.Tensor)
            or not is_plain_tensor(gu)
            or not is_plain_tensor(scales)
            or not (gu.is_cuda and scales.is_cuda and gu.device == device and scales.device == device)
            or gu.dtype != torch.float8_e4m3fn
            or gu.ndim != 2
            or gu.shape[0] != m
            or gu.shape[1] % 2 != 0
            or (expected_k is not None and gu.shape[1] != 2 * expected_k)
            or gu.stride(1) != 1
            or scales.dtype != torch.float32
            or scales.shape != (m, 2)
            or not scales.is_contiguous()
        ):
            return _fail("X_SRC_PACKED_SILU_MUL_FP8: expected CUDA row-major E4M3 [M, 2*K] and contiguous fp32 [M, 2]")
        return X_SRC_PACKED_SILU_MUL_FP8, gu.shape[1] // 2, (gu, scales)
    if kind == X_SRC_SIGMOID_MUL and len(x_source) == 3:
        a_2d = _ok_2d(x_source[1], "x_source.attn_out", expected_k)
        g_2d = _ok_2d(x_source[2], "x_source.gate", None if a_2d is None else a_2d.shape[1])
        if a_2d is None or g_2d is None:
            return _fail("X_SRC_SIGMOID_MUL: shape or device mismatch")
        return X_SRC_SIGMOID_MUL, a_2d.shape[1], (a_2d, g_2d)
    return _fail(f"invalid x_source kind/arity {kind}/{len(x_source)}")


def prepare_x_source_for_save(
    x_2d: torch.Tensor, x_source: tuple | None, use_triton: bool
) -> tuple[int, tuple[torch.Tensor, ...]]:
    """Validate optional ``x_source`` for activation pruning; returns ``(X_SRC_IDENTITY, ())`` on any unsupported input."""
    m, k = x_2d.shape
    if x_source is None or not use_triton or m == 0 or k == 0:
        return X_SRC_IDENTITY, ()
    unpacked = _unpack_x_source(x_source, x_2d.device, m, expected_k=k, strict=False)
    return (unpacked[0], unpacked[2]) if unpacked is not None else (X_SRC_IDENTITY, ())


def _resolve_dwa_x_source(
    x_2d: torch.Tensor | None, x_source: tuple | None, device: torch.device, dtype: torch.dtype, m: int
) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    if x_source is None:
        if x_2d is None:
            raise ValueError("fused_dropout_lora_a_dwa: either x_2d or x_source must be provided")
        _validate_triton_tensor(x_2d, "x_2d")
        x_2d = _ensure_row_major_2d(x_2d, "x_2d")
        if x_2d.device != device or x_2d.dtype != dtype or x_2d.shape[0] != m:
            raise ValueError(f"x_2d ({x_2d.shape}, {x_2d.dtype}) incompatible with d_ha (M={m}, {dtype})")
        return X_SRC_IDENTITY, x_2d.shape[1], x_2d, x_2d, x_2d, x_2d.stride(0), 0
    unpacked = _unpack_x_source(x_source, device, m, strict=True)
    assert unpacked is not None
    kind, k, tensors = unpacked
    if kind == X_SRC_CENTERED_RMSNORM:
        h_2d, w_1d, rstd_1d = tensors
        return kind, k, h_2d, w_1d, rstd_1d, h_2d.stride(0), 0
    if kind == X_SRC_PACKED_SILU_MUL:
        (gu_2d,) = tensors
        return kind, k, gu_2d, gu_2d, gu_2d, gu_2d.stride(0), 0
    if kind == X_SRC_PACKED_SILU_MUL_FP8:
        gu_2d, scales = tensors
        return kind, k, gu_2d, scales, gu_2d, gu_2d.stride(0), 0
    a_2d, g_2d = tensors
    return kind, k, a_2d, g_2d, a_2d, a_2d.stride(0), g_2d.stride(0)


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
    ranks = tuple(w.shape[0] for w in w_a_list)
    if m == 0 or k == 0:
        return tuple(
            (torch.empty if m == 0 else torch.zeros)((m, r), device=x_2d.device, dtype=x_2d.dtype) for r in ranks
        )
    bm, bk, has_drop, shape_args, drop_args, kw = _common_launch_meta(m, k, ranks, x_2d.dtype, p, seeds, row_offset)
    tot = triton.cdiv(k, bk)
    split_k, k_tps = (
        _resolve_fwd_split_k(m, k, bm, bk)
        if split_k_override is None
        else ((1, tot) if split_k_override <= 1 else (split_k_override, max(1, triton.cdiv(tot, split_k_override))))
    )
    bufs = _alloc_split_bufs(split_k, tuple((m, r) for r in ranks), x_2d.device, x_2d.dtype)
    ptrs = (x_2d, *_pad3(w_a_list), *_pad3(bufs))
    w_st = _pad3(tuple(w.stride(0) for w in w_a_list))
    b_st = _pad3(tuple(b.stride(1 if split_k > 1 else 0) for b in bufs))
    inv_keep = 1.0 / (1.0 - p) if has_drop else 1.0
    _lora_dropout_fwd_kernel[(triton.cdiv(m, bm), split_k)](
        *ptrs, *shape_args, x_2d.stride(0), *w_st, *b_st, *drop_args, inv_keep, k_tps, HAS_SPLIT_K=split_k > 1, **kw
    )
    return _reduce_split_buffers(bufs, x_2d.dtype) if split_k > 1 else bufs


def _launch_dwa(
    x_2d: torch.Tensor | None,
    d_ha_list: tuple[torch.Tensor, ...],
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    *,
    scalings: Sequence[float] | None = None,
    x_source: tuple | None = None,
    split_m_override: int | None = None,
) -> tuple[torch.Tensor, ...]:
    ref_dha = d_ha_list[0]
    m, device, dtype = ref_dha.shape[0], ref_dha.device, ref_dha.dtype
    xt, k, x_ptr, s1_ptr, s2_ptr, sxm, s1m = _resolve_dwa_x_source(x_2d, x_source, device, dtype, m)
    ranks = tuple(d.shape[1] for d in d_ha_list)
    if k == 0 or m == 0:
        return tuple((torch.empty if k == 0 else torch.zeros)((r, k), device=device, dtype=dtype) for r in ranks)
    bm, bk, _, shape_args, drop_args, kw = _common_launch_meta(
        m, k, ranks, dtype, p, seeds, row_offset, is_dwa=True, x_transform=xt
    )
    tot = triton.cdiv(m, bm)
    split_m, m_tps = (
        _resolve_dwa_split_m(m, k, bm, bk)
        if split_m_override is None
        else ((1, tot) if split_m_override <= 1 else (split_m_override, max(1, triton.cdiv(tot, split_m_override))))
    )
    scales = _resolve_branch_scales(len(ranks), p, scalings, "fused_dropout_lora_a_dwa")
    bufs = _alloc_split_bufs(split_m, tuple((r, k) for r in ranks), device, dtype)
    ptrs = (x_ptr, s1_ptr, s2_ptr, *_pad3(d_ha_list), *_pad3(bufs))
    d_st = _pad3(tuple(d.stride(0) for d in d_ha_list))
    b_st = _pad3(tuple(b.stride(1 if split_m > 1 else 0) for b in bufs))
    tail = (*drop_args, *_pad3(scales), m_tps)
    _lora_dropout_dwa_kernel[(triton.cdiv(k, bk), split_m)](
        *ptrs, *shape_args, sxm, s1m, *d_st, *b_st, *tail, HAS_SPLIT_M=split_m > 1, X_TRANSFORM=xt, **kw
    )
    return _reduce_split_buffers(bufs, dtype) if split_m > 1 else bufs


def _launch_dx(
    dx_out: torch.Tensor,
    d_ha_list: tuple[torch.Tensor, ...],
    w_a_list: tuple[torch.Tensor, ...],
    p: float,
    seeds: tuple[int, ...],
    row_offset: int,
    *,
    accumulate: bool,
    scalings: Sequence[float] | None = None,
    large_m_override: bool | None = None,
) -> torch.Tensor:
    m, k = dx_out.shape
    if m == 0 or k == 0:
        return dx_out
    ranks = tuple(w.shape[0] for w in w_a_list)
    large_m = (m >= _DX_LARGE_M_THRESHOLD) if large_m_override is None else large_m_override
    bm, bk, _, shape_args, drop_args, kw = _common_launch_meta(
        m, k, ranks, dx_out.dtype, p, seeds, row_offset, is_dx=True, large_m=large_m
    )
    scales = _resolve_branch_scales(len(ranks), p, scalings, "fused_dropout_lora_a_dx")
    ptrs = (dx_out, *_pad3(d_ha_list), *_pad3(w_a_list))
    d_st, w_st = _pad3(tuple(d.stride(0) for d in d_ha_list)), _pad3(tuple(w.stride(0) for w in w_a_list))
    _lora_dropout_dx_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
        *ptrs, *shape_args, dx_out.stride(0), *d_st, *w_st, *drop_args, *_pad3(scales), ACCUMULATE_DX=accumulate, **kw
    )
    return dx_out


def _validate_call(p: float, n: int, seeds: Sequence[int], label: str) -> float:
    p_f = float(p)
    if not (0.0 <= p_f < 1.0):
        raise ValueError(f"dropout probability p must be in [0.0, 1.0), got {p}")
    if not (1 <= n <= _MAX_BRANCHES):
        raise ValueError(f"{label}: expected 1..{_MAX_BRANCHES} LoRA branches, got {n}")
    if len(seeds) != n:
        raise ValueError(f"{label}: got {len(seeds)} seeds for {n} branches")
    return p_f


def _validate_branch_list(
    tensors: Sequence[torch.Tensor],
    name: str,
    label: str,
    *,
    device: torch.device | None,
    dtype: torch.dtype | None,
    expected_dim: int | None,
    rank_axis: int,
) -> tuple[torch.Tensor, ...]:
    checked, other_axis = [], 1 - rank_axis
    for idx, t in enumerate(tensors):
        _validate_triton_tensor(t, f"{name}[{idx}]")
        t = _ensure_row_major_2d(t, f"{name}[{idx}]")
        if device is None:
            device, dtype, expected_dim = t.device, t.dtype, t.shape[other_axis]
        elif t.device != device or t.dtype != dtype:
            raise ValueError(f"{label}: {name}[{idx}] ({t.device}, {t.dtype}) does not match ({device}, {dtype})")
        if expected_dim is not None and t.shape[other_axis] != expected_dim:
            raise ValueError(f"{label}: {name}[{idx}] dim {t.shape[other_axis]} does not match {expected_dim}")
        if not (1 <= t.shape[rank_axis] <= _MAX_RANK):
            raise ValueError(f"{label}: {name}[{idx}] rank {t.shape[rank_axis]} outside supported 1..{_MAX_RANK}")
        checked.append(t)
    return tuple(checked)


def sample_lora_dropout_seeds(num_branches: int, *, generator: torch.Generator | None = None) -> tuple[int, ...]:
    """Draw ``num_branches`` 63-bit integer seeds on CPU without synchronizing the CUDA stream."""
    if not (1 <= num_branches <= _MAX_BRANCHES):
        raise ValueError(f"sample_lora_dropout_seeds: expected 1..{_MAX_BRANCHES} LoRA branches, got {num_branches}")
    return tuple(_seed_scratch[:num_branches].random_(0, (1 << 63) - 1, generator=generator).tolist())


def supports_fused_lora_dropout_linear(
    x_2d: torch.Tensor, w_a_list: Sequence[torch.Tensor], p: float = 0.0, *, allow_fp32_weights: bool = False
) -> bool:
    """True when ``(x_2d, w_a_list, p)`` can run on the fused CUDA Triton (or ``TRITON_INTERPRET=1``) kernels."""
    if not (0.0 <= float(p) < 1.0) or not (1 <= len(w_a_list) <= _MAX_BRANCHES):
        return False
    interpret = _is_triton_interpret()
    if (
        (not x_2d.is_cuda and not interpret)
        or not is_plain_tensor(x_2d)
        or x_2d.ndim != 2
        or x_2d.stride(1) != 1
        or x_2d.dtype not in SUPPORTED_DTYPES
    ):
        return False
    k, x_dev, x_dt = x_2d.shape[1], x_2d.device, x_2d.dtype
    return all(
        (w.is_cuda or interpret)
        and is_plain_tensor(w)
        and w.device == x_dev
        and (w.dtype == x_dt or (allow_fp32_weights and w.dtype == torch.float32))
        and w.ndim == 2
        and w.stride(1) == 1
        and w.shape[1] == k
        and 1 <= w.shape[0] <= _MAX_RANK
        for w in w_a_list
    )


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor, w_a_list: Sequence[torch.Tensor], p: float, seeds: Sequence[int], *, row_offset: int = 0
) -> tuple[torch.Tensor, ...]:
    """Fused ``(dropout(x_2d, p, seed_i) @ w_a_i.T)`` across 1..3 branches, reading ``x_2d`` once."""
    p_f = _validate_call(p, len(w_a_list), seeds, "fused_dropout_lora_a_fwd")
    _validate_triton_tensor(x_2d, "fused_dropout_lora_a_fwd")
    x_2d = _ensure_row_major_2d(x_2d, "x_2d")
    checked_w = _validate_branch_list(
        w_a_list, "w_a", "fused_dropout_lora_a_fwd", device=x_2d.device, dtype=x_2d.dtype, expected_dim=x_2d.shape[1], rank_axis=0
    )
    return _launch_fwd(x_2d, checked_w, p_f, tuple(seeds), int(row_offset))


def fused_dropout_lora_a_dwa(
    x_2d: torch.Tensor | None,
    d_ha_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
    x_source: tuple | None = None,
) -> tuple[torch.Tensor, ...]:
    """Fused ``dW_A_i = scaling_i * (d_ha_i.T @ dropout(x_2d, p, seed_i))`` across 1..3 branches with exact Philox
    replay and optional in-register ``x_source`` reconstruction."""
    p_f = _validate_call(p, len(d_ha_list), seeds, "fused_dropout_lora_a_dwa")
    if x_2d is not None:
        _validate_triton_tensor(x_2d, "fused_dropout_lora_a_dwa")
        x_2d = _ensure_row_major_2d(x_2d, "x_2d")
    checked_dha = _validate_branch_list(
        d_ha_list,
        "d_ha",
        "fused_dropout_lora_a_dwa",
        device=x_2d.device if x_2d is not None else None,
        dtype=x_2d.dtype if x_2d is not None else None,
        expected_dim=x_2d.shape[0] if x_2d is not None else None,
        rank_axis=1,
    )
    return _launch_dwa(x_2d, checked_dha, p_f, tuple(seeds), int(row_offset), scalings=scalings, x_source=x_source)


def _run_dx(dx_base, d_ha_list, w_a_list, p: float, seeds, row_offset: int, scalings, label: str) -> torch.Tensor:
    p_f = _validate_call(p, len(w_a_list), seeds, label)
    if len(d_ha_list) != len(w_a_list):
        raise ValueError(f"{label}: mismatched lengths d_ha={len(d_ha_list)}, w_a={len(w_a_list)}")
    if dx_base is not None:
        _validate_triton_tensor(dx_base, label)
        if dx_base.ndim != 2 or dx_base.stride(1) != 1:
            raise ValueError(f"{label}: dx_base must be 2D row-major, got {tuple(dx_base.shape)}")
        m, k, dev, dt, dx_out = dx_base.shape[0], dx_base.shape[1], dx_base.device, dx_base.dtype, dx_base
    else:
        _validate_triton_tensor(d_ha_list[0], label)
        m, k, dev, dt = d_ha_list[0].shape[0], w_a_list[0].shape[1], d_ha_list[0].device, d_ha_list[0].dtype
        dx_out = torch.empty((m, k), device=dev, dtype=dt)
    checked_dha = _validate_branch_list(d_ha_list, "d_ha", label, device=dev, dtype=dt, expected_dim=m, rank_axis=1)
    checked_w = _validate_branch_list(w_a_list, "w_a", label, device=dev, dtype=dt, expected_dim=k, rank_axis=0)
    for idx, (d_ha, w_a) in enumerate(zip(checked_dha, checked_w, strict=True)):
        if d_ha.shape[1] != w_a.shape[0]:
            raise ValueError(f"{label}: branch {idx} rank mismatch d_ha={tuple(d_ha.shape)}, w_a={tuple(w_a.shape)}")
    return _launch_dx(
        dx_out, checked_dha, checked_w, p_f, tuple(seeds), int(row_offset), accumulate=dx_base is not None, scalings=scalings
    )


def fused_add_dropout_lora_a_dx_(
    dx_base: torch.Tensor,
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
) -> torch.Tensor:
    """In-place ``dx_base += sum_i scaling_i * dropout_bwd(d_ha_i @ w_a_i, p, seed_i)`` in one read-modify-write."""
    return _run_dx(dx_base, d_ha_list, w_a_list, p, seeds, row_offset, scalings, "fused_add_dropout_lora_a_dx_")


def fused_dropout_lora_a_dx(
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
) -> torch.Tensor:
    """Out-of-place ``sum_i scaling_i * dropout_bwd(d_ha_i @ w_a_i, p, seed_i)`` without reading an initial buffer."""
    return _run_dx(None, d_ha_list, w_a_list, p, seeds, row_offset, scalings, "fused_dropout_lora_a_dx")


class _FusedDropoutLoraAGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, p: float, seeds: tuple[int, ...], row_offset: int, *w_a_list: torch.Tensor):
        outs = fused_dropout_lora_a_fwd(x_2d, w_a_list, p, seeds, row_offset=row_offset)
        need_x, need_w = any(w.requires_grad for w in w_a_list), x_2d.requires_grad
        ctx.save_for_backward(x_2d if need_x else None, *(w if need_w else None for w in w_a_list))
        ctx.p, ctx.seeds, ctx.row_offset, ctx.x_meta = p, seeds, row_offset, (x_2d.shape, x_2d.device, x_2d.dtype)
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_h_list: torch.Tensor | None):
        x_2d, *saved_w = ctx.saved_tensors
        p, seeds, ro = ctx.p, ctx.seeds, ctx.row_offset
        dx = None
        if ctx.needs_input_grad[0]:
            active = [(g, w, s) for g, w, s in zip(grad_h_list, saved_w, seeds, strict=True) if g is not None and w is not None]
            if active:
                gs, ws, ss = zip(*active, strict=True)
                dx = fused_dropout_lora_a_dx(gs, ws, p, ss, row_offset=ro)
            else:
                dx = torch.zeros(ctx.x_meta[0], device=ctx.x_meta[1], dtype=ctx.x_meta[2])
        dwa: list[torch.Tensor | None] = [None] * len(seeds)
        act = [(i, g, s) for i, (g, s) in enumerate(zip(grad_h_list, seeds, strict=True)) if ctx.needs_input_grad[4 + i] and g is not None]
        if act:
            assert x_2d is not None
            idxs, gs, ss = zip(*act, strict=True)
            for idx, gw in zip(idxs, fused_dropout_lora_a_dwa(x_2d, gs, p, ss, row_offset=ro), strict=True):
                dwa[idx] = gw
        return dx, None, None, None, *dwa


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
    """Differentiable grouped ``dropout + lora_A`` across 1..3 branches with eager fallback off CUDA."""
    if training and not (0.0 <= float(p) < 1.0):
        raise ValueError(f"dropout probability p must be in [0.0, 1.0), got {p}")
    eff_p, n = (float(p) if training else 0.0), len(w_a_list)
    if n == 0:
        return ()
    if not supports_fused_lora_dropout_linear(x_2d, w_a_list, eff_p):
        return tuple(F.linear(F.dropout(x_2d, p=eff_p, training=eff_p > 0.0), w_a) for w_a in w_a_list)
    if seeds is None:
        eff_seeds = sample_lora_dropout_seeds(n, generator=generator) if eff_p > 0.0 else (0,) * n
    elif len(seeds) != n:
        raise ValueError(f"fused_dropout_lora_a_group: got {len(seeds)} seeds for {n} branches")
    else:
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
    x_transforms: Sequence[int] = (
        X_SRC_IDENTITY,
        X_SRC_CENTERED_RMSNORM,
        X_SRC_PACKED_SILU_MUL,
        X_SRC_SIGMOID_MUL,
        X_SRC_PACKED_SILU_MUL_FP8,
    ),
    norm_weight_dtypes: Sequence[torch.dtype] | None = None,
) -> None:
    """Pre-compile every forward, ``dW_A`` (split/non-split and ``X_TRANSFORM``), split-reduce, and in-place ``dx``
    Triton variant for ``device`` and ``dtype`` so nothing compiles mid-step. Rank-local."""
    if dtype not in SUPPORTED_DTYPES:
        return
    dev = torch.device(device)
    if (dev.type != "cuda" and not _is_triton_interpret()) or (dev.type == "cuda" and not torch.cuda.is_available()):
        return

    norm_dtypes = (
        tuple(dict.fromkeys(d for d in norm_weight_dtypes if d in SUPPORTED_DTYPES)) if norm_weight_dtypes else ()
    ) or (dtype,)

    for k in (k for k in k_values if k > 0):
        x, dx = torch.zeros((2, k), device=dev, dtype=dtype), torch.zeros((2, k), device=dev, dtype=dtype)
        rstd = torch.ones((2,), device=dev, dtype=torch.float32)
        x_sources: dict[int, tuple[tuple | None, ...]] = {
            X_SRC_IDENTITY: (None,),
            X_SRC_CENTERED_RMSNORM: tuple(
                (X_SRC_CENTERED_RMSNORM, x, torch.zeros((k,), device=dev, dtype=nd), rstd) for nd in norm_dtypes
            ),
            X_SRC_PACKED_SILU_MUL: ((X_SRC_PACKED_SILU_MUL, torch.zeros((2, 2 * k), device=dev, dtype=dtype)),),
            X_SRC_SIGMOID_MUL: ((X_SRC_SIGMOID_MUL, x, torch.zeros((2, k), device=dev, dtype=dtype)),),
        }
        if dev.type == "cuda":
            x_fp8 = torch.zeros((2, k), device=dev, dtype=torch.float8_e4m3fn)
            x_sources[X_SRC_CENTERED_RMSNORM] = (
                *x_sources[X_SRC_CENTERED_RMSNORM],
                *((X_SRC_CENTERED_RMSNORM, x_fp8, torch.zeros((k,), device=dev, dtype=nd), rstd) for nd in norm_dtypes),
            )
            x_sources[X_SRC_PACKED_SILU_MUL_FP8] = (
                (
                    X_SRC_PACKED_SILU_MUL_FP8,
                    torch.zeros((2, 2 * k), device=dev, dtype=torch.float8_e4m3fn),
                    torch.ones((2, 2), device=dev, dtype=torch.float32),
                ),
            )
        for r in (r for r in ranks if 1 <= r <= _MAX_RANK):
            w, d_ha = torch.zeros((r, k), device=dev, dtype=dtype), torch.zeros((2, r), device=dev, dtype=dtype)
            for n_b in (n for n in branch_counts if 1 <= n <= _MAX_BRANCHES):
                w_tuple, dha_tuple = (w,) * n_b, (d_ha,) * n_b
                for has_drop in dropout_modes:
                    p, seeds = (0.05, tuple(range(1, n_b + 1))) if has_drop else (0.0, (0,) * n_b)
                    for split in (1, 2):
                        _launch_fwd(x, w_tuple, p, seeds, 0, split_k_override=split)
                        for xt in x_transforms:
                            for x_src in x_sources.get(xt, ()):
                                _launch_dwa(
                                    x if x_src is None else None,
                                    dha_tuple,
                                    p,
                                    seeds,
                                    0,
                                    x_source=x_src,
                                    split_m_override=split,
                                )
                    for large_m in (False, True) if n_b >= 2 else (False,):
                        _launch_dx(dx, dha_tuple, w_tuple, p, seeds, 0, accumulate=True, large_m_override=large_m)
                if r % 16 != 0:
                    _reduce_split_buffers(
                        tuple(torch.zeros((2, 3, r), device=dev, dtype=torch.float32) for _ in range(n_b)), dtype
                    )


def warm_lora_dropout_kernels(model: nn.Module) -> None:
    """Pre-compile grouped LoRA ``dropout + lora_A`` Triton kernels for ``model``'s CUDA device, dtype, and LoRA
    shapes so no variant compiles mid-step. Rank-local."""
    if not torch.cuda.is_available():
        return
    lora_child_ids = {
        id(c)
        for m in model.modules()
        for a in ("lora_A", "lora_B")
        if isinstance((sub := getattr(m, a, None)), nn.ModuleDict)
        for c in sub.values()
    }
    lora_dev = lora_dt = base_dev = base_dt = None
    lora_ranks, dropout_modes, norm_dtypes = set(), set(), set()
    base_unaligned_k = lora_unaligned_k = False

    def _ok_cuda(t: object) -> bool:
        return isinstance(t, torch.Tensor) and t.is_cuda and t.dtype in SUPPORTED_DTYPES and is_plain_tensor(t)

    for module in model.modules():
        for nm in (
            getattr(module, "input_layernorm", None),
            getattr(module, "pre_feedforward_layernorm", None),
            module if "rmsnorm" in type(module).__name__.lower() else None,
        ):
            if isinstance(nm, nn.Module) and _ok_cuda(w := getattr(nm, "weight", None)):
                norm_dtypes.add(w.dtype)
        if type(module) is nn.Linear and module.bias is None and id(module) not in lora_child_ids and _ok_cuda(module.weight):
            if base_dev is None or (base_dt == torch.float32 and module.weight.dtype != torch.float32):
                base_dev, base_dt = module.weight.device, module.weight.dtype
            base_unaligned_k |= module.in_features > 0 and module.in_features % 16 != 0
        if isinstance(lora_a_dict := getattr(module, "lora_A", None), nn.ModuleDict):
            drop_dict = getattr(module, "lora_dropout", None)
            for name, la in lora_a_dict.items():
                if type(la) is nn.Linear and la.bias is None and _ok_cuda(la.weight):
                    if lora_dev is None:
                        lora_dev, lora_dt = la.weight.device, la.weight.dtype
                    if 1 <= la.out_features <= _MAX_RANK:
                        lora_ranks.add(int(la.out_features))
                    lora_unaligned_k |= la.in_features > 0 and la.in_features % 16 != 0
                    if isinstance(drop_dict, nn.ModuleDict) and name in drop_dict:
                        dropout_modes.add(False)
                        if type(d := drop_dict[name]) is nn.Dropout and float(d.p) > 0.0:
                            dropout_modes.add(True)

    device, dtype = (base_dev, base_dt) if base_dev is not None else (lora_dev, lora_dt)
    if device is None or dtype is None:
        return
    extra_norm = tuple(d for d in sorted(norm_dtypes, key=str) if d != dtype)
    with torch.no_grad():
        warm_lora_dropout_linear(
            device,
            dtype,
            branch_counts=_DEFAULT_WARMUP_BRANCH_COUNTS,
            ranks=tuple(sorted(lora_ranks)) if lora_ranks else _DEFAULT_WARMUP_RANKS,
            dropout_modes=tuple(sorted(dropout_modes)) if dropout_modes else (False, True),
            k_values=(64, 65) if (lora_unaligned_k if lora_ranks else base_unaligned_k) else (64,),
            **({"norm_weight_dtypes": (dtype, *extra_norm)} if extra_norm else {}),
        )
