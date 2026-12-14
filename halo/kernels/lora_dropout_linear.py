"""Grouped LoRA A projections with stateless Philox-4x32-7 dropout and optional activation reconstruction."""

from __future__ import annotations

import functools
import threading
from collections import defaultdict
from collections.abc import Sequence
from contextlib import contextmanager
from itertools import combinations, product
from math import prod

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
MAX_FUSED_LORA_BRANCHES = 3
_MAX_RANK = 128
_DEFAULT_WARMUP_RANKS = (8, 16, 32, 64)
_DEFAULT_WARMUP_BRANCH_COUNTS = (1, 2, 3)
_SPLIT_REDUCE_BLOCK = 1024
_DX_LARGE_M_THRESHOLD = 8192
_FWD_NO_SPLIT_M_THRESHOLD = 8192
_COMMON_NO_SPEC = ("M", "oct_stride", "r0", "r1", "r2", "seed0", "seed1", "seed2", "row_offset", "thresh_u16")
_DX_NO_SPEC = (*_COMMON_NO_SPEC, "scale0", "scale1", "scale2")
_seed_scratch = torch.empty((MAX_FUSED_LORA_BRANCHES,), dtype=torch.int64, device="cpu")
_dropout_state = threading.local()


def _active_seed_salt() -> torch.Tensor | None:
    return getattr(_dropout_state, "salt", None)


@contextmanager
def lora_dropout_seed_salt(salt: torch.Tensor | None):
    """Use a replay-time Philox salt for all grouped LoRA launches in a forward/backward pair."""
    if salt is not None and not (salt.is_cuda and salt.dtype == torch.int64 and salt.numel() == 1):
        raise ValueError("LoRA dropout seed salt must be a single CUDA int64")
    previous = _active_seed_salt()
    # CUDA autograd workers would otherwise miss the caller's thread-local salt.
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        _dropout_state.salt = salt
        try:
            yield
        finally:
            _dropout_state.salt = previous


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
            return tensor.view(-1 if tensor.shape[-1] else prod(tensor.shape[:-1]), tensor.shape[-1])
        except RuntimeError:
            return None
    return None


def as_2d_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Return a row-major 2D view of ``tensor``, copying only when reshaping is not zero-copy."""
    view = try_view_2d_row_major(tensor)
    return view if view is not None else tensor.contiguous().view(prod(tensor.shape[:-1]), tensor.shape[-1])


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


def _matrix(t: torch.Tensor, name: str, *, writable: bool = False, dtypes=SUPPORTED_DTYPES) -> torch.Tensor:
    if not t.is_cuda and not _is_triton_interpret():
        raise ValueError(f"{name}: expected CUDA tensor (or TRITON_INTERPRET=1), got {t.device}")
    if not is_plain_tensor(t) or t.ndim != 2 or t.layout != torch.strided or t.dtype not in dtypes:
        raise ValueError(f"{name}: expected a plain 2D strided tensor in {dtypes}")
    if writable and (t.stride(1) != 1 or (t.shape[0] > 1 and t.stride(0) < t.shape[1])):
        raise ValueError(f"{name}: expected non-overlapping rows with unit inner stride")
    return t if t.stride(1) == 1 else t.contiguous()


def _branch_scales(n, p, scalings):
    inv_keep = 1.0 / (1.0 - p)
    if scalings is None:
        return (inv_keep,) * n
    if len(scalings) != n:
        raise ValueError(f"got {len(scalings)} scalings for {n} branches")
    return tuple(inv_keep * float(s) for s in scalings)


@functools.lru_cache(maxsize=128)
def _resolve_tile_config(
    max_r: int,
    num_branches: int,
    dtype: torch.dtype,
    *,
    is_dx: bool = False,
    is_dwa: bool = False,
    has_dropout: bool = True,
    has_split_m: bool = False,
    unsplit_fp8_fwd: bool = False,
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
            # Without dropout both branches reuse the same reconstructed tile, extending its live range.
            if not has_dropout and num_branches == 2 and x_transform == X_SRC_CENTERED_RMSNORM:
                return 64, 32, block_r, 4, 2
            stages = 3 if num_branches == 1 and x_transform != X_SRC_SIGMOID_MUL else 2
            if not has_dropout and num_branches == 1 and x_transform == X_SRC_SIGMOID_MUL and dtype == torch.float16:
                stages = 1
            if x_transform == X_SRC_PACKED_SILU_MUL_FP8:
                # Only the split kernel's fp32 output avoids spills with two stages on SM120.
                stages = 2 if has_split_m else 1
            return 64, 32 if num_branches == 3 else 64, block_r, 4, stages
        if num_branches == 1:
            return 32, 128, block_r, 4, 1 if unsplit_fp8_fwd else 2
        return 64, 32, block_r, 4, 3
    is_fwd = not is_dx and not is_dwa
    block_m = 32 if (block_r > 64 or num_branches >= 2) else 64
    if dtype == torch.float32:
        return block_m, 32, block_r, 4, 1 if is_dx else 2
    # fwd B=3 BLOCK_R>=64 uses BK=32 for 0 spills in 4 warps (2 CTAs/SM); fwd B=2 & dwa B=3 use 8 warps at BK=64.
    block_k = 32 if (is_fwd and num_branches == MAX_FUSED_LORA_BRANCHES and block_r >= 64) else 64
    use_8w = block_r >= 64 and ((is_fwd and num_branches == 2) or (is_dwa and num_branches == MAX_FUSED_LORA_BRANCHES))
    stages = 1 if is_dx else (3 if num_branches == 1 else 2)
    if unsplit_fp8_fwd and (block_r, num_branches) in ((16, 3), (32, 1)):
        stages -= 1
    return block_m, block_k, block_r, 8 if use_8w else 4, stages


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
    if m >= _FWD_NO_SPLIT_M_THRESHOLD or (block_k >= 128 and inner_tiles <= 32):
        return 1, inner_tiles
    return _resolve_split(triton.cdiv(m, block_m), inner_tiles, 256 if block_m >= 64 else 512, 8, 8, 4)


@functools.lru_cache(maxsize=256)
def _resolve_dwa_split_m(m: int, k: int, block_m: int, block_k: int) -> tuple[int, int]:
    outer, inner = triton.cdiv(k, block_k), triton.cdiv(m, block_m)
    # On short sequences, reducing partial gradients costs more than the extra parallelism saves.
    if inner < 24 or (inner < 48 and (outer <= 64 or outer >= 300)):
        return 1, inner
    return _resolve_split(outer, inner, 936, 6 if outer >= 100 else 8, 4, 2)


@triton.jit
def _branch_seeds(seed0, seed1, seed2, seed_salt_ptr, HAS_SEED_SALT: tl.constexpr):
    if HAS_SEED_SALT:
        salt = tl.load(seed_salt_ptr)
        return seed0 ^ salt, seed1 ^ salt, seed2 ^ salt
    return seed0, seed1, seed2


@triton.jit
def _philox_drop_8x(
    val, zero, seed: tl.int64, offs_m, k_tile,
    oct_stride: tl.int32, row_offset: tl.int64, thresh_u16: tl.int32,
    DROP: tl.constexpr, USE_I64: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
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


@triton.jit(do_not_specialize=["num_splits"])
def _grouped_split_reduce_cast_kernel(
    in0_ptr, in1_ptr, in2_ptr, out0_ptr, out1_ptr, out2_ptr,
    n0: tl.int64, n1: tl.int64, n2: tl.int64, num_splits: tl.int32,
    NUM_BRANCHES: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    for i in tl.static_range(NUM_BRANCHES):
        n = (n0, n1, n2)[i]
        if (tl.program_id(1) == i) & (base < n):
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for s in range(0, num_splits):
                acc += tl.load((in0_ptr, in1_ptr, in2_ptr)[i] + s * n + offs, mask=offs < n, other=0.0)
            out = (out0_ptr, out1_ptr, out2_ptr)[i]
            tl.store(out + offs, acc.to(out.dtype.element_ty), mask=offs < n)


@triton.jit
def _tile_span(total, per_split, SPLIT: tl.constexpr):
    if SPLIT:
        start = tl.program_id(1) * per_split
        return start, tl.maximum(0, tl.minimum(per_split, total - start))
    return 0, total


@triton.jit
def _load_rank_tile(ptr, stride, rows, cols, mask, offsets, rank, EVEN: tl.constexpr, RANK_ROWS: tl.constexpr):
    if not EVEN:
        valid = offsets < rank
        mask = mask & (valid[:, None] if RANK_ROWS else valid[None, :])
    return tl.load(ptr + rows * stride + cols, mask=mask, other=0.0)


@triton.jit(do_not_specialize=[*_COMMON_NO_SPEC, "inv_keep", "k_tiles_per_split"])
def _lora_dropout_fwd_kernel(
    x_ptr, w0_ptr, w1_ptr, w2_ptr, h0_ptr, h1_ptr, h2_ptr,
    M: tl.int32, K: tl.int32, oct_stride: tl.int32, r0: tl.int32, r1: tl.int32, r2: tl.int32,
    stride_xm, stride_w0r, stride_w1r, stride_w2r, stride_h0m, stride_h1m, stride_h2m,
    seed0: tl.int64, seed1: tl.int64, seed2: tl.int64, row_offset: tl.int64, thresh_u16: tl.int32,
    inv_keep: tl.float32, k_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr, HAS_DROPOUT: tl.constexpr, HAS_SPLIT_K: tl.constexpr,
    EVEN_R: tl.constexpr, USE_I64_OFFSET: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BLOCK_R: tl.constexpr,
    x_scale_ptr=None, X_IS_FP8: tl.constexpr = False,
    seed_salt_ptr=None, HAS_SEED_SALT: tl.constexpr = False,
):  # fmt: skip
    seeds = _branch_seeds(seed0, seed1, seed2, seed_salt_ptr, HAS_SEED_SALT)
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = (offs_m < M)[:, None]
    m64 = offs_m.to(tl.int64)[:, None]
    if X_IS_FP8:
        x_sc = tl.load(x_scale_ptr + offs_m.to(tl.int64), mask=offs_m < M, other=0.0).to(tl.float32)[:, None]
    offs_r = tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    start, count = _tile_span(tl.cdiv(K, BK), k_tiles_per_split, HAS_SPLIT_K)
    zero = tl.zeros((BM, BLOCK_R), dtype=tl.float32)
    acc0, acc1, acc2 = zero, zero, zero
    z = tl.full((), 0.0, dtype=w0_ptr.dtype.element_ty)
    os, ro, th = oct_stride, row_offset, thresh_u16

    for kt in range(0, count):
        ki = start + kt
        ok = ki * BK + tl.arange(0, BK)
        k1, mk = ok[None, :], (ok < K)[None, :]
        xt = tl.load(x_ptr + m64 * stride_xm + k1, mask=mm & mk, other=0.0)
        if X_IS_FP8:
            xt = (xt.to(tl.float32) * x_sc).to(w0_ptr.dtype.element_ty)

        for i in tl.static_range(NUM_BRANCHES):
            ptr = (w0_ptr, w1_ptr, w2_ptr)[i]
            stride = (stride_w0r, stride_w1r, stride_w2r)[i]
            rank, seed = (r0, r1, r2)[i], seeds[i]
            w = _load_rank_tile(ptr, stride, r64, k1, mk, offs_r, rank, EVEN_R, True)
            x = _philox_drop_8x(xt, z, seed, offs_m, ki, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            dot = tl.dot(x, tl.trans(w), (acc0, acc1, acc2)[i], input_precision="ieee")
            if i == 0:
                acc0 = dot
            elif i == 1:
                acc1 = dot
            else:
                acc2 = dot

    for i in tl.static_range(NUM_BRANCHES):
        out, stride = (h0_ptr, h1_ptr, h2_ptr)[i], (stride_h0m, stride_h1m, stride_h2m)[i]
        if HAS_SPLIT_K:
            out += tl.program_id(1).to(tl.int64) * (M.to(tl.int64) * stride)
        acc = (acc0, acc1, acc2)[i]
        if HAS_DROPOUT:
            acc = acc * inv_keep
        mask = mm if EVEN_R else (mm & (offs_r < (r0, r1, r2)[i])[None, :])
        tl.store(out + m64 * stride + r_1, acc.to(out.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=[*_DX_NO_SPEC, "m_tiles_per_split"])
def _lora_dropout_dwa_kernel(
    x_ptr, src1_ptr, src2_ptr, dha0_ptr, dha1_ptr, dha2_ptr, dwa0_ptr, dwa1_ptr, dwa2_ptr,
    M: tl.int32, K: tl.int32, oct_stride: tl.int32, r0: tl.int32, r1: tl.int32, r2: tl.int32,
    stride_xm, stride_src1m,
    stride_dha0m, stride_dha1m, stride_dha2m, stride_dwa0r, stride_dwa1r, stride_dwa2r,
    seed0: tl.int64, seed1: tl.int64, seed2: tl.int64, row_offset: tl.int64, thresh_u16: tl.int32,
    scale0: tl.float32, scale1: tl.float32, scale2: tl.float32, m_tiles_per_split: tl.int32,
    NUM_BRANCHES: tl.constexpr, HAS_DROPOUT: tl.constexpr, HAS_SPLIT_M: tl.constexpr,
    EVEN_R: tl.constexpr, USE_I64_OFFSET: tl.constexpr, X_TRANSFORM: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BLOCK_R: tl.constexpr,
    seed_salt_ptr=None, HAS_SEED_SALT: tl.constexpr = False,
):  # fmt: skip
    seeds = _branch_seeds(seed0, seed1, seed2, seed_salt_ptr, HAS_SEED_SALT)
    pid_k = tl.program_id(0)
    ok = pid_k * BK + tl.arange(0, BK)
    mask_k = ok < K
    k1, mk = ok[None, :], mask_k[None, :]
    offs_r = tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    start, count = _tile_span(tl.cdiv(M, BM), m_tiles_per_split, HAS_SPLIT_M)
    zero = tl.zeros((BLOCK_R, BK), dtype=tl.float32)
    acc0, acc1, acc2 = zero, zero, zero
    compute_dt = dha0_ptr.dtype.element_ty
    z = tl.full((), 0.0, dtype=compute_dt)
    os, ro, th = oct_stride, row_offset, thresh_u16
    if X_TRANSFORM == 1:
        one_plus_w = 1.0 + tl.load(src1_ptr + ok, mask=mask_k, other=0.0).to(tl.float32)

    for mt in range(0, count):
        om = (start + mt) * BM + tl.arange(0, BM)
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

        for i in tl.static_range(NUM_BRANCHES):
            ptr = (dha0_ptr, dha1_ptr, dha2_ptr)[i]
            stride = (stride_dha0m, stride_dha1m, stride_dha2m)[i]
            rank, seed = (r0, r1, r2)[i], seeds[i]
            d = _load_rank_tile(ptr, stride, m64, r_1, mm, offs_r, rank, EVEN_R, False)
            x = _philox_drop_8x(xt, z, seed, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK)
            dot = tl.dot(tl.trans(d), x, (acc0, acc1, acc2)[i], input_precision="ieee")
            if i == 0:
                acc0 = dot
            elif i == 1:
                acc1 = dot
            else:
                acc2 = dot

    for i in tl.static_range(NUM_BRANCHES):
        out, stride = (dwa0_ptr, dwa1_ptr, dwa2_ptr)[i], (stride_dwa0r, stride_dwa1r, stride_dwa2r)[i]
        rank = (r0, r1, r2)[i]
        if HAS_SPLIT_M:
            out += tl.program_id(1).to(tl.int64) * (rank.to(tl.int64) * stride)
        acc = (acc0, acc1, acc2)[i] * (scale0, scale1, scale2)[i]
        mask = mk if EVEN_R else ((offs_r < rank)[:, None] & mk)
        tl.store(out + r64 * stride + k1, acc.to(out.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=list(_DX_NO_SPEC))
def _lora_dropout_dx_kernel(
    dx_ptr, dha0_ptr, dha1_ptr, dha2_ptr, w0_ptr, w1_ptr, w2_ptr,
    M: tl.int32, K: tl.int32, oct_stride: tl.int32, r0: tl.int32, r1: tl.int32, r2: tl.int32,
    stride_dxm, stride_dha0m, stride_dha1m, stride_dha2m, stride_w0r, stride_w1r, stride_w2r,
    seed0: tl.int64, seed1: tl.int64, seed2: tl.int64, row_offset: tl.int64, thresh_u16: tl.int32,
    scale0: tl.float32, scale1: tl.float32, scale2: tl.float32,
    NUM_BRANCHES: tl.constexpr, HAS_DROPOUT: tl.constexpr, ACCUMULATE_DX: tl.constexpr,
    EVEN_R: tl.constexpr, USE_I64_OFFSET: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BLOCK_R: tl.constexpr,
    seed_salt_ptr=None, HAS_SEED_SALT: tl.constexpr = False,
):  # fmt: skip
    seeds = _branch_seeds(seed0, seed1, seed2, seed_salt_ptr, HAS_SEED_SALT)
    pid_m, pid_k = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    ok = pid_k * BK + tl.arange(0, BK)
    mm, mk, k1 = (om < M)[:, None], (ok < K)[None, :], ok[None, :]
    mask_mk = mm & mk
    m64, offs_r = om.to(tl.int64)[:, None], tl.arange(0, BLOCK_R)
    r_1, r64 = offs_r[None, :], offs_r.to(tl.int64)[:, None]
    os, ro, th = oct_stride, row_offset, thresh_u16
    delta = 0.0
    for i in tl.static_range(NUM_BRANCHES):
        rank, seed, scale = (r0, r1, r2)[i], seeds[i], (scale0, scale1, scale2)[i]
        d_ptr, d_stride = (dha0_ptr, dha1_ptr, dha2_ptr)[i], (stride_dha0m, stride_dha1m, stride_dha2m)[i]
        w_ptr, w_stride = (w0_ptr, w1_ptr, w2_ptr)[i], (stride_w0r, stride_w1r, stride_w2r)[i]
        d = _load_rank_tile(d_ptr, d_stride, m64, r_1, mm, offs_r, rank, EVEN_R, False)
        w = _load_rank_tile(w_ptr, w_stride, r64, k1, mk, offs_r, rank, EVEN_R, True)
        dot = tl.dot(d, w, out_dtype=tl.float32, input_precision="ieee")
        term = _philox_drop_8x(dot, 0.0, seed, om, pid_k, os, ro, th, HAS_DROPOUT, USE_I64_OFFSET, BM, BK) * scale
        delta = term if i == 0 else delta + term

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


def _common_launch_meta(m, k, ranks, dtype, p, seeds, row_offset, **flags):
    bm, bk, br, num_warps, num_stages = _resolve_tile_config(max(ranks), len(ranks), dtype, **flags)
    shape = (m, k, (k + 7) // 8, *_pad3(ranks))
    drop = (*_pad3(tuple(_normalize_seed(s) for s in seeds)), row_offset, _dropout_thresh_u16(p))
    kw = {
        "NUM_BRANCHES": len(ranks),
        "HAS_DROPOUT": p > 0.0,
        "EVEN_R": all(r == br for r in ranks),
        "USE_I64_OFFSET": p > 0.0 and _use_i64_philox_offset(m, k, bm, bk, row_offset),
        "BM": bm,
        "BK": bk,
        "BLOCK_R": br,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }
    if p > 0.0 and (salt := _active_seed_salt()) is not None:
        kw.update(seed_salt_ptr=salt, HAS_SEED_SALT=True)
    return bm, bk, shape, drop, kw


def _source_width(kind, x):
    return x.shape[1] // 2 if kind in (X_SRC_PACKED_SILU_MUL, X_SRC_PACKED_SILU_MUL_FP8) else x.shape[1]


def _unpack_x_source(source, device, m, *, for_save=False):
    """Only the explicit dW_A entry point may copy inputs. Activation pruning requires zero-copy views."""
    if not isinstance(source, tuple) or len(source) < 2 or not isinstance(source[0], int):
        raise ValueError("Expected an x_source tuple with a transform and its tensors")
    kind, *ts = source
    for t in ts:
        local = isinstance(t, torch.Tensor) and t.device == device
        if not local or t.layout != torch.strided or not is_plain_tensor(t):
            raise ValueError(f"x_source requires plain strided tensors on {device}")

    def rows(t, dtypes=SUPPORTED_DTYPES):
        if t.dtype not in dtypes or (
            (not for_save or t.dtype == torch.float8_e4m3fn) and not t.is_cuda and not _is_triton_interpret()
        ):
            raise ValueError(f"x_source: expected CUDA tensor in {dtypes}")
        if not for_save and t.ndim != 2:
            raise ValueError("x_source: expected 2D tensor")
        view = try_view_2d_row_major(t) if for_save else (t if t.stride(1) == 1 else t.contiguous())
        if view is None or view.shape[0] != m:
            raise ValueError(f"x_source: expected {m} rows with unit inner stride")
        return view

    if kind == X_SRC_CENTERED_RMSNORM and len(ts) == 3:
        h, w, rstd = rows(ts[0], (*SUPPORTED_DTYPES, torch.float8_e4m3fn)), ts[1], ts[2]
        valid_w = w.dtype in SUPPORTED_DTYPES and w.shape == (h.shape[1],)
        if not valid_w or rstd.dtype != torch.float32 or rstd.numel() != m:
            raise ValueError("X_SRC_CENTERED_RMSNORM: invalid weight or rstd")
        if for_save and not (w.is_contiguous() and rstd.is_contiguous()):
            raise ValueError("X_SRC_CENTERED_RMSNORM: non-contiguous weight or rstd")
        return kind, (h, w.contiguous(), rstd.contiguous().view(m))
    if kind == X_SRC_SIGMOID_MUL and len(ts) == 2:
        a, gate = map(rows, ts)
        if a.shape == gate.shape:
            return kind, (a, gate)
    if kind == X_SRC_PACKED_SILU_MUL and len(ts) == 1:
        gu = rows(ts[0])
        if gu.shape[1] % 2 == 0:
            return kind, (gu,)
    if kind == X_SRC_PACKED_SILU_MUL_FP8 and len(ts) == 2:
        gu, scales = ts
        values_ok = gu.is_cuda and gu.ndim == 2 and gu.stride(1) == 1 and gu.shape[0] == m and gu.shape[1] % 2 == 0
        scales_ok = scales.shape == (m, 2) and scales.dtype == torch.float32 and scales.is_contiguous()
        if values_ok and gu.dtype == torch.float8_e4m3fn and scales_ok:
            return kind, (gu, scales)
    raise ValueError(f"x_source: invalid transform {kind} or input shapes for {m} rows")


def prepare_x_source_for_save(
    x_2d: torch.Tensor, x_source: tuple | None, use_triton: bool
) -> tuple[int, tuple[torch.Tensor, ...]]:
    """Use a reconstruction source only when all its saved tensors match the original activation."""
    if x_source is not None and use_triton and x_2d.numel():
        try:
            kind, ts = _unpack_x_source(x_source, x_2d.device, x_2d.shape[0], for_save=True)
        except ValueError:
            return X_SRC_IDENTITY, ()
        if _source_width(kind, ts[0]) == x_2d.shape[1]:
            return kind, ts
    return X_SRC_IDENTITY, ()


def _resolve_dwa_x_source(x_2d, x_source, device, dtype, m, *, trusted=False):
    if not trusted and x_2d is not None:
        x_2d = _matrix(x_2d, "x_2d")
        if x_2d.device != device or x_2d.dtype != dtype or x_2d.shape[0] != m:
            raise ValueError(f"x_2d incompatible with d_ha ({device}, {dtype}, M={m})")
    if x_source is None:
        if x_2d is None:
            raise ValueError("fused_dropout_lora_a_dwa requires x_2d or x_source")
        return X_SRC_IDENTITY, x_2d.shape[1], x_2d, x_2d, x_2d, x_2d.stride(0), 0
    kind, ts = (x_source[0], x_source[1:]) if trusted else _unpack_x_source(x_source, device, m)
    x, s1, s2 = _pad3(ts)
    k = _source_width(kind, x)
    if x_2d is not None and x_2d.shape[1] != k:
        raise ValueError(f"x_source width {k} does not match x_2d")
    return kind, k, x, s1, s2, x.stride(0), s1.stride(0) if kind == X_SRC_SIGMOID_MUL else 0


def _strides(ts):
    return _pad3(tuple(t.stride(-2) for t in ts))


def _launch_projection(
    m, k, inputs, p, seeds, row_offset, sources, strides, override, *, transform=None, scalings=None, x_scale=None
):
    dwa = transform is not None
    ranks = tuple(t.shape[1 if dwa else 0] for t in inputs)
    shapes = tuple((r, k) if dwa else (m, r) for r in ranks)
    ref = inputs[0]
    if not m or not k:
        return tuple(ref.new_zeros(shape) for shape in shapes)
    flags = {"is_dwa": True, "x_transform": transform, "has_dropout": p > 0} if dwa else {}
    bm, bk, shape, drop, kw = _common_launch_meta(m, k, ranks, ref.dtype, p, seeds, row_offset, **flags)
    outer, inner = (triton.cdiv(k, bk), triton.cdiv(m, bm)) if dwa else (triton.cdiv(m, bm), triton.cdiv(k, bk))
    if override is None:
        splits, per_split = (_resolve_dwa_split_m if dwa else _resolve_fwd_split_k)(m, k, bm, bk)
    else:
        splits, per_split = max(1, override), triton.cdiv(inner, max(1, override))
    split = splits > 1
    bufs = tuple(ref.new_empty((splits, *s), dtype=torch.float32) if split else ref.new_empty(s) for s in shapes)
    ptrs = (*sources, *_pad3(inputs), *_pad3(bufs))
    args = (*shape, *strides, *_strides(inputs), *_strides(bufs), *drop)
    if dwa:
        if split and transform == X_SRC_PACKED_SILU_MUL_FP8:
            kw["num_stages"] = _resolve_tile_config(max(ranks), len(ranks), ref.dtype, has_split_m=True, **flags)[-1]
        # Salted Philox and two live activation tiles otherwise spill on SM120.
        if kw.get("HAS_SEED_SALT") and transform in (X_SRC_PACKED_SILU_MUL, X_SRC_SIGMOID_MUL):
            kw["num_stages"] = 1 if len(ranks) == 2 and not split else min(2, kw["num_stages"])
        scales = _pad3(_branch_scales(len(ranks), p, scalings))
        _lora_dropout_dwa_kernel[(outer, splits)](
            *ptrs, *args, *scales, per_split, HAS_SPLIT_M=split, X_TRANSFORM=transform, **kw
        )
    else:
        if x_scale is not None:
            kw.update(x_scale_ptr=x_scale, X_IS_FP8=True)
            if not split:
                kw["num_stages"] = _resolve_tile_config(max(ranks), len(ranks), ref.dtype, unsplit_fp8_fwd=True)[-1]
        _lora_dropout_fwd_kernel[(outer, splits)](*ptrs, *args, 1.0 / (1.0 - p), per_split, HAS_SPLIT_K=split, **kw)
    return _reduce_split_buffers(bufs, ref.dtype) if split else bufs


def _launch_fwd(x_2d, w_a_list, p, seeds, row_offset, *, split_k_override=None, x_scale=None):
    return _launch_projection(
        *x_2d.shape, w_a_list, p, seeds, row_offset, (x_2d,), (x_2d.stride(0),), split_k_override, x_scale=x_scale
    )


def _launch_dwa(
    x_2d, d_ha_list, p, seeds, row_offset, *, scalings=None, x_source=None, split_m_override=None, trusted=False
):
    d = d_ha_list[0]
    m = d.shape[0]
    kind, k, x, a, b, sx, sa = _resolve_dwa_x_source(x_2d, x_source, d.device, d.dtype, m, trusted=trusted)
    return _launch_projection(
        m, k, d_ha_list, p, seeds, row_offset, (x, a, b), (sx, sa), split_m_override, transform=kind, scalings=scalings
    )


def _launch_dx(dx_out, d_ha_list, w_a_list, p, seeds, row_offset, *, accumulate, scalings=None, large_m_override=None):
    m, k = dx_out.shape
    if not m or not k:
        return dx_out
    ranks = tuple(w.shape[0] for w in w_a_list)
    large_m = (m >= _DX_LARGE_M_THRESHOLD) if large_m_override is None else large_m_override
    bm, bk, shape, drop, kw = _common_launch_meta(
        m, k, ranks, dx_out.dtype, p, seeds, row_offset, is_dx=True, large_m=large_m
    )
    ptrs = (dx_out, *_pad3(d_ha_list), *_pad3(w_a_list))
    strides = (dx_out.stride(0), *_strides(d_ha_list), *_strides(w_a_list))
    scales = _pad3(_branch_scales(len(ranks), p, scalings))
    _lora_dropout_dx_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
        *ptrs, *shape, *strides, *drop, *scales, ACCUMULATE_DX=accumulate, **kw
    )
    return dx_out


def _checked_branches(tensors, p, seeds, *, weights=False, ref=None):
    n = len(tensors)
    if not 0.0 <= float(p) < 1.0:
        raise ValueError(f"dropout probability p must be in [0.0, 1.0), got {p}")
    if not 1 <= n <= MAX_FUSED_LORA_BRANCHES or len(seeds) != n:
        raise ValueError(
            f"Expected 1..{MAX_FUSED_LORA_BRANCHES} LoRA branches with one seed each, got {n} and {len(seeds)} seeds"
        )
    name, rank_axis = ("w_a", 0) if weights else ("d_ha", 1)
    checked = tuple(_matrix(t, f"{name}[{i}]") for i, t in enumerate(tensors))
    if ref is None:
        ref = checked[0]
    for i, t in enumerate(checked):
        if t.device != ref.device or t.dtype != ref.dtype or t.shape[1 - rank_axis] != ref.shape[1 - rank_axis]:
            raise ValueError(f"{name}[{i}] does not match the expected device, dtype or shape")
        if not 1 <= t.shape[rank_axis] <= _MAX_RANK:
            raise ValueError(f"{name}[{i}] rank {t.shape[rank_axis]} outside supported 1..{_MAX_RANK}")
    return checked


def sample_lora_dropout_seeds(num_branches: int, *, generator: torch.Generator | None = None) -> tuple[int, ...]:
    """Draw ``num_branches`` 63-bit integer seeds on CPU without synchronizing the CUDA stream."""
    if not (1 <= num_branches <= MAX_FUSED_LORA_BRANCHES):
        raise ValueError(
            f"sample_lora_dropout_seeds: expected 1..{MAX_FUSED_LORA_BRANCHES} LoRA branches, got {num_branches}"
        )
    return tuple(_seed_scratch[:num_branches].random_(0, (1 << 63) - 1, generator=generator).tolist())


def supports_fused_lora_dropout_linear(
    x_2d: torch.Tensor, w_a_list: Sequence[torch.Tensor], p: float = 0.0, *, allow_fp32_weights: bool = False
) -> bool:
    """True when ``(x_2d, w_a_list, p)`` can run on the fused CUDA Triton (or ``TRITON_INTERPRET=1``) kernels."""
    if not (0.0 <= float(p) < 1.0) or not (1 <= len(w_a_list) <= MAX_FUSED_LORA_BRANCHES):
        return False
    interpret = _is_triton_interpret()

    def matrix(t):
        return (t.is_cuda or interpret) and is_plain_tensor(t) and t.ndim == 2 and t.stride(1) == 1

    if not matrix(x_2d) or x_2d.dtype not in SUPPORTED_DTYPES:
        return False
    dtypes = (x_2d.dtype, torch.float32) if allow_fp32_weights else (x_2d.dtype,)
    for w in w_a_list:
        if not matrix(w) or w.device != x_2d.device or w.dtype not in dtypes:
            return False
        if w.shape[1] != x_2d.shape[1] or not 1 <= w.shape[0] <= _MAX_RANK:
            return False
    return True


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    x_scale: torch.Tensor | None = None,
    _trusted: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute dropout(x) @ W_A.T for up to three branches, decoding row-scaled FP8 in registers."""
    if not _trusted:
        dtypes = SUPPORTED_DTYPES if x_scale is None else (torch.float8_e4m3fn,)
        x_2d = _matrix(x_2d, "x_2d", dtypes=dtypes)
        w_a_list = _checked_branches(w_a_list, p, seeds, weights=True, ref=x_2d if x_scale is None else None)
        if x_scale is not None:
            w = w_a_list[0]
            if not (
                w.dtype in (torch.bfloat16, torch.float16)
                and x_2d.shape[1] == w.shape[1]
                and isinstance(x_scale, torch.Tensor)
                and x_2d.device == w.device == x_scale.device
                and is_plain_tensor(x_scale)
                and x_scale.dtype == torch.float32
                and x_scale.shape == (x_2d.shape[0], 1)
                and x_scale.is_contiguous()
            ):
                raise ValueError("Expected E4M3 [M, K] and contiguous FP32 x_scale [M, 1] matching the LoRA weights")
    return _launch_fwd(x_2d, w_a_list, float(p), seeds, int(row_offset), x_scale=x_scale)


def fused_dropout_lora_a_dwa(
    x_2d: torch.Tensor | None,
    d_ha_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
    x_source: tuple | None = None,
    _trusted: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute scaled dHA.T @ dropout(x), optionally reconstructing x from saved tensors."""
    if not _trusted:
        d_ha_list = _checked_branches(d_ha_list, p, seeds)
    return _launch_dwa(
        x_2d, d_ha_list, float(p), seeds, int(row_offset), scalings=scalings, x_source=x_source, trusted=_trusted
    )


def _dx_branches(d_ha_list, w_a_list, p, seeds, dx_base=None):
    gs = _checked_branches(d_ha_list, p, seeds, ref=dx_base)
    ws = _checked_branches(w_a_list, p, seeds, weights=True, ref=dx_base)
    if gs[0].device != ws[0].device or gs[0].dtype != ws[0].dtype:
        raise ValueError("d_ha and w_a must match in device and dtype")
    if any(g.shape[1] != w.shape[0] for g, w in zip(gs, ws, strict=True)):
        raise ValueError("d_ha and w_a branch rank mismatch")
    return gs, ws


def _byte_span(t):
    # Include padding conservatively. Distinct storage headers can point into the same allocation.
    size = 1 + (t.shape[0] - 1) * t.stride(0) + (t.shape[1] - 1) * t.stride(1)
    start = t.data_ptr()
    return start, start + size * t.element_size()


def fused_add_dropout_lora_a_dx_(
    dx_base: torch.Tensor,
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
    _trusted: bool = False,
) -> torch.Tensor:
    """Accumulate scaled dropout gradients into a non-overlapping row-major destination."""
    if not _trusted:
        _matrix(dx_base, "dx_base", writable=True)
        inputs = (*d_ha_list, *w_a_list)
        d_ha_list, w_a_list = _dx_branches(d_ha_list, w_a_list, p, seeds, dx_base)
        if dx_base.numel():
            start, end = _byte_span(dx_base)
            if any(lo < end and start < hi for lo, hi in map(_byte_span, inputs)):
                raise ValueError("dx_base must not alias d_ha or w_a")
    _launch_dx(dx_base, d_ha_list, w_a_list, float(p), seeds, int(row_offset), accumulate=True, scalings=scalings)
    if not _trusted and dx_base.numel():
        torch.autograd.graph.increment_version(dx_base)
    return dx_base


def fused_dropout_lora_a_dx(
    d_ha_list: Sequence[torch.Tensor],
    w_a_list: Sequence[torch.Tensor],
    p: float,
    seeds: Sequence[int],
    *,
    row_offset: int = 0,
    scalings: Sequence[float] | None = None,
) -> torch.Tensor:
    """Compute scaled dropout gradients without reading an initial dX buffer."""
    gs, ws = _dx_branches(d_ha_list, w_a_list, p, seeds)
    dx = gs[0].new_empty((gs[0].shape[0], ws[0].shape[1]))
    return _launch_dx(dx, gs, ws, float(p), seeds, int(row_offset), accumulate=False, scalings=scalings)


class _FusedDropoutLoraAGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d, p, seeds, row_offset, *w_a_list):
        ctx.save_for_backward(
            x_2d if any(ctx.needs_input_grad[4:]) else None, *(w_a_list if ctx.needs_input_grad[0] else ())
        )
        ctx.p, ctx.seeds, ctx.row_offset = p, seeds, row_offset
        return _launch_fwd(x_2d, w_a_list, p, seeds, row_offset)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        x, *ws = ctx.saved_tensors
        p, seeds, ro = ctx.p, ctx.seeds, ctx.row_offset
        dx = fused_dropout_lora_a_dx(grads, ws, p, seeds, row_offset=ro) if ws else None
        dwa = [None] * len(seeds)
        if x is not None:
            indices = [i for i, need in enumerate(ctx.needs_input_grad[4:]) if need]
            gs, ss = tuple(grads[i] for i in indices), tuple(seeds[i] for i in indices)
            for idx, gw in zip(indices, fused_dropout_lora_a_dwa(x, gs, p, ss, row_offset=ro), strict=True):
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
    branch_counts: Sequence[int] = _DEFAULT_WARMUP_BRANCH_COUNTS,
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
    _mixed_ranks: Sequence[tuple[int, ...]] = (),
) -> None:
    """Compile split and unsplit forward/dW_A and both dX modes, without consuming training RNG."""
    dev = torch.device(device)
    if dtype not in SUPPORTED_DTYPES or not (
        torch.cuda.is_available() if dev.type == "cuda" else _is_triton_interpret()
    ):
        return
    norm_dtypes = {d for d in norm_weight_dtypes or () if d in SUPPORTED_DTYPES} or {dtype}
    groups = [(r,) * n for r, n in product(ranks, branch_counts) if 1 <= n <= MAX_FUSED_LORA_BRANCHES]
    for k in k_values:
        if k <= 0:
            continue
        x = torch.zeros((2, k), device=dev, dtype=dtype)
        dx, rstd = torch.zeros_like(x), x.new_ones((2,), dtype=torch.float32)
        gu = x.new_zeros((2, 2 * k))
        sources = [(X_SRC_IDENTITY, x), (X_SRC_PACKED_SILU_MUL, gu), (X_SRC_SIGMOID_MUL, x, x)]
        hidden = [x]
        x_fp8 = None
        if dev.type == "cuda":
            x_fp8 = x.new_zeros(x.shape, dtype=torch.float8_e4m3fn)
            hidden.append(x_fp8)
            fp8_gu = gu.new_zeros(gu.shape, dtype=torch.float8_e4m3fn)
            sources.append((X_SRC_PACKED_SILU_MUL_FP8, fp8_gu, x.new_ones((2, 2), dtype=torch.float32)))
        for h, nd in product(hidden, norm_dtypes):
            sources.append((X_SRC_CENTERED_RMSNORM, h, x.new_zeros((k,), dtype=nd), rstd))
        for group in (*groups, *_mixed_ranks):
            n = len(group)
            if not 1 <= n <= MAX_FUSED_LORA_BRANCHES or not all(1 <= r <= _MAX_RANK for r in group):
                continue
            ws = tuple(x.new_zeros((r, k)) for r in group)
            gs = tuple(x.new_zeros((2, r)) for r in group)
            for drop in dropout_modes:
                p, seeds = (0.05, tuple(range(1, n + 1))) if drop else (0.0, (0,) * n)
                for split in (1, 2):
                    _launch_fwd(x, ws, p, seeds, 0, split_k_override=split)
                    if x_fp8 is not None and dtype in (torch.bfloat16, torch.float16):
                        _launch_fwd(x_fp8, ws, p, seeds, 0, split_k_override=split, x_scale=rstd[:, None])
                    for source in sources:
                        if source[0] in x_transforms:
                            src = None if source[0] == X_SRC_IDENTITY else source
                            _launch_dwa(x, gs, p, seeds, 0, x_source=src, split_m_override=split, trusted=True)
                large_modes = (False, True) if n > 1 and 32 < max(group) <= 64 and dtype != torch.float32 else (False,)
                for accumulate, large in product((True, False), large_modes):
                    _launch_dx(dx, gs, ws, p, seeds, 0, accumulate=accumulate, large_m_override=large)
            if any(r % 16 for r in group):
                _reduce_split_buffers(tuple(x.new_zeros((2, 3, r), dtype=torch.float32) for r in group), dtype)


@torch.no_grad()
def warm_lora_dropout_kernels(model: nn.Module) -> None:
    """Bound grouped branch counts by sibling adapters of matching input width, or warm defaults before PEFT."""
    if not torch.cuda.is_available():
        return

    def supported(t):
        return isinstance(t, torch.Tensor) and t.is_cuda and t.dtype in SUPPORTED_DTYPES and is_plain_tensor(t)

    base, norm_dtypes, unaligned = None, set(), False
    adapters = defaultdict(list)
    for path, module in model.named_modules():
        if type(module) is nn.Linear and module.bias is None and supported(w := module.weight):
            if base is None or base.dtype == torch.float32:
                base = w
            unaligned |= module.in_features % 16 != 0
        if ("rmsnorm" in type(module).__name__.lower() or "layernorm" in path) and supported(
            w := getattr(module, "weight", None)
        ):
            norm_dtypes.add(w.dtype)
        if isinstance(bank := getattr(module, "lora_A", None), nn.ModuleDict):
            w, drops = getattr(module, "weight", None), getattr(module, "lora_dropout", None) or {}
            for name, a in bank.items():
                if type(a) is not nn.Linear or a.bias is not None or not supported(a.weight):
                    continue
                if not 1 <= a.out_features <= _MAX_RANK:
                    continue
                # Autocast projects FP32 adapter weights in the frozen base dtype.
                weight = w if supported(w) else a.weight
                drop = name not in drops or getattr(drops[name], "p", 0.0) > 0.0
                adapters[weight.device, weight.dtype].append(
                    (path.rpartition(".")[0], a.in_features, a.out_features, drop)
                )
    if not adapters and base is not None:
        adapters[base.device, base.dtype] = []
    for (device, dtype), entries in adapters.items():
        siblings = defaultdict(list)
        for owner, width, rank, _ in entries:
            siblings[owner, width].append(rank)
        max_n = min(MAX_FUSED_LORA_BRANCHES, max(map(len, siblings.values()), default=MAX_FUSED_LORA_BRANCHES))
        ranks = tuple(sorted({r for _, _, r, _ in entries})) or _DEFAULT_WARMUP_RANKS
        # Mixed ranks can change both EVEN_R and individual stride specializations.
        mixed = {
            group
            for bank in siblings.values()
            if len(set(bank)) > 1
            for n in range(2, max_n + 1)
            for group in combinations(bank, n)
            if len(set(group)) > 1
        }
        # Packed gate/up sources stride by 2*K, so K=8 mod 16 has its own alignment class.
        widths = {1 if k == 1 else (64 if k % 16 == 0 else 72 if k % 8 == 0 else 65) for _, k in siblings}
        warm_lora_dropout_linear(
            device,
            dtype,
            branch_counts=tuple(range(1, max_n + 1)),
            ranks=ranks,
            dropout_modes=(False, True) if not entries or any(e[-1] for e in entries) else (False,),
            k_values=tuple(sorted(widths)) or ((64, 65) if unaligned else (64,)),
            _mixed_ranks=tuple(sorted(mixed)),
            norm_weight_dtypes=(dtype, *sorted(norm_dtypes - {dtype}, key=str)),
        )
