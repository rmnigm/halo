"""Frozen Blackwell NVFP4 linears with independently quantized forward and backward weights."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import (
    frozen_fp8_base_mode,
    frozen_fp8_bwd_nvfp4_enabled,
    frozen_nvfp4_base_mode,
    frozen_nvfp4_hadamard_enabled,
)
from halo.kernels.lowp.fake_quant_triton import mul_rn

NVFP4_DIM_ALIGNMENT = 128
NVFP4_GLOBAL_SCALE_FLOOR = torch.finfo(torch.float32).tiny
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_GLOBAL_SCALE_FLOOR = NVFP4_GLOBAL_SCALE_FLOOR
_GLOBAL_SCALE_DIVISOR = 2688.0
# Normalized WHT-16 (H_16 / 4) can amplify L_inf by at most 4x, so reserving 2 exponent bits avoids saturation.
_HADAMARD_GLOBAL_SCALE_DIVISOR = 672.0
# Row-wise FP8 E4M3 weights satisfy |w_fp8 * w_scale| <= 448 * amax(w_scale), so divisor / 448 is exact (6.0 / 1.5).
_FP8_E4M3_MAX = 448.0
_QUANT_BLOCKS = 128
# Elements per program of the single-pass abs-amax reduction, one atomic max each.
_AMAX_BLOCK = 8192
# Single-pass FP8 -> NVFP4 backward tile: BN=64 matches one 4-block SWIZZLE_32_4_4 k-tile; BK=32 matches 128 blocks.
_BWD_FP8_BK = 32
_BWD_FP8_BN = 64
# Divisible by 64 so block_offset = n0 // 16 aligns on 4-block swizzle tiles while bounding transient memory.
_BWD_FP8_CHUNK_ROWS = 1024


@functools.cache
def _device_capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def supports_frozen_nvfp4_device(device: torch.device) -> bool:
    """Whether the device provides Blackwell FP4 scaled GEMM and the required PyTorch dtype/API."""
    return (
        device.type == "cuda"
        and hasattr(torch, "float4_e2m1fn_x2")
        and hasattr(F, "scaled_mm")
        and torch.cuda.is_available()
        and _device_capability(torch.cuda.current_device() if device.index is None else device.index) >= (10, 0)
    )


def nvfp4_quantized_nbytes(rows: int, cols: int) -> int:
    """Exact byte footprint of NVFP4 codes, swizzled E4M3 block scales and FP32 global scale for ``[rows, cols]``."""
    return rows * (cols // 2) + triton.cdiv(rows, 128) * triton.cdiv(cols // 16, 4) * 512 + 4


def swizzle_nvfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pad and flatten logical ``[M, K/16]`` scales in cuBLAS SWIZZLE_32_4_4 order."""
    rows, blocks = scales.shape
    mt, kt = triton.cdiv(rows, 128), triton.cdiv(blocks, 4)
    padded = scales.new_zeros((mt * 128, kt * 4))
    padded[:rows, :blocks] = scales
    return padded.view(mt, 4, 32, kt, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


def unswizzle_nvfp4_scales(scales: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    """Recover logical ``[rows, blocks]`` scales from a flat SWIZZLE_32_4_4 buffer."""
    mt, kt = triton.cdiv(rows, 128), triton.cdiv(blocks, 4)
    return scales.view(mt, kt, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(mt * 128, kt * 4)[:rows, :blocks]


@triton.jit
def nvfp4_div_rn(a, b):
    """IEEE fp32 division with subnormals preserved for NVFP4 scaling."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def nvfp4_scale_offset(row, block, k_tiles):
    """Flat index of ``(row, block)`` in cuBLASLt ``SWIZZLE_32_4_4`` order."""
    return (((row // 128 * k_tiles + block // 4) * 32 + row % 32) * 4 + row % 128 // 32) * 4 + block % 4


@triton.jit
def nvfp4_max_nan(a, b):
    """NaN-propagating maximum for NVFP4 block reductions."""
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _wht2(vals):
    a, b = tl.split(vals)
    return tl.join(a + b, a - b)


@triton.jit
def _wht4(vals, ROWS: tl.constexpr):
    a, b = tl.split(vals.reshape(ROWS, 2, 2))
    return tl.join(_wht2(a + b), _wht2(a - b)).reshape(ROWS, 4)


@triton.jit
def _wht8(vals, ROWS: tl.constexpr):
    a, b = tl.split(vals.reshape(ROWS, 4, 2))
    return tl.join(_wht4(a + b, ROWS), _wht4(a - b, ROWS)).reshape(ROWS, 8)


@triton.jit
def _wht16(vals, ROWS: tl.constexpr):
    a, b = tl.split(vals.reshape(ROWS, 8, 2))
    inv4 = tl.full((ROWS, 16), 0.25, tl.float32)
    return mul_rn(tl.join(_wht8(a + b, ROWS), _wht8(a - b, ROWS)).reshape(ROWS, 16), inv4)


@triton.jit
def _global_scale_kernel(amax_ptr, out_ptr, FLOOR: tl.constexpr, DIVISOR: tl.constexpr = 2688.0):
    scale = tl.maximum(nvfp4_div_rn(tl.load(amax_ptr), DIVISOR), FLOOR, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr, scale)


@triton.jit(do_not_specialize=["m", "k", "sx0", "sx1", "n"])
def _abs_amax_kernel(
    x_ptr,
    out_bits_ptr,
    m,
    k,
    sx0,
    sx1,
    n,
    BLOCK: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
):
    """Single-pass ``max |x|`` into zero-initialized int32 ``out_bits_ptr`` as fp32 bits; NaN maps to ``0x7FC00000``
    so ``NaN > +inf > finite >= 0`` in signed int32."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n
    if IS_CONTIGUOUS:
        vals = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    else:
        row = offs // k
        col = offs % k
        vals = tl.load(x_ptr + row * sx0 + col * sx1, mask=valid, other=0.0).to(tl.float32)
    bits = vals.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    bits = tl.where(vals == vals, bits, 0x7FC00000)
    tl.atomic_max(out_bits_ptr, tl.max(bits, axis=0))


@triton.jit(do_not_specialize=["m", "k", "sx0", "sx1", "sq", "k_tiles", "row_offset", "block_offset"])
def _quantize_nvfp4_kernel(
    x_ptr,
    global_ptr,
    q_ptr,
    scale_ptr,
    m,
    k,
    sx0,
    sx1,
    sq,
    k_tiles,
    row_offset,
    block_offset,
    BLOCKS: tl.constexpr,
    USE_HADAMARD: tl.constexpr = False,
):
    idx = tl.arange(0, BLOCKS)
    row = tl.program_id(0).to(tl.int64) * (BLOCKS // 4) + idx // 4
    block = tl.program_id(1).to(tl.int64) * 4 + idx % 4
    valid = (row < m) & (block < k // 16)
    cols = block[:, None] * 16 + tl.arange(0, 16)[None, :]
    vals = tl.load(x_ptr + row[:, None] * sx0 + cols * sx1, valid[:, None], other=0).to(tl.float32)
    if USE_HADAMARD:
        vals = _wht16(vals, BLOCKS)
    amax = tl.reduce(tl.abs(vals), 1, nvfp4_max_nan)
    global_scale = tl.load(global_ptr)
    scale_f32 = tl.minimum(
        nvfp4_div_rn(nvfp4_div_rn(amax, 6.0), global_scale), 448.0, propagate_nan=tl.PropagateNan.ALL
    )
    scale = tl.where(valid, scale_f32, 0.0).to(tl.float8e4nv)
    divisor = mul_rn(scale.to(tl.float32), global_scale)
    normalized = nvfp4_div_rn(vals, tl.where(divisor == 0, 1.0, divisor)[:, None])
    normalized = tl.where((divisor == 0)[:, None], 0.0, normalized)
    even, odd = tl.split(normalized.reshape(BLOCKS, 8, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, $2, $1; cvt.u32.u8 $0, packed; }",
        constraints="=r,f,f",
        args=[even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(q_ptr + row[:, None] * sq + block[:, None] * 8 + tl.arange(0, 8)[None, :], packed, valid[:, None])
    offset = nvfp4_scale_offset(row + row_offset, block + block_offset, k_tiles)
    tl.store(scale_ptr + offset, scale, row < tl.cdiv(m, 128) * 128)


@triton.jit(do_not_specialize=["n", "k", "sw0", "sq", "k_tiles"])
def _quantize_bwd_from_fp8_kernel(
    w_ptr,
    w_scale_ptr,
    global_ptr,
    q_ptr,
    scale_ptr,
    n,
    k,
    sw0,
    sq,
    k_tiles,
    BK: tl.constexpr,
    BN: tl.constexpr,
    USE_HADAMARD: tl.constexpr = False,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_k = offs_k < k
    mask_n = offs_n < n

    # Coalesced [BN, BK] load from row-major w_fp8 [N, K], transpose and dequantize directly in registers.
    w_tile = tl.load(
        w_ptr + offs_n[:, None] * sw0 + offs_k[None, :],
        mask=mask_n[:, None] & mask_k[None, :],
        other=0.0,
    )
    w_scale = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    vals = mul_rn(tl.trans(w_tile.to(tl.float32)), w_scale[None, :])

    blocks_per_tile: tl.constexpr = BN // 16
    vals = vals.reshape(BK * blocks_per_tile, 16)
    if USE_HADAMARD:
        vals = _wht16(vals, BK * blocks_per_tile)

    amax = tl.reduce(tl.abs(vals), 1, nvfp4_max_nan)
    global_scale = tl.load(global_ptr)
    scale_f32 = tl.minimum(
        nvfp4_div_rn(nvfp4_div_rn(amax, 6.0), global_scale), 448.0, propagate_nan=tl.PropagateNan.ALL
    )

    block_idx = tl.arange(0, BK * blocks_per_tile)
    row = pid_k * BK + block_idx // blocks_per_tile
    block = pid_n * blocks_per_tile + block_idx % blocks_per_tile
    valid_block = (row < k) & (block < n // 16)
    scale = tl.where(valid_block, scale_f32, 0.0).to(tl.float8e4nv)

    divisor = mul_rn(scale.to(tl.float32), global_scale)
    normalized = nvfp4_div_rn(vals, tl.where(divisor == 0, 1.0, divisor)[:, None])
    normalized = tl.where((divisor == 0)[:, None], 0.0, normalized)
    even, odd = tl.split(normalized.reshape(BK * blocks_per_tile, 8, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, $2, $1; cvt.u32.u8 $0, packed; }",
        constraints="=r,f,f",
        args=[even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)

    q_cols = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(
        q_ptr + offs_k[:, None] * sq + q_cols[None, :],
        packed.reshape(BK, BN // 2),
        mask=mask_k[:, None] & (q_cols[None, :] < n // 2),
    )
    offset = nvfp4_scale_offset(row, block, k_tiles)
    tl.store(scale_ptr + offset, scale, row < tl.cdiv(k, 128) * 128)


def _wht2_eager(x: torch.Tensor) -> torch.Tensor:
    a, b = x.unbind(-1)
    return torch.stack((a + b, a - b), dim=-1)


def _wht4_eager(x: torch.Tensor) -> torch.Tensor:
    a, b = x.reshape(*x.shape[:-1], 2, 2).unbind(-1)
    return torch.stack((_wht2_eager(a + b), _wht2_eager(a - b)), dim=-1).reshape_as(x)


def _wht8_eager(x: torch.Tensor) -> torch.Tensor:
    a, b = x.reshape(*x.shape[:-1], 4, 2).unbind(-1)
    return torch.stack((_wht4_eager(a + b), _wht4_eager(a - b)), dim=-1).reshape_as(x)


def _wht16_eager(x: torch.Tensor) -> torch.Tensor:
    """Apply symmetric orthogonal 16-point Walsh-Hadamard transform (H_16 / 4) along the last dimension."""
    a, b = x.reshape(*x.shape[:-1], 8, 2).unbind(-1)
    return torch.stack((_wht8_eager(a + b), _wht8_eager(a - b)), dim=-1).reshape_as(x) * 0.25


def nvfp4_global_scale(amax: torch.Tensor, *, hadamard: bool = False) -> torch.Tensor:
    """Derive a 0-d FP32 NVFP4 global scale from a tensor ``amax`` without host sync."""
    divisor = _HADAMARD_GLOBAL_SCALE_DIVISOR if hadamard else _GLOBAL_SCALE_DIVISOR
    if amax.is_cuda:
        scale = torch.empty_like(amax)
        _global_scale_kernel[(1,)](amax, scale, FLOOR=_GLOBAL_SCALE_FLOOR, DIVISOR=divisor, num_warps=1)
        return scale
    return (amax / divisor).clamp_min(_GLOBAL_SCALE_FLOOR)


def nvfp4_bwd_global_scale_from_fp8_scale(w_scale: torch.Tensor, *, hadamard: bool = False) -> torch.Tensor:
    """Derive an exact NVFP4 backward ``global_scale`` directly from row-wise FP8 ``w_scale`` with zero extra pass."""
    amax_scale = (
        w_scale.detach().abs().amax().float() if w_scale.numel() else w_scale.new_zeros((), dtype=torch.float32)
    )
    divisor = (_HADAMARD_GLOBAL_SCALE_DIVISOR if hadamard else _GLOBAL_SCALE_DIVISOR) / _FP8_E4M3_MAX
    if amax_scale.is_cuda:
        scale = torch.empty_like(amax_scale)
        _global_scale_kernel[(1,)](amax_scale, scale, FLOOR=_GLOBAL_SCALE_FLOOR, DIVISOR=divisor, num_warps=1)
        return scale
    return (amax_scale / divisor).clamp_min(_GLOBAL_SCALE_FLOOR)


_global_scale = nvfp4_global_scale


def _quantize_eager(
    x: torch.Tensor, global_scale: torch.Tensor, *, hadamard: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.float().reshape(x.shape[0], x.shape[1] // 16, 16)
    if hadamard:
        blocks = _wht16_eager(blocks)
    scale = (blocks.abs().amax(-1) / 6.0 / global_scale).clamp_max(448).to(torch.float8_e4m3fn)
    divisor = scale.float() * global_scale
    vals = blocks / divisor.masked_fill(divisor == 0, 1).unsqueeze(-1)
    vals = vals.masked_fill((divisor == 0).unsqueeze(-1), 0).reshape(x.shape)
    mag = vals.abs()
    midpoints = torch.tensor(_E2M1_MIDPOINTS, device=x.device)
    codes = torch.bucketize(mag, midpoints).to(torch.uint8)
    ties_up = (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
    codes = (codes + ties_up.to(torch.uint8)) | (torch.signbit(vals).to(torch.uint8) << 3)
    return codes[:, 0::2] | (codes[:, 1::2] << 4), scale


def _quantize_into(
    x: torch.Tensor,
    q: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    rows: int,
    cols: int,
    row_offset: int = 0,
    block_offset: int = 0,
    hadamard: bool = False,
) -> None:
    m, k = x.shape
    if m == 0:
        return
    if x.is_cuda:
        if not supports_frozen_nvfp4_device(x.device):
            raise ValueError("NVFP4 quantization requires CUDA SM100+ and PyTorch with float4_e2m1fn_x2/scaled_mm.")
        grid = (triton.cdiv(m, 128) * 128 // (_QUANT_BLOCKS // 4), triton.cdiv(k // 16, 4))
        _quantize_nvfp4_kernel[grid](
            x,
            global_scale,
            q,
            scales,
            m,
            k,
            *x.stride(),
            q.stride(0),
            triton.cdiv(cols // 16, 4),
            row_offset,
            block_offset,
            BLOCKS=_QUANT_BLOCKS,
            USE_HADAMARD=hadamard,
            num_warps=4,
            enable_fp_fusion=False,
        )
    else:
        codes, logical_scales = _quantize_eager(x, global_scale, hadamard=hadamard)
        q.copy_(codes)
        mt, kt = triton.cdiv(rows, 128), triton.cdiv(cols // 16, 4)
        scales.view(mt, kt, 32, 4, 4)[
            row_offset // 128 : triton.cdiv(row_offset + m, 128),
            block_offset // 4 : triton.cdiv(block_offset + k // 16, 4),
        ] = swizzle_nvfp4_scales(logical_scales).view(triton.cdiv(m, 128), triton.cdiv(k // 16, 4), 32, 4, 4)


def _allocate_quantized(rows: int, cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.empty((rows, cols // 2), device=device, dtype=torch.uint8)
    scales = torch.empty(
        (triton.cdiv(rows, 128) * triton.cdiv(cols // 16, 4) * 512,), device=device, dtype=torch.float8_e4m3fn
    )
    return codes, scales


def nvfp4_abs_amax(x_2d: torch.Tensor) -> torch.Tensor:
    """Single-pass zero-allocation ``x_2d.abs().amax().float()`` returning a 0-d float32 tensor without host sync."""
    n = x_2d.numel()
    if n == 0:
        return x_2d.new_zeros((), dtype=torch.float32)
    if x_2d.is_cuda:
        out_bits = torch.zeros((), device=x_2d.device, dtype=torch.int32)
        m, k = x_2d.shape
        is_contig = x_2d.is_contiguous()
        _abs_amax_kernel[(triton.cdiv(n, _AMAX_BLOCK),)](
            x_2d,
            out_bits,
            m,
            k,
            x_2d.stride(0),
            x_2d.stride(1),
            n,
            BLOCK=_AMAX_BLOCK,
            IS_CONTIGUOUS=is_contig,
            num_warps=8,
        )
        return out_bits.view(torch.float32)
    return x_2d.detach().abs().amax().float()


def quantize_nvfp4_swizzled(
    x_2d: torch.Tensor, *, hadamard: bool = False, amax: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]``, K divisible by 16, optionally reusing its unrotated float32 scalar absolute maximum."""
    if x_2d.ndim != 2 or x_2d.shape[1] == 0 or x_2d.shape[1] % 16:
        raise ValueError("NVFP4 quantization requires a 2D matrix with positive K divisible by 16.")
    if x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("NVFP4 quantization requires bfloat16, float16 or float32 input.")
    if amax is not None and (amax.dtype != torch.float32 or amax.ndim != 0 or amax.device != x_2d.device):
        raise ValueError("NVFP4 amax must be a float32 scalar on the input device.")
    q, scales = _allocate_quantized(*x_2d.shape, x_2d.device)
    amax_f32 = nvfp4_abs_amax(x_2d) if amax is None else amax.detach()
    global_scale = _global_scale(amax_f32, hadamard=hadamard)
    _quantize_into(x_2d, q, scales, global_scale, rows=x_2d.shape[0], cols=x_2d.shape[1], hadamard=hadamard)
    return q.view(torch.float4_e2m1fn_x2), scales, global_scale


@torch.no_grad()
def quantize_bwd_from_fp8(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    hadamard: bool = False,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize transposed row-wise FP8 weight ``(w_fp8 * w_scale).T`` ``[K, N]`` to NVFP4 in one CUDA pass (or
    bounded row chunks on CPU)."""
    if w_fp8.ndim != 2 or w_fp8.shape[0] == 0 or w_fp8.shape[1] == 0 or w_fp8.shape[0] % 16:
        raise ValueError("quantize_bwd_from_fp8 requires a 2D weight with positive N divisible by 16 and K > 0.")
    n, k = w_fp8.shape
    w_scale_1d = w_scale.reshape(-1)
    if w_scale_1d.numel() != n:
        raise ValueError(f"Expected w_scale with {n} elements, got {w_scale_1d.numel()}.")
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("quantize_bwd_from_fp8 requires bfloat16, float16 or float32 out_dtype.")
    w_2d = w_fp8.contiguous()
    if global_scale is not None and (
        global_scale.ndim != 0 or global_scale.dtype != torch.float32 or global_scale.device != w_2d.device
    ):
        raise ValueError("quantize_bwd_from_fp8 requires global_scale to be a 0-d float32 tensor on w_fp8's device.")
    s_1d = w_scale_1d.to(device=w_2d.device, dtype=torch.float32).contiguous()
    qb, sb = _allocate_quantized(k, n, w_2d.device)
    if w_2d.is_cuda:
        if not supports_frozen_nvfp4_device(w_2d.device):
            raise ValueError("NVFP4 quantization requires CUDA SM100+ and PyTorch with float4_e2m1fn_x2/scaled_mm.")
        gs = nvfp4_bwd_global_scale_from_fp8_scale(s_1d, hadamard=hadamard) if global_scale is None else global_scale
        k_tiles = triton.cdiv(n // 16, 4)
        grid = (triton.cdiv(k, 128) * (128 // _BWD_FP8_BK), k_tiles)
        _quantize_bwd_from_fp8_kernel[grid](
            w_2d,
            s_1d,
            gs,
            qb,
            sb,
            n,
            k,
            w_2d.stride(0),
            qb.stride(0),
            k_tiles,
            BK=_BWD_FP8_BK,
            BN=_BWD_FP8_BN,
            USE_HADAMARD=hadamard,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return qb.view(torch.float4_e2m1fn_x2), sb, gs
    s_col = s_1d.unsqueeze(1)
    if global_scale is not None:
        for n0 in range(0, n, _BWD_FP8_CHUNK_ROWS):
            n1 = min(n0 + _BWD_FP8_CHUNK_ROWS, n)
            deq = w_2d[n0:n1].float() * s_col[n0:n1]
            _quantize_into(
                deq.t(),
                qb[:, n0 // 2 : n1 // 2],
                sb,
                global_scale,
                rows=k,
                cols=n,
                block_offset=n0 // 16,
                hadamard=hadamard,
            )
        return qb.view(torch.float4_e2m1fn_x2), sb, global_scale
    if n <= _BWD_FP8_CHUNK_ROWS:
        deq = (w_2d.float() * s_col).to(out_dtype)
        gs = _global_scale(deq.abs().amax().float(), hadamard=hadamard)
        _quantize_into(deq.t(), qb, sb, gs, rows=k, cols=n, hadamard=hadamard)
        return qb.view(torch.float4_e2m1fn_x2), sb, gs
    amax_chunks = [
        (w_2d[n0 : min(n0 + _BWD_FP8_CHUNK_ROWS, n)].float() * s_col[n0 : min(n0 + _BWD_FP8_CHUNK_ROWS, n)])
        .to(out_dtype)
        .abs()
        .amax()
        .float()
        for n0 in range(0, n, _BWD_FP8_CHUNK_ROWS)
    ]
    gs = _global_scale(torch.stack(amax_chunks).amax(), hadamard=hadamard)
    for n0 in range(0, n, _BWD_FP8_CHUNK_ROWS):
        n1 = min(n0 + _BWD_FP8_CHUNK_ROWS, n)
        deq = (w_2d[n0:n1].float() * s_col[n0:n1]).to(out_dtype)
        _quantize_into(
            deq.t(),
            qb[:, n0 // 2 : n1 // 2],
            sb,
            gs,
            rows=k,
            cols=n,
            block_offset=n0 // 16,
            hadamard=hadamard,
        )
    return qb.view(torch.float4_e2m1fn_x2), sb, gs


@triton.jit(do_not_specialize=["rows", "cols", "start"])
def _dequantize_nvfp4_kernel(
    q_ptr, s_ptr, g_ptr, out_ptr, rows, cols, start, BLOCK: tl.constexpr, USE_HADAMARD: tl.constexpr = False
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // cols + start, idx % cols
    valid = idx < rows * cols
    byte = tl.load(q_ptr + row * (cols // 2) + col // 2, valid, other=0).to(tl.int32)
    code = (byte >> (4 * (col % 2))) & 15
    mag = code & 7
    # E2M1 has a subnormal 0.5; the other codes use a one-bit mantissa and bias one.
    value = tl.where(mag < 2, mag * 0.5, (1.0 + (mag & 1) * 0.5) * tl.exp2((mag >> 1) - 1.0))
    value = mul_rn(value, tl.where((code & 8) != 0, -1.0, 1.0))
    scale = tl.load(s_ptr + nvfp4_scale_offset(row, col // 16, tl.cdiv(cols // 16, 4)), valid, other=0.0).to(
        tl.float32
    )
    out = mul_rn(mul_rn(value, scale), tl.load(g_ptr))
    if USE_HADAMARD:
        out = _wht16(out.reshape(BLOCK // 16, 16), BLOCK // 16).reshape(BLOCK)
    tl.store(out_ptr + idx, out, valid)


def _dequantize_rows(
    q: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    start: int,
    rows: int,
    out_dtype: torch.dtype,
    *,
    hadamard: bool = False,
) -> torch.Tensor:
    cols = q.shape[1] * 2
    out = torch.empty((rows, cols), device=q.device, dtype=out_dtype)
    if not out.numel():
        return out
    if q.is_cuda:
        _dequantize_nvfp4_kernel[(triton.cdiv(out.numel(), 1024),)](
            q.view(torch.uint8),
            scales,
            global_scale,
            out,
            rows,
            cols,
            start,
            BLOCK=1024,
            USE_HADAMARD=hadamard,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out
    raw = q.view(torch.uint8)[start : start + rows]
    codes = torch.stack((raw & 15, raw >> 4), -1).reshape(rows, cols)
    levels = torch.tensor(_E2M1_LEVELS, device=q.device)
    vals = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1.0, 1.0)
    logical = unswizzle_nvfp4_scales(scales, q.shape[0], cols // 16)[start : start + rows].float()
    blocks = vals.reshape(rows, cols // 16, 16) * logical.unsqueeze(-1) * global_scale
    if hadamard:
        blocks = _wht16_eager(blocks)
    return blocks.reshape(rows, cols).to(out_dtype)


def dequantize_nvfp4(
    q: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    hadamard: bool = False,
) -> torch.Tensor:
    """Decode the stored FP4 codes and both scales into the requested floating dtype."""
    return _dequantize_rows(q, scales, global_scale, 0, q.shape[0], out_dtype, hadamard=hadamard)


def nvfp4_mm_prequant(
    q_a: torch.Tensor,
    scale_a: torch.Tensor,
    global_scale_a: torch.Tensor,
    w_bwd: torch.Tensor,
    scale_bwd: torch.Tensor,
    global_scale_bwd: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Multiply pre-quantized NVFP4 activation ``q_a [M, N/2]`` by NVFP4 weight ``w_bwd [K, N/2]``."""
    if q_a.shape[0] == 0:
        return torch.empty((0, w_bwd.shape[0]), device=q_a.device, dtype=out_dtype)
    if not q_a.is_cuda:
        # Q^T Q = I so multiplying the rotated FP4 payloads directly matches the Blackwell Tensor Core path.
        return (
            dequantize_nvfp4(q_a, scale_a, global_scale_a) @ dequantize_nvfp4(w_bwd, scale_bwd, global_scale_bwd).t()
        ).to(out_dtype)
    out = F.scaled_mm(
        q_a,
        w_bwd.t(),
        scale_a=[scale_a, global_scale_a],
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        scale_b=[scale_bwd, global_scale_bwd],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=torch.bfloat16,
    )
    return out if out_dtype == torch.bfloat16 else out.to(out_dtype)


def nvfp4_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    hadamard: bool = False,
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamically quantize ``x`` to NVFP4 and compute ``x @ weight^T``."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    q, sx, gx = quantize_nvfp4_swizzled(x, hadamard=hadamard, amax=amax)
    return nvfp4_mm_prequant(q, sx, gx, weight, scales, global_scale, x.dtype)


_nvfp4_mm = nvfp4_mm


@dataclass(frozen=True)
class FrozenNVFP4Weight:
    """Two frozen NVFP4 orientations; dequantization restores the stored forward base, not its unquantized source."""

    w_fwd: torch.Tensor
    scale_fwd: torch.Tensor
    global_scale_fwd: torch.Tensor
    w_bwd: torch.Tensor
    scale_bwd: torch.Tensor
    global_scale_bwd: torch.Tensor
    orig_dtype: torch.dtype
    hadamard: bool = False

    @property
    def out_features(self) -> int:
        return self.w_fwd.shape[0]

    @property
    def in_features(self) -> int:
        return self.w_fwd.shape[1] * 2

    @property
    def device(self) -> torch.device:
        return self.w_fwd.device

    @property
    def nbytes(self) -> int:
        tensors = (
            self.w_fwd,
            self.scale_fwd,
            self.global_scale_fwd,
            self.w_bwd,
            self.scale_bwd,
            self.global_scale_bwd,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    @classmethod
    def from_tensor(cls, weight: torch.Tensor, *, hadamard: bool | None = None) -> FrozenNVFP4Weight:
        """Quantize both contraction axes of a frozen weight without retaining the floating source."""
        return cls.from_slices((weight,), hadamard=hadamard)

    @classmethod
    @torch.no_grad()
    def from_slices(cls, weights: Sequence[torch.Tensor], *, hadamard: bool | None = None) -> FrozenNVFP4Weight:
        """Quantize aligned row slices directly into both orientations, without a floating concatenation/transpose."""
        if not weights:
            raise ValueError("FrozenNVFP4Weight requires at least one weight.")
        first = weights[0]
        if first.ndim != 2:
            raise ValueError("FrozenNVFP4Weight requires 2D weights.")
        k = first.shape[1]
        if any(
            w.ndim != 2
            or w.shape[1] != k
            or w.device != first.device
            or w.dtype != first.dtype
            or w.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or not w.shape[0]
            or not k
            or w.shape[0] % NVFP4_DIM_ALIGNMENT
            or k % NVFP4_DIM_ALIGNMENT
            for w in weights
        ):
            raise ValueError(
                "FrozenNVFP4Weight requires matching dtype/device/K and positive dimensions divisible by 128."
            )
        use_hadamard = frozen_nvfp4_hadamard_enabled() if hadamard is None else hadamard
        n = sum(w.shape[0] for w in weights)
        amax = torch.stack([w.detach().abs().amax().float() for w in weights]).amax()
        global_scale = _global_scale(amax, hadamard=use_hadamard)
        qf, sf = _allocate_quantized(n, k, first.device)
        qb, sb = _allocate_quantized(k, n, first.device)
        offset = 0
        for weight in weights:
            count = weight.shape[0]
            _quantize_into(
                weight,
                qf[offset : offset + count],
                sf,
                global_scale,
                rows=n,
                cols=k,
                row_offset=offset,
                hadamard=use_hadamard,
            )
            _quantize_into(
                weight.t(),
                qb[:, offset // 2 : (offset + count) // 2],
                sb,
                global_scale,
                rows=k,
                cols=n,
                block_offset=offset // 16,
                hadamard=use_hadamard,
            )
            offset += count
        return cls(
            qf.view(torch.float4_e2m1fn_x2),
            sf,
            global_scale,
            qb.view(torch.float4_e2m1fn_x2),
            sb,
            global_scale.clone(),
            first.dtype,
            hadamard=use_hadamard,
        )

    def dequantize(
        self, start: int = 0, length: int | None = None, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Decode forward weight rows for state dictionaries, adapter merge and device/dtype restoration."""
        rows = self.out_features - start if length is None else length
        if start < 0 or rows < 0 or start + rows > self.out_features:
            raise ValueError("FrozenNVFP4Weight.dequantize row range is outside the weight.")
        return _dequantize_rows(
            self.w_fwd,
            self.scale_fwd,
            self.global_scale_fwd,
            start,
            rows,
            self.orig_dtype if out_dtype is None else out_dtype,
            hadamard=self.hadamard,
        )

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Apply the frozen forward orientation to dynamically quantized activations."""
        return _nvfp4_mm(x_2d, self.w_fwd, self.scale_fwd, self.global_scale_fwd, hadamard=self.hadamard)

    def backward_dx(self, grad_2d: torch.Tensor) -> torch.Tensor:
        """Apply the independently quantized transpose without allocating a weight transpose during backward."""
        return _nvfp4_mm(grad_2d, self.w_bwd, self.scale_bwd, self.global_scale_bwd, hadamard=self.hadamard)


def warm_frozen_nvfp4_kernels(model: nn.Module) -> None:
    """Warm shape-independent quantization and restoration kernels before the first training step."""
    nvfp4_mode = frozen_nvfp4_base_mode()
    bwd_nvfp4 = nvfp4_mode == "off" and frozen_fp8_base_mode() == "fp8_bwd" and frozen_fp8_bwd_nvfp4_enabled()
    if nvfp4_mode == "off" and not bwd_nvfp4:
        return
    hadamard = frozen_nvfp4_hadamard_enabled()
    devices = {
        (p.device, p.dtype) for p in model.parameters() if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)
    }
    for device, dtype in devices:
        if not supports_frozen_nvfp4_device(device):
            if nvfp4_mode != "off":
                raise ValueError("HALO_FROZEN_NVFP4_BASE requires a CUDA SM100+ device and PyTorch NVFP4 support.")
            continue
        with torch.no_grad():
            x = torch.zeros((128, 128), device=device, dtype=dtype)
            weight = FrozenNVFP4Weight.from_tensor(x, hadamard=hadamard)
            weight.forward(x)
            weight.backward_dx(x)
            weight.dequantize()
            nvfp4_abs_amax(torch.zeros((16, 256), device=device, dtype=dtype)[:, ::2])
            w_fp8 = torch.zeros((128, 128), device=device, dtype=torch.float8_e4m3fn)
            w_scale = torch.ones((128,), device=device, dtype=torch.float32)
            quantize_bwd_from_fp8(w_fp8, w_scale, out_dtype=dtype, hadamard=hadamard)
