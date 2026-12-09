"""Blackwell SM100+ NVFP4 backward quantization and two-level ``F.scaled_mm`` primitives for frozen FP8 linears."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled
from halo.kernels.lowp.fake_quant_triton import mul_rn

NVFP4_DIM_ALIGNMENT = 128
# Backward GEMM dX = dy @ W contracts over out_features (K_bwd), which only needs one 4-block SWIZZLE_32_4_4 k-tile.
NVFP4_BWD_K_ALIGNMENT = 64
NVFP4_GLOBAL_SCALE_FLOOR = torch.finfo(torch.float32).tiny
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_GLOBAL_SCALE_DIVISOR = 2688.0
# Row-wise FP8 E4M3 weights satisfy |w_fp8 * w_scale| <= 448 * amax(w_scale), so divisor / 448 is exact (6.0).
_FP8_E4M3_MAX = 448.0
_QUANT_BLOCKS = 128
# Single-pass FP8 -> NVFP4 backward tile: BN=64 matches one 4-block SWIZZLE_32_4_4 k-tile; BK=64 with 8 warps keeps
# 16 elements/thread (0 spills on SM120) while widening coalesced FP8 row loads to 64 B.
_BWD_FP8_BK = 64
_BWD_FP8_BN = 64
_BWD_FP8_NUM_WARPS = 8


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
def nvfp4_quantize_blocks(vals_f32, global_scale, valid_block, N_BLOCKS: tl.constexpr):
    """Quantize ``[N_BLOCKS, 16]`` fp32 blocks to packed ``[N_BLOCKS, 8]`` E2M1x2 uint8 bytes, E4M3 scales, and block
    amax."""
    block_amax = tl.reduce(tl.abs(vals_f32), 1, nvfp4_max_nan)
    scale_f32 = tl.minimum(
        nvfp4_div_rn(nvfp4_div_rn(block_amax, 6.0), global_scale), 448.0, propagate_nan=tl.PropagateNan.ALL
    )
    scale = tl.where(valid_block, scale_f32, 0.0).to(tl.float8e4nv)
    divisor = mul_rn(scale.to(tl.float32), global_scale)
    normalized = nvfp4_div_rn(vals_f32, tl.where(divisor == 0, 1.0, divisor)[:, None])
    normalized = tl.where((divisor == 0)[:, None], 0.0, normalized)
    even, odd = tl.split(normalized.reshape(N_BLOCKS, 8, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, $2, $1; cvt.u32.u8 $0, packed; }",
        constraints="=r,f,f",
        args=[even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    return packed, scale, block_amax


@triton.jit
def _global_scale_kernel(amax_ptr, out_ptr, FLOOR: tl.constexpr, DIVISOR: tl.constexpr = 2688.0):
    scale = tl.maximum(nvfp4_div_rn(tl.load(amax_ptr), DIVISOR), FLOOR, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr, scale)


@triton.jit(do_not_specialize=["m", "k", "sx0", "sx1", "sq", "k_tiles"])
def _quantize_nvfp4_kernel(
    x_ptr,
    amax_ptr,
    global_out_ptr,
    q_ptr,
    scale_ptr,
    m,
    k,
    sx0,
    sx1,
    sq,
    k_tiles,
    BLOCKS: tl.constexpr,
    FLOOR: tl.constexpr,
    DIVISOR: tl.constexpr = 2688.0,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    global_scale = tl.maximum(nvfp4_div_rn(tl.load(amax_ptr), DIVISOR), FLOOR, propagate_nan=tl.PropagateNan.ALL)
    if pid_m == 0 and pid_k == 0:
        tl.store(global_out_ptr, global_scale)
    idx = tl.arange(0, BLOCKS)
    row = pid_m.to(tl.int64) * (BLOCKS // 4) + idx // 4
    block = pid_k.to(tl.int64) * 4 + idx % 4
    valid = (row < m) & (block < k // 16)
    cols = block[:, None] * 16 + tl.arange(0, 16)[None, :]
    vals = tl.load(x_ptr + row[:, None] * sx0 + cols * sx1, valid[:, None], other=0).to(tl.float32)
    packed, scale, _ = nvfp4_quantize_blocks(vals, global_scale, valid, BLOCKS)
    tl.store(q_ptr + row[:, None] * sq + block[:, None] * 8 + tl.arange(0, 8)[None, :], packed, valid[:, None])
    tl.store(scale_ptr + nvfp4_scale_offset(row, block, k_tiles), scale, row < tl.cdiv(m, 128) * 128)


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
    block_idx = tl.arange(0, BK * blocks_per_tile)
    row = pid_k * BK + block_idx // blocks_per_tile
    block = pid_n * blocks_per_tile + block_idx % blocks_per_tile
    valid_block = (row < k) & (block < n // 16)
    packed, scale, _ = nvfp4_quantize_blocks(
        vals.reshape(BK * blocks_per_tile, 16), tl.load(global_ptr), valid_block, BK * blocks_per_tile
    )

    q_cols = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(
        q_ptr + offs_k[:, None] * sq + q_cols[None, :],
        packed.reshape(BK, BN // 2),
        mask=mask_k[:, None] & (q_cols[None, :] < n // 2),
    )
    tl.store(scale_ptr + nvfp4_scale_offset(row, block, k_tiles), scale, row < tl.cdiv(k, 128) * 128)


def nvfp4_global_scale(amax: torch.Tensor) -> torch.Tensor:
    """Derive a 0-d FP32 NVFP4 global scale from a tensor ``amax`` without host sync."""
    if amax.is_cuda:
        scale = torch.empty_like(amax)
        _global_scale_kernel[(1,)](
            amax, scale, FLOOR=NVFP4_GLOBAL_SCALE_FLOOR, DIVISOR=_GLOBAL_SCALE_DIVISOR, num_warps=1
        )
        return scale
    return (amax / _GLOBAL_SCALE_DIVISOR).clamp_min(NVFP4_GLOBAL_SCALE_FLOOR)


def nvfp4_bwd_global_scale_from_fp8_scale(w_scale: torch.Tensor) -> torch.Tensor:
    """Derive an exact NVFP4 backward ``global_scale`` directly from row-wise FP8 ``w_scale`` with zero extra pass."""
    amax_scale = (
        w_scale.detach().abs().amax().float() if w_scale.numel() else w_scale.new_zeros((), dtype=torch.float32)
    )
    divisor = _GLOBAL_SCALE_DIVISOR / _FP8_E4M3_MAX
    if amax_scale.is_cuda:
        scale = torch.empty_like(amax_scale)
        _global_scale_kernel[(1,)](amax_scale, scale, FLOOR=NVFP4_GLOBAL_SCALE_FLOOR, DIVISOR=divisor, num_warps=1)
        return scale
    return (amax_scale / divisor).clamp_min(NVFP4_GLOBAL_SCALE_FLOOR)


def _quantize_eager(x: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.float().reshape(x.shape[0], x.shape[1] // 16, 16)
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


def _dequantize_eager(q: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    rows, cols = q.shape[0], q.shape[1] * 2
    raw = q.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), -1).reshape(rows, cols)
    levels = torch.tensor(_E2M1_LEVELS, device=q.device)
    vals = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1.0, 1.0)
    logical = unswizzle_nvfp4_scales(scales, rows, cols // 16).float()
    return (vals.reshape(rows, cols // 16, 16) * logical.unsqueeze(-1) * global_scale).reshape(rows, cols)


def _allocate_quantized(rows: int, cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.empty((rows, cols // 2), device=device, dtype=torch.uint8)
    scales = torch.empty(
        (triton.cdiv(rows, 128) * triton.cdiv(cols // 16, 4) * 512,), device=device, dtype=torch.float8_e4m3fn
    )
    return codes, scales


def nvfp4_abs_amax(x_2d: torch.Tensor) -> torch.Tensor:
    """Zero-allocation ``x_2d.abs().amax().float()`` returning a 0-d float32 tensor without host sync."""
    if x_2d.numel() == 0:
        return x_2d.new_zeros((), dtype=torch.float32)
    return torch.linalg.vector_norm(x_2d.detach(), ord=float("inf"), dtype=torch.float32)


def quantize_nvfp4_swizzled(
    x_2d: torch.Tensor, *, amax: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]``, K divisible by 16, optionally reusing its float32 scalar absolute maximum."""
    if x_2d.ndim != 2 or x_2d.shape[1] == 0 or x_2d.shape[1] % 16:
        raise ValueError("NVFP4 quantization requires a 2D matrix with positive K divisible by 16.")
    if x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("NVFP4 quantization requires bfloat16, float16 or float32 input.")
    if amax is not None and (amax.dtype != torch.float32 or amax.ndim != 0 or amax.device != x_2d.device):
        raise ValueError("NVFP4 amax must be a float32 scalar on the input device.")
    m, k = x_2d.shape
    q, scales = _allocate_quantized(m, k, x_2d.device)
    amax_f32 = nvfp4_abs_amax(x_2d) if amax is None else amax.detach()
    if m > 0 and x_2d.is_cuda:
        if not supports_frozen_nvfp4_device(x_2d.device):
            raise ValueError("NVFP4 quantization requires CUDA SM100+ and PyTorch with float4_e2m1fn_x2/scaled_mm.")
        global_scale = torch.empty((), device=x_2d.device, dtype=torch.float32)
        k_tiles = triton.cdiv(k // 16, 4)
        grid = (triton.cdiv(m, 128) * 128 // (_QUANT_BLOCKS // 4), k_tiles)
        _quantize_nvfp4_kernel[grid](
            x_2d,
            amax_f32,
            global_scale,
            q,
            scales,
            m,
            k,
            *x_2d.stride(),
            q.stride(0),
            k_tiles,
            BLOCKS=_QUANT_BLOCKS,
            FLOOR=NVFP4_GLOBAL_SCALE_FLOOR,
            DIVISOR=_GLOBAL_SCALE_DIVISOR,
            num_warps=4,
            enable_fp_fusion=False,
        )
    else:
        global_scale = nvfp4_global_scale(amax_f32)
        if m > 0:
            codes, logical_scales = _quantize_eager(x_2d, global_scale)
            q.copy_(codes)
            scales.copy_(swizzle_nvfp4_scales(logical_scales))
    return q.view(torch.float4_e2m1fn_x2), scales, global_scale


@torch.no_grad()
def quantize_bwd_from_fp8(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize transposed row-wise FP8 weight ``(w_fp8 * w_scale).T`` ``[K, N]`` to NVFP4 in one CUDA pass (or eager
    CPU fallback)."""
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
    gs = nvfp4_bwd_global_scale_from_fp8_scale(s_1d) if global_scale is None else global_scale
    if w_2d.is_cuda:
        if not supports_frozen_nvfp4_device(w_2d.device):
            raise ValueError("NVFP4 quantization requires CUDA SM100+ and PyTorch with float4_e2m1fn_x2/scaled_mm.")
        qb, sb = _allocate_quantized(k, n, w_2d.device)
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
            num_warps=_BWD_FP8_NUM_WARPS,
            enable_fp_fusion=False,
        )
        return qb.view(torch.float4_e2m1fn_x2), sb, gs
    deq_t = (w_2d.float() * s_1d.unsqueeze(1)).t()
    codes, logical_scales = _quantize_eager(deq_t, gs)
    return codes.view(torch.float4_e2m1fn_x2), swizzle_nvfp4_scales(logical_scales), gs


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
        return (
            _dequantize_eager(q_a, scale_a, global_scale_a) @ _dequantize_eager(w_bwd, scale_bwd, global_scale_bwd).t()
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
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamically quantize ``x`` to NVFP4 and compute ``x @ weight^T``."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    q, sx, gx = quantize_nvfp4_swizzled(x, amax=amax)
    return nvfp4_mm_prequant(q, sx, gx, weight, scales, global_scale, x.dtype)


def warm_frozen_nvfp4_kernels(model: nn.Module) -> None:
    """Warm shape-independent NVFP4 backward quantization and GEMM kernels before the first training step."""
    if not (frozen_fp8_base_enabled() and frozen_fp8_bwd_nvfp4_enabled()):
        return
    devices = {
        (p.device, p.dtype) for p in model.parameters() if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)
    }
    for device, dtype in devices:
        if not supports_frozen_nvfp4_device(device):
            continue
        with torch.no_grad():
            x = torch.zeros((128, 128), device=device, dtype=dtype)
            w_fp8 = torch.zeros((128, 128), device=device, dtype=torch.float8_e4m3fn)
            w_scale = torch.ones((128,), device=device, dtype=torch.float32)
            w_bwd, s_bwd, gs_bwd = quantize_bwd_from_fp8(w_fp8, w_scale, out_dtype=dtype)
            nvfp4_mm(x, w_bwd, s_bwd, gs_bwd)
            nvfp4_abs_amax(torch.zeros((16, 256), device=device, dtype=dtype)[:, ::2])
