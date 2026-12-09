"""Fused packed SiLU-GLU backward with single-pass SWIZZLE_32_4_4 NVFP4 gradient quantization for Muse Glimmer."""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled, muse_glimmer_kernels_enabled
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.kernels.frozen_nvfp4_linear import (
    NVFP4_GLOBAL_SCALE_FLOOR,
    nvfp4_div_rn,
    nvfp4_max_nan,
    nvfp4_quantize_blocks,
    nvfp4_scale_offset,
    supports_frozen_nvfp4_device,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.lora_dropout_linear import is_plain_tensor

GLU_NVFP4_BM = 32
GLU_NVFP4_BN = 64
GLU_NVFP4_NUM_WARPS = 8
GLU_NVFP4_MIN_TOKENS = 4096
# 2688 / 4 = 672 leaves 4x dynamic-range headroom above the EMA amax before E4M3 block scales clamp at 448.
_EMA_GLOBAL_SCALE_DIVISOR = 672.0
_EMA_ZERO_FALLBACK_SCALE = 1.0 / _EMA_GLOBAL_SCALE_DIVISOR
_EMA_DECAY = 0.5
_GLU_NVFP4_DTYPES = (torch.bfloat16, torch.float16)


def fp8_weight_uses_nvfp4_bwd(fp8_weight: FrozenFP8Weight) -> bool:
    """Whether ``fp8_weight`` executes cached or streaming Blackwell NVFP4 backward ``dX``."""
    return fp8_weight.w_nvfp4_bwd_cache is not None or (
        fp8_weight.w_col_cache is None and fp8_weight.uses_nvfp4_bwd_cache
    )


def can_fuse_glu_nvfp4_bwd(gate_up: torch.Tensor, fp8_weight: FrozenFP8Weight | None) -> bool:
    """Whether ``gate_up`` has enough token rows and Blackwell NVFP4 eligibility to fuse ``d_gate_up`` quantization."""
    packed_width = gate_up.shape[-1] if gate_up.ndim > 0 else 0
    width = packed_width // 2
    n_rows = gate_up.numel() // packed_width if packed_width > 0 else 0
    return (
        fp8_weight is not None
        and n_rows >= GLU_NVFP4_MIN_TOKENS
        and gate_up.is_cuda
        and is_plain_tensor(gate_up)
        and gate_up.dtype in _GLU_NVFP4_DTYPES
        and width > 0
        and width % GLU_NVFP4_BN == 0
        and torch.is_grad_enabled()
        and gate_up.requires_grad
        and supports_frozen_nvfp4_device(gate_up.device)
        and fp8_weight_uses_nvfp4_bwd(fp8_weight)
    )


@triton.jit
def _advance_amax_ema_kernel(
    state_ptr,
    out_scalar_ptr,
    FLOOR: tl.constexpr,
    ZERO_FALLBACK: tl.constexpr,
    DIVISOR: tl.constexpr = 672.0,
    DECAY: tl.constexpr = 0.5,
    INIT: tl.constexpr = False,
):
    actual = tl.load(state_ptr.to(tl.pointer_type(tl.int32)) + 2).to(tl.float32, bitcast=True)
    tl.store(state_ptr + 2, 0.0)
    actual_finite = (actual == actual) & (actual < float("inf"))
    if INIT:
        ema = tl.where(actual_finite, actual, 0.0)
        tl.store(out_scalar_ptr, actual)
    else:
        tl.store(out_scalar_ptr, tl.load(state_ptr + 1))
        prev = tl.load(state_ptr)
        prev_finite = (prev == prev) & (prev < float("inf"))
        next_ema = tl.where(prev_finite, tl.maximum(actual, prev * DECAY), actual)
        ema = tl.where(actual_finite, next_ema, prev)
    tl.store(state_ptr, ema)
    scaled = tl.maximum(nvfp4_div_rn(ema, DIVISOR), FLOOR, propagate_nan=tl.PropagateNan.ALL)
    tl.store(state_ptr + 1, tl.where(ema == 0.0, ZERO_FALLBACK, scaled))


@triton.jit(do_not_specialize=["n_rows", "stride_gus", "k_tiles"])
def _packed_silu_mul_bwd_nvfp4_kernel(
    gu_ptr,
    gu_scale_ptr,
    dout_ptr,
    global_scale_ptr,
    dgu_ptr,
    q_ptr,
    scale_ptr,
    actual_amax_i32_ptr,
    n_rows,
    width,
    stride_gu,
    stride_gus,
    stride_dout,
    k_tiles,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    EMIT_NVFP4: tl.constexpr = True,
    FP8_GATE_UP: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rows_64 = rows.to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    valid_row = rows < n_rows
    valid = valid_row[:, None] & (cols[None, :] < width)
    dgu_dtype = dgu_ptr.dtype.element_ty

    # Retire gate/sigmoid before loading dout and up so peak live registers stay <= 64 on SM120.
    gate = tl.load(gu_ptr + rows_64[:, None] * stride_gu + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if FP8_GATE_UP:
        s_gate = tl.load(gu_scale_ptr + rows_64 * stride_gus, mask=valid_row, other=0.0).to(tl.float32)
        gate = gate * s_gate[:, None]
    sigmoid = tl.sigmoid(gate)
    act = gate * sigmoid
    d_silu = sigmoid + act * (1.0 - sigmoid)

    dout = tl.load(dout_ptr + rows_64[:, None] * stride_dout + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    dup_r = (dout * act).to(dgu_dtype)
    d_silu_dout = dout * d_silu

    up = tl.load(gu_ptr + rows_64[:, None] * stride_gu + width + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if FP8_GATE_UP:
        s_up = tl.load(gu_scale_ptr + rows_64 * stride_gus + 1, mask=valid_row, other=0.0).to(tl.float32)
        up = up * s_up[:, None]
    dgate_r = (d_silu_dout * up).to(dgu_dtype)

    dgu_off = rows_64[:, None] * (2 * width) + cols[None, :]
    tl.store(dgu_ptr + dgu_off, dgate_r, mask=valid)
    tl.store(dgu_ptr + dgu_off + width, dup_r, mask=valid)

    # Retire CTA amax into global memory before NVFP4 quantization so block_amax is dead inside nvfp4_quantize_blocks.
    both_abs = tl.maximum(
        tl.where(valid, tl.abs(dgate_r.to(tl.float32)), 0.0),
        tl.where(valid, tl.abs(dup_r.to(tl.float32)), 0.0),
        propagate_nan=tl.PropagateNan.ALL,
    )
    cta_amax = tl.reduce(tl.reduce(both_abs, 1, nvfp4_max_nan), 0, nvfp4_max_nan)
    amax_bits = tl.where(cta_amax == cta_amax, cta_amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF, 0x7FC00000)
    tl.atomic_max(actual_amax_i32_ptr, amax_bits)

    if EMIT_NVFP4:
        blocks_per_row: tl.constexpr = BN // 16
        n_blocks: tl.constexpr = BM * blocks_per_row
        block_idx = tl.arange(0, n_blocks)
        b_row = pid_m * BM + block_idx // blocks_per_row
        b_col_gate = pid_n * blocks_per_row + block_idx % blocks_per_row
        valid_block = (b_row < n_rows) & (b_col_gate < width // 16)
        scale_mask = b_row < tl.cdiv(n_rows, 128) * 128
        q_cols = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        q_valid = valid_row[:, None] & (q_cols[None, :] < width // 2)
        global_scale = tl.load(global_scale_ptr)

        q_gate, s_gate_q, _ = nvfp4_quantize_blocks(
            dgate_r.to(tl.float32).reshape(n_blocks, 16), global_scale, valid_block, n_blocks
        )
        tl.store(q_ptr + rows_64[:, None] * width + q_cols[None, :], q_gate.reshape(BM, BN // 2), mask=q_valid)
        tl.store(scale_ptr + nvfp4_scale_offset(b_row, b_col_gate, k_tiles), s_gate_q, mask=scale_mask)

        q_up, s_up_q, _ = nvfp4_quantize_blocks(
            dup_r.to(tl.float32).reshape(n_blocks, 16), global_scale, valid_block, n_blocks
        )
        q_up_off = rows_64[:, None] * width + (width // 2) + q_cols[None, :]
        tl.store(q_ptr + q_up_off, q_up.reshape(BM, BN // 2), mask=q_valid)
        tl.store(scale_ptr + nvfp4_scale_offset(b_row, width // 16 + b_col_gate, k_tiles), s_up_q, mask=scale_mask)


def packed_silu_mul_bwd_nvfp4(
    gu_2d: torch.Tensor,
    grad_2d: torch.Tensor,
    fp8_weight: FrozenFP8Weight,
    *,
    gu_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
    """Compute BF16/FP16 ``d_gate_up`` and, from call 2 on, fused NVFP4 ``(q, scales, global_scale)`` in two launches.

    ``fp8_weight.dgu_amax_ema`` holds ``[ema_amax, pending_global_scale, zeroed_amax_scratch]`` (shape ``(3,)``).
    """
    n_rows, packed_width = gu_2d.shape
    width = packed_width // 2
    if packed_width % 2 or width == 0 or width % GLU_NVFP4_BN:
        raise ValueError(f"packed_silu_mul_bwd_nvfp4 requires width > 0 divisible by {GLU_NVFP4_BN}, got {width}.")
    is_fp8_gu = gu_scale is not None
    dgu_dtype = (grad_2d.dtype if out_dtype is None else out_dtype) if is_fp8_gu else (out_dtype or gu_2d.dtype)
    if is_fp8_gu:
        if gu_2d.dtype != torch.float8_e4m3fn:
            raise ValueError(f"FP8 gate_up input must be float8_e4m3fn, got {gu_2d.dtype}.")
        gu_scale_2d = (
            gu_scale
            if (gu_scale.ndim == 2 and gu_scale.shape == (n_rows, 2) and gu_scale.stride(1) == 1)
            else gu_scale.contiguous().reshape(n_rows, 2)
        )
        stride_gus = gu_scale_2d.stride(0)
    else:
        gu_scale_2d = None
        stride_gus = 0

    dgu = torch.empty((n_rows, packed_width), device=gu_2d.device, dtype=dgu_dtype)
    if n_rows == 0:
        return dgu, None, None

    n_tiles = width // GLU_NVFP4_BN
    state = fp8_weight.dgu_amax_ema
    if state is None:
        state = torch.zeros((3,), device=gu_2d.device, dtype=torch.float32)
        amax_out = torch.empty((), device=gu_2d.device, dtype=torch.float32)
        grid = (triton.cdiv(n_rows, GLU_NVFP4_BM), n_tiles)
        _packed_silu_mul_bwd_nvfp4_kernel[grid](
            gu_2d,
            gu_scale_2d,
            grad_2d,
            None,
            dgu,
            None,
            None,
            state[2:].view(torch.int32),
            n_rows,
            width,
            gu_2d.stride(0),
            stride_gus,
            grad_2d.stride(0),
            0,
            BM=GLU_NVFP4_BM,
            BN=GLU_NVFP4_BN,
            EMIT_NVFP4=False,
            FP8_GATE_UP=is_fp8_gu,
            num_warps=GLU_NVFP4_NUM_WARPS,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _advance_amax_ema_kernel[(1,)](
            state,
            amax_out,
            FLOOR=NVFP4_GLOBAL_SCALE_FLOOR,
            ZERO_FALLBACK=_EMA_ZERO_FALLBACK_SCALE,
            DIVISOR=_EMA_GLOBAL_SCALE_DIVISOR,
            DECAY=_EMA_DECAY,
            INIT=True,
            num_warps=1,
        )
        fp8_weight.dgu_amax_ema = state
        return dgu, None, amax_out

    k_tiles = triton.cdiv(packed_width // 16, 4)
    m_swizzle_tiles = triton.cdiv(n_rows, 128)
    dy_fp4_u8 = torch.empty((n_rows, width), device=gu_2d.device, dtype=torch.uint8)
    dy_scale = torch.empty((m_swizzle_tiles * k_tiles * 512,), device=gu_2d.device, dtype=torch.float8_e4m3fn)
    global_scale_out = torch.empty((), device=gu_2d.device, dtype=torch.float32)

    grid = (m_swizzle_tiles * (128 // GLU_NVFP4_BM), n_tiles)
    _packed_silu_mul_bwd_nvfp4_kernel[grid](
        gu_2d,
        gu_scale_2d,
        grad_2d,
        state[1:2],
        dgu,
        dy_fp4_u8,
        dy_scale,
        state[2:].view(torch.int32),
        n_rows,
        width,
        gu_2d.stride(0),
        stride_gus,
        grad_2d.stride(0),
        k_tiles,
        BM=GLU_NVFP4_BM,
        BN=GLU_NVFP4_BN,
        EMIT_NVFP4=True,
        FP8_GATE_UP=is_fp8_gu,
        num_warps=GLU_NVFP4_NUM_WARPS,
        num_stages=2,
        enable_fp_fusion=False,
    )
    _advance_amax_ema_kernel[(1,)](
        state,
        global_scale_out,
        FLOOR=NVFP4_GLOBAL_SCALE_FLOOR,
        ZERO_FALLBACK=_EMA_ZERO_FALLBACK_SCALE,
        DIVISOR=_EMA_GLOBAL_SCALE_DIVISOR,
        DECAY=_EMA_DECAY,
        INIT=False,
        num_warps=1,
    )
    return dgu, (dy_fp4_u8.view(torch.float4_e2m1fn_x2), dy_scale, global_scale_out), None


def warm_muse_glimmer_glu_nvfp4_kernels(model: nn.Module) -> None:
    """Pre-compile the fused GLU-NVFP4 backward and EMA helper kernels for ``model``'s Blackwell CUDA dtypes."""
    if (
        not torch.cuda.is_available()
        or not muse_glimmer_kernels_enabled()
        or not fused_glu_enabled()
        or not frozen_fp8_base_enabled()
        or not frozen_fp8_bwd_nvfp4_enabled()
    ):
        return
    pairs: set[tuple[torch.device, torch.dtype]] = set()
    for param in model.parameters():
        if not param.is_cuda or not is_plain_tensor(param):
            continue
        if param.dtype in _GLU_NVFP4_DTYPES:
            pairs.add((param.device, param.dtype))
        elif param.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            pairs.add((param.device, torch.bfloat16))
    for device, dtype in sorted(pairs, key=lambda item: (item[0].index or 0, str(item[1]))):
        if not supports_frozen_nvfp4_device(device):
            continue
        dummy_fp8 = FrozenFP8Weight.from_tensor(torch.zeros((256, 128), device=device, dtype=dtype))
        gu = torch.zeros((2, 256), device=device, dtype=dtype)
        dout = torch.zeros((2, 128), device=device, dtype=dtype)
        packed_silu_mul_bwd_nvfp4(gu, dout, dummy_fp8)
        packed_silu_mul_bwd_nvfp4(gu, dout, dummy_fp8)
        dummy_fp8_gu = FrozenFP8Weight.from_tensor(torch.zeros((256, 128), device=device, dtype=dtype))
        gu_fp8 = torch.zeros((2, 256), device=device, dtype=torch.float8_e4m3fn)
        gu_scale = torch.ones((2, 2), device=device, dtype=torch.float32)
        packed_silu_mul_bwd_nvfp4(gu_fp8, dout, dummy_fp8_gu, gu_scale=gu_scale, out_dtype=dtype)
        packed_silu_mul_bwd_nvfp4(gu_fp8, dout, dummy_fp8_gu, gu_scale=gu_scale, out_dtype=dtype)
