"""Fused packed SiLU-GLU backward with single-pass SWIZZLE_32_4_4 NVFP4 gradient quantization for Muse Glimmer."""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.env import muse_glimmer_kernels_enabled
from halo.kernels.frozen_lora_linear import FP8_SUPPORTED_DTYPES, FrozenFP8Weight, fp8_weight_uses_nvfp4_bwd
from halo.kernels.frozen_nvfp4_linear import (
    NVFP4_GLOBAL_SCALE_FLOOR,
    allocate_nvfp4_payload,
    nvfp4_div_rn,
    nvfp4_max_nan,
    nvfp4_quantize_blocks,
    nvfp4_scale_offset,
    nvfp4_warmup_types,
    supports_frozen_nvfp4_device,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.lora_dropout_linear import SUPPORTED_DTYPES, is_plain_tensor

GLU_NVFP4_BM = 32
GLU_NVFP4_BN = 64
GLU_NVFP4_NUM_WARPS = 8
GLU_NVFP4_MIN_TOKENS = 2048
# 2688 / 4 = 672 leaves 4x headroom above EMA amax before E4M3 block scales clamp at 448.
_EMA_GLOBAL_SCALE_DIVISOR = 672.0
_EMA_ZERO_FALLBACK_SCALE = 1.0 / _EMA_GLOBAL_SCALE_DIVISOR
_EMA_DECAY = 0.5


def supports_glu_nvfp4_width(width: int) -> bool:
    return width > 0 and width % GLU_NVFP4_BN == 0


def can_fuse_glu_nvfp4_bwd(gate_up: torch.Tensor, fp8_weight: FrozenFP8Weight | None) -> bool:
    if fp8_weight is None or not (torch.is_grad_enabled() and gate_up.requires_grad):
        return False
    packed = gate_up.shape[-1] if gate_up.ndim else 0
    if packed != fp8_weight.out_features or packed % 2 or not supports_glu_nvfp4_width(packed // 2):
        return False
    if gate_up.shape[:-1].numel() < GLU_NVFP4_MIN_TOKENS or gate_up.dtype not in FP8_SUPPORTED_DTYPES:
        return False
    return (
        is_plain_tensor(gate_up)
        and supports_frozen_nvfp4_device(gate_up.device)
        and fp8_weight_uses_nvfp4_bwd(fp8_weight)
    )


@triton.jit
def _advance_amax_ema_kernel(
    state_ptr, out_scalar_ptr, FLOOR: tl.constexpr, ZERO_FALLBACK: tl.constexpr,
    DIVISOR: tl.constexpr = 672.0, DECAY: tl.constexpr = 0.5, INIT: tl.constexpr = False,
):  # fmt: skip
    actual = tl.load(state_ptr.to(tl.pointer_type(tl.int32)) + 2).to(tl.float32, bitcast=True)
    tl.store(state_ptr + 2, 0.0)
    actual_finite = (actual == actual) & (actual < float("inf"))
    if INIT:
        ema = tl.where(actual_finite, actual, 0.0)
        tl.store(out_scalar_ptr, actual)
    else:
        tl.store(out_scalar_ptr, tl.where(actual_finite, tl.load(state_ptr + 1), actual))
        prev = tl.load(state_ptr)
        next_ema = tl.where((prev == prev) & (prev < float("inf")), tl.maximum(actual, prev * DECAY), actual)
        ema = tl.where(actual_finite, next_ema, prev)
    tl.store(state_ptr, ema)
    scaled = tl.maximum(nvfp4_div_rn(ema, DIVISOR), FLOOR, propagate_nan=tl.PropagateNan.ALL)
    tl.store(state_ptr + 1, tl.where(ema == 0.0, ZERO_FALLBACK, scaled))


def prepare_nvfp4_ema_step(fp8_weight: FrozenFP8Weight, device: torch.device) -> tuple[torch.Tensor, bool]:
    state = fp8_weight.dgu_amax_ema
    if fp8_weight.device != device:
        raise ValueError("NVFP4 weight and gradient must share a device.")
    if state is None:
        return torch.zeros(3, device=device, dtype=torch.float32), False
    if state.device != device or state.dtype != torch.float32 or state.shape != (3,) or not state.is_contiguous():
        raise ValueError("NVFP4 EMA requires three contiguous FP32 values on the gradient device.")
    return state, True


def finish_nvfp4_ema_step(fp8_weight: FrozenFP8Weight, state: torch.Tensor, *, emit_nvfp4: bool) -> torch.Tensor:
    out = state.new_empty(())
    scales = NVFP4_GLOBAL_SCALE_FLOOR, _EMA_ZERO_FALLBACK_SCALE, _EMA_GLOBAL_SCALE_DIVISOR
    _advance_amax_ema_kernel[(1,)](state, out, *scales, _EMA_DECAY, not emit_nvfp4, num_warps=1)
    if not emit_nvfp4:
        fp8_weight.dgu_amax_ema = state
    return out


@triton.jit(do_not_specialize=["n_rows", "stride_gus", "k_tiles"])
def _packed_silu_mul_bwd_nvfp4_kernel(
    gu_ptr, gu_scale_ptr, dout_ptr, global_scale_ptr,
    dgu_ptr, q_ptr, scale_ptr, actual_amax_i32_ptr,
    n_rows, width, stride_gu, stride_gus, stride_dout, k_tiles,
    BM: tl.constexpr = 32, BN: tl.constexpr = 64,
    EMIT_NVFP4: tl.constexpr = True, FP8_GATE_UP: tl.constexpr = False,
):  # fmt: skip
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rows_64 = rows.to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    valid_row = rows < n_rows
    valid = valid_row[:, None] & (cols[None, :] < width)
    dgu_dtype = dgu_ptr.dtype.element_ty

    # Retire gate/sigmoid before loading dout and up to keep SM120 live registers <= 64.
    gate = tl.load(gu_ptr + rows_64[:, None] * stride_gu + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if FP8_GATE_UP:
        gate = gate * tl.load(gu_scale_ptr + rows_64 * stride_gus, mask=valid_row, other=0.0).to(tl.float32)[:, None]
    sigmoid = tl.sigmoid(gate)
    act = gate * sigmoid
    d_silu = sigmoid + act * (1.0 - sigmoid)

    dout = tl.load(dout_ptr + rows_64[:, None] * stride_dout + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    dup_r = (dout * act).to(dgu_dtype)
    d_silu_dout = dout * d_silu

    up = tl.load(gu_ptr + rows_64[:, None] * stride_gu + width + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if FP8_GATE_UP:
        up = up * tl.load(gu_scale_ptr + rows_64 * stride_gus + 1, mask=valid_row, other=0.0).to(tl.float32)[:, None]
    dgate_r = (d_silu_dout * up).to(dgu_dtype)

    dgu_off = rows_64[:, None] * (2 * width) + cols[None, :]
    tl.store(dgu_ptr + dgu_off, dgate_r, mask=valid)
    tl.store(dgu_ptr + dgu_off + width, dup_r, mask=valid)

    # Retire CTA amax before nvfp4_quantize_blocks so block_amax is dead inside quantization.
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
):
    """Compute ``d_gate_up`` and, after step-0 EMA bootstrap, swizzled NVFP4 ``(q, scales, global_scale)``."""
    rows, packed = gu_2d.shape
    width, device = packed // 2, gu_2d.device
    if packed % 2 or not supports_glu_nvfp4_width(width):
        raise ValueError(f"Expected a positive gate width divisible by {GLU_NVFP4_BN}, got packed width {packed}.")
    if grad_2d.shape != (rows, width) or grad_2d.device != device:
        raise ValueError(f"grad_2d must have shape {(rows, width)} on {device}.")
    if gu_2d.stride(-1) != 1 or grad_2d.stride(-1) != 1:
        raise ValueError("Packed gate/up and grad_2d require unit inner strides.")
    fp8 = gu_scale is not None
    if fp8:
        if gu_2d.dtype != torch.float8_e4m3fn or gu_scale.dtype != torch.float32 or gu_scale.device != device:
            raise ValueError("FP8 gate/up requires E4M3 values and FP32 scales on the same device.")
        if gu_scale.shape != (rows, 2) or gu_scale.stride(-1) != 1:
            raise ValueError(f"gu_scale requires shape {(rows, 2)} and unit inner stride.")
    dtype = out_dtype or (grad_2d.dtype if fp8 else gu_2d.dtype)
    dtypes = (grad_2d.dtype, dtype) if fp8 else (gu_2d.dtype, grad_2d.dtype, dtype)
    if any(dt not in SUPPORTED_DTYPES for dt in dtypes):
        raise ValueError("Expected BF16, FP16 or FP32 gate/up values and gradients.")
    dgu = gu_2d.new_empty(gu_2d.shape, dtype=dtype)
    if not rows:
        return dgu, None, None
    if not supports_frozen_nvfp4_device(device):
        raise ValueError("Packed NVFP4 backward requires a CUDA device with NVFP4 support.")
    state, emit = prepare_nvfp4_ema_step(fp8_weight, device)
    q, scales, kt = allocate_nvfp4_payload(rows, packed, device) if emit else (None, None, 0)
    # The quantizing path writes all padded swizzle rows.
    padded = triton.cdiv(rows, 128) * 128 if emit else rows
    grid = triton.cdiv(padded, GLU_NVFP4_BM), width // GLU_NVFP4_BN
    ptrs = gu_2d, gu_scale, grad_2d, state[1:2] if emit else None, dgu, q, scales, state[2:].view(torch.int32)
    dims = rows, width, gu_2d.stride(0), gu_scale.stride(0) if fp8 else 0, grad_2d.stride(0), kt
    kw = {"BM": GLU_NVFP4_BM, "BN": GLU_NVFP4_BN, "EMIT_NVFP4": emit, "FP8_GATE_UP": fp8}
    _packed_silu_mul_bwd_nvfp4_kernel[grid](
        *ptrs, *dims, num_warps=GLU_NVFP4_NUM_WARPS, num_stages=2, enable_fp_fusion=False, **kw
    )
    scalar = finish_nvfp4_ema_step(fp8_weight, state, emit_nvfp4=emit)
    return (dgu, (q.view(torch.float4_e2m1fn_x2), scales, scalar), None) if emit else (dgu, None, scalar)


def warm_muse_glimmer_glu_nvfp4_kernels(model: nn.Module) -> None:
    if not (muse_glimmer_kernels_enabled() and fused_glu_enabled()):
        return
    for device, dtype in nvfp4_warmup_types(model):
        gu = torch.zeros((2, 256), device=device, dtype=dtype)
        dout = gu.new_zeros((2, 128))
        gu_fp8 = gu.new_zeros(gu.shape, dtype=torch.float8_e4m3fn)
        gu_scale = gu.new_ones((2, 2), dtype=torch.float32)
        for gu_in, sc in ((gu, None), (gu_fp8, gu_scale)):
            dummy = FrozenFP8Weight.from_tensor(gu.new_zeros((256, 128)))
            for _ in range(2):
                packed_silu_mul_bwd_nvfp4(gu_in, dout, dummy, gu_scale=sc, out_dtype=dtype)
