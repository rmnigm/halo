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
_LORA_BM = 64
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


@triton.jit
def _store_glu_tile(
    dx_r, global_scale, q_ptr, scale_ptr, pid_m, col_start, n_rows, width, k_tiles,
    BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    # Both halves consist of whole BN tiles. Only the scale layout pads M to 128.
    n_blocks: tl.constexpr = BM * (BN // 16)
    idx = tl.arange(0, n_blocks)
    b_row = pid_m * BM + idx // (BN // 16)
    b_col = col_start // 16 + idx % (BN // 16)
    valid = b_row < n_rows
    q, scale, bmax = nvfp4_quantize_blocks(dx_r.to(tl.float32).reshape(n_blocks, 16), global_scale, valid, n_blocks)
    rows = pid_m * BM + tl.arange(0, BM)
    q_cols = col_start // 2 + tl.arange(0, BN // 2)
    q_off = rows.to(tl.int64)[:, None] * width + q_cols[None, :]
    tl.store(q_ptr + q_off, q.reshape(BM, BN // 2), mask=rows[:, None] < n_rows)
    padded_rows = tl.cdiv(n_rows, 128) * 128
    tl.store(scale_ptr + nvfp4_scale_offset(b_row, b_col, k_tiles), scale, mask=b_row < padded_rows)
    return tl.where(valid, bmax, 0.0)


@triton.jit
def _accumulate_glu_amax(actual_amax_i32_ptr, cta_amax):
    bits = tl.where(cta_amax == cta_amax, cta_amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF, 0x7FC00000)
    tl.atomic_max(actual_amax_i32_ptr, bits, sem="relaxed")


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

    if EMIT_NVFP4:
        gs = tl.load(global_scale_ptr)
        bmax_g = _store_glu_tile(dgate_r, gs, q_ptr, scale_ptr, pid_m, pid_n * BN, n_rows, width, k_tiles, BM, BN)
        bmax_u = _store_glu_tile(
            dup_r, gs, q_ptr, scale_ptr, pid_m, width + pid_n * BN, n_rows, width, k_tiles, BM, BN
        )
        cta_amax = tl.reduce(nvfp4_max_nan(bmax_g, bmax_u), 0, nvfp4_max_nan)
    else:
        both_abs = nvfp4_max_nan(tl.abs(dgate_r.to(tl.float32)), tl.abs(dup_r.to(tl.float32)))
        cta_amax = tl.reduce(tl.reduce(tl.where(valid, both_abs, 0.0), 1, nvfp4_max_nan), 0, nvfp4_max_nan)
    _accumulate_glu_amax(actual_amax_i32_ptr, cta_amax)


@triton.jit
def _load_dout(dout_ptr, rows_64, stride_dout, cols, valid_row):
    offsets = rows_64[:, None] * stride_dout + cols[None, :]
    return tl.load(dout_ptr + offsets, mask=valid_row[:, None], other=0.0).to(tl.float32)


@triton.jit(do_not_specialize=["n_rows", "stride_gus", "k_tiles", "scale_g", "scale_u", "rank", "m_tiles_per_split"])
def _packed_silu_mul_bwd_nvfp4_lora_kernel(
    gu_ptr, gu_scale_ptr, dout_ptr, global_scale_ptr, q_ptr, scale_ptr, actual_amax_i32_ptr,
    ha_g_ptr, ha_u_ptr, wb_g_ptr, wb_u_ptr, dha_g_ptr, dha_u_ptr, dwb_g_ptr, dwb_u_ptr,
    n_rows, width, stride_gu, stride_gus, stride_dout, k_tiles, rank,
    scale_g: tl.float32, scale_u: tl.float32, m_tiles_per_split,
    BM: tl.constexpr, BN: tl.constexpr, BLOCK_R: tl.constexpr, EVEN_R: tl.constexpr,
    HAS_SPLIT_M: tl.constexpr, FP8_GATE_UP: tl.constexpr,
):  # fmt: skip
    # Adjacent gate/up programs share the gate and dout tiles in L2.
    pid0 = tl.program_id(0)
    is_gate = (pid0 & 1) == 0
    pid_n = pid0 >> 1
    pid_s = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    col_start = pid_n * BN + tl.where(is_gate, 0, width)
    r = tl.arange(0, BLOCK_R)
    wb_ptr = tl.where(is_gate, wb_g_ptr, wb_u_ptr)
    ha_ptr = tl.where(is_gate, ha_g_ptr, ha_u_ptr)
    # Both dHA buffers are fresh aligned allocations, even for sliced gate/up inputs.
    dha_ptr = tl.multiple_of(tl.where(is_gate, dha_g_ptr, dha_u_ptr), 16)
    dwb_ptr = tl.where(is_gate, dwb_g_ptr, dwb_u_ptr)
    scale_b = tl.where(is_gate, scale_g, scale_u)
    out_dtype = wb_ptr.dtype.element_ty
    stride_r = BLOCK_R if EVEN_R else rank
    wb_off = cols[:, None] * stride_r + r[None, :]
    mask_r = None if EVEN_R else r[None, :] < rank
    wb = tl.load(wb_ptr + wb_off, mask=mask_r, other=None if EVEN_R else 0.0)
    dwb_acc = tl.zeros((BN, BLOCK_R), dtype=tl.float32)
    cta_amax = tl.full((), 0.0, dtype=tl.float32)
    gs = tl.load(global_scale_ptr)
    total_m_tiles = tl.cdiv(n_rows, 128) * (128 // BM)
    m_start = pid_s * m_tiles_per_split if HAS_SPLIT_M else 0
    m_count = tl.minimum(m_tiles_per_split, total_m_tiles - m_start) if HAS_SPLIT_M else total_m_tiles
    for mt in range(m_count):
        # Rotate the split so neighboring width tiles update different dHA rows.
        pid_m = m_start + ((mt + pid_n) % m_count)
        rows = pid_m * BM + tl.arange(0, BM)
        rows_64 = rows.to(tl.int64)
        valid_row = rows < n_rows
        gu_off = rows_64[:, None] * stride_gu + cols[None, :]
        gate = tl.load(gu_ptr + gu_off, mask=valid_row[:, None], other=0.0).to(tl.float32)
        if FP8_GATE_UP:
            gate *= tl.load(gu_scale_ptr + rows_64 * stride_gus, mask=valid_row, other=0.0)[:, None]
        sigmoid = tl.sigmoid(gate)
        act = gate * sigmoid
        # Load dout inside each branch so the gate derivative retires sigmoid before the load.
        if is_gate:
            d_silu = sigmoid + act * (1.0 - sigmoid)
            dout = _load_dout(dout_ptr, rows_64, stride_dout, cols, valid_row)
            up = tl.load(gu_ptr + gu_off + width, mask=valid_row[:, None], other=0.0).to(tl.float32)
            if FP8_GATE_UP:
                up *= tl.load(gu_scale_ptr + rows_64 * stride_gus + 1, mask=valid_row, other=0.0)[:, None]
            dx_r = (dout * d_silu * up).to(out_dtype)
        else:
            dout = _load_dout(dout_ptr, rows_64, stride_dout, cols, valid_row)
            dx_r = (dout * act).to(out_dtype)

        bmax = _store_glu_tile(dx_r, gs, q_ptr, scale_ptr, pid_m, col_start, n_rows, width, k_tiles, BM, BN)
        cta_amax = nvfp4_max_nan(cta_amax, tl.reduce(bmax, 0, nvfp4_max_nan))
        ha_off = rows_64[:, None] * stride_r + r[None, :]
        mask_ha = valid_row[:, None] if EVEN_R else valid_row[:, None] & mask_r
        ha = tl.load(ha_ptr + ha_off, mask=mask_ha, other=0.0)
        dwb_acc = tl.dot(tl.trans(dx_r), ha, dwb_acc)
        dha_p = tl.dot(dx_r, wb, out_dtype=tl.float32)
        tl.atomic_add(dha_ptr + ha_off, dha_p, mask=mask_ha, sem="relaxed")

    _accumulate_glu_amax(actual_amax_i32_ptr, cta_amax)
    if HAS_SPLIT_M:
        tl.atomic_add(dwb_ptr + wb_off, dwb_acc * scale_b, mask=mask_r, sem="relaxed")
    else:
        tl.store(dwb_ptr + wb_off, (dwb_acc * scale_b).to(dwb_ptr.dtype.element_ty), mask=mask_r)


def _validate_glu_inputs(gu_2d, grad_2d, gu_scale, out_dtype):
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
    return dtype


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
    fp8 = gu_scale is not None
    dtype = _validate_glu_inputs(gu_2d, grad_2d, gu_scale, out_dtype)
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


def packed_silu_mul_bwd_nvfp4_lora(
    gu_2d: torch.Tensor,
    grad_2d: torch.Tensor,
    fp8_weight: FrozenFP8Weight,
    lora_b_handoff: tuple,
    *,
    gu_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
):
    """Return NVFP4 codes/scales and both (unscaled dHA, scaled dWB) pairs without materializing dGU."""
    dtype = _validate_glu_inputs(gu_2d, grad_2d, gu_scale, out_dtype)
    rows, packed = gu_2d.shape
    width, device = packed // 2, gu_2d.device
    ha_g, ha_u, wb_g, wb_u, sg, su, dtg, dtu = lora_b_handoff
    rank = ha_g.shape[-1]
    if (
        dtype not in FP8_SUPPORTED_DTYPES
        or not 1 <= rank <= 64
        or any(
            t.shape != (size, rank) or t.device != device or t.dtype != dtype or not t.is_contiguous()
            for t, size in ((ha_g, rows), (ha_u, rows), (wb_g, width), (wb_u, width))
        )
    ):
        raise ValueError("Fused GLU requires contiguous BF16/FP16 LoRA operands of matching rank in [1, 64].")
    state, emit = prepare_nvfp4_ema_step(fp8_weight, device)
    if not rows or not emit or not supports_frozen_nvfp4_device(device):
        raise ValueError("Fused GLU requires nonempty CUDA NVFP4 gradients after EMA bootstrap.")
    total_m_tiles = triton.cdiv(rows, 128) * (128 // _LORA_BM)
    splits = 4 if total_m_tiles >= 16 else 2 if total_m_tiles >= 4 else 1
    # The 16-column layout spills on SM120. Mask small ranks in a 32-column tile.
    block_r = max(32, triton.next_power_of_2(rank))
    q, scales, kt = allocate_nvfp4_payload(rows, packed, device)
    dha_g, dha_u = (torch.zeros_like(ha_g, dtype=torch.float32) for _ in range(2))
    if splits > 1:
        dwb_g, dwb_u = (torch.zeros_like(wb_g, dtype=torch.float32) for _ in range(2))
    else:
        dwb_g, dwb_u = (torch.empty_like(wb_g, dtype=dtg if dtg == dtu else torch.float32) for _ in range(2))
    grid = (2 * (width // GLU_NVFP4_BN), splits)
    _packed_silu_mul_bwd_nvfp4_lora_kernel[grid](
        gu_2d, gu_scale, grad_2d, state[1:2], q, scales, state[2:].view(torch.int32),
        ha_g, ha_u, wb_g, wb_u, dha_g, dha_u, dwb_g, dwb_u,
        rows, width, gu_2d.stride(0), gu_scale.stride(0) if gu_scale is not None else 0, grad_2d.stride(0), kt,
        rank, float(sg), float(su), triton.cdiv(total_m_tiles, splits),
        BM=_LORA_BM, BN=GLU_NVFP4_BN, BLOCK_R=block_r, EVEN_R=rank == block_r,
        HAS_SPLIT_M=splits > 1, FP8_GATE_UP=gu_scale is not None,
        num_warps=4, num_stages=3 if gu_scale is not None else 2, enable_fp_fusion=False,
    )  # fmt: skip
    scalar = finish_nvfp4_ema_step(fp8_weight, state, emit_nvfp4=True)
    payload = q.view(torch.float4_e2m1fn_x2), scales, scalar
    return payload, (dha_g.to(dtype), dwb_g.to(dtg)), (dha_u.to(dtype), dwb_u.to(dtu))


@torch.no_grad()
def warm_muse_glimmer_glu_nvfp4_kernels(model: nn.Module) -> None:
    if not (muse_glimmer_kernels_enabled() and fused_glu_enabled()):
        return
    ranks = {64}
    for module in model.modules():
        if isinstance(bank := getattr(module, "lora_A", None), nn.ModuleDict):
            ranks.update(
                a.out_features for a in bank.values() if isinstance(a, nn.Linear) and 1 <= a.out_features <= 64
            )
    for device, dtype in nvfp4_warmup_types(model):
        gu = torch.zeros((256, 256), device=device, dtype=dtype)
        dout = gu.new_zeros((256, 128))
        gu_fp8 = gu.new_zeros(gu.shape, dtype=torch.float8_e4m3fn)
        gu_scale = gu.new_ones((256, 2), dtype=torch.float32)
        for gu_in, sc in ((gu, None), (gu_fp8, gu_scale)):
            dummy = FrozenFP8Weight.from_tensor(gu.new_zeros((256, 128)))
            for _ in range(2):
                packed_silu_mul_bwd_nvfp4(gu_in, dout, dummy, gu_scale=sc, out_dtype=dtype)
            for rank in sorted(ranks):
                ha = gu.new_zeros((256, rank))
                for rows in (128, 256):
                    handoff = (ha[:rows], ha[:rows], ha[:128], ha[:128], 1.0, 1.0, dtype, dtype)
                    packed_silu_mul_bwd_nvfp4_lora(
                        gu_in[:rows], dout[:rows], dummy, handoff, gu_scale=None if sc is None else sc[:rows]
                    )
