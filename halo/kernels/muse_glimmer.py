"""Fused Triton kernels for Muse Glimmer's decoder layers: centered RMSNorm, post-norm residual add, sandwich
post-norm + add + pre-norm, QK-norm + RoPE (standalone and packed in-place), sigmoid gating, and SiLU-GLU."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled, muse_glimmer_kernels_enabled
from halo.kernels.frozen_lora_linear import (
    FP8_E4M3_MAX,
    FP8_SCALE_EPS,
    FP8_SUPPORTED_DTYPES,
    FrozenFP8Weight,
    fp8_weight_uses_nvfp4_bwd,
    pop_precomputed_grad_amax,
    pop_precomputed_grad_nvfp4,
    quantize_fp8_row_values,
    quantize_rowwise_fp8,
    register_precomputed_grad_amax,
    register_precomputed_grad_fused_glu,
    register_precomputed_grad_nvfp4,
    supports_frozen_fp8_device,
    to_fp8_nan_preserving,
)
from halo.kernels.frozen_nvfp4_linear import (
    allocate_nvfp4_payload,
    nvfp4_max_nan,
    nvfp4_quantize_blocks,
    nvfp4_scale_offset,
    supports_frozen_nvfp4_device,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lora_dropout_linear import SUPPORTED_DTYPES, X_SRC_CENTERED_RMSNORM, as_2d_row_major, is_plain_tensor
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_MIN_TOKENS,
    can_fuse_glu_nvfp4_bwd,
    finish_nvfp4_ema_step,
    packed_silu_mul_bwd_nvfp4,
    packed_silu_mul_bwd_nvfp4_lora,
    prepare_nvfp4_ema_step,
)

MAX_FP8_GLU_BLOCK = 32768
_MAX_SINGLE_BLOCK = 8192
_DW_GROUPS = 256
_QKVG_BWD_GROUPS = 512
_SIGMOID_BLOCK = 1024
_LOOPED_FP8_GLU_BLOCK = 8192
_FP8_E4M3_MAX_CONST = tl.constexpr(FP8_E4M3_MAX)
_FP8_SCALE_EPS_CONST = tl.constexpr(FP8_SCALE_EPS)


def _can_run_triton(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and is_plain_tensor(t) and t.dtype in SUPPORTED_DTYPES for t in tensors)


def supports_fp8_only_row(x: torch.Tensor, *others: torch.Tensor) -> bool:
    """Whether a norm or sigmoid gate can quantize a whole row in registers."""
    return x.ndim > 0 and 0 < x.shape[-1] <= _MAX_SINGLE_BLOCK and _can_run_triton(x, *others)


def _can_save_fp8_norm_hat(x, w_post, n_cols: int, *, dtype=None, grad_enabled: bool | None = None) -> bool:
    dt = x.dtype if dtype is None else dtype
    use_grad = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    n_rows = x.numel() // n_cols if n_cols > 0 else 0
    ok = use_grad and not w_post.requires_grad and dt in FP8_SUPPORTED_DTYPES and n_rows >= GLU_NVFP4_MIN_TOKENS
    return ok and x.is_cuda and frozen_fp8_base_enabled() and supports_frozen_fp8_device(x.device)


def can_fuse_norm_nvfp4_bwd(
    x: torch.Tensor,
    w_post: torch.Tensor,
    fp8_weight: FrozenFP8Weight | None,
    w_pre: torch.Tensor | None = None,
    *,
    min_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> bool:
    n_cols = x.shape[-1] if x.ndim else 0
    if fp8_weight is None or fp8_weight.out_features != n_cols or x.shape[:-1].numel() < min_tokens:
        return False
    ok_cols = 0 < n_cols <= _MAX_SINGLE_BLOCK and n_cols % 16 == 0
    ok_x = (
        x.is_cuda
        and is_plain_tensor(x)
        and x.dtype in FP8_SUPPORTED_DTYPES
        and torch.is_grad_enabled()
        and x.requires_grad
    )
    ok_w = not w_post.requires_grad and (w_pre is None or not w_pre.requires_grad)
    return (
        ok_cols and ok_x and ok_w and supports_frozen_nvfp4_device(x.device) and fp8_weight_uses_nvfp4_bwd(fp8_weight)
    )


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(1, 1) if tensor.ndim == 0 else as_2d_row_major(tensor)


def _empty_activation(x, shape, emit_bf16):
    # FP8-only consumers need the autograd edge and shape, but never read this storage.
    return x.new_empty(shape) if emit_bf16 else x.new_empty((1,)).expand(shape)


def _empty_rowwise_fp8(x, width=None, scales=1):
    rows = x.shape[:-1].numel()
    return (
        x.new_empty((rows, x.shape[-1] if width is None else width), dtype=torch.float8_e4m3fn),
        x.new_empty((rows, scales) if scales else (rows,), dtype=torch.float32),
    )


def _require_norm_shapes(x: torch.Tensor, weight: torch.Tensor, name: str) -> None:
    if x.ndim < 1 or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(f"{name}: weight shape {tuple(weight.shape)} incompatible with input shape {tuple(x.shape)}")
    if weight.device != x.device:
        raise ValueError(f"{name}: weight on {weight.device} does not match input on {x.device}")


def _require_matching(a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str) -> None:
    if a.shape != b.shape or a.device != b.device:
        raise ValueError(
            f"{name_a} ({tuple(a.shape)}, {a.device}) does not match {name_b} ({tuple(b.shape)}, {b.device})"
        )


def _norm_launch_config(n_cols: int) -> tuple[int, int]:
    block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
    return block, 4 if block <= 1024 else (8 if block <= 4096 else 16)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _register_grad_amax(grad, amax_i32):
    if amax_i32 is not None:
        register_precomputed_grad_amax(grad, amax_i32.view(torch.float32))


@triton.jit
def _rms_dx(dy, x_hat, one_plus_w, rstd, n_cols):
    m = dy * one_plus_w
    return rstd * (m - x_hat * (tl.sum(m * x_hat, axis=0) / n_cols))


@triton.jit
def _store_grad_amax(amax_ptr, local_amax):
    bits = tl.where(local_amax != local_amax, 0x7FC00000, local_amax.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_ptr, bits, sem="relaxed")


@triton.jit
def _quantize_and_store_fp8_row(vals_f32, mask, row, n_cols, cols, fp8_ptr, scale_ptr):
    q, sc = quantize_fp8_row_values(tl.where(mask, vals_f32, 0.0))
    tl.store(fp8_ptr + row * n_cols + cols, q, mask=mask)
    tl.store(scale_ptr + row, sc)


@triton.jit
def _store_norm_grad_nvfp4(
    grad_r, mask, row_i, row, n_cols, local_amax,
    gs, q_ptr, sc_ptr, k_tiles,
    BLOCK_N: tl.constexpr, EMIT_AMAX: tl.constexpr, EMIT_NVFP4: tl.constexpr,
):  # fmt: skip
    if EMIT_AMAX or EMIT_NVFP4:
        grad_f32 = tl.where(mask, grad_r.to(tl.float32), 0.0)
        if EMIT_NVFP4:
            n_blocks: tl.constexpr = BLOCK_N // 16
            b_idx = tl.arange(0, n_blocks)
            q_cols = tl.arange(0, BLOCK_N // 2)
            packed, scale_q, block_amax = nvfp4_quantize_blocks(
                grad_f32.reshape(n_blocks, 16), gs, b_idx < (n_cols // 16), n_blocks
            )
            tl.store(q_ptr + row * (n_cols // 2) + q_cols, packed.reshape(BLOCK_N // 2), mask=q_cols < (n_cols // 2))
            tl.store(sc_ptr + nvfp4_scale_offset(row_i, b_idx, k_tiles), scale_q, mask=b_idx < (k_tiles * 4))
        if EMIT_AMAX:
            values = block_amax if EMIT_NVFP4 else tl.abs(grad_f32)
            local_amax = nvfp4_max_nan(local_amax, tl.reduce(values, axis=0, combine_fn=nvfp4_max_nan))
    return local_amax


@triton.jit
def _centered_rms_norm_fwd_kernel(
    x_ptr, r_ptr, w_ptr, y_ptr, rstd_ptr,
    n_cols, stride_x, stride_r, eps, HAS_RESIDUAL: tl.constexpr, BLOCK_N: tl.constexpr,
    fp8_ptr=None, scale_ptr=None, EMIT_FP8: tl.constexpr = False,
    x_hat_fp8_ptr=None, x_hat_scale_ptr=None, SAVE_X_HAT_FP8: tl.constexpr = False,
    EMIT_BF16: tl.constexpr = True,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)
    x_hat = x * rstd
    out = x_hat * (1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32))
    if HAS_RESIDUAL:
        r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        out = r + out.to(x_ptr.dtype.element_ty).to(tl.float32)
    rounded = out.to(y_ptr.dtype.element_ty if HAS_RESIDUAL else x_ptr.dtype.element_ty)
    if EMIT_BF16:
        tl.store(y_ptr + row * n_cols + cols, rounded, mask=mask)
    if SAVE_X_HAT_FP8:
        _quantize_and_store_fp8_row(x_hat, mask, row, n_cols, cols, x_hat_fp8_ptr, x_hat_scale_ptr)
    if EMIT_FP8:
        _quantize_and_store_fp8_row(rounded.to(tl.float32), mask, row, n_cols, cols, fp8_ptr, scale_ptr)


@triton.jit(do_not_specialize=["n_rows", "num_groups", "k_tiles"])
def _centered_rms_norm_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, partial_dw_ptr,
    n_rows, n_cols, num_groups, stride_dy, stride_x,
    BLOCK_N: tl.constexpr, COMPUTE_DX: tl.constexpr, COMPUTE_DW: tl.constexpr,
    amax_u32_ptr=None, EMIT_DX_AMAX: tl.constexpr = False,
    x_hat_scale_ptr=None, X_IS_FP8_HAT: tl.constexpr = False,
    global_scale_ptr=None, q_ptr=None, scale_ptr=None, k_tiles=0, EMIT_NVFP4: tl.constexpr = False,
    skip_ptr=None, stride_skip=0, ADD_SKIP: tl.constexpr = False,
):  # fmt: skip
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    one_plus_w = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dx_dtype = dx_ptr.dtype.element_ty
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    gs = tl.load(global_scale_ptr) if EMIT_NVFP4 else 0.0
    local_amax = 0.0
    for row_i in range(pid, n_rows, num_groups):
        row = tl.cast(row_i, tl.int64)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x_raw = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = (x_raw * tl.load(x_hat_scale_ptr + row)) if X_IS_FP8_HAT else (x_raw * rstd)
        if COMPUTE_DW:
            dw_acc += dy * x_hat
        if COMPUTE_DX:
            dx_r = _rms_dx(dy, x_hat, one_plus_w, rstd, n_cols).to(dx_dtype)
            if ADD_SKIP:
                skip = tl.load(skip_ptr + row * stride_skip + cols, mask=mask, other=0.0).to(tl.float32)
                dx_r = (dx_r.to(tl.float32) + skip).to(dx_dtype)
            tl.store(dx_ptr + row * n_cols + cols, dx_r, mask=mask)
            if EMIT_DX_AMAX or EMIT_NVFP4:
                local_amax = _store_norm_grad_nvfp4(
                    dx_r, mask, row_i, row, n_cols, local_amax,
                    gs, q_ptr, scale_ptr, k_tiles,
                    BLOCK_N, EMIT_DX_AMAX, EMIT_NVFP4,
                )  # fmt: skip
    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=mask)
    if EMIT_DX_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


def _centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    wdtype = _work_dtype(x.dtype)
    xf = x.to(wdtype)
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * (1.0 + weight.to(wdtype))).to(x.dtype)


@triton.jit
def _fused_post_norm_add_pre_norm_fwd_kernel(
    s_ptr, r_ptr, w_post_ptr, w_pre_ptr, h_ptr, p_ptr, rstd_post_ptr, rstd_pre_ptr,
    n_cols, stride_s, stride_r, eps_post, eps_pre, BLOCK_N: tl.constexpr,
    fp8_ptr=None, scale_ptr=None, EMIT_FP8: tl.constexpr = False,
    s_hat_fp8_ptr=None, s_hat_scale_ptr=None, SAVE_S_HAT_FP8: tl.constexpr = False,
    h_hat_fp8_ptr=None, h_hat_scale_ptr=None, SAVE_H_HAT_FP8: tl.constexpr = False,
    EMIT_PRE_BF16: tl.constexpr = True,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    h_dtype = h_ptr.dtype.element_ty

    s = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.rsqrt(tl.sum(s * s, axis=0) / n_cols + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    s_hat = s * rstd_post
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    norm_s = (s_hat * (1.0 + w_post)).to(s_ptr.dtype.element_ty).to(tl.float32)
    h_rounded = (tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32) + norm_s).to(h_dtype)
    tl.store(h_ptr + row * n_cols + cols, h_rounded, mask=mask)
    if SAVE_S_HAT_FP8:
        _quantize_and_store_fp8_row(s_hat, mask, row, n_cols, cols, s_hat_fp8_ptr, s_hat_scale_ptr)

    # Keep rounded h_mid in registers so pre-norm matches two separate kernel calls.
    h_f32 = tl.where(mask, h_rounded.to(tl.float32), 0.0)
    rstd_pre = tl.rsqrt(tl.sum(h_f32 * h_f32, axis=0) / n_cols + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    h_hat = h_f32 * rstd_pre
    rounded = (h_hat * (1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32))).to(h_dtype)
    if EMIT_PRE_BF16:
        tl.store(p_ptr + row * n_cols + cols, rounded, mask=mask)
    if SAVE_H_HAT_FP8:
        _quantize_and_store_fp8_row(h_hat, mask, row, n_cols, cols, h_hat_fp8_ptr, h_hat_scale_ptr)
    if EMIT_FP8:
        _quantize_and_store_fp8_row(rounded.to(tl.float32), mask, row, n_cols, cols, fp8_ptr, scale_ptr)


@triton.jit(do_not_specialize=["n_rows", "num_groups", "k_tiles"])
def _fused_post_norm_add_pre_norm_bwd_kernel(
    dh_ptr, dp_ptr, s_ptr, h_ptr, w_post_ptr, w_pre_ptr, rstd_post_ptr, rstd_pre_ptr,
    ds_ptr, dr_ptr, partial_dw_post_ptr, partial_dw_pre_ptr,
    n_rows, n_cols, num_groups, stride_dh, stride_dp, stride_s,
    BLOCK_N: tl.constexpr, COMPUTE_DS: tl.constexpr, COMPUTE_DR: tl.constexpr,
    NEED_DW_POST: tl.constexpr, NEED_DW_PRE: tl.constexpr,
    amax_u32_ptr=None, EMIT_DS_AMAX: tl.constexpr = False,
    s_hat_scale_ptr=None, S_IS_FP8_HAT: tl.constexpr = False,
    h_hat_scale_ptr=None, H_IS_FP8_HAT: tl.constexpr = False,
    global_scale_ptr=None, q_ptr=None, scale_ptr=None, k_tiles=0, EMIT_NVFP4: tl.constexpr = False,
):  # fmt: skip
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    one_plus_w_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    one_plus_w_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ds_dtype = ds_ptr.dtype.element_ty
    dr_dtype = dr_ptr.dtype.element_ty
    dw_post_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if NEED_DW_POST else 0.0
    dw_pre_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if NEED_DW_PRE else 0.0
    gs = tl.load(global_scale_ptr) if EMIT_NVFP4 else 0.0
    local_amax = 0.0

    for row_i in range(pid, n_rows, num_groups):
        row = tl.cast(row_i, tl.int64)
        dp = tl.load(dp_ptr + row * stride_dp + cols, mask=mask, other=0.0).to(tl.float32)
        h_raw = tl.load(h_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row)
        h_hat = (h_raw * tl.load(h_hat_scale_ptr + row)) if H_IS_FP8_HAT else (h_raw * rstd_pre)
        if NEED_DW_PRE:
            dw_pre_acc += dp * h_hat
        d_pre_in = _rms_dx(dp, h_hat, one_plus_w_pre, rstd_pre, n_cols)
        dh_total = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32) + d_pre_in
        if COMPUTE_DR:
            tl.store(dr_ptr + row * n_cols + cols, dh_total.to(dr_dtype), mask=mask)
        if COMPUTE_DS or NEED_DW_POST:
            s_raw = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            s_hat = (s_raw * tl.load(s_hat_scale_ptr + row)) if S_IS_FP8_HAT else (s_raw * rstd_post)
            if NEED_DW_POST:
                dw_post_acc += dh_total * s_hat
            if COMPUTE_DS:
                ds = _rms_dx(dh_total, s_hat, one_plus_w_post, rstd_post, n_cols)
                ds_r = ds.to(ds_dtype)
                tl.store(ds_ptr + row * n_cols + cols, ds_r, mask=mask)
                if EMIT_DS_AMAX or EMIT_NVFP4:
                    local_amax = _store_norm_grad_nvfp4(
                        ds_r, mask, row_i, row, n_cols, local_amax,
                        gs, q_ptr, scale_ptr, k_tiles,
                        BLOCK_N, EMIT_DS_AMAX, EMIT_NVFP4,
                    )  # fmt: skip

    pdw_off = pid.to(tl.int64) * n_cols + cols
    if NEED_DW_POST:
        tl.store(partial_dw_post_ptr + pdw_off, dw_post_acc, mask=mask)
    if NEED_DW_PRE:
        tl.store(partial_dw_pre_ptr + pdw_off, dw_pre_acc, mask=mask)
    if EMIT_DS_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


def _norm_forward(s, r, wp, ep, wpr, epr, fp8_out, s_hat, h_hat, emit_bf16):
    rows, cols = s.shape
    has_residual = r is not None
    if has_residual:
        h = s.new_empty(s.shape, dtype=torch.promote_types(s.dtype, r.dtype))
    else:
        r = s
        h = _empty_activation(s, s.shape, emit_bf16)
    p = _empty_activation(h, h.shape, emit_bf16) if wpr is not None else None
    rs = s.new_empty((rows,), dtype=torch.float32)
    rh = torch.empty_like(rs) if wpr is not None else None
    if rows:
        block, warps = _norm_launch_config(cols)
        dims = cols, s.stride(0), r.stride(0), ep
        fp8 = (*fp8_out, True) if fp8_out else (None, None, False)
        sh = (*s_hat, True) if s_hat else (None, None, False)
        if wpr is None:
            _centered_rms_norm_fwd_kernel[(rows,)](
                s, r, wp, h, rs, *dims, has_residual, block, *fp8, *sh, emit_bf16, num_warps=warps
            )
        else:
            hh = (*h_hat, True) if h_hat else (None, None, False)
            ptrs = s, r, wp, wpr, h, p, rs, rh
            _fused_post_norm_add_pre_norm_fwd_kernel[(rows,)](
                *ptrs, *dims, epr, block, *fp8, *sh, *hh, emit_bf16, num_warps=warps
            )
    return h, p, rs, rh


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, r, wp, ep, wpr, epr, fp8_out, s_hat, h_hat, emit_amax, nvfp4, emit_bf16, return_skip=False):
        shape = s.shape
        ctx.meta = shape, s.dtype, r.dtype if r is not None else None, emit_amax, nvfp4, return_skip
        s = _as_2d(s)
        r = _as_2d(r) if r is not None else None
        wp = wp.contiguous()
        wpr = wpr.contiguous() if wpr is not None else None
        h, p, rs, rh = _norm_forward(s, r, wp, ep, wpr, epr, fp8_out, s_hat, h_hat, emit_bf16)
        if return_skip:
            p = s
        sh = s_hat or (s, None)
        hh = h_hat or (h if wpr is not None else None, None)
        ctx.save_for_backward(*sh, *hh, wp, wpr, rs, rh)
        rstd = rh if wpr is not None else rs
        ctx.mark_non_differentiable(rstd)
        return h.view(shape), p.view(shape) if p is not None else None, rstd

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_h, grad_p, _grad_rstd):
        shape, s_dtype, r_dtype, emit_amax, nvfp4, return_skip = ctx.meta
        s, sc_s, h, sc_h, wp, wpr, rs, rh = ctx.saved_tensors
        need_s, need_r, need_wp, _, need_wpr = ctx.needs_input_grad[:5]
        if wpr is None and not (need_s or need_wp):
            return None, (grad_h.to(r_dtype) if need_r else None), *((None,) * 11)
        if wpr is None and return_skip and grad_h is None:
            return (grad_p.to(s_dtype) if need_s and grad_p is not None else None), None, *((None,) * 11)

        rows, cols = s.shape
        groups = min(rows, _DW_GROUPS if need_wp or need_wpr else _QKVG_BWD_GROUPS)
        ds = s.new_empty(shape if need_s else (0,), dtype=s_dtype)
        dwp = rs.new_empty((groups, cols)) if need_wp else rs
        dwpr = rs.new_empty((groups, cols)) if need_wpr else rh
        state = amax = gs = q = scales = None
        k_tiles = 0
        if rows and need_s and nvfp4 is not None and fp8_weight_uses_nvfp4_bwd(nvfp4):
            state, emit = prepare_nvfp4_ema_step(nvfp4, s.device)
            amax = state[2:].view(torch.int32)
            if emit:
                gs = state[1:2]
                q, scales, k_tiles = allocate_nvfp4_payload(
                    rows, cols, s.device, zero_scales=bool(rows % 128 or cols % 64)
                )
        elif emit_amax and need_s:
            amax = s.new_zeros((), dtype=torch.int32)

        dh = _as_2d(grad_h)
        block, warps = _norm_launch_config(cols)
        dims = rows, cols, groups, dh.stride(0)
        post = amax, amax is not None, sc_s, sc_s is not None
        quant = gs, q, scales, k_tiles, q is not None
        if wpr is None:
            dr = grad_h.to(r_dtype) if need_r else None
            skip = _as_2d(grad_p) if return_skip and grad_p is not None and need_s else None
            skip_args = (skip, skip.stride(0), True) if skip is not None else (None, 0, False)
            if rows:
                ptrs = dh, s, wp, rs, ds, dwp
                _centered_rms_norm_bwd_kernel[(groups,)](
                    *ptrs, *dims, s.stride(0), block, need_s, need_wp, *post, *quant, *skip_args, num_warps=warps
                )
        else:
            dr = s.new_empty(shape if need_r else (0,), dtype=r_dtype)
            if rows:
                dp = _as_2d(grad_p)
                ptrs = dh, dp, s, h, wp, wpr, rs, rh, ds, dr, dwp, dwpr
                dims = (*dims, dp.stride(0), s.stride(0), block, need_s, need_r, need_wp, need_wpr)
                _fused_post_norm_add_pre_norm_bwd_kernel[(groups,)](
                    *ptrs, *dims, *post, sc_h, sc_h is not None, *quant, num_warps=warps
                )
        if state is not None:
            scalar = finish_nvfp4_ema_step(nvfp4, state, emit_nvfp4=q is not None)
            if q is not None:
                register_precomputed_grad_nvfp4(ds, q.view(torch.float4_e2m1fn_x2), scales, scalar)
            else:
                register_precomputed_grad_amax(ds, scalar)
        else:
            _register_grad_amax(ds, amax)
        dwp = dwp.sum(dim=0).to(wp.dtype) if need_wp else None
        dwpr = dwpr.sum(dim=0).to(wpr.dtype) if need_wpr else None
        return ds if need_s else None, dr if need_r else None, dwp, None, dwpr, *((None,) * 8)


def _run_norm(
    s,
    r,
    wp,
    ep,
    wpr=None,
    epr=None,
    *,
    emit_fp8=False,
    emit_bf16=True,
    return_x_source=False,
    return_skip=False,
    emit_grad_amax=False,
    nvfp4_weight=None,
    min_nvfp4_tokens=GLU_NVFP4_MIN_TOKENS,
):
    _require_norm_shapes(s, wp, "centered_rms_norm")
    if r is not None:
        _require_matching(s, r, "sublayer_out", "residual")
    if wpr is not None:
        _require_norm_shapes(s, wpr, "fused_post_norm_add_pre_norm (w_pre)")
    if return_skip and (r is not None or wpr is not None or emit_grad_amax or nvfp4_weight is not None):
        raise ValueError("return_skip is only supported for plain centered RMSNorm without residual or amax/NVFP4.")
    cols = s.shape[-1]
    tensors = tuple(t for t in (s, r, wp, wpr) if t is not None)
    source = fp8 = None
    triton_norm = supports_fp8_only_row(*tensors)
    if not emit_bf16 and (not emit_fp8 or not triton_norm or (r is not None and wpr is None)):
        raise ValueError("emit_bf16=False requires a Triton norm with FP8 output and no residual on that output")
    if triton_norm:
        need_grad = torch.is_grad_enabled() and (return_x_source or any(t.requires_grad for t in tensors))
        fp8 = _empty_rowwise_fp8(s) if emit_fp8 else None
        save_s = _can_save_fp8_norm_hat(s, wp, cols, grad_enabled=need_grad)
        save_h = wpr is not None and _can_save_fp8_norm_hat(
            s, wpr, cols, dtype=torch.promote_types(s.dtype, r.dtype), grad_enabled=need_grad
        )
        sh = _empty_rowwise_fp8(s, scales=0) if save_s else None
        hh = _empty_rowwise_fp8(s, scales=0) if save_h else None
        if nvfp4_weight is not None and not can_fuse_norm_nvfp4_bwd(
            s, wp, nvfp4_weight, wpr, min_tokens=min_nvfp4_tokens
        ):
            nvfp4_weight = None
        h, p, rstd = _Norm.apply(
            s, r, wp, ep, wpr, epr, fp8, sh, hh, emit_grad_amax, nvfp4_weight, emit_bf16, return_skip
        )
        if return_x_source:
            x, weight, hat = (h, wpr, hh) if wpr is not None else (s, wp, sh)
            raw, scale = hat or (x, rstd)
            source = X_SRC_CENTERED_RMSNORM, raw, weight, scale
    else:
        h = _centered_rms_norm_eager(s, wp, ep)
        if r is not None:
            h = r + h
        p = s if return_skip else (_centered_rms_norm_eager(h, wpr, epr) if wpr is not None else None)
        rstd = None
        if emit_fp8:
            fp8 = quantize_rowwise_fp8(_as_2d((h if wpr is None else p).detach()))
    out = (h, rstd) if p is None else (h, p, rstd)
    out += fp8 or ()
    return (*out, source) if return_x_source else out


def centered_rms_norm_with_rstd(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, return_x_source: bool = False, return_skip: bool = False
):
    return _run_norm(x, None, weight, float(eps), return_x_source=return_x_source, return_skip=return_skip)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _run_norm(x, None, weight, float(eps))[0]


def centered_rms_norm_with_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    return_x_source: bool = False,
    emit_bf16: bool = True,
    return_skip: bool = False,
):
    return _run_norm(
        x,
        None,
        weight,
        float(eps),
        emit_fp8=True,
        emit_bf16=emit_bf16,
        return_x_source=return_x_source,
        return_skip=return_skip,
    )


def fused_post_norm_add(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    *,
    emit_grad_amax: bool = False,
    nvfp4_weight: FrozenFP8Weight | None = None,
    min_nvfp4_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> torch.Tensor:
    args = sublayer_out, residual, w_post, float(eps_post)
    opts = {"emit_grad_amax": emit_grad_amax, "nvfp4_weight": nvfp4_weight, "min_nvfp4_tokens": min_nvfp4_tokens}
    return _run_norm(*args, **opts)[0]


def fused_post_norm_add_pre_norm_with_rstd(sublayer_out, residual, w_post, eps_post, w_pre, eps_pre, **kwargs):
    return _run_norm(sublayer_out, residual, w_post, float(eps_post), w_pre, float(eps_pre), emit_fp8=False, **kwargs)


def fused_post_norm_add_pre_norm(sublayer_out, residual, w_post, eps_post, w_pre, eps_pre, **kwargs):
    args = sublayer_out, residual, w_post, eps_post, w_pre, eps_pre
    return fused_post_norm_add_pre_norm_with_rstd(*args, **kwargs)[:2]


def fused_post_norm_add_pre_norm_with_fp8(
    sublayer_out, residual, w_post, eps_post, w_pre, eps_pre, *, emit_bf16: bool = True, **kwargs
):
    args = sublayer_out, residual, w_post, float(eps_post), w_pre, float(eps_pre)
    return _run_norm(*args, emit_fp8=True, emit_bf16=emit_bf16, **kwargs)


@triton.jit
def _accum_row_amax(local_amax, vals, mask):
    row_amax = tl.reduce(tl.abs(tl.where(mask, vals.to(tl.float32), 0.0)), axis=0, combine_fn=nvfp4_max_nan)
    return tl.maximum(local_amax, row_amax, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _qk_rope_bwd_head(
    dy_base, src_base, dx_base, cos_ptr, sin_ptr,
    b, s, scb, scs, ssb, sss,
    rstd, scale, inv_scale, D, local_amax,
    UNROTATE_SRC: tl.constexpr, HAS_ROPE: tl.constexpr, EMIT_AMAX: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
):  # fmt: skip
    dx_dt = dx_base.dtype.element_ty
    if HAS_ROPE:
        half, d0 = D // 2, tl.arange(0, BLOCK_HALF)
        mask0 = d0 < half
        dy0 = tl.load(dy_base + d0, mask=mask0, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        s0_in = tl.load(src_base + d0, mask=mask0, other=0.0).to(tl.float32)
        s1_in = tl.load(src_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        c_base, s_base = cos_ptr + b * scb + s * scs, sin_ptr + b * ssb + s * sss
        c0 = tl.load(c_base + d0, mask=mask0, other=0.0).to(tl.float32)
        sn0 = tl.load(s_base + d0, mask=mask0, other=0.0).to(tl.float32)
        c1 = tl.load(c_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        sn1 = tl.load(s_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        m0, m1 = (dy0 * c0 + dy1 * sn1) * scale, (dy1 * c1 - dy0 * sn0) * scale
        if UNROTATE_SRC:
            xh0, xh1 = (s0_in * c0 + s1_in * sn1) * inv_scale, (s1_in * c1 - s0_in * sn0) * inv_scale
        else:
            xh0, xh1 = s0_in * rstd, s1_in * rstd
        dot = tl.sum(m0 * xh0 + m1 * xh1, axis=0) / D
        dx0, dx1 = (rstd * (m0 - xh0 * dot)).to(dx_dt), (rstd * (m1 - xh1 * dot)).to(dx_dt)
        tl.store(dx_base + d0, dx0, mask=mask0)
        tl.store(dx_base + half + d0, dx1, mask=mask0)
        if EMIT_AMAX:
            pair = tl.maximum(
                tl.abs(tl.where(mask0, dx0.to(tl.float32), 0.0)),
                tl.abs(tl.where(mask0, dx1.to(tl.float32), 0.0)),
                propagate_nan=tl.PropagateNan.ALL,
            )
            local_amax = tl.maximum(
                local_amax, tl.reduce(pair, axis=0, combine_fn=nvfp4_max_nan), propagate_nan=tl.PropagateNan.ALL
            )
    else:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        dy = tl.load(dy_base + d, mask=mask, other=0.0).to(tl.float32)
        src = tl.load(src_base + d, mask=mask, other=0.0).to(tl.float32)
        dx = _rms_dx(dy, src * (inv_scale if UNROTATE_SRC else rstd), scale, rstd, D).to(dx_dt)
        tl.store(dx_base + d, dx, mask=mask)
        if EMIT_AMAX:
            local_amax = _accum_row_amax(local_amax, dx, mask)
    return local_amax


@triton.jit(do_not_specialize=["S", "H_q", "H_k"])
def _qk_norm_rope_fwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, oq_ptr, ok_ptr, rstd_ptr,
    S, H_q, H_k, D,
    stride_qb, stride_qs, stride_qh, stride_kb, stride_ks, stride_kh,
    stride_oqb, stride_oqs, stride_okb, stride_oks,
    stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s,
    eps, qk_scale_factor,
    HEAD_FIRST: tl.constexpr, HAS_ROPE: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
):  # fmt: skip
    bs, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    b, s = bs // S, bs % S
    out_dtype = oq_ptr.dtype.element_ty
    if h < H_q:
        in_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        out_base = oq_ptr + (((b * H_q + h) * S + s) * D if HEAD_FIRST else (b * stride_oqb + s * stride_oqs + h * D))
        scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        in_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        ok_off = ((b * H_k + hk) * S + s) * D if HEAD_FIRST else (b * stride_okb + s * stride_oks + hk * D)
        out_base, scale = ok_ptr + ok_off, tl.full([], 1.0, tl.float32)

    if HAS_ROPE:
        half, d0 = D // 2, tl.arange(0, BLOCK_HALF)
        mask0 = d0 < half
        x0 = tl.load(in_base + d0, mask=mask0, other=0.0).to(tl.float32)
        x1 = tl.load(in_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / D + eps)
        tl.store(rstd_ptr + bs * (H_q + H_k) + h, rstd)
        u0, u1 = x0 * rstd * scale, x1 * rstd * scale
        cos_base = cos_ptr + b * stride_cos_b + s * stride_cos_s
        sin_base = sin_ptr + b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_base + d0, mask=mask0, other=0.0).to(tl.float32)
        s0 = tl.load(sin_base + d0, mask=mask0, other=0.0).to(tl.float32)
        c1 = tl.load(cos_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        tl.store(out_base + d0, (u0 * c0 - u1 * s0).to(out_dtype), mask=mask0)
        tl.store(out_base + half + d0, (u1 * c1 + u0 * s1).to(out_dtype), mask=mask0)
    else:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        x = tl.load(in_base + d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + bs * (H_q + H_k) + h, rstd)
        tl.store(out_base + d, (x * rstd * scale).to(out_dtype), mask=mask)


@triton.jit(do_not_specialize=["S", "H_q", "H_k"])
def _qk_norm_rope_bwd_kernel(
    doq_ptr, dok_ptr, q_ptr, k_ptr, cos_ptr, sin_ptr, rstd_ptr, dq_ptr, dk_ptr,
    S, H_q, H_k, D,
    stride_qb, stride_qs, stride_qh, stride_kb, stride_ks, stride_kh,
    stride_doqb, stride_doqh, stride_doqs, stride_dokb, stride_dokh, stride_doks,
    stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s,
    qk_scale_factor, HAS_ROPE: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
):  # fmt: skip
    bs, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    b, s = bs // S, bs % S
    rstd = tl.load(rstd_ptr + bs * (H_q + H_k) + h)
    if h < H_q:
        x_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        dy_base = doq_ptr + b * stride_doqb + h * stride_doqh + s * stride_doqs
        dx_base, scale = dq_ptr + ((b * S + s) * H_q + h) * D, tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        x_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        dy_base = dok_ptr + b * stride_dokb + hk * stride_dokh + s * stride_doks
        dx_base, scale = dk_ptr + ((b * S + s) * H_k + hk) * D, tl.full([], 1.0, tl.float32)
    _qk_rope_bwd_head(
        dy_base, x_base, dx_base, cos_ptr, sin_ptr,
        b, s, stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s,
        rstd, scale, 1.0, D, 0.0,
        False, HAS_ROPE, False, BLOCK_D, BLOCK_HALF,
    )  # fmt: skip


@triton.jit(do_not_specialize=[
    "n_rows", "num_groups", "S", "H_q", "H_k", "H_v", "g_dim", "total_dim",
    "stride_dqb", "stride_dqs", "stride_dkb", "stride_dks", "stride_dvb", "stride_dvs",
    "stride_dgb", "stride_dgs", "stride_cos_b", "stride_sin_b",
])  # fmt: skip
def _qkvg_split_norm_rope_bwd_kernel(
    dq_ptr, dk_ptr, dv_ptr, dg_ptr, qkvg_ptr, cos_ptr, sin_ptr, rstd_ptr,
    dqkvg_ptr, amax_u32_ptr,
    n_rows, num_groups, S, H_q, H_k, H_v, D, g_dim, total_dim,
    stride_dqb, stride_dqs, stride_dqh, stride_dkb, stride_dks, stride_dkh,
    stride_dvb, stride_dvs, stride_dvh, stride_dgb, stride_dgs,
    stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s,
    qk_scale_factor, inv_qk_scale,
    HAS_ROPE: tl.constexpr, EMIT_AMAX: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
):  # fmt: skip
    pid_r, tile = tl.program_id(0), tl.program_id(1).to(tl.int64)
    total_qk = H_q + H_k
    total_qkv = total_qk + H_v
    qkv_dim = total_qkv * D
    dx_dtype = dqkvg_ptr.dtype.element_ty
    local_amax = 0.0

    for row_i in range(pid_r, n_rows, num_groups):
        bs = tl.cast(row_i, tl.int64)
        b, s, row_off = bs // S, bs % S, bs * total_dim
        if tile < total_qk:
            head_off = row_off + tile * D
            rstd = tl.load(rstd_ptr + bs * total_qk + tile)
            if tile < H_q:
                dy_base = dq_ptr + b * stride_dqb + s * stride_dqs + tile * stride_dqh
                scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
                inv_scale = tl.full([], 1.0, tl.float32) * inv_qk_scale
            else:
                dy_base = dk_ptr + b * stride_dkb + s * stride_dks + (tile - H_q) * stride_dkh
                scale, inv_scale = tl.full([], 1.0, tl.float32), tl.full([], 1.0, tl.float32)
            local_amax = _qk_rope_bwd_head(
                dy_base, qkvg_ptr + head_off, dqkvg_ptr + head_off, cos_ptr, sin_ptr,
                b, s, stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s,
                rstd, scale, inv_scale, D, local_amax,
                True, HAS_ROPE, EMIT_AMAX, BLOCK_D, BLOCK_HALF,
            )  # fmt: skip
        elif tile < total_qkv:
            d = tl.arange(0, BLOCK_D)
            mask = d < D
            v_off = b * stride_dvb + s * stride_dvs + (tile - total_qk) * stride_dvh + d
            dv = tl.load(dv_ptr + v_off, mask=mask, other=0.0).to(dx_dtype)
            tl.store(dqkvg_ptr + row_off + tile * D + d, dv, mask=mask)
            if EMIT_AMAX:
                local_amax = _accum_row_amax(local_amax, dv, mask)
        else:
            g_cols = (tile - total_qkv) * BLOCK_D + tl.arange(0, BLOCK_D)
            g_mask = g_cols < g_dim
            dg = tl.load(dg_ptr + b * stride_dgb + s * stride_dgs + g_cols, mask=g_mask, other=0.0).to(dx_dtype)
            tl.store(dqkvg_ptr + row_off + qkv_dim + g_cols, dg, mask=g_mask)
            if EMIT_AMAX:
                local_amax = _accum_row_amax(local_amax, dg, g_mask)

    if EMIT_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


def _unit_last_stride(t):
    return t if t.stride(-1) == 1 else t.contiguous()


def _rope_args(cos, sin, fallback):
    if cos is None:
        return fallback, fallback, (0, 0, 0, 0)
    strides = tuple(v for t in (cos, sin) for v in (0 if t.shape[0] == 1 else t.stride(0), t.stride(1)))
    return cos, sin, strides


def _qk_meta(dim, cos):
    block = max(triton.next_power_of_2(dim), 32 if cos is not None else 16)
    warps = 2 if block <= 128 else (4 if block <= 512 else 8)
    return {"BLOCK_D": block, "BLOCK_HALF": max(block // 2, 16), "HAS_ROPE": cos is not None, "num_warps": warps}


def _qk_forward(q, k, cos, sin, eps, scale, oq, ok, head_first=False):
    batch, seq, hq, dim = q.shape
    hk = k.shape[2]
    rstd = q.new_empty((batch * seq, hq + hk), dtype=torch.float32)
    if cos is not None:
        cos, sin = _unit_last_stride(cos), _unit_last_stride(sin)
    if rstd.numel() and dim:
        c, s, rope = _rope_args(cos, sin, q)
        strides = (*q.stride()[:3], *k.stride()[:3], *oq.stride()[:2], *ok.stride()[:2], *rope)
        ptrs = q, k, c, s, oq, ok, rstd
        _qk_norm_rope_fwd_kernel[rstd.shape](
            *ptrs, seq, hq, hk, dim, *strides, eps, scale, HEAD_FIRST=head_first, **_qk_meta(dim, cos)
        )
    return cos, sin, rstd


def _rope_grad(doq_b, dok_b, uq, uk, target: torch.Tensor, *, rotate: bool) -> torch.Tensor:
    rq, rk = (_rotate_half(uq), _rotate_half(uk)) if rotate else (uq, uk)
    g = (doq_b * rq).sum(dim=2) + (dok_b * rk).sum(dim=2)
    return (g.sum(dim=0, keepdim=True) if target.shape[0] == 1 else g).to(target.dtype)


def _matches_rope(t, x, dim):
    return t.device == x.device and t.ndim == 3 and t.shape[0] in (1, x.shape[0]) and t.shape[1:] == (x.shape[1], dim)


def _validate_qk_norm_rope(q: torch.Tensor, k: torch.Tensor, cos, sin) -> None:
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError(
            f"qk_norm_rope expects matching 4D q and k [B, S, H, D], got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    if q.device != k.device or q.dtype != k.dtype:
        raise ValueError(f"qk_norm_rope device/dtype mismatch q=({q.device}, {q.dtype}), k=({k.device}, {k.dtype})")
    if (cos is None) != (sin is None):
        raise ValueError("qk_norm_rope requires both cos and sin to be provided, or both None")
    if cos is not None and sin is not None:
        if q.shape[3] % 2 != 0:
            raise ValueError(f"qk_norm_rope with RoPE requires even head_dim, got {q.shape[3]}")
        for label, t in (("cos", cos), ("sin", sin)):
            if not _matches_rope(t, q, q.shape[3]):
                raise ValueError(
                    f"qk_norm_rope: {label} ({tuple(t.shape)}, {t.device}) incompatible with q {tuple(q.shape)}"
                )


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, eps, qk_scale_factor, head_first):
        q, k = _unit_last_stride(q), _unit_last_stride(k)
        oq, ok = (t.new_empty(t.transpose(1, 2).shape if head_first else t.shape) for t in (q, k))
        ctx.save_for_backward(q, k, *_qk_forward(q, k, cos, sin, eps, qk_scale_factor, oq, ok, head_first))
        ctx.meta = head_first, qk_scale_factor
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        head_first, scale = ctx.meta
        q, k, cos, sin, rstd = ctx.saved_tensors
        need_q, need_k, need_cos, need_sin = ctx.needs_input_grad[:4]
        batch, seq, hq, dim = q.shape
        hk = k.shape[2]
        dq = dk = dc = ds = None
        doq, dok = _unit_last_stride(grad_q), _unit_last_stride(grad_k)
        if need_q or need_k:
            # Stores use contiguous BSHD offsets even when inputs are dense transposes.
            dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
            if rstd.numel() and dim:
                c, s, rope = _rope_args(cos, sin, q)
                axes = (0, 1, 2) if head_first else (0, 2, 1)
                grad_strides = tuple(t.stride(i) for t in (doq, dok) for i in axes)
                strides = (*q.stride()[:3], *k.stride()[:3], *grad_strides, *rope)
                ptrs = doq, dok, q, k, c, s, rstd, dq, dk
                _qk_norm_rope_bwd_kernel[rstd.shape](*ptrs, seq, hq, hk, dim, *strides, scale, **_qk_meta(dim, cos))
        if need_cos or need_sin:
            rq, rk = rstd.view(batch, seq, hq + hk, 1).split((hq, hk), dim=2)
            if head_first:
                doq, dok = doq.transpose(1, 2), dok.transpose(1, 2)
            args = doq.float(), dok.float(), q.float() * rq * scale, k.float() * rk
            dc = _rope_grad(*args, cos, rotate=False) if need_cos else None
            ds = _rope_grad(*args, sin, rotate=True) if need_sin else None
        return dq if need_q else None, dk if need_k else None, dc, ds, None, None, None


class _QKVGSplitNormRopeInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, cos, sin, eps, scale, dims, dim, emit_amax):
        q, k, v, gate = qkvg.detach().split(dims, dim=-1)
        q, k, v = (t.unflatten(-1, (t.shape[-1] // dim, dim)) for t in (q, k, v))
        cos, sin, rstd = _qk_forward(q, k, cos, sin, eps, scale, q, k)
        # Raw stores bypass PyTorch. Detached outputs share the saved tensor's version counter.
        torch.autograd.graph.increment_version(qkvg)
        ctx.save_for_backward(qkvg, cos, sin, rstd)
        ctx.meta = q.shape[2], k.shape[2], v.shape[2], dim, dims[3], scale, emit_amax
        return q.detach(), k.detach(), v.detach(), gate.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        hq, hk, hv, dim, gate, scale, emit_amax = ctx.meta
        qkvg, cos, sin, rstd = ctx.saved_tensors
        batch, seq, total = qkvg.shape
        rows, dqkvg = batch * seq, torch.empty_like(qkvg)
        amax = qkvg.new_zeros((), dtype=torch.int32) if emit_amax else None
        if rows:
            do = tuple(_unit_last_stride(t) for t in grads)
            c, s, rope = _rope_args(cos, sin, qkvg)
            ptrs = (*do, qkvg, c, s, rstd, dqkvg, amax)
            groups = min(rows, _QKVG_BWD_GROUPS)
            dims = rows, groups, seq, hq, hk, hv, dim, gate, total
            strides = tuple(v for t in do for v in t.stride()[:-1])
            kw = _qk_meta(dim, cos)
            grid = (groups, hq + hk + hv + triton.cdiv(gate, kw["BLOCK_D"]))
            _qkvg_split_norm_rope_bwd_kernel[grid](
                *ptrs, *dims, *strides, *rope, scale, 1.0 / scale, EMIT_AMAX=emit_amax, **kw
            )
        _register_grad_amax(dqkvg, amax)
        return dqkvg, *((None,) * 7)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale_factor: float,
    *,
    head_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_qk_norm_rope(q, k, cos, sin)
    tensors = (q, k, cos, sin) if cos is not None and sin is not None else (q, k)
    if _can_run_triton(*tensors) and q.shape[3] <= 2048:
        return _QKNormRope.apply(q, k, cos, sin, float(eps), float(qk_scale_factor), bool(head_first))
    dtype, wdtype = q.dtype, _work_dtype(q.dtype)
    qf, kf = q.to(wdtype), k.to(wdtype)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * float(qk_scale_factor)
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if cos is not None and sin is not None:
        cf, sf = cos.to(wdtype).unsqueeze(2), sin.to(wdtype).unsqueeze(2)
        uq, uk = uq * cf + _rotate_half(uq) * sf, uk * cf + _rotate_half(uk) * sf
    if head_first:
        uq, uk = uq.transpose(1, 2), uk.transpose(1, 2)
    return uq.to(dtype).contiguous(), uk.to(dtype).contiguous()


def can_fuse_qkvg_norm_rope_inplace(qkvg: torch.Tensor, cos, sin, *, head_dim: int, qk_scale_factor: float) -> bool:
    ok_q = qkvg.ndim == 3 and qkvg.is_contiguous() and qkvg.dtype in FP8_SUPPORTED_DTYPES and _can_run_triton(qkvg)
    if not (ok_q and 0 < head_dim <= 2048 and qk_scale_factor > 0.0):
        return False
    if cos is None and sin is None:
        return True
    if cos is None or sin is None or head_dim % 2 != 0:
        return False
    return _can_run_triton(cos, sin) and all(
        _matches_rope(t, qkvg, head_dim) and t.dtype == qkvg.dtype and not t.requires_grad for t in (cos, sin)
    )


def qkvg_split_norm_rope_inplace(
    qkvg: torch.Tensor,
    cos,
    sin,
    eps: float,
    qk_scale_factor: float,
    *,
    qkvg_dims: tuple[int, int, int, int],
    head_dim: int,
    emit_grad_amax: bool = False,
    _owned: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize packed Q/K with orthonormal RoPE. Only a fresh projection may transfer ownership."""
    bad_dims = len(qkvg_dims) != 4 or head_dim <= 0 or min(qkvg_dims) <= 0 or any(w % head_dim for w in qkvg_dims[:3])
    if bad_dims or qkvg.ndim != 3 or qkvg.shape[-1] != sum(qkvg_dims):
        raise ValueError(f"qkvg shape {tuple(qkvg.shape)} incompatible with dims {qkvg_dims} and head_dim={head_dim}")
    if not can_fuse_qkvg_norm_rope_inplace(qkvg, cos, sin, head_dim=head_dim, qk_scale_factor=qk_scale_factor):
        raise ValueError("qkvg_split_norm_rope_inplace requires contiguous CUDA BF16/FP16 3D qkvg and non-grad RoPE")
    if not _owned or (qkvg.is_leaf and qkvg.requires_grad) or qkvg._base is not None or qkvg.storage_offset():
        qkvg = qkvg.clone()
    return _QKVGSplitNormRopeInplace.apply(
        qkvg, cos, sin, float(eps), float(qk_scale_factor), qkvg_dims, head_dim, bool(emit_grad_amax)
    )


@triton.jit(do_not_specialize=["col_tiles"])
def _sigmoid_mul_fwd_kernel(
    a_ptr, g_ptr, out_ptr, n_cols, col_tiles, stride_a, stride_g,
    BLOCK: tl.constexpr, fp8_ptr=None, scale_ptr=None, EMIT_FP8: tl.constexpr = False,
    EMIT_BF16: tl.constexpr = True,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    row, cols = pid // col_tiles, (pid % col_tiles) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    rounded = (a * tl.sigmoid(g)).to(a_ptr.dtype.element_ty)
    if EMIT_BF16:
        tl.store(out_ptr + row * n_cols + cols, rounded, mask=mask)
    if EMIT_FP8:
        _quantize_and_store_fp8_row(rounded.to(tl.float32), mask, row, n_cols, cols, fp8_ptr, scale_ptr)


@triton.jit(do_not_specialize=["col_tiles"])
def _sigmoid_mul_bwd_kernel(
    dout_ptr, a_ptr, g_ptr, da_ptr, dg_ptr, n_cols, col_tiles, stride_dout, stride_a, stride_g,
    BLOCK: tl.constexpr, COMPUTE_DA: tl.constexpr, COMPUTE_DG: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    row, cols = pid // col_tiles, (pid % col_tiles) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32))
    if COMPUTE_DA:
        tl.store(da_ptr + row * n_cols + cols, (dout * s).to(da_ptr.dtype.element_ty), mask=mask)
    if COMPUTE_DG:
        a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + row * n_cols + cols, (dout * a * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


class _SigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output, gate, fp8_out, emit_bf16):
        a, g = _as_2d(attn_output), _as_2d(gate)
        rows, cols = a.shape
        out = _empty_activation(a, attn_output.shape, emit_bf16)
        if out.numel():
            block, nw = _norm_launch_config(cols) if fp8_out else (_SIGMOID_BLOCK, 4)
            tiles = triton.cdiv(cols, block)
            fp8 = (*fp8_out, True) if fp8_out else (None, None, False)
            _sigmoid_mul_fwd_kernel[(rows * tiles,)](
                a, g, out, cols, tiles, a.stride(0), g.stride(0), block, *fp8, emit_bf16, num_warps=nw
            )
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        a, g = ctx.saved_tensors
        need_a, need_g = ctx.needs_input_grad[:2]
        rows, cols = a.shape
        da = a.new_empty(grad_out.shape) if need_a else None
        dg = g.new_empty(grad_out.shape) if need_g else None
        if grad_out.numel():
            dy = _as_2d(grad_out)
            tiles = triton.cdiv(cols, _SIGMOID_BLOCK)
            ptrs = dy, a, g, da if need_a else a, dg if need_g else g
            dims = cols, tiles, dy.stride(0), a.stride(0), g.stride(0)
            _sigmoid_mul_bwd_kernel[(rows * tiles,)](*ptrs, *dims, _SIGMOID_BLOCK, need_a, need_g, num_warps=4)
        return da, dg, None, None


def sigmoid_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _require_matching(attn_output, gate, "attn_output", "gate")
    if _can_run_triton(attn_output, gate):
        return _SigmoidMul.apply(attn_output, gate, None, True)
    wdtype = _work_dtype(attn_output.dtype)
    return (attn_output.to(wdtype) * torch.sigmoid(gate.to(wdtype))).to(attn_output.dtype)


def sigmoid_mul_with_fp8(
    attn_output: torch.Tensor, gate: torch.Tensor, *, emit_bf16: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_matching(attn_output, gate, "attn_output", "gate")
    if supports_fp8_only_row(attn_output, gate):
        fp8_out = _empty_rowwise_fp8(attn_output)
        return _SigmoidMul.apply(attn_output, gate, fp8_out, emit_bf16), *fp8_out
    if not emit_bf16:
        raise ValueError("emit_bf16=False requires a Triton sigmoid gate with FP8 output")
    y = sigmoid_mul(attn_output, gate)
    return y, *quantize_rowwise_fp8(_as_2d(y.detach()))


@triton.jit
def _fp8_scale_from_lanes(lanes):
    amax = tl.reduce(lanes, axis=0, combine_fn=nvfp4_max_nan)
    return nvfp4_max_nan(amax * (1.0 / _FP8_E4M3_MAX_CONST), _FP8_SCALE_EPS_CONST)


@triton.jit
def _packed_silu_mul_fp8_fwd_kernel(
    gu_ptr, out_ptr, fp8_ptr, scale_ptr, n_cols: tl.constexpr, stride_gu, BLOCK_N: tl.constexpr,
    gu_fp8_ptr=None, gu_scale_ptr=None, SAVE_FP8_GU: tl.constexpr = False, LOOPED: tl.constexpr = False,
    EMIT_BF16: tl.constexpr = True,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    if not LOOPED:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        gate = tl.load(gu_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        if SAVE_FP8_GU:
            gate_fp8, scale_g = quantize_fp8_row_values(tl.where(mask, gate, 0.0))
            tl.store(gu_fp8_ptr + row * (2 * n_cols) + cols, gate_fp8, mask=mask)
            tl.store(gu_scale_ptr + row * 2, scale_g)
        activated = gate * tl.sigmoid(gate)
        up = tl.load(gu_ptr + row * stride_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        if SAVE_FP8_GU:
            up_fp8, scale_u = quantize_fp8_row_values(tl.where(mask, up, 0.0))
            tl.store(gu_fp8_ptr + row * (2 * n_cols) + n_cols + cols, up_fp8, mask=mask)
            tl.store(gu_scale_ptr + row * 2 + 1, scale_u)
        rounded = (activated * up).to(gu_ptr.dtype.element_ty)
        if EMIT_BF16:
            tl.store(out_ptr + row * n_cols + cols, rounded, mask=mask)
        _quantize_and_store_fp8_row(rounded.to(tl.float32), mask, row, n_cols, cols, fp8_ptr, scale_ptr)
    else:
        base_gu = gu_ptr + row * stride_gu
        # Reduce across lanes once per row, after all tiles have contributed.
        amax_g = tl.zeros((BLOCK_N,), tl.float32)
        amax_u = tl.zeros((BLOCK_N,), tl.float32)
        amax_y = tl.zeros((BLOCK_N,), tl.float32)
        for off in range(0, n_cols, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(base_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            y = g * tl.sigmoid(g) * u
            if EMIT_BF16:
                rounded = y.to(gu_ptr.dtype.element_ty)
                tl.store(out_ptr + row * n_cols + cols, rounded, mask=mask)
                y = rounded.to(tl.float32)
            amax_g = nvfp4_max_nan(amax_g, tl.abs(g))
            amax_u = nvfp4_max_nan(amax_u, tl.abs(u))
            amax_y = nvfp4_max_nan(amax_y, tl.abs(y))
        sg, su, sy = _fp8_scale_from_lanes(amax_g), _fp8_scale_from_lanes(amax_u), _fp8_scale_from_lanes(amax_y)
        tl.store(gu_scale_ptr + row * 2, sg)
        tl.store(gu_scale_ptr + row * 2 + 1, su)
        tl.store(scale_ptr + row, sy)
        inv_g, inv_u, inv_y = 1.0 / sg, 1.0 / su, 1.0 / sy
        base_guf, base_fp8 = gu_fp8_ptr + row * (2 * n_cols), fp8_ptr + row * n_cols
        for off in range(0, n_cols, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(base_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            if EMIT_BF16:
                y = tl.load(out_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                y = g * tl.sigmoid(g) * u
            tl.store(base_guf + cols, to_fp8_nan_preserving(g * inv_g), mask=mask)
            tl.store(base_guf + n_cols + cols, to_fp8_nan_preserving(u * inv_u), mask=mask)
            tl.store(base_fp8 + cols, to_fp8_nan_preserving(y * inv_y), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _packed_silu_mul_bwd_kernel(
    gu_ptr, dout_ptr, dgu_ptr, n_rows, n_cols, stride_gu, stride_dout,
    BLOCK_N: tl.constexpr, ROWS: tl.constexpr, gu_scale_ptr=None, FP8_GU: tl.constexpr = False,
):  # fmt: skip
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < n_cols) & (row < n_rows)
        gate = tl.load(gu_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + row * stride_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        if FP8_GU:
            gate *= tl.load(gu_scale_ptr + row * 2, mask=row < n_rows, other=0.0)
            up *= tl.load(gu_scale_ptr + row * 2 + 1, mask=row < n_rows, other=0.0)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        tl.store(dgu_ptr + row * (2 * n_cols) + cols, dgate, mask=mask)
        tl.store(dgu_ptr + row * (2 * n_cols) + n_cols + cols, dout * (gate * sigmoid), mask=mask)


def _launch_packed_silu_mul_fp8_fwd(gu_2d, y_out, fp8_out, gu_out, emit_bf16):
    n_rows, packed_width = gu_2d.shape
    if not n_rows:
        return
    width = packed_width // 2
    full_block = max(triton.next_power_of_2(width), 64)
    looped = gu_out is not None and full_block > _LOOPED_FP8_GLU_BLOCK
    block = _LOOPED_FP8_GLU_BLOCK if looped else full_block
    gu = gu_out or (None, None)
    warps = 16 if looped or block > 8192 else 8
    _packed_silu_mul_fp8_fwd_kernel[(n_rows,)](
        gu_2d,
        y_out,
        *fp8_out,
        width,
        gu_2d.stride(0),
        block,
        *gu,
        gu_out is not None,
        looped,
        emit_bf16,
        num_warps=warps,
    )


def chunked_lora_b_packed_silu_mul_fp8_fwd(gu_2d, ha_g, wb_g, scale_g, ha_u, wb_u, scale_u):
    """Apply gate/up LoRA B and fused FP8 SiLU-GLU in L2-resident row chunks."""
    rows, packed_width = gu_2d.shape
    width = packed_width // 2
    fp8_out = _empty_rowwise_fp8(gu_2d, width)
    gu_out = _empty_rowwise_fp8(gu_2d, scales=2)
    y_dummy = _empty_activation(gu_2d, (rows, width), emit_bf16=False)
    chunk = 512 if rows >= 4096 else 1024
    starts = range(0, rows, chunk)
    if rows >= 4096:
        starts = reversed(starts)
    wb_gt, wb_ut = wb_g.t(), wb_u.t()
    for st in starts:
        en = min(st + chunk, rows)
        g_dst = gu_2d[st:en, :width]
        u_dst = gu_2d[st:en, width:]
        torch.addmm(g_dst, ha_g[st:en], wb_gt, beta=1.0, alpha=scale_g, out=g_dst)
        torch.addmm(u_dst, ha_u[st:en], wb_ut, beta=1.0, alpha=scale_u, out=u_dst)
        _launch_packed_silu_mul_fp8_fwd(
            gu_2d[st:en],
            y_dummy,
            (fp8_out[0][st:en], fp8_out[1][st:en]),
            (gu_out[0][st:en], gu_out[1][st:en]),
            emit_bf16=False,
        )
    return fp8_out, gu_out


class _PackedSiluMul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, gate_up: torch.Tensor, fp8_out, gu_out, nvfp4_w, lora_b_handoff, emit_bf16, precomputed=False
    ) -> torch.Tensor:
        gu_2d = _as_2d(gate_up)
        n_rows, packed_width = gu_2d.shape
        width = packed_width // 2
        if fp8_out is None:
            y_out = GluCombine.silu().packed(gate_up.detach())
        else:
            y_out = _empty_activation(gu_2d, (*gate_up.shape[:-1], width), emit_bf16)
            if not precomputed:
                _launch_packed_silu_mul_fp8_fwd(gu_2d, y_out, fp8_out, gu_out, emit_bf16)
        handoff = lora_b_handoff if nvfp4_w is not None and lora_b_handoff is not None else ()
        ctx.save_for_backward(*(gu_out or (gu_2d, None)), *handoff[:4])
        ctx.meta = gate_up.shape, gate_up.dtype, nvfp4_w, handoff[4:]
        return y_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        shape, gu_dtype, fp8_weight, lora_meta = ctx.meta
        gu_2d, gu_scale, *lora_operands = ctx.saved_tensors
        n_rows, packed_width = gu_2d.shape
        width = packed_width // 2
        if n_rows == 0:
            return gu_2d.new_empty(shape, dtype=gu_dtype), *((None,) * 6)
        grad_2d = _as_2d(grad_out)
        if fp8_weight is not None and fp8_weight_uses_nvfp4_bwd(fp8_weight):
            if lora_meta and fp8_weight.dgu_amax_ema is not None:
                nvfp4, gate_grads, up_grads = packed_silu_mul_bwd_nvfp4_lora(
                    gu_2d, grad_2d, fp8_weight, (*lora_operands, *lora_meta), gu_scale=gu_scale, out_dtype=gu_dtype
                )
                dgu_dummy = gu_2d.new_empty((1,), dtype=gu_dtype).expand(shape)
                register_precomputed_grad_fused_glu(dgu_dummy, nvfp4, (gate_grads, up_grads))
                return dgu_dummy, *((None,) * 6)
            dgu, prequant_nvfp4, amax = packed_silu_mul_bwd_nvfp4(
                gu_2d, grad_2d, fp8_weight, gu_scale=gu_scale, out_dtype=gu_dtype
            )
            dgu_view = dgu.view(shape)
            if prequant_nvfp4 is not None:
                register_precomputed_grad_nvfp4(dgu_view, *prequant_nvfp4)
            elif amax is not None:
                register_precomputed_grad_amax(dgu_view, amax)
            return dgu_view, *((None,) * 6)
        dgu = torch.empty(gu_2d.shape, device=gu_2d.device, dtype=gu_dtype)
        block, rows = (1024, 4) if width <= 1024 else (512, 8)
        dims = (n_rows, width, gu_2d.stride(0), grad_2d.stride(0))
        _packed_silu_mul_bwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, block))](
            gu_2d, grad_2d, dgu, *dims, BLOCK_N=block, ROWS=rows, gu_scale_ptr=gu_scale, FP8_GU=gu_scale is not None
        )
        return dgu.view(shape), *((None,) * 6)


def supports_fp8_saved_gate_up(gate_up: torch.Tensor) -> bool:
    ok_dim = gate_up.ndim > 0 and gate_up.shape[-1] % 2 == 0 and 0 < gate_up.shape[-1] // 2 <= MAX_FP8_GLU_BLOCK
    return ok_dim and gate_up.dtype in FP8_SUPPORTED_DTYPES and _can_run_triton(gate_up)


def packed_silu_mul_fused(
    gate_up: torch.Tensor,
    *,
    emit_fp8: bool = True,
    emit_bf16: bool = True,
    save_fp8_gu: bool = False,
    nvfp4_weight=None,
    lora_b_handoff=None,
    precomputed_fp8=None,
):
    if gate_up.ndim < 1 or gate_up.shape[-1] % 2:
        raise ValueError("packed_silu_mul_fused requires an even last dimension containing [gate | up]")
    if save_fp8_gu and (not emit_fp8 or not supports_fp8_saved_gate_up(gate_up)):
        raise ValueError(
            f"packed_silu_mul_fused with save_fp8_gu requires CUDA BF16/FP16 with gate/up width in [1, {MAX_FP8_GLU_BLOCK}]"
        )
    width = gate_up.shape[-1] // 2
    fuse_nvfp4 = nvfp4_weight if can_fuse_glu_nvfp4_bwd(gate_up, nvfp4_weight) else None
    can_triton_fp8 = emit_fp8 and _can_run_triton(gate_up) and 0 < width <= MAX_FP8_GLU_BLOCK
    if not emit_bf16 and not can_triton_fp8:
        raise ValueError("emit_bf16=False requires Triton packed SiLU with emit_fp8=True")
    if precomputed_fp8 is not None:
        fp8_out, gu_out = precomputed_fp8
    else:
        fp8_out = _empty_rowwise_fp8(gate_up, width) if can_triton_fp8 else None
        gu_out = _empty_rowwise_fp8(gate_up, scales=2) if save_fp8_gu else None
    if can_triton_fp8 or fuse_nvfp4 is not None:
        y = _PackedSiluMul.apply(
            gate_up, fp8_out, gu_out, fuse_nvfp4, lora_b_handoff, emit_bf16, precomputed_fp8 is not None
        )
    else:
        y = GluCombine.silu().packed(gate_up)
    if emit_fp8 and not can_triton_fp8:
        fp8_out = quantize_rowwise_fp8(_as_2d(y.detach()))
    if (emit_fp8 and fp8_out is None) or (save_fp8_gu and gu_out is None):
        raise RuntimeError("Packed SiLU did not produce the requested FP8 activations.")
    return y, fp8_out, gu_out


def packed_silu_mul_with_fp8(
    gate_up: torch.Tensor, *, nvfp4_weight=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y, fp8_out, _ = packed_silu_mul_fused(gate_up, nvfp4_weight=nvfp4_weight)
    return y, *fp8_out


def packed_silu_mul_with_fp8_saved(gate_up: torch.Tensor, *, nvfp4_weight=None):
    y, fp8_out, gu_out = packed_silu_mul_fused(gate_up, save_fp8_gu=True, nvfp4_weight=nvfp4_weight)
    return y, *fp8_out, *gu_out


def _model_cuda_dtypes(model: nn.Module) -> tuple[torch.device | None, torch.dtype | None, torch.dtype | None]:
    device = hidden_dtype = None
    for name, param in model.named_parameters():
        if not param.is_cuda or param.dtype not in SUPPORTED_DTYPES:
            continue
        if device is None:
            device, hidden_dtype = param.device, param.dtype
        if "norm" in name:
            return device, hidden_dtype, param.dtype
    return device, hidden_dtype, hidden_dtype


def _device_supports_bf16(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def _warm_bwd(outputs: torch.Tensor | tuple[torch.Tensor, ...], inputs: tuple[torch.Tensor, ...]) -> None:
    outs = outputs if isinstance(outputs, tuple) else (outputs,)
    trainable = tuple(t for t in inputs if t.requires_grad)
    g0 = torch.autograd.grad(outs, trainable, tuple(torch.ones_like(o) for o in outs))[0]
    pop_precomputed_grad_amax(g0)
    pop_precomputed_grad_nvfp4(g0)


def _warm_norms(device, dtype, norm_dtype, width, rms_eps, post_eps, fp8):
    nv = fp8 and width % 16 == 0 and frozen_fp8_bwd_nvfp4_enabled() and supports_frozen_nvfp4_device(device)
    for trainable in (False, True):
        wp = torch.zeros(width, device=device, dtype=norm_dtype, requires_grad=trainable)
        wpr = torch.zeros_like(wp, requires_grad=trainable)
        warm_hat = device.type == "cuda" and fp8 and not trainable
        for rows in (2, GLU_NVFP4_MIN_TOKENS) if warm_hat else (2,):
            x = torch.zeros(rows, width, device=device, dtype=dtype, requires_grad=True)
            res = torch.zeros_like(x, requires_grad=True)
            _warm_bwd(centered_rms_norm(x, wp, rms_eps), (x, wp))
            if not trainable:
                _warm_bwd(centered_rms_norm_with_rstd(x, wp, rms_eps, return_skip=True)[:2], (x, wp))
            if fp8:
                _warm_bwd(centered_rms_norm_with_fp8(x, wp, rms_eps)[0], (x, wp))
                if not trainable:
                    _warm_bwd(centered_rms_norm_with_fp8(x, wp, rms_eps, return_skip=True)[:2], (x, wp))
                if warm_hat:
                    centered_rms_norm_with_fp8(x, wp, rms_eps, emit_bf16=False)
                    fused_post_norm_add_pre_norm_with_fp8(x, res, wp, post_eps, wpr, rms_eps, emit_bf16=False)
            post = (x, res, wp, post_eps)
            for r in (res, res.detach()):
                sandwich = x, r, wp, post_eps, wpr, rms_eps
                if fp8:
                    _warm_bwd(fused_post_norm_add_pre_norm_with_fp8(*sandwich)[:2], (x, r, wp, wpr))
                calls = [(fused_post_norm_add_pre_norm, sandwich, (x, r, wp, wpr))]
                if r.requires_grad:
                    calls.append((fused_post_norm_add, post, (x, r, wp)))
                for fn, args, inputs in calls:
                    for emit in (False, True) if device.type == "cuda" else (False,):
                        _warm_bwd(fn(*args, emit_grad_amax=emit), inputs)
                    if nv and rows == GLU_NVFP4_MIN_TOKENS:
                        # Bootstrap EMA, then emit packed gradients.
                        weight = FrozenFP8Weight.from_tensor(x.new_zeros((width, 128)))
                        for _ in range(2):
                            _warm_bwd(fn(*args, emit_grad_amax=True, nvfp4_weight=weight), inputs)


def warm_muse_glimmer_kernels(model: nn.Module, *, text_cfg=None) -> None:
    if not torch.cuda.is_available() or not muse_glimmer_kernels_enabled():
        return
    cfg = text_cfg if text_cfg is not None else getattr(model, "config", None)
    tc = getattr(cfg, "text_config", None) or cfg
    if getattr(tc, "model_type", None) != "muse_glimmer_text":
        return
    device, dtype, norm_dtype = _model_cuda_dtypes(model)
    if device is None or dtype is None or norm_dtype is None:
        return

    warmup_dtypes = [dtype, torch.bfloat16] if (dtype == torch.float32 and _device_supports_bf16(device)) else [dtype]
    attrs = ("hidden_size", "head_dim", "num_attention_heads", "num_key_value_heads", "intermediate_size")
    hidden_size, head_dim, num_q_heads, num_kv_heads, intermediate_size = (int(getattr(tc, a, 0) or 0) for a in attrs)
    rms_eps = float(getattr(tc, "rms_norm_eps", 1e-5))
    post_eps = float(getattr(tc, "post_norm_eps", 1e-8))
    qk_scale = float(getattr(tc, "qk_scale_factor", 1.0))

    for dt in warmup_dtypes:
        fp8 = frozen_fp8_base_enabled() and dt in FP8_SUPPORTED_DTYPES
        zeros = partial(torch.zeros, device=device, dtype=dt, requires_grad=True)
        if 0 < hidden_size <= _MAX_SINGLE_BLOCK:
            _warm_norms(device, dt, norm_dtype, hidden_size, rms_eps, post_eps, fp8)
        if min(head_dim, num_q_heads, num_kv_heads) > 0:
            q, k = (zeros(1, 2, heads, head_dim) for heads in (num_q_heads, num_kv_heads))
            q_dim, k_dim = num_q_heads * head_dim, num_kv_heads * head_dim
            dims = q_dim, k_dim, k_dim, q_dim
            qkvg = zeros(1, 2, sum(dims))
            sin = zeros(1, 2, head_dim, requires_grad=False)
            for c, s in ((torch.ones_like(sin), sin), (None, None)):
                for hf in (True, False):
                    _warm_bwd(qk_norm_rope(q, k, c, s, rms_eps, qk_scale, head_first=hf), (q, k))
                if can_fuse_qkvg_norm_rope_inplace(qkvg, c, s, head_dim=head_dim, qk_scale_factor=qk_scale):
                    for emit in (False, True):
                        kw = {"qkvg_dims": dims, "head_dim": head_dim, "emit_grad_amax": emit}
                        _warm_bwd(qkvg_split_norm_rope_inplace(qkvg, c, s, rms_eps, qk_scale, **kw), (qkvg,))
            a, gate = zeros(1, 2, q_dim), zeros(1, 2, q_dim)
            if fp8 and supports_fp8_only_row(a, gate):
                sigmoid_mul_with_fp8(a, gate, emit_bf16=False)
            for g in (gate, gate.detach()):
                _warm_bwd(sigmoid_mul(a, g), (a, g))
                if fp8:
                    _warm_bwd(sigmoid_mul_with_fp8(a, g)[0], (a, g))

        if intermediate_size > 0:
            gate, up = zeros(2, intermediate_size), zeros(2, intermediate_size)
            gate_up = zeros(2, 2 * intermediate_size)
            _warm_bwd(GluCombine.silu()(gate, up), (gate, up))
            _warm_bwd(GluCombine.silu().packed(gate_up), (gate_up,))
            if fp8:
                _warm_bwd(packed_silu_mul_with_fp8(gate_up)[0], (gate_up,))
                if supports_fp8_saved_gate_up(gate_up):
                    _warm_bwd(packed_silu_mul_with_fp8_saved(gate_up)[0], (gate_up,))
                    for save in (False, True):
                        packed_silu_mul_fused(gate_up, emit_bf16=False, save_fp8_gu=save)
