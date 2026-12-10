"""Fused Triton kernels for Muse Glimmer's decoder layers: centered RMSNorm, post-norm residual add, sandwich
post-norm + add + pre-norm, QK-norm + RoPE (standalone and packed in-place), sigmoid gating, and SiLU-GLU."""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled, muse_glimmer_kernels_enabled
from halo.kernels.frozen_lora_linear import (
    FP8_E4M3_MAX,
    FP8_SCALE_EPS,
    FrozenFP8Weight,
    max_nan_combine,
    pop_precomputed_grad_amax,
    pop_precomputed_grad_nvfp4,
    quantize_fp8_row_values,
    quantize_rowwise_fp8,
    register_precomputed_grad_amax,
    register_precomputed_grad_nvfp4,
    supports_frozen_fp8_device,
    to_fp8_nan_preserving,
)
from halo.kernels.frozen_nvfp4_linear import (
    nvfp4_quantize_blocks,
    nvfp4_scale_offset,
    supports_frozen_nvfp4_device,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lora_dropout_linear import (
    SUPPORTED_DTYPES,
    X_SRC_CENTERED_RMSNORM,
    as_2d_row_major,
    is_plain_tensor,
)
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_MIN_TOKENS,
    can_fuse_glu_nvfp4_bwd,
    finish_nvfp4_ema_step,
    fp8_weight_uses_nvfp4_bwd,
    packed_silu_mul_bwd_nvfp4,
    prepare_nvfp4_ema_step,
)

# Single-pass register-resident column ceiling; Muse Glimmer's hidden_size=6656 rounds to 8192.
_MAX_SINGLE_BLOCK = 8192
# Deterministic partial-reduction groups for trainable norm weight gradients (no fp32 atomics).
_DW_GROUPS = 256
_QKVG_BWD_GROUPS = 512
_SIGMOID_BLOCK = 1024
_MAX_FP8_GLU_BLOCK = 32768
_LOOPED_FP8_GLU_BLOCK = 8192
_FP8_DTYPES = (torch.bfloat16, torch.float16)
_FP8_E4M3_MAX_CONST = tl.constexpr(FP8_E4M3_MAX)
_FP8_SCALE_EPS_CONST = tl.constexpr(FP8_SCALE_EPS)


def _can_run_triton(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and is_plain_tensor(t) and t.dtype in SUPPORTED_DTYPES for t in tensors)


def _can_save_fp8_norm_hat(x: torch.Tensor, w_post: torch.Tensor, n_cols: int) -> bool:
    return (
        not w_post.requires_grad
        and x.dtype in _FP8_DTYPES
        and n_cols > 0
        and x.is_cuda
        and frozen_fp8_base_enabled()
        and supports_frozen_fp8_device(x.device)
    )


def can_fuse_norm_nvfp4_bwd(
    x: torch.Tensor,
    w_post: torch.Tensor,
    fp8_weight: FrozenFP8Weight | None,
    w_pre: torch.Tensor | None = None,
    *,
    min_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> bool:
    """Whether norm backward can emit EMA-scaled SWIZZLE_32_4_4 NVFP4 ``dx`` in a single pass."""
    n_cols = x.shape[-1] if x.ndim > 0 else 0
    n_rows = x.numel() // n_cols if n_cols > 0 else 0
    return (
        fp8_weight is not None
        and fp8_weight.out_features == n_cols
        and n_rows >= min_tokens
        and 0 < n_cols <= _MAX_SINGLE_BLOCK
        and n_cols % 16 == 0
        and x.is_cuda
        and is_plain_tensor(x)
        and x.dtype in _FP8_DTYPES
        and not w_post.requires_grad
        and (w_pre is None or not w_pre.requires_grad)
        and torch.is_grad_enabled()
        and x.requires_grad
        and supports_frozen_nvfp4_device(x.device)
        and fp8_weight_uses_nvfp4_bwd(fp8_weight)
    )


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(1, 1) if tensor.ndim == 0 else as_2d_row_major(tensor)


def _empty_rowwise_fp8(x: torch.Tensor, width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    n_cols = x.shape[-1] if width is None else width
    n_rows = x.numel() // x.shape[-1] if x.shape[-1] else x.shape[:-1].numel()
    return (
        torch.empty((n_rows, n_cols), device=x.device, dtype=torch.float8_e4m3fn),
        torch.empty((n_rows, 1), device=x.device, dtype=torch.float32),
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


def _validate_sandwich_norm(
    sublayer_out: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, w_pre: torch.Tensor
) -> None:
    _require_matching(sublayer_out, residual, "sublayer_out", "residual")
    _require_norm_shapes(sublayer_out, w_post, "fused_post_norm_add_pre_norm (w_post)")
    _require_norm_shapes(sublayer_out, w_pre, "fused_post_norm_add_pre_norm (w_pre)")


def _norm_launch_config(n_cols: int) -> tuple[int, int]:
    block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
    return block, 4 if block <= 1024 else (8 if block <= 4096 else 16)


def _qk_launch_config(head_dim: int, has_rope: bool) -> tuple[int, int, int]:
    block_half = max(triton.next_power_of_2(max(head_dim // 2, 1)), 16) if has_rope else 16
    block_d = block_half * 2 if has_rope else max(triton.next_power_of_2(max(head_dim, 1)), 16)
    return (
        block_d,
        (block_half if has_rope else max(block_d // 2, 16)),
        2 if block_d <= 128 else (4 if block_d <= 512 else 8),
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _register_grad_amax(grad: torch.Tensor | None, amax_i32: torch.Tensor | None, *, zero: bool = False) -> None:
    if grad is not None and (zero or amax_i32 is not None):
        amax = torch.zeros((), device=grad.device, dtype=torch.float32) if zero else amax_i32.view(torch.float32)
        register_precomputed_grad_amax(grad, amax)


def _alloc_hat_fp8(n_rows: int, n_cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((n_rows, n_cols), device=device, dtype=torch.float8_e4m3fn),
        torch.empty((n_rows,), device=device, dtype=torch.float32),
    )


def _prepare_norm_grad_handoff(
    n_rows: int,
    n_cols: int,
    device: torch.device,
    need_grad: bool,
    emit_grad_amax: bool,
    nvfp4_weight: FrozenFP8Weight | None,
):
    if not need_grad:
        return False, False, None, None, None, None, 0, None
    if nvfp4_weight is not None and fp8_weight_uses_nvfp4_bwd(nvfp4_weight):
        state, emit_nvfp4 = prepare_nvfp4_ema_step(nvfp4_weight, device)
        amax_i32 = state[2:].view(torch.int32)
        if emit_nvfp4:
            k_tiles = triton.cdiv(n_cols // 16, 4)
            scale_len = triton.cdiv(n_rows, 128) * k_tiles * 512
            q_u8 = torch.empty((n_rows, n_cols // 2), device=device, dtype=torch.uint8)
            if n_rows % 128 == 0 and n_cols % 64 == 0:
                scales = torch.empty((scale_len,), device=device, dtype=torch.float8_e4m3fn)
            else:
                scales = torch.zeros((scale_len,), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
            return True, True, amax_i32, state[1:2], q_u8, scales, k_tiles, state
        return True, False, amax_i32, None, None, None, 0, state
    if emit_grad_amax:
        return True, False, torch.zeros((), device=device, dtype=torch.int32), None, None, None, 0, None
    return False, False, None, None, None, None, 0, None


def _finish_norm_grad_handoff(
    grad_out: torch.Tensor | None,
    nvfp4_weight: FrozenFP8Weight | None,
    state: torch.Tensor | None,
    emit_nvfp4: bool,
    q_u8: torch.Tensor | None,
    scales: torch.Tensor | None,
    amax_i32: torch.Tensor | None,
) -> None:
    if grad_out is None:
        return
    if state is not None and nvfp4_weight is not None:
        scalar = finish_nvfp4_ema_step(nvfp4_weight, state, emit_nvfp4=emit_nvfp4)
        if emit_nvfp4 and q_u8 is not None and scales is not None:
            register_precomputed_grad_nvfp4(grad_out, q_u8.view(torch.float4_e2m1fn_x2), scales, scalar)
        else:
            register_precomputed_grad_amax(grad_out, scalar)
    else:
        _register_grad_amax(grad_out, amax_i32)


@triton.jit
def _rms_dx(dy, x_hat, one_plus_w, rstd, n_cols):
    m = dy * one_plus_w
    return rstd * (m - x_hat * (tl.sum(m * x_hat, axis=0) / n_cols))


@triton.jit
def _store_grad_amax(amax_ptr, local_amax):
    bits = tl.where(local_amax != local_amax, 0x7FC00000, local_amax.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_ptr, bits, sem="relaxed")


@triton.jit
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_cols,
    stride_x,
    stride_r,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    fp8_ptr=None,
    scale_ptr=None,
    EMIT_FP8: tl.constexpr = False,
    x_hat_fp8_ptr=None,
    x_hat_scale_ptr=None,
    SAVE_X_HAT_FP8: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)
    x_hat = x * rstd
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = x_hat * (1.0 + w)
    if HAS_RESIDUAL:
        r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        out = r + out.to(x_ptr.dtype.element_ty).to(tl.float32)
    rounded = out.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * n_cols + cols, rounded, mask=mask)
    if SAVE_X_HAT_FP8:
        xh_q, xh_s = quantize_fp8_row_values(tl.where(mask, x_hat, 0.0))
        tl.store(x_hat_fp8_ptr + row * n_cols + cols, xh_q, mask=mask)
        tl.store(x_hat_scale_ptr + row, xh_s)
    if EMIT_FP8:
        quantized, scale = quantize_fp8_row_values(tl.where(mask, rounded.to(tl.float32), 0.0))
        tl.store(fp8_ptr + row * n_cols + cols, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)


@triton.jit(do_not_specialize=["n_rows", "num_groups", "k_tiles"])
def _centered_rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    num_groups,
    stride_dy,
    stride_x,
    BLOCK_N: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    amax_u32_ptr=None,
    EMIT_DX_AMAX: tl.constexpr = False,
    x_hat_scale_ptr=None,
    X_IS_FP8_HAT: tl.constexpr = False,
    global_scale_ptr=None,
    q_ptr=None,
    scale_ptr=None,
    k_tiles=0,
    EMIT_NVFP4: tl.constexpr = False,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    one_plus_w = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dx_dtype = dx_ptr.dtype.element_ty
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    global_scale = tl.load(global_scale_ptr) if EMIT_NVFP4 else 0.0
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
            dx = _rms_dx(dy, x_hat, one_plus_w, rstd, n_cols)
            dx_rounded = dx.to(dx_dtype)
            tl.store(dx_ptr + row * n_cols + cols, dx_rounded, mask=mask)
            if EMIT_DX_AMAX or EMIT_NVFP4:
                dx_f32 = tl.where(mask, dx_rounded.to(tl.float32), 0.0)
                if EMIT_DX_AMAX:
                    row_amax = tl.reduce(tl.abs(dx_f32), axis=0, combine_fn=max_nan_combine)
                    local_amax = tl.maximum(local_amax, row_amax, propagate_nan=tl.PropagateNan.ALL)
                if EMIT_NVFP4:
                    n_blocks: tl.constexpr = BLOCK_N // 16
                    b_idx = tl.arange(0, n_blocks)
                    q_cols = tl.arange(0, BLOCK_N // 2)
                    packed, scale_q, _ = nvfp4_quantize_blocks(
                        dx_f32.reshape(n_blocks, 16), global_scale, b_idx < (n_cols // 16), n_blocks
                    )
                    q_off = row * (n_cols // 2) + q_cols
                    tl.store(q_ptr + q_off, packed.reshape(BLOCK_N // 2), mask=q_cols < (n_cols // 2))
                    sc_off = nvfp4_scale_offset(row_i, b_idx, k_tiles)
                    tl.store(scale_ptr + sc_off, scale_q, mask=b_idx < (k_tiles * 4))
    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=mask)
    if EMIT_DX_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        residual: torch.Tensor | None = None,
        fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        emit_grad_amax: bool = False,
        nvfp4_weight: FrozenFP8Weight | None = None,
        hat_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape, x_2d, w, has_res = x.shape, _as_2d(x), weight.contiguous(), residual is not None
        r_2d = _as_2d(residual) if has_res else x_2d
        out_dtype = torch.promote_types(x.dtype, residual.dtype) if has_res else x.dtype
        n_rows, n_cols = x_2d.shape
        y_2d = torch.empty((n_rows, n_cols), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        save_fp8_hat = hat_out is not None or _can_save_fp8_norm_hat(x, weight, n_cols)
        if hat_out is not None:
            xh_fp8, xh_scale = hat_out
        elif save_fp8_hat:
            xh_fp8, xh_scale = _alloc_hat_fp8(n_rows, n_cols, x.device)
        else:
            xh_fp8 = xh_scale = None
        if n_rows > 0:
            block, num_warps = _norm_launch_config(n_cols)
            ptrs, dims = (x_2d, r_2d, w, y_2d, rstd), (n_cols, x_2d.stride(0), r_2d.stride(0), float(eps))
            fp8_p, sc_p = fp8_out if fp8_out is not None else (None, None)
            _centered_rms_norm_fwd_kernel[(n_rows,)](
                *ptrs,
                *dims,
                HAS_RESIDUAL=has_res,
                BLOCK_N=block,
                fp8_ptr=fp8_p,
                scale_ptr=sc_p,
                EMIT_FP8=fp8_out is not None,
                x_hat_fp8_ptr=xh_fp8,
                x_hat_scale_ptr=xh_scale,
                SAVE_X_HAT_FP8=save_fp8_hat,
                num_warps=num_warps,
            )
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(*((xh_fp8, xh_scale, w, rstd) if save_fp8_hat else (x_2d, w, rstd)))
        ctx.shape, ctx.x_dtype, ctx.save_fp8_hat = shape, x.dtype, save_fp8_hat
        ctx.res_dtype, ctx.emit_grad_amax = residual.dtype if has_res else None, emit_grad_amax
        ctx.nvfp4_weight = nvfp4_weight
        return y_2d.view(shape), rstd

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, _grad_rstd: torch.Tensor | None = None):
        if ctx.save_fp8_hat:
            x_saved, xh_scale, w, rstd = ctx.saved_tensors
        else:
            x_saved, w, rstd = ctx.saved_tensors
            xh_scale = None
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        # grad_out is never mutated by the norm backward, so d_residual can alias it safely.
        dr = grad_out.to(ctx.res_dtype) if (ctx.res_dtype is not None and ctx.needs_input_grad[3]) else None
        n_rows, n_cols = x_saved.shape
        n_args = len(ctx.needs_input_grad)
        if not need_dx and not need_dw:
            return (None, None, None, dr, None, None, None, None)[:n_args]
        if n_rows == 0:
            dx_out = (
                torch.empty((0, n_cols), device=x_saved.device, dtype=ctx.x_dtype).view(ctx.shape) if need_dx else None
            )
            _register_grad_amax(dx_out, None, zero=bool(ctx.emit_grad_amax))
            dw_out = torch.zeros_like(w) if need_dw else None
            return (dx_out, dw_out, None, dr, None, None, None, None)[:n_args]
        dy_2d = _as_2d(grad_out)
        block, num_warps = _norm_launch_config(n_cols)
        dx = torch.empty((n_rows, n_cols), device=x_saved.device, dtype=ctx.x_dtype) if need_dx else None
        emit_amax, emit_nvfp4, amax_i32, gs_ptr, q_u8, scales, k_tiles, state = _prepare_norm_grad_handoff(
            n_rows, n_cols, x_saved.device, dx is not None, bool(ctx.emit_grad_amax), ctx.nvfp4_weight
        )
        num_groups = min(n_rows, _DW_GROUPS if need_dw else _QKVG_BWD_GROUPS)
        pdw = torch.empty((num_groups, n_cols), device=x_saved.device, dtype=torch.float32) if need_dw else None
        dx_buf = dx if dx is not None else torch.empty((0, 0), device=x_saved.device, dtype=ctx.x_dtype)
        ptrs = (dy_2d, x_saved, w, rstd, dx_buf, pdw if pdw is not None else rstd)
        dims = (n_rows, n_cols, num_groups, dy_2d.stride(0), x_saved.stride(0))
        _centered_rms_norm_bwd_kernel[(num_groups,)](
            *ptrs,
            *dims,
            BLOCK_N=block,
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            amax_u32_ptr=amax_i32,
            EMIT_DX_AMAX=emit_amax,
            x_hat_scale_ptr=xh_scale,
            X_IS_FP8_HAT=ctx.save_fp8_hat,
            global_scale_ptr=gs_ptr,
            q_ptr=q_u8,
            scale_ptr=scales,
            k_tiles=k_tiles,
            EMIT_NVFP4=emit_nvfp4,
            num_warps=num_warps,
        )
        dx_out = dx.view(ctx.shape) if dx is not None else None
        _finish_norm_grad_handoff(dx_out, ctx.nvfp4_weight, state, emit_nvfp4, q_u8, scales, amax_i32)
        dw_out = pdw.sum(dim=0).to(w.dtype) if pdw is not None else None
        return (dx_out, dw_out, None, dr, None, None, None, None)[:n_args]


def _centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    wdtype = _work_dtype(x.dtype)
    xf = x.to(wdtype)
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * (1.0 + weight.to(wdtype))).to(x.dtype)


def _build_norm_x_source(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor | None,
    hat_out: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple | None:
    if hat_out is not None:
        return (X_SRC_CENTERED_RMSNORM, hat_out[0], weight, hat_out[1])
    if rstd is not None:
        return (X_SRC_CENTERED_RMSNORM, x, weight, rstd)
    return None


def centered_rms_norm_with_rstd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    return_x_source: bool = False,
) -> tuple:
    """Return ``centered_rms_norm(x, weight, eps)`` and saved ``rstd`` (plus optional ``x_source``)."""
    _require_norm_shapes(x, weight, "centered_rms_norm")
    if _can_run_triton(x, weight) and x.shape[-1] <= _MAX_SINGLE_BLOCK:
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols if n_cols else 0
        hat_out = (
            _alloc_hat_fp8(n_rows, n_cols, x.device)
            if return_x_source and _can_save_fp8_norm_hat(x, weight, n_cols)
            else None
        )
        y, rstd = _CenteredRMSNorm.apply(x, weight, float(eps), None, None, False, None, hat_out)
        return (y, rstd, _build_norm_x_source(x, weight, rstd, hat_out)) if return_x_source else (y, rstd)
    y = _centered_rms_norm_eager(x, weight, float(eps))
    return (y, None, None) if return_x_source else (y, None)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``((x.float() * rstd) * (1 + weight.float())).to(x.dtype)``, Gemma-2 style."""
    return centered_rms_norm_with_rstd(x, weight, eps)[0]


def centered_rms_norm_with_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    return_x_source: bool = False,
) -> tuple:
    """Return the centered norm, saved ``rstd``, and forward-only row-wise FP8 (plus optional ``x_source``)."""
    _require_norm_shapes(x, weight, "centered_rms_norm_with_fp8")
    if _can_run_triton(x, weight) and 0 < x.shape[-1] <= _MAX_SINGLE_BLOCK:
        fp8_out = _empty_rowwise_fp8(x)
        n_rows, n_cols = fp8_out[0].shape
        hat_out = (
            _alloc_hat_fp8(n_rows, n_cols, x.device)
            if return_x_source and _can_save_fp8_norm_hat(x, weight, n_cols)
            else None
        )
        y, rstd = _CenteredRMSNorm.apply(x, weight, float(eps), None, fp8_out, False, None, hat_out)
        if return_x_source:
            return y, rstd, *fp8_out, _build_norm_x_source(x, weight, rstd, hat_out)
        return y, rstd, *fp8_out
    y, rstd = centered_rms_norm_with_rstd(x, weight, eps)
    q, sc = quantize_rowwise_fp8(_as_2d(y.detach()))
    return (y, rstd, q, sc, _build_norm_x_source(x, weight, rstd, None)) if return_x_source else (y, rstd, q, sc)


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
    """Single-pass ``residual + centered_rms_norm(sublayer_out, w_post, eps_post)``."""
    _require_matching(sublayer_out, residual, "sublayer_out", "residual")
    _require_norm_shapes(sublayer_out, w_post, "fused_post_norm_add")
    if _can_run_triton(sublayer_out, residual, w_post) and sublayer_out.shape[-1] <= _MAX_SINGLE_BLOCK:
        fuse_nvfp4 = (
            nvfp4_weight
            if can_fuse_norm_nvfp4_bwd(sublayer_out, w_post, nvfp4_weight, min_tokens=min_nvfp4_tokens)
            else None
        )
        return _CenteredRMSNorm.apply(
            sublayer_out, w_post, float(eps_post), residual, None, emit_grad_amax, fuse_nvfp4
        )[0]
    return residual + _centered_rms_norm_eager(sublayer_out, w_post, float(eps_post))


@triton.jit
def _fused_post_norm_add_pre_norm_fwd_kernel(
    s_ptr,
    r_ptr,
    w_post_ptr,
    w_pre_ptr,
    h_ptr,
    p_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_cols,
    stride_s,
    stride_r,
    eps_post,
    eps_pre,
    BLOCK_N: tl.constexpr,
    fp8_ptr=None,
    scale_ptr=None,
    EMIT_FP8: tl.constexpr = False,
    s_hat_fp8_ptr=None,
    s_hat_scale_ptr=None,
    SAVE_S_HAT_FP8: tl.constexpr = False,
    h_hat_fp8_ptr=None,
    h_hat_scale_ptr=None,
    SAVE_H_HAT_FP8: tl.constexpr = False,
):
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
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    h_rounded = (r + norm_s).to(h_dtype)
    tl.store(h_ptr + row * n_cols + cols, h_rounded, mask=mask)
    if SAVE_S_HAT_FP8:
        sh_q, sh_s = quantize_fp8_row_values(tl.where(mask, s_hat, 0.0))
        tl.store(s_hat_fp8_ptr + row * n_cols + cols, sh_q, mask=mask)
        tl.store(s_hat_scale_ptr + row, sh_s)
    # Keep the exact rounded h_mid in registers for pre-norm so forward matches two separate calls.
    h_f32 = tl.where(mask, h_rounded.to(tl.float32), 0.0)
    rstd_pre = tl.rsqrt(tl.sum(h_f32 * h_f32, axis=0) / n_cols + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    h_hat = h_f32 * rstd_pre
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rounded = (h_hat * (1.0 + w_pre)).to(h_dtype)
    tl.store(p_ptr + row * n_cols + cols, rounded, mask=mask)
    if SAVE_H_HAT_FP8:
        hh_q, hh_s = quantize_fp8_row_values(tl.where(mask, h_hat, 0.0))
        tl.store(h_hat_fp8_ptr + row * n_cols + cols, hh_q, mask=mask)
        tl.store(h_hat_scale_ptr + row, hh_s)
    if EMIT_FP8:
        quantized, scale = quantize_fp8_row_values(tl.where(mask, rounded.to(tl.float32), 0.0))
        tl.store(fp8_ptr + row * n_cols + cols, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)


@triton.jit(do_not_specialize=["n_rows", "num_groups", "k_tiles"])
def _fused_post_norm_add_pre_norm_bwd_kernel(
    dh_ptr,
    dp_ptr,
    s_ptr,
    h_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    ds_ptr,
    dr_ptr,
    partial_dw_post_ptr,
    partial_dw_pre_ptr,
    n_rows,
    n_cols,
    num_groups,
    stride_dh,
    stride_dp,
    stride_s,
    BLOCK_N: tl.constexpr,
    COMPUTE_DS: tl.constexpr,
    COMPUTE_DR: tl.constexpr,
    NEED_DW_POST: tl.constexpr,
    NEED_DW_PRE: tl.constexpr,
    amax_u32_ptr=None,
    EMIT_DS_AMAX: tl.constexpr = False,
    s_hat_scale_ptr=None,
    S_IS_FP8_HAT: tl.constexpr = False,
    h_hat_scale_ptr=None,
    H_IS_FP8_HAT: tl.constexpr = False,
    global_scale_ptr=None,
    q_ptr=None,
    scale_ptr=None,
    k_tiles=0,
    EMIT_NVFP4: tl.constexpr = False,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    one_plus_w_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    one_plus_w_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ds_dtype = ds_ptr.dtype.element_ty
    dr_dtype = dr_ptr.dtype.element_ty
    dw_post_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if NEED_DW_POST else 0.0
    dw_pre_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if NEED_DW_PRE else 0.0
    global_scale = tl.load(global_scale_ptr) if EMIT_NVFP4 else 0.0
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
                ds_rounded = ds.to(ds_dtype)
                tl.store(ds_ptr + row * n_cols + cols, ds_rounded, mask=mask)
                if EMIT_DS_AMAX or EMIT_NVFP4:
                    ds_f32 = tl.where(mask, ds_rounded.to(tl.float32), 0.0)
                    if EMIT_DS_AMAX:
                        row_amax = tl.reduce(tl.abs(ds_f32), axis=0, combine_fn=max_nan_combine)
                        local_amax = tl.maximum(local_amax, row_amax, propagate_nan=tl.PropagateNan.ALL)
                    if EMIT_NVFP4:
                        n_blocks: tl.constexpr = BLOCK_N // 16
                        b_idx = tl.arange(0, n_blocks)
                        q_cols = tl.arange(0, BLOCK_N // 2)
                        packed, scale_q, _ = nvfp4_quantize_blocks(
                            ds_f32.reshape(n_blocks, 16), global_scale, b_idx < (n_cols // 16), n_blocks
                        )
                        q_off = row * (n_cols // 2) + q_cols
                        tl.store(q_ptr + q_off, packed.reshape(BLOCK_N // 2), mask=q_cols < (n_cols // 2))
                        sc_off = nvfp4_scale_offset(row_i, b_idx, k_tiles)
                        tl.store(scale_ptr + sc_off, scale_q, mask=b_idx < (k_tiles * 4))

    pdw_off = pid.to(tl.int64) * n_cols + cols
    if NEED_DW_POST:
        tl.store(partial_dw_post_ptr + pdw_off, dw_post_acc, mask=mask)
    if NEED_DW_PRE:
        tl.store(partial_dw_pre_ptr + pdw_off, dw_pre_acc, mask=mask)
    if EMIT_DS_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


class _FusedPostNormAddPreNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        sublayer_out: torch.Tensor,
        residual: torch.Tensor,
        w_post,
        eps_post: float,
        w_pre,
        eps_pre: float,
        fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        emit_grad_amax: bool = False,
        nvfp4_weight: FrozenFP8Weight | None = None,
        pre_hat_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        shape, dev = sublayer_out.shape, sublayer_out.device
        out_dtype = torch.promote_types(sublayer_out.dtype, residual.dtype)
        s_2d, r_2d, wp, wpr = _as_2d(sublayer_out), _as_2d(residual), w_post.contiguous(), w_pre.contiguous()
        n_rows, n_cols = s_2d.shape
        h_2d = torch.empty((n_rows, n_cols), device=dev, dtype=out_dtype)
        p_2d = torch.empty((n_rows, n_cols), device=dev, dtype=out_dtype)
        rstd_post = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        save_s_hat = _can_save_fp8_norm_hat(sublayer_out, w_post, n_cols)
        save_h_hat = pre_hat_out is not None or _can_save_fp8_norm_hat(h_2d, w_pre, n_cols)
        sh_fp8, sh_scale = _alloc_hat_fp8(n_rows, n_cols, dev) if save_s_hat else (None, None)
        if pre_hat_out is not None:
            hh_fp8, hh_scale = pre_hat_out
        elif save_h_hat:
            hh_fp8, hh_scale = _alloc_hat_fp8(n_rows, n_cols, dev)
        else:
            hh_fp8 = hh_scale = None
        if n_rows > 0:
            block, num_warps = _norm_launch_config(n_cols)
            ptrs = (s_2d, r_2d, wp, wpr, h_2d, p_2d, rstd_post, rstd_pre)
            dims = (n_cols, s_2d.stride(0), r_2d.stride(0), float(eps_post), float(eps_pre))
            fp8_p, sc_p = fp8_out if fp8_out is not None else (None, None)
            _fused_post_norm_add_pre_norm_fwd_kernel[(n_rows,)](
                *ptrs,
                *dims,
                BLOCK_N=block,
                fp8_ptr=fp8_p,
                scale_ptr=sc_p,
                EMIT_FP8=fp8_out is not None,
                s_hat_fp8_ptr=sh_fp8,
                s_hat_scale_ptr=sh_scale,
                SAVE_S_HAT_FP8=save_s_hat,
                h_hat_fp8_ptr=hh_fp8,
                h_hat_scale_ptr=hh_scale,
                SAVE_H_HAT_FP8=save_h_hat,
                num_warps=num_warps,
            )
        ctx.mark_non_differentiable(rstd_pre)
        saved_post = (sh_fp8, sh_scale) if save_s_hat else (s_2d,)
        saved_pre = (hh_fp8, hh_scale) if save_h_hat else (h_2d,)
        ctx.save_for_backward(*saved_post, *saved_pre, wp, wpr, rstd_post, rstd_pre)
        ctx.shape, ctx.s_dtype, ctx.out_dtype = shape, sublayer_out.dtype, out_dtype
        ctx.save_s_hat, ctx.save_h_hat = save_s_hat, save_h_hat
        ctx.res_dtype, ctx.emit_grad_amax, ctx.nvfp4_weight = residual.dtype, emit_grad_amax, nvfp4_weight
        return h_2d.view(shape), p_2d.view(shape), rstd_pre

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_h_mid: torch.Tensor | None, grad_pre_normed: torch.Tensor | None, _grad_rstd=None):
        saved = ctx.saved_tensors
        idx = 2 if ctx.save_s_hat else 1
        s_saved, sh_scale = (saved[0], saved[1]) if ctx.save_s_hat else (saved[0], None)
        h_saved, hh_scale = (saved[idx], saved[idx + 1]) if ctx.save_h_hat else (saved[idx], None)
        w_post, w_pre, rstd_post, rstd_pre = saved[idx + (2 if ctx.save_h_hat else 1) :]
        need_ds, need_dr, need_dw_post, _, need_dw_pre, _ = ctx.needs_input_grad[:6]
        n_args = len(ctx.needs_input_grad)
        if not (need_ds or need_dr or need_dw_post or need_dw_pre):
            return (None,) * n_args
        n_rows, n_cols = s_saved.shape
        if n_rows == 0:
            ds_out = torch.empty(ctx.shape, device=s_saved.device, dtype=ctx.s_dtype) if need_ds else None
            _register_grad_amax(ds_out, None, zero=bool(ctx.emit_grad_amax))
            dr_out = torch.empty(ctx.shape, device=s_saved.device, dtype=ctx.res_dtype) if need_dr else None
            dw_p = torch.zeros_like(w_post) if need_dw_post else None
            dw_pr = torch.zeros_like(w_pre) if need_dw_pre else None
            return (ds_out, dr_out, dw_p, None, dw_pr, None, None, None, None, None)[:n_args]
        z_shape = (n_rows, n_cols)
        dh_2d = (
            _as_2d(grad_h_mid)
            if grad_h_mid is not None
            else torch.zeros(z_shape, device=s_saved.device, dtype=ctx.out_dtype)
        )
        dp_2d = (
            _as_2d(grad_pre_normed)
            if grad_pre_normed is not None
            else torch.zeros(z_shape, device=s_saved.device, dtype=ctx.out_dtype)
        )
        block, num_warps = _norm_launch_config(n_cols)
        ds_2d = torch.empty(z_shape, device=s_saved.device, dtype=ctx.s_dtype) if need_ds else None
        dr_2d = torch.empty(z_shape, device=s_saved.device, dtype=ctx.res_dtype) if need_dr else None
        emit_amax, emit_nvfp4, amax_i32, gs_ptr, q_u8, scales, k_tiles, state = _prepare_norm_grad_handoff(
            n_rows, n_cols, s_saved.device, ds_2d is not None, bool(ctx.emit_grad_amax), ctx.nvfp4_weight
        )
        num_groups = min(n_rows, _DW_GROUPS if (need_dw_post or need_dw_pre) else _QKVG_BWD_GROUPS)
        pdw_shape = (num_groups, n_cols)
        pdw_post = torch.empty(pdw_shape, device=s_saved.device, dtype=torch.float32) if need_dw_post else None
        pdw_pre = torch.empty(pdw_shape, device=s_saved.device, dtype=torch.float32) if need_dw_pre else None
        ds_buf = ds_2d if ds_2d is not None else torch.empty((0, 0), device=s_saved.device, dtype=ctx.s_dtype)
        dr_buf = dr_2d if dr_2d is not None else torch.empty((0, 0), device=s_saved.device, dtype=ctx.res_dtype)
        ptrs = (
            dh_2d,
            dp_2d,
            s_saved,
            h_saved,
            w_post,
            w_pre,
            rstd_post,
            rstd_pre,
            ds_buf,
            dr_buf,
            pdw_post if pdw_post is not None else rstd_post,
            pdw_pre if pdw_pre is not None else rstd_pre,
        )
        dims = (n_rows, n_cols, num_groups, dh_2d.stride(0), dp_2d.stride(0), s_saved.stride(0))
        kw = {
            "COMPUTE_DS": need_ds,
            "COMPUTE_DR": need_dr,
            "NEED_DW_POST": need_dw_post,
            "NEED_DW_PRE": need_dw_pre,
            "amax_u32_ptr": amax_i32,
            "EMIT_DS_AMAX": emit_amax,
            "s_hat_scale_ptr": sh_scale,
            "S_IS_FP8_HAT": ctx.save_s_hat,
            "h_hat_scale_ptr": hh_scale,
            "H_IS_FP8_HAT": ctx.save_h_hat,
            "global_scale_ptr": gs_ptr,
            "q_ptr": q_u8,
            "scale_ptr": scales,
            "k_tiles": k_tiles,
            "EMIT_NVFP4": emit_nvfp4,
        }
        _fused_post_norm_add_pre_norm_bwd_kernel[(num_groups,)](*ptrs, *dims, BLOCK_N=block, num_warps=num_warps, **kw)
        ds_out = ds_2d.view(ctx.shape) if ds_2d is not None else None
        _finish_norm_grad_handoff(ds_out, ctx.nvfp4_weight, state, emit_nvfp4, q_u8, scales, amax_i32)
        return (
            ds_out,
            dr_2d.view(ctx.shape) if dr_2d is not None else None,
            pdw_post.sum(dim=0).to(w_post.dtype) if pdw_post is not None else None,
            None,
            pdw_pre.sum(dim=0).to(w_pre.dtype) if pdw_pre is not None else None,
            None,
            None,
            None,
            None,
            None,
        )[:n_args]


def _maybe_pre_hat_out(
    sublayer_out: torch.Tensor, residual: torch.Tensor, w_pre: torch.Tensor, *, return_x_source: bool
) -> tuple[torch.Tensor, torch.Tensor] | None:
    n_cols = sublayer_out.shape[-1]
    out_dt = torch.promote_types(sublayer_out.dtype, residual.dtype)
    if (
        return_x_source
        and not w_pre.requires_grad
        and out_dt in _FP8_DTYPES
        and n_cols > 0
        and sublayer_out.is_cuda
        and frozen_fp8_base_enabled()
        and supports_frozen_fp8_device(sublayer_out.device)
    ):
        n_rows = sublayer_out.numel() // n_cols
        return _alloc_hat_fp8(n_rows, n_cols, sublayer_out.device)
    return None


def fused_post_norm_add_pre_norm_with_rstd(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    emit_grad_amax: bool = False,
    nvfp4_weight: FrozenFP8Weight | None = None,
    return_x_source: bool = False,
    min_nvfp4_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> tuple:
    """Return ``(h_mid, pre_normed, rstd_pre)`` (plus optional ``x_source``) for a sandwich norm pair."""
    _validate_sandwich_norm(sublayer_out, residual, w_post, w_pre)
    if _can_run_triton(sublayer_out, residual, w_post, w_pre) and sublayer_out.shape[-1] <= _MAX_SINGLE_BLOCK:
        hat_out = _maybe_pre_hat_out(sublayer_out, residual, w_pre, return_x_source=return_x_source)
        fuse_nvfp4 = (
            nvfp4_weight
            if can_fuse_norm_nvfp4_bwd(sublayer_out, w_post, nvfp4_weight, w_pre, min_tokens=min_nvfp4_tokens)
            else None
        )
        args = (sublayer_out, residual, w_post, float(eps_post), w_pre, float(eps_pre))
        h_mid, p, rstd = _FusedPostNormAddPreNorm.apply(*args, None, emit_grad_amax, fuse_nvfp4, hat_out)
        if return_x_source:
            return h_mid, p, rstd, _build_norm_x_source(h_mid, w_pre, rstd, hat_out)
        return h_mid, p, rstd
    h_mid = residual + _centered_rms_norm_eager(sublayer_out, w_post, float(eps_post))
    p = _centered_rms_norm_eager(h_mid, w_pre, float(eps_pre))
    return (h_mid, p, None, None) if return_x_source else (h_mid, p, None)


def fused_post_norm_add_pre_norm(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    emit_grad_amax: bool = False,
    nvfp4_weight: FrozenFP8Weight | None = None,
    min_nvfp4_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``h_mid = residual + centered_rms_norm(sublayer_out)`` and ``centered_rms_norm(h_mid)``."""
    return fused_post_norm_add_pre_norm_with_rstd(
        sublayer_out,
        residual,
        w_post,
        eps_post,
        w_pre,
        eps_pre,
        emit_grad_amax=emit_grad_amax,
        nvfp4_weight=nvfp4_weight,
        min_nvfp4_tokens=min_nvfp4_tokens,
    )[:2]


def fused_post_norm_add_pre_norm_with_fp8(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    emit_grad_amax: bool = False,
    nvfp4_weight: FrozenFP8Weight | None = None,
    return_x_source: bool = False,
    min_nvfp4_tokens: int = GLU_NVFP4_MIN_TOKENS,
) -> tuple:
    """Return the residual sum, pre-norm, saved ``rstd_pre``, and FP8 of the pre-norm output (plus ``x_source``)."""
    _validate_sandwich_norm(sublayer_out, residual, w_post, w_pre)
    if _can_run_triton(sublayer_out, residual, w_post, w_pre) and 0 < sublayer_out.shape[-1] <= _MAX_SINGLE_BLOCK:
        fp8_out = _empty_rowwise_fp8(sublayer_out)
        hat_out = _maybe_pre_hat_out(sublayer_out, residual, w_pre, return_x_source=return_x_source)
        fuse_nvfp4 = (
            nvfp4_weight
            if can_fuse_norm_nvfp4_bwd(sublayer_out, w_post, nvfp4_weight, w_pre, min_tokens=min_nvfp4_tokens)
            else None
        )
        args = (sublayer_out, residual, w_post, float(eps_post), w_pre, float(eps_pre))
        h, p, rstd = _FusedPostNormAddPreNorm.apply(*args, fp8_out, emit_grad_amax, fuse_nvfp4, hat_out)
        if return_x_source:
            return h, p, rstd, *fp8_out, _build_norm_x_source(h, w_pre, rstd, hat_out)
        return h, p, rstd, *fp8_out
    h, p, rstd = fused_post_norm_add_pre_norm_with_rstd(
        sublayer_out, residual, w_post, eps_post, w_pre, eps_pre, emit_grad_amax=emit_grad_amax
    )
    q, sc = quantize_rowwise_fp8(_as_2d(p.detach()))
    return (h, p, rstd, q, sc, _build_norm_x_source(h, w_pre, rstd, None)) if return_x_source else (h, p, rstd, q, sc)


@triton.jit(do_not_specialize=["S", "H_q", "H_k"])
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    rstd_ptr,
    S,
    H_q,
    H_k,
    D,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_oqb,
    stride_oqs,
    stride_okb,
    stride_oks,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    qk_scale_factor,
    HEAD_FIRST: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    b, s = bs // S, bs % S
    total_heads = H_q + H_k
    out_dtype = oq_ptr.dtype.element_ty

    if h < H_q:
        in_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        out_base = oq_ptr + (((b * H_q + h) * S + s) * D if HEAD_FIRST else (b * stride_oqb + s * stride_oqs + h * D))
        scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        in_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        ok_off = ((b * H_k + hk) * S + s) * D if HEAD_FIRST else (b * stride_okb + s * stride_oks + hk * D)
        out_base = ok_ptr + ok_off
        scale = tl.full([], 1.0, tl.float32)

    if HAS_ROPE:
        half = D // 2
        d0 = tl.arange(0, BLOCK_HALF)
        mask0 = d0 < half
        x0 = tl.load(in_base + d0, mask=mask0, other=0.0).to(tl.float32)
        x1 = tl.load(in_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / D + eps)
        tl.store(rstd_ptr + bs * total_heads + h, rstd)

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
        tl.store(rstd_ptr + bs * total_heads + h, rstd)
        tl.store(out_base + d, (x * rstd * scale).to(out_dtype), mask=mask)


@triton.jit(do_not_specialize=["S", "H_q", "H_k"])
def _qk_norm_rope_bwd_kernel(
    doq_ptr,
    dok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dq_ptr,
    dk_ptr,
    S,
    H_q,
    H_k,
    D,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_doqb,
    stride_doqh,
    stride_doqs,
    stride_dokb,
    stride_dokh,
    stride_doks,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    qk_scale_factor,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    b, s = bs // S, bs % S
    dx_dtype = dq_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + bs * (H_q + H_k) + h)

    if h < H_q:
        x_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        dy_base = doq_ptr + b * stride_doqb + h * stride_doqh + s * stride_doqs
        dx_base = dq_ptr + ((b * S + s) * H_q + h) * D
        scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        x_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        dy_base = dok_ptr + b * stride_dokb + hk * stride_dokh + s * stride_doks
        dx_base = dk_ptr + ((b * S + s) * H_k + hk) * D
        scale = tl.full([], 1.0, tl.float32)

    if HAS_ROPE:
        half = D // 2
        d0 = tl.arange(0, BLOCK_HALF)
        mask0 = d0 < half
        dy0 = tl.load(dy_base + d0, mask=mask0, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        cos_base = cos_ptr + b * stride_cos_b + s * stride_cos_s
        sin_base = sin_ptr + b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_base + d0, mask=mask0, other=0.0).to(tl.float32)
        s0 = tl.load(sin_base + d0, mask=mask0, other=0.0).to(tl.float32)
        c1 = tl.load(cos_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + half + d0, mask=mask0, other=0.0).to(tl.float32)

        m0, m1 = (dy0 * c0 + dy1 * s1) * scale, (dy1 * c1 - dy0 * s0) * scale
        xh0 = tl.load(x_base + d0, mask=mask0, other=0.0).to(tl.float32) * rstd
        xh1 = tl.load(x_base + half + d0, mask=mask0, other=0.0).to(tl.float32) * rstd
        dot = tl.sum(m0 * xh0 + m1 * xh1, axis=0) / D
        tl.store(dx_base + d0, (rstd * (m0 - xh0 * dot)).to(dx_dtype), mask=mask0)
        tl.store(dx_base + half + d0, (rstd * (m1 - xh1 * dot)).to(dx_dtype), mask=mask0)
    else:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        dy = tl.load(dy_base + d, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_base + d, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_base + d, _rms_dx(dy, x * rstd, scale, rstd, D).to(dx_dtype), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_groups",
        "S",
        "H_q",
        "H_k",
        "H_v",
        "g_dim",
        "total_dim",
        "stride_dqb",
        "stride_dqs",
        "stride_dkb",
        "stride_dks",
        "stride_dvb",
        "stride_dvs",
        "stride_dgb",
        "stride_dgs",
        "stride_cos_b",
        "stride_sin_b",
    ]
)
def _qkvg_split_norm_rope_bwd_kernel(
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dg_ptr,
    qkvg_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dqkvg_ptr,
    amax_u32_ptr,
    n_rows,
    num_groups,
    S,
    H_q,
    H_k,
    H_v,
    D,
    g_dim,
    total_dim,
    stride_dqb,
    stride_dqs,
    stride_dqh,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_dvb,
    stride_dvs,
    stride_dvh,
    stride_dgb,
    stride_dgs,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    qk_scale_factor,
    inv_qk_scale,
    HAS_ROPE: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid_r = tl.program_id(0)
    tile = tl.program_id(1).to(tl.int64)
    total_qk = H_q + H_k
    total_qkv = total_qk + H_v
    qkv_dim = total_qkv * D
    dx_dtype = dqkvg_ptr.dtype.element_ty
    local_amax = 0.0

    for row_i in range(pid_r, n_rows, num_groups):
        bs = tl.cast(row_i, tl.int64)
        b, s = bs // S, bs % S
        row_off = bs * total_dim
        if tile < total_qk:
            head_off = row_off + tile * D
            rstd = tl.load(rstd_ptr + bs * total_qk + tile)
            if tile < H_q:
                dy_base = dq_ptr + b * stride_dqb + s * stride_dqs + tile * stride_dqh
                scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
                inv_scale = tl.full([], 1.0, tl.float32) * inv_qk_scale
            else:
                dy_base = dk_ptr + b * stride_dkb + s * stride_dks + (tile - H_q) * stride_dkh
                scale = tl.full([], 1.0, tl.float32)
                inv_scale = tl.full([], 1.0, tl.float32)
            if HAS_ROPE:
                half = D // 2
                d0 = tl.arange(0, BLOCK_HALF)
                mask0 = d0 < half
                dy0 = tl.load(dy_base + d0, mask=mask0, other=0.0).to(tl.float32)
                dy1 = tl.load(dy_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
                y0 = tl.load(qkvg_ptr + head_off + d0, mask=mask0, other=0.0).to(tl.float32)
                y1 = tl.load(qkvg_ptr + head_off + half + d0, mask=mask0, other=0.0).to(tl.float32)
                cos_base = cos_ptr + b * stride_cos_b + s * stride_cos_s
                sin_base = sin_ptr + b * stride_sin_b + s * stride_sin_s
                c0 = tl.load(cos_base + d0, mask=mask0, other=0.0).to(tl.float32)
                s0 = tl.load(sin_base + d0, mask=mask0, other=0.0).to(tl.float32)
                c1 = tl.load(cos_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
                s1 = tl.load(sin_base + half + d0, mask=mask0, other=0.0).to(tl.float32)

                m0, m1 = (dy0 * c0 + dy1 * s1) * scale, (dy1 * c1 - dy0 * s0) * scale
                xh0, xh1 = (y0 * c0 + y1 * s1) * inv_scale, (y1 * c1 - y0 * s0) * inv_scale
                dot = tl.sum(m0 * xh0 + m1 * xh1, axis=0) / D
                dx0 = (rstd * (m0 - xh0 * dot)).to(dx_dtype)
                dx1 = (rstd * (m1 - xh1 * dot)).to(dx_dtype)
                tl.store(dqkvg_ptr + head_off + d0, dx0, mask=mask0)
                tl.store(dqkvg_ptr + head_off + half + d0, dx1, mask=mask0)
                if EMIT_AMAX:
                    a0 = tl.abs(tl.where(mask0, dx0.to(tl.float32), 0.0))
                    a1 = tl.abs(tl.where(mask0, dx1.to(tl.float32), 0.0))
                    pair_max = tl.maximum(a0, a1, propagate_nan=tl.PropagateNan.ALL)
                    h_amax = tl.reduce(pair_max, axis=0, combine_fn=max_nan_combine)
                    local_amax = tl.maximum(local_amax, h_amax, propagate_nan=tl.PropagateNan.ALL)
            else:
                d = tl.arange(0, BLOCK_D)
                mask = d < D
                dy = tl.load(dy_base + d, mask=mask, other=0.0).to(tl.float32)
                y = tl.load(qkvg_ptr + head_off + d, mask=mask, other=0.0).to(tl.float32)
                dx = _rms_dx(dy, y * inv_scale, scale, rstd, D).to(dx_dtype)
                tl.store(dqkvg_ptr + head_off + d, dx, mask=mask)
                if EMIT_AMAX:
                    h_abs = tl.abs(tl.where(mask, dx.to(tl.float32), 0.0))
                    h_amax = tl.reduce(h_abs, axis=0, combine_fn=max_nan_combine)
                    local_amax = tl.maximum(local_amax, h_amax, propagate_nan=tl.PropagateNan.ALL)
        elif tile < total_qkv:
            hv = tile - total_qk
            d = tl.arange(0, BLOCK_D)
            mask = d < D
            dv = tl.load(dv_ptr + b * stride_dvb + s * stride_dvs + hv * stride_dvh + d, mask=mask, other=0.0).to(
                dx_dtype
            )
            tl.store(dqkvg_ptr + row_off + tile * D + d, dv, mask=mask)
            if EMIT_AMAX:
                v_amax = tl.reduce(tl.abs(tl.where(mask, dv.to(tl.float32), 0.0)), axis=0, combine_fn=max_nan_combine)
                local_amax = tl.maximum(local_amax, v_amax, propagate_nan=tl.PropagateNan.ALL)
        else:
            g_cols = (tile - total_qkv) * BLOCK_D + tl.arange(0, BLOCK_D)
            g_mask = g_cols < g_dim
            dg = tl.load(dg_ptr + b * stride_dgb + s * stride_dgs + g_cols, mask=g_mask, other=0.0).to(dx_dtype)
            tl.store(dqkvg_ptr + row_off + qkv_dim + g_cols, dg, mask=g_mask)
            if EMIT_AMAX:
                g_abs = tl.abs(tl.where(g_mask, dg.to(tl.float32), 0.0))
                g_amax = tl.reduce(g_abs, axis=0, combine_fn=max_nan_combine)
                local_amax = tl.maximum(local_amax, g_amax, propagate_nan=tl.PropagateNan.ALL)

    if EMIT_AMAX:
        _store_grad_amax(amax_u32_ptr, local_amax)


def _rope_ptrs_and_strides(cos: torch.Tensor | None, sin: torch.Tensor | None, fallback: torch.Tensor):
    if cos is None or sin is None:
        return fallback, fallback, 0, 0, 0, 0
    c = cos if cos.stride(-1) == 1 else cos.contiguous()
    s = sin if sin.stride(-1) == 1 else sin.contiguous()
    return (
        c,
        s,
        (0 if c.shape[0] == 1 else c.stride(0)),
        c.stride(1),
        (0 if s.shape[0] == 1 else s.stride(0)),
        s.stride(1),
    )


def _rope_grad(
    doq_b: torch.Tensor,
    dok_b: torch.Tensor,
    uq: torch.Tensor,
    uk: torch.Tensor,
    target: torch.Tensor,
    *,
    rotate: bool,
) -> torch.Tensor:
    g = (doq_b * (_rotate_half(uq) if rotate else uq)).sum(dim=2) + (
        dok_b * (_rotate_half(uk) if rotate else uk)
    ).sum(dim=2)
    return (g.sum(dim=0, keepdim=True) if target.shape[0] == 1 else g).to(target.dtype)


def _validate_qk_norm_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> None:
    if q.ndim != 4 or k.ndim != 4 or (q.shape[0], q.shape[1], q.shape[3]) != (k.shape[0], k.shape[1], k.shape[3]):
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
            if (
                t.ndim != 3
                or t.shape[0] not in (1, q.shape[0])
                or t.shape[1:] != (q.shape[1], q.shape[3])
                or t.device != q.device
            ):
                raise ValueError(
                    f"qk_norm_rope: {label} ({tuple(t.shape)}, {t.device}) incompatible with q {tuple(q.shape)}"
                )


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos, sin, eps: float, qk_scale_factor: float, head_first: bool):
        B, S, H_q, D = q.shape
        H_k, has_rope = k.shape[2], cos is not None
        q = q if q.stride(-1) == 1 else q.contiguous()
        k = k if k.stride(-1) == 1 else k.contiguous()
        out_q = torch.empty((B, H_q, S, D) if head_first else (B, S, H_q, D), device=q.device, dtype=q.dtype)
        out_k = torch.empty((B, H_k, S, D) if head_first else (B, S, H_k, D), device=k.device, dtype=k.dtype)
        rstd = torch.empty((B * S, H_q + H_k), device=q.device, dtype=torch.float32)

        cos_c, sin_c, *rope_strides = _rope_ptrs_and_strides(cos, sin, q)
        if B * S > 0 and (H_q + H_k) > 0 and D > 0:
            block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
            ptrs = (q, k, cos_c, sin_c, out_q, out_k, rstd)
            in_s = (q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2))
            out_s = (out_q.stride(0), out_q.stride(1), out_k.stride(0), out_k.stride(1))
            _qk_norm_rope_fwd_kernel[(B * S, H_q + H_k)](
                *ptrs,
                S,
                H_q,
                H_k,
                D,
                *in_s,
                *out_s,
                *rope_strides,
                float(eps),
                float(qk_scale_factor),
                HEAD_FIRST=head_first,
                HAS_ROPE=has_rope,
                BLOCK_D=block_d,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
        ctx.save_for_backward(*((q, k, cos_c, sin_c, rstd) if has_rope else (q, k, rstd)))
        ctx.has_rope, ctx.head_first, ctx.qk_scale_factor = has_rope, head_first, float(qk_scale_factor)
        return out_q, out_k

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        has_rope, head_first = ctx.has_rope, ctx.head_first
        saved = ctx.saved_tensors
        q, k, cos, sin, rstd = saved if has_rope else (saved[0], saved[1], None, None, saved[2])
        need_dq, need_dk = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_dcos, need_dsin = has_rope and ctx.needs_input_grad[2], has_rope and ctx.needs_input_grad[3]
        if not (need_dq or need_dk or need_dcos or need_dsin):
            return None, None, None, None, None, None, None
        B, S, H_q, D = q.shape
        H_k = k.shape[2]
        if B * S == 0 or (H_q + H_k) == 0 or D == 0:
            return (
                torch.empty_like(q) if need_dq else None,
                torch.empty_like(k) if need_dk else None,
                torch.zeros_like(cos) if need_dcos else None,
                torch.zeros_like(sin) if need_dsin else None,
                None,
                None,
                None,
            )
        oq_sh = (B, H_q, S, D) if head_first else (B, S, H_q, D)
        ok_sh = (B, H_k, S, D) if head_first else (B, S, H_k, D)
        doq = (grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()) if grad_q is not None else q.new_zeros(oq_sh)
        dok = (grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()) if grad_k is not None else k.new_zeros(ok_sh)
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        if need_dq or need_dk:
            cos_c, sin_c, *rope_strides = _rope_ptrs_and_strides(cos, sin, q)
            block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
            ptrs = (doq, dok, q, k, cos_c, sin_c, rstd, dq, dk)
            qk_s = (S, H_q, H_k, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2))
            doq_s = (
                (doq.stride(0), doq.stride(1), doq.stride(2))
                if head_first
                else (doq.stride(0), doq.stride(2), doq.stride(1))
            )
            dok_s = (
                (dok.stride(0), dok.stride(1), dok.stride(2))
                if head_first
                else (dok.stride(0), dok.stride(2), dok.stride(1))
            )
            _qk_norm_rope_bwd_kernel[(B * S, H_q + H_k)](
                *ptrs,
                *qk_s,
                *doq_s,
                *dok_s,
                *rope_strides,
                ctx.qk_scale_factor,
                HAS_ROPE=has_rope,
                BLOCK_D=block_d,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
        dcos = dsin = None
        if need_dcos or need_dsin:
            rstd_4d = rstd.view(B, S, H_q + H_k, 1)
            uq = q.float() * rstd_4d[:, :, :H_q] * ctx.qk_scale_factor
            uk = k.float() * rstd_4d[:, :, H_q:]
            doq_b = (doq.transpose(1, 2) if head_first else doq).float()
            dok_b = (dok.transpose(1, 2) if head_first else dok).float()
            if need_dcos and cos is not None:
                dcos = _rope_grad(doq_b, dok_b, uq, uk, cos, rotate=False)
            if need_dsin and sin is not None:
                dsin = _rope_grad(doq_b, dok_b, uq, uk, sin, rotate=True)
        return (dq if need_dq else None), (dk if need_dk else None), dcos, dsin, None, None, None


def _contig_last_or_zeros(grad: torch.Tensor | None, ref: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if grad is None:
        return ref.new_zeros(shape)
    return grad if grad.stride(-1) == 1 else grad.contiguous()


class _QKVGSplitNormRopeInplace(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkvg: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale_factor: float,
        H_q: int,
        H_k: int,
        H_v: int,
        D: int,
        g_dim: int,
        emit_grad_amax: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, total_dim = qkvg.shape
        has_rope = cos is not None
        q_dim, qk_dim = H_q * D, (H_q + H_k) * D
        qkv_dim = qk_dim + H_v * D
        base = qkvg.detach()
        rstd = torch.empty((B * S, H_q + H_k), device=qkvg.device, dtype=torch.float32)
        cos_c, sin_c, *rope_strides = _rope_ptrs_and_strides(cos, sin, base)
        if B * S > 0:
            q_view = base[..., :q_dim].view(B, S, H_q, D)
            k_view = base[..., q_dim:qk_dim].view(B, S, H_k, D)
            block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
            in_s = (S * total_dim, total_dim, D, S * total_dim, total_dim, D)
            out_s = (S * total_dim, total_dim, S * total_dim, total_dim)
            _qk_norm_rope_fwd_kernel[(B * S, H_q + H_k)](
                q_view,
                k_view,
                cos_c,
                sin_c,
                q_view,
                k_view,
                rstd,
                S,
                H_q,
                H_k,
                D,
                *in_s,
                *out_s,
                *rope_strides,
                float(eps),
                float(qk_scale_factor),
                HEAD_FIRST=False,
                HAS_ROPE=has_rope,
                BLOCK_D=block_d,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
        st, dev, dt = base.untyped_storage(), base.device, base.dtype
        sb, ss = S * total_dim, total_dim
        out_q = torch.empty((), device=dev, dtype=dt).set_(st, 0, (B, S, H_q, D), (sb, ss, D, 1))
        out_k = torch.empty((), device=dev, dtype=dt).set_(st, q_dim, (B, S, H_k, D), (sb, ss, D, 1))
        out_v = torch.empty((), device=dev, dtype=dt).set_(st, qk_dim, (B, S, H_v, D), (sb, ss, D, 1))
        out_g = torch.empty((), device=dev, dtype=dt).set_(st, qkv_dim, (B, S, g_dim), (sb, ss, 1))
        ctx.save_for_backward(*((base, cos_c, sin_c, rstd) if has_rope else (base, rstd)))
        ctx.meta = (has_rope, H_q, H_k, H_v, D, g_dim, float(qk_scale_factor), bool(emit_grad_amax))
        return out_q, out_k, out_v, out_g

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
        grad_v: torch.Tensor | None,
        grad_g: torch.Tensor | None,
    ):
        if not ctx.needs_input_grad[0]:
            return (None,) * 11
        has_rope, H_q, H_k, H_v, D, g_dim, qk_scale, emit_amax = ctx.meta
        saved = ctx.saved_tensors
        qkvg, cos, sin, rstd = saved if has_rope else (saved[0], None, None, saved[1])
        B, S, total_dim = qkvg.shape
        n_rows = B * S
        dqkvg = torch.empty_like(qkvg)
        if n_rows == 0:
            _register_grad_amax(dqkvg, None, zero=emit_amax)
            return (dqkvg, *((None,) * 10))
        doq = _contig_last_or_zeros(grad_q, qkvg, (B, S, H_q, D))
        dok = _contig_last_or_zeros(grad_k, qkvg, (B, S, H_k, D))
        dov = _contig_last_or_zeros(grad_v, qkvg, (B, S, H_v, D))
        dog = _contig_last_or_zeros(grad_g, qkvg, (B, S, g_dim))
        amax_i32 = torch.zeros((), device=qkvg.device, dtype=torch.int32) if emit_amax else None
        cos_c, sin_c, *rope_strides = _rope_ptrs_and_strides(cos, sin, qkvg)
        block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
        num_groups = min(n_rows, _QKVG_BWD_GROUPS)
        total_tiles = H_q + H_k + H_v + triton.cdiv(g_dim, block_d)
        grad_strides = (
            doq.stride(0),
            doq.stride(1),
            doq.stride(2),
            dok.stride(0),
            dok.stride(1),
            dok.stride(2),
            dov.stride(0),
            dov.stride(1),
            dov.stride(2),
            dog.stride(0),
            dog.stride(1),
        )
        _qkvg_split_norm_rope_bwd_kernel[(num_groups, total_tiles)](
            doq,
            dok,
            dov,
            dog,
            qkvg,
            cos_c,
            sin_c,
            rstd,
            dqkvg,
            amax_i32,
            n_rows,
            num_groups,
            S,
            H_q,
            H_k,
            H_v,
            D,
            g_dim,
            total_dim,
            *grad_strides,
            *rope_strides,
            qk_scale,
            1.0 / qk_scale,
            HAS_ROPE=has_rope,
            EMIT_AMAX=emit_amax,
            BLOCK_D=block_d,
            BLOCK_HALF=block_half,
            num_warps=num_warps,
        )
        _register_grad_amax(dqkvg, amax_i32)
        return (dqkvg, *((None,) * 10))


def _qk_norm_rope_eager(q, k, cos, sin, eps: float, qk_scale_factor: float, *, head_first: bool = True):
    dtype, wdtype = q.dtype, _work_dtype(q.dtype)
    qf, kf = q.to(wdtype), k.to(wdtype)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * qk_scale_factor
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf = cos.to(wdtype).unsqueeze(2), sin.to(wdtype).unsqueeze(2)
        uq, uk = uq * cf + _rotate_half(uq) * sf, uk * cf + _rotate_half(uk) * sf
    if head_first:
        uq, uk = uq.transpose(1, 2), uk.transpose(1, 2)
    return uq.to(dtype).contiguous(), uk.to(dtype).contiguous()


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
    """Fused weightless RMSNorm on ``q`` and ``k``, ``q`` scaling, optional RoPE, and BHSD/BSHD output layout."""
    _validate_qk_norm_rope(q, k, cos, sin)
    tensors = (q, k, cos, sin) if cos is not None and sin is not None else (q, k)
    if _can_run_triton(*tensors) and q.shape[3] <= 2048:
        return _QKNormRope.apply(q, k, cos, sin, float(eps), float(qk_scale_factor), bool(head_first))
    return _qk_norm_rope_eager(q, k, cos, sin, float(eps), float(qk_scale_factor), head_first=bool(head_first))


def can_fuse_qkvg_norm_rope_inplace(
    qkvg: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    head_dim: int,
    qk_scale_factor: float,
) -> bool:
    """Whether contiguous packed ``[B, S, Q+K+V+G]`` can execute in-place BSHD QK-norm + RoPE."""
    if (
        qkvg.ndim != 3
        or not qkvg.is_contiguous()
        or qkvg.dtype not in _FP8_DTYPES
        or not _can_run_triton(qkvg)
        or not (0 < head_dim <= 2048)
        or qk_scale_factor <= 0.0
    ):
        return False
    if cos is None and sin is None:
        return True
    if cos is None or sin is None or head_dim % 2 != 0:
        return False
    return (
        _can_run_triton(cos, sin)
        and not cos.requires_grad
        and not sin.requires_grad
        and all(
            t.ndim == 3 and t.shape[0] in (1, qkvg.shape[0]) and t.shape[1:] == (qkvg.shape[1], head_dim)
            for t in (cos, sin)
        )
    )


def qkvg_split_norm_rope_inplace(
    qkvg: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale_factor: float,
    *,
    qkvg_dims: tuple[int, int, int, int],
    head_dim: int,
    emit_grad_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize and RoPE ``q`` and ``k`` in-place inside packed ``qkvg`` and return ``(q, k, v, gate)`` non-views."""
    q_dim, k_dim, v_dim, g_dim = qkvg_dims
    if (
        head_dim <= 0
        or q_dim <= 0
        or k_dim <= 0
        or v_dim <= 0
        or g_dim <= 0
        or q_dim % head_dim != 0
        or k_dim % head_dim != 0
        or v_dim % head_dim != 0
        or qkvg.ndim != 3
        or qkvg.shape[-1] != q_dim + k_dim + v_dim + g_dim
    ):
        raise ValueError(f"qkvg shape {tuple(qkvg.shape)} incompatible with dims {qkvg_dims} and head_dim={head_dim}")
    if not can_fuse_qkvg_norm_rope_inplace(qkvg, cos, sin, head_dim=head_dim, qk_scale_factor=qk_scale_factor):
        raise ValueError("qkvg_split_norm_rope_inplace requires contiguous CUDA BF16/FP16 3D qkvg and non-grad RoPE")
    needs_clone = (qkvg.is_leaf and qkvg.requires_grad) or qkvg._base is not None or qkvg.storage_offset() != 0
    target = qkvg.clone() if needs_clone else qkvg
    return _QKVGSplitNormRopeInplace.apply(
        target,
        cos,
        sin,
        float(eps),
        float(qk_scale_factor),
        q_dim // head_dim,
        k_dim // head_dim,
        v_dim // head_dim,
        int(head_dim),
        int(g_dim),
        bool(emit_grad_amax),
    )


@triton.jit(do_not_specialize=["col_tiles"])
def _sigmoid_mul_fwd_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_cols,
    col_tiles,
    stride_a,
    stride_g,
    BLOCK: tl.constexpr,
    fp8_ptr=None,
    scale_ptr=None,
    EMIT_FP8: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    row, cols = pid // col_tiles, (pid % col_tiles) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    rounded = (a * tl.sigmoid(g)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * n_cols + cols, rounded, mask=mask)
    if EMIT_FP8:
        quantized, scale = quantize_fp8_row_values(tl.where(mask, rounded.to(tl.float32), 0.0))
        tl.store(fp8_ptr + row * n_cols + cols, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)


@triton.jit(do_not_specialize=["col_tiles"])
def _sigmoid_mul_bwd_kernel(
    dout_ptr,
    a_ptr,
    g_ptr,
    da_ptr,
    dg_ptr,
    n_cols,
    col_tiles,
    stride_dout,
    stride_a,
    stride_g,
    BLOCK: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
):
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
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate: torch.Tensor,
        fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        shape, a_2d, g_2d = attn_output.shape, _as_2d(attn_output), _as_2d(gate)
        n_rows, n_cols = a_2d.shape
        out_2d = torch.empty((n_rows, n_cols), device=a_2d.device, dtype=a_2d.dtype)
        if n_rows > 0 and n_cols > 0:
            block, num_warps = _norm_launch_config(n_cols) if fp8_out is not None else (_SIGMOID_BLOCK, 4)
            col_tiles = triton.cdiv(n_cols, block)
            args = (a_2d, g_2d, out_2d, n_cols, col_tiles, a_2d.stride(0), g_2d.stride(0))
            fp8_p, sc_p = fp8_out if fp8_out is not None else (None, None)
            _sigmoid_mul_fwd_kernel[(n_rows * col_tiles,)](
                *args, BLOCK=block, fp8_ptr=fp8_p, scale_ptr=sc_p, EMIT_FP8=fp8_out is not None, num_warps=num_warps
            )
        ctx.save_for_backward(a_2d, g_2d)
        ctx.shape = shape
        return out_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, g_2d = ctx.saved_tensors
        need_da, need_dg = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_da and not need_dg:
            return (None,) * len(ctx.needs_input_grad)
        n_rows, n_cols = a_2d.shape
        da_2d = torch.empty((n_rows, n_cols), device=a_2d.device, dtype=a_2d.dtype) if need_da else None
        dg_2d = torch.empty((n_rows, n_cols), device=g_2d.device, dtype=g_2d.dtype) if need_dg else None
        if n_rows > 0 and n_cols > 0:
            dout_2d = _as_2d(grad_out)
            col_tiles = triton.cdiv(n_cols, _SIGMOID_BLOCK)
            ptrs = (dout_2d, a_2d, g_2d, da_2d if da_2d is not None else a_2d, dg_2d if dg_2d is not None else g_2d)
            dims = (n_cols, col_tiles, dout_2d.stride(0), a_2d.stride(0), g_2d.stride(0))
            _sigmoid_mul_bwd_kernel[(n_rows * col_tiles,)](
                *ptrs, *dims, BLOCK=_SIGMOID_BLOCK, COMPUTE_DA=need_da, COMPUTE_DG=need_dg, num_warps=4
            )
        return (
            da_2d.view(ctx.shape) if da_2d is not None else None,
            dg_2d.view(ctx.shape) if dg_2d is not None else None,
            None,
        )[: len(ctx.needs_input_grad)]


def sigmoid_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Single-pass ``(attn_output.float() * sigmoid(gate.float())).to(attn_output.dtype)``."""
    _require_matching(attn_output, gate, "attn_output", "gate")
    if _can_run_triton(attn_output, gate):
        return _SigmoidMul.apply(attn_output, gate)
    wdtype = _work_dtype(attn_output.dtype)
    return (attn_output.to(wdtype) * torch.sigmoid(gate.to(wdtype))).to(attn_output.dtype)


def sigmoid_mul_with_fp8(
    attn_output: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sigmoid gating and forward-only FP8 quantized from the rounded output."""
    _require_matching(attn_output, gate, "attn_output", "gate")
    if _can_run_triton(attn_output, gate) and 0 < attn_output.shape[-1] <= _MAX_SINGLE_BLOCK:
        fp8_out = _empty_rowwise_fp8(attn_output)
        y = _SigmoidMul.apply(attn_output, gate, fp8_out)
        return y, *fp8_out
    y = sigmoid_mul(attn_output, gate)
    return y, *quantize_rowwise_fp8(_as_2d(y.detach()))


@triton.jit
def _packed_silu_mul_fp8_fwd_kernel(
    gu_ptr,
    out_ptr,
    fp8_ptr,
    scale_ptr,
    n_cols: tl.constexpr,
    stride_gu,
    BLOCK_N: tl.constexpr,
    gu_fp8_ptr=None,
    gu_scale_ptr=None,
    SAVE_FP8_GU: tl.constexpr = False,
    LOOPED: tl.constexpr = False,
):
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
        rounded = (activated * up).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * n_cols + cols, rounded, mask=mask)
        quantized, scale = quantize_fp8_row_values(tl.where(mask, rounded.to(tl.float32), 0.0))
        tl.store(fp8_ptr + row * n_cols + cols, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        base_gu = gu_ptr + row * stride_gu
        base_out = out_ptr + row * n_cols
        amax_g = 0.0
        amax_u = 0.0
        amax_y = 0.0
        for off in range(0, n_cols, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(base_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            y_r = (g * tl.sigmoid(g) * u).to(out_ptr.dtype.element_ty)
            tl.store(base_out + cols, y_r, mask=mask)
            ag = tl.reduce(tl.abs(tl.where(mask, g, 0.0)), axis=0, combine_fn=max_nan_combine)
            au = tl.reduce(tl.abs(tl.where(mask, u, 0.0)), axis=0, combine_fn=max_nan_combine)
            ay = tl.reduce(tl.abs(tl.where(mask, y_r.to(tl.float32), 0.0)), axis=0, combine_fn=max_nan_combine)
            amax_g = tl.maximum(amax_g, ag, propagate_nan=tl.PropagateNan.ALL)
            amax_u = tl.maximum(amax_u, au, propagate_nan=tl.PropagateNan.ALL)
            amax_y = tl.maximum(amax_y, ay, propagate_nan=tl.PropagateNan.ALL)
        sg = tl.maximum(
            amax_g * (1.0 / _FP8_E4M3_MAX_CONST), _FP8_SCALE_EPS_CONST, propagate_nan=tl.PropagateNan.ALL
        )
        su = tl.maximum(
            amax_u * (1.0 / _FP8_E4M3_MAX_CONST), _FP8_SCALE_EPS_CONST, propagate_nan=tl.PropagateNan.ALL
        )
        sy = tl.maximum(
            amax_y * (1.0 / _FP8_E4M3_MAX_CONST), _FP8_SCALE_EPS_CONST, propagate_nan=tl.PropagateNan.ALL
        )
        tl.store(gu_scale_ptr + row * 2, sg)
        tl.store(gu_scale_ptr + row * 2 + 1, su)
        tl.store(scale_ptr + row, sy)
        inv_g, inv_u, inv_y = 1.0 / sg, 1.0 / su, 1.0 / sy
        base_guf = gu_fp8_ptr + row * (2 * n_cols)
        base_fp8 = fp8_ptr + row * n_cols
        for off in range(0, n_cols, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(base_gu + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(base_out + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(base_guf + cols, to_fp8_nan_preserving(g * inv_g), mask=mask)
            tl.store(base_guf + n_cols + cols, to_fp8_nan_preserving(u * inv_u), mask=mask)
            tl.store(base_fp8 + cols, to_fp8_nan_preserving(y * inv_y), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _packed_silu_mul_bwd_kernel(
    gu_ptr,
    dout_ptr,
    dgu_ptr,
    n_rows,
    n_cols,
    stride_gu,
    stride_dout,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    gu_scale_ptr=None,
    FP8_GU: tl.constexpr = False,
):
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
        activated = gate * sigmoid
        dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        dup = dout * activated
        tl.store(dgu_ptr + row * (2 * n_cols) + cols, dgate, mask=mask)
        tl.store(dgu_ptr + row * (2 * n_cols) + n_cols + cols, dup, mask=mask)


class _PackedSiluMul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        fp8_out: tuple[torch.Tensor, torch.Tensor] | None,
        gu_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        nvfp4_weight: FrozenFP8Weight | None = None,
    ) -> torch.Tensor:
        gu_2d = _as_2d(gate_up)
        n_rows, packed_width = gu_2d.shape
        width = packed_width // 2
        if fp8_out is None:
            y_out = GluCombine.silu().packed(gate_up.detach())
        else:
            y = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
            if n_rows:
                full_block = max(triton.next_power_of_2(width), 64)
                looped = gu_out is not None and full_block > _LOOPED_FP8_GLU_BLOCK
                block = _LOOPED_FP8_GLU_BLOCK if looped else full_block
                gu_p, gu_sc = gu_out if gu_out is not None else (None, None)
                _packed_silu_mul_fp8_fwd_kernel[(n_rows,)](
                    gu_2d,
                    y,
                    *fp8_out,
                    width,
                    gu_2d.stride(0),
                    BLOCK_N=block,
                    gu_fp8_ptr=gu_p,
                    gu_scale_ptr=gu_sc,
                    SAVE_FP8_GU=gu_out is not None,
                    LOOPED=looped,
                    num_warps=16 if (looped or block > 8192) else 8,
                )
            y_out = y.view(*gate_up.shape[:-1], width)
        ctx.save_for_backward(*(gu_out if gu_out is not None else (gu_2d,)))
        ctx.shape = gate_up.shape
        ctx.gu_dtype = gate_up.dtype
        ctx.nvfp4_weight = nvfp4_weight
        return y_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * len(ctx.needs_input_grad)
        gu_2d, *scales = ctx.saved_tensors
        gu_scale = scales[0] if scales else None
        n_rows, packed_width = gu_2d.shape
        width = packed_width // 2
        if n_rows == 0:
            empty = torch.empty((0, packed_width), device=gu_2d.device, dtype=ctx.gu_dtype).view(ctx.shape)
            return (empty, None, None, None)[: len(ctx.needs_input_grad)]
        grad_2d = _as_2d(grad_out)
        fp8_weight: FrozenFP8Weight | None = ctx.nvfp4_weight
        if fp8_weight is not None and fp8_weight_uses_nvfp4_bwd(fp8_weight):
            dgu, prequant_nvfp4, amax = packed_silu_mul_bwd_nvfp4(
                gu_2d, grad_2d, fp8_weight, gu_scale=gu_scale, out_dtype=ctx.gu_dtype
            )
            dgu_view = dgu.view(ctx.shape)
            if prequant_nvfp4 is not None:
                register_precomputed_grad_nvfp4(dgu_view, *prequant_nvfp4)
            elif amax is not None:
                register_precomputed_grad_amax(dgu_view, amax)
            return (dgu_view, None, None, None)[: len(ctx.needs_input_grad)]
        dgu = torch.empty(gu_2d.shape, device=gu_2d.device, dtype=ctx.gu_dtype)
        block, rows = (1024, 4) if width <= 1024 else (512, 8)
        _packed_silu_mul_bwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, block))](
            gu_2d,
            grad_2d,
            dgu,
            n_rows,
            width,
            gu_2d.stride(0),
            grad_2d.stride(0),
            BLOCK_N=block,
            ROWS=rows,
            gu_scale_ptr=gu_scale,
            FP8_GU=gu_scale is not None,
        )
        return (dgu.view(ctx.shape), None, None, None)[: len(ctx.needs_input_grad)]


def supports_fp8_saved_gate_up(gate_up: torch.Tensor) -> bool:
    """Whether packed ``[gate | up]`` can use the CUDA BF16/FP16 FP8 save kernel."""
    return (
        gate_up.ndim > 0
        and gate_up.shape[-1] % 2 == 0
        and 0 < gate_up.shape[-1] // 2 <= _MAX_FP8_GLU_BLOCK
        and gate_up.dtype in _FP8_DTYPES
        and _can_run_triton(gate_up)
    )


def packed_silu_mul_fused(
    gate_up: torch.Tensor,
    *,
    emit_fp8: bool = True,
    save_fp8_gu: bool = False,
    nvfp4_weight: FrozenFP8Weight | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Fused packed ``[gate | up]`` SiLU multiply with optional forward FP8, FP8-saved gate/up, and NVFP4 backward."""
    if gate_up.ndim < 1 or gate_up.shape[-1] % 2:
        raise ValueError("packed_silu_mul_fused requires an even last dimension containing [gate | up]")
    if save_fp8_gu and (not emit_fp8 or not supports_fp8_saved_gate_up(gate_up)):
        raise ValueError(
            "packed_silu_mul_fused with save_fp8_gu requires CUDA BF16/FP16 with gate/up width in [1, 32768]"
        )
    width = gate_up.shape[-1] // 2
    fuse_nvfp4 = nvfp4_weight if can_fuse_glu_nvfp4_bwd(gate_up, nvfp4_weight) else None
    can_triton_fp8 = emit_fp8 and _can_run_triton(gate_up) and 0 < width <= _MAX_FP8_GLU_BLOCK
    if not can_triton_fp8 and fuse_nvfp4 is None:
        y = GluCombine.silu().packed(gate_up)
        return y, (quantize_rowwise_fp8(_as_2d(y.detach())) if emit_fp8 else None), None
    fp8_out = _empty_rowwise_fp8(gate_up, width) if can_triton_fp8 else None
    gu_out = (
        (
            torch.empty((fp8_out[0].shape[0], 2 * width), device=gate_up.device, dtype=torch.float8_e4m3fn),
            torch.empty((fp8_out[0].shape[0], 2), device=gate_up.device, dtype=torch.float32),
        )
        if save_fp8_gu and fp8_out is not None
        else None
    )
    y = _PackedSiluMul.apply(gate_up, fp8_out, gu_out, fuse_nvfp4)
    if emit_fp8 and fp8_out is None:
        fp8_out = quantize_rowwise_fp8(_as_2d(y.detach()))
    return y, fp8_out, gu_out


def packed_silu_mul_with_fp8(
    gate_up: torch.Tensor, *, nvfp4_weight: FrozenFP8Weight | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return SiLU of packed ``[gate | up]`` and FP8 of its rounded output."""
    y, fp8_out, _ = packed_silu_mul_fused(gate_up, emit_fp8=True, save_fp8_gu=False, nvfp4_weight=nvfp4_weight)
    if fp8_out is None:
        raise RuntimeError("packed_silu_mul_fused(emit_fp8=True) returned no FP8 output.")
    return y, *fp8_out


def packed_silu_mul_with_fp8_saved(
    gate_up: torch.Tensor, *, nvfp4_weight: FrozenFP8Weight | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return SiLU/FP8 outputs and packed E4M3 gate/up with FP32 scales ``[M, 2]`` saved for backward."""
    y, fp8_out, gu_out = packed_silu_mul_fused(gate_up, emit_fp8=True, save_fp8_gu=True, nvfp4_weight=nvfp4_weight)
    if fp8_out is None or gu_out is None:
        raise RuntimeError("packed_silu_mul_fused(emit_fp8=True, save_fp8_gu=True) returned incomplete FP8 outputs.")
    return y, *fp8_out, *gu_out


def _model_cuda_dtypes(model: nn.Module) -> tuple[torch.device | None, torch.dtype | None, torch.dtype | None]:
    device = hidden_dtype = norm_dtype = None
    for name, param in model.named_parameters():
        if not param.is_cuda or param.dtype not in SUPPORTED_DTYPES:
            continue
        if device is None:
            device, hidden_dtype = param.device, param.dtype
        if "norm" in name and norm_dtype is None:
            norm_dtype = param.dtype
        if hidden_dtype is not None and norm_dtype is not None:
            break
    return device, hidden_dtype, norm_dtype or hidden_dtype


def _device_supports_bf16(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def _warm_zeros(
    shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, *, requires_grad: bool = True
) -> torch.Tensor:
    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=requires_grad)


def warm_muse_glimmer_kernels(model: nn.Module, *, text_cfg=None) -> None:
    """Pre-compile every Muse Glimmer Triton kernel for ``model``'s CUDA device, dtype and geometry."""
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
    hidden_size, head_dim, num_q_heads, num_kv_heads, intermediate_size = (
        int(getattr(tc, a, 0) or 0)
        for a in ("hidden_size", "head_dim", "num_attention_heads", "num_key_value_heads", "intermediate_size")
    )
    rms_eps = float(getattr(tc, "rms_norm_eps", 1e-5))
    post_eps = float(getattr(tc, "post_norm_eps", 1e-8))
    qk_scale = float(getattr(tc, "qk_scale_factor", 1.0))
    warm_fp8 = frozen_fp8_base_enabled()

    for dt in warmup_dtypes:
        if 0 < hidden_size <= _MAX_SINGLE_BLOCK:
            for w_grad in (False, True):
                x = _warm_zeros((2, hidden_size), device, dt)
                res = _warm_zeros((2, hidden_size), device, dt)
                res_fr = _warm_zeros((2, hidden_size), device, dt, requires_grad=False)
                w_post = _warm_zeros((hidden_size,), device, norm_dtype, requires_grad=w_grad)
                w_pre = _warm_zeros((hidden_size,), device, norm_dtype, requires_grad=w_grad)
                y = centered_rms_norm(x, w_post, rms_eps)
                torch.autograd.grad(y, (x, w_post) if w_grad else (x,), torch.ones_like(y))
                if warm_fp8 and dt in _FP8_DTYPES:
                    y, _, _, _ = centered_rms_norm_with_fp8(x, w_post, rms_eps)
                    torch.autograd.grad(y, (x, w_post) if w_grad else (x,), torch.ones_like(y))
                for emit_amax in (False, True) if device.type == "cuda" else (False,):
                    h = fused_post_norm_add(x, res, w_post, post_eps, emit_grad_amax=emit_amax)
                    grads = torch.autograd.grad(h, (x, res, w_post) if w_grad else (x, res), torch.ones_like(h))
                    pop_precomputed_grad_amax(grads[0])
                    for r_in, r_grad in ((res, True), (res_fr, False)):
                        h_mid, pre = fused_post_norm_add_pre_norm(
                            x, r_in, w_post, post_eps, w_pre, rms_eps, emit_grad_amax=emit_amax
                        )
                        targets = (x, *((r_in,) if r_grad else ()), *((w_post, w_pre) if w_grad else ()))
                        cot_pair = (torch.ones_like(h_mid), torch.ones_like(pre))
                        grads = torch.autograd.grad((h_mid, pre), targets, cot_pair)
                        pop_precomputed_grad_amax(grads[0])
                        if warm_fp8 and not emit_amax and dt in _FP8_DTYPES:
                            h_mid, pre, _, _, _ = fused_post_norm_add_pre_norm_with_fp8(
                                x, r_in, w_post, post_eps, w_pre, rms_eps
                            )
                            torch.autograd.grad((h_mid, pre), targets, cot_pair)
            if (
                warm_fp8
                and frozen_fp8_bwd_nvfp4_enabled()
                and dt in _FP8_DTYPES
                and hidden_size % 16 == 0
                and supports_frozen_nvfp4_device(device)
            ):
                x_nv = _warm_zeros((2, hidden_size), device, dt)
                r_nv = _warm_zeros((2, hidden_size), device, dt)
                r_nv_fr = _warm_zeros((2, hidden_size), device, dt, requires_grad=False)
                wp_fr = _warm_zeros((hidden_size,), device, norm_dtype, requires_grad=False)
                wpr_fr = _warm_zeros((hidden_size,), device, norm_dtype, requires_grad=False)
                dummy_post = FrozenFP8Weight.from_tensor(torch.zeros((hidden_size, 128), device=device, dtype=dt))
                for _ in range(2):
                    h_nv = fused_post_norm_add(
                        x_nv, r_nv, wp_fr, post_eps, emit_grad_amax=True, nvfp4_weight=dummy_post, min_nvfp4_tokens=1
                    )
                    dx_nv = torch.autograd.grad(h_nv, (x_nv, r_nv), torch.ones_like(h_nv))[0]
                    pop_precomputed_grad_amax(dx_nv)
                    pop_precomputed_grad_nvfp4(dx_nv)
                for r_in, r_grad in ((r_nv, True), (r_nv_fr, False)):
                    dummy_sw = FrozenFP8Weight.from_tensor(torch.zeros((hidden_size, 128), device=device, dtype=dt))
                    for _ in range(2):
                        hm_nv, pr_nv = fused_post_norm_add_pre_norm(
                            x_nv,
                            r_in,
                            wp_fr,
                            post_eps,
                            wpr_fr,
                            rms_eps,
                            emit_grad_amax=True,
                            nvfp4_weight=dummy_sw,
                            min_nvfp4_tokens=1,
                        )
                        cots = (torch.ones_like(hm_nv), torch.ones_like(pr_nv))
                        ds_nv = torch.autograd.grad((hm_nv, pr_nv), (x_nv, r_in) if r_grad else (x_nv,), cots)[0]
                        pop_precomputed_grad_amax(ds_nv)
                        pop_precomputed_grad_nvfp4(ds_nv)

        if head_dim > 0 and num_q_heads > 0 and num_kv_heads > 0:
            q = _warm_zeros((1, 2, num_q_heads, head_dim), device, dt)
            k = _warm_zeros((1, 2, num_kv_heads, head_dim), device, dt)
            cos = torch.ones((1, 2, head_dim), device=device, dtype=dt)
            sin = _warm_zeros((1, 2, head_dim), device, dt, requires_grad=False)
            for head_first in (True, False):
                for c, s in ((cos, sin), (None, None)):
                    oq, ok = qk_norm_rope(q, k, c, s, rms_eps, qk_scale, head_first=head_first)
                    torch.autograd.grad((oq, ok), (q, k), (torch.ones_like(oq), torch.ones_like(ok)))
            q_dim, k_dim = num_q_heads * head_dim, num_kv_heads * head_dim
            qkvg_dims = (q_dim, k_dim, k_dim, q_dim)
            qkvg = _warm_zeros((1, 2, sum(qkvg_dims)), device, dt)
            if can_fuse_qkvg_norm_rope_inplace(qkvg, cos, sin, head_dim=head_dim, qk_scale_factor=qk_scale):
                for c, s in ((cos, sin), (None, None)):
                    for emit_amax in (False, True):
                        oq, ok, ov, og = qkvg_split_norm_rope_inplace(
                            qkvg,
                            c,
                            s,
                            rms_eps,
                            qk_scale,
                            qkvg_dims=qkvg_dims,
                            head_dim=head_dim,
                            emit_grad_amax=emit_amax,
                        )
                        cots = (torch.ones_like(oq), torch.ones_like(ok), torch.ones_like(ov), torch.ones_like(og))
                        dqkvg = torch.autograd.grad((oq, ok, ov, og), qkvg, cots)[0]
                        pop_precomputed_grad_amax(dqkvg)
            a = _warm_zeros((1, 2, num_q_heads * head_dim), device, dt)
            for g_grad in (True, False):
                g = _warm_zeros((1, 2, num_q_heads * head_dim), device, dt, requires_grad=g_grad)
                gated = sigmoid_mul(a, g)
                torch.autograd.grad(gated, (a, g) if g_grad else (a,), torch.ones_like(gated))
                if warm_fp8 and dt in _FP8_DTYPES:
                    gated, _, _ = sigmoid_mul_with_fp8(a, g)
                    torch.autograd.grad(gated, (a, g) if g_grad else (a,), torch.ones_like(gated))

        if intermediate_size > 0:
            gate = _warm_zeros((2, intermediate_size), device, dt)
            up = _warm_zeros((2, intermediate_size), device, dt)
            gate_up = _warm_zeros((2, 2 * intermediate_size), device, dt)
            out = GluCombine.silu()(gate, up)
            torch.autograd.grad(out, (gate, up), torch.ones_like(out))
            packed_out = GluCombine.silu().packed(gate_up)
            torch.autograd.grad(packed_out, (gate_up,), torch.ones_like(packed_out))
            if warm_fp8 and dt in _FP8_DTYPES:
                packed_out, _, _ = packed_silu_mul_with_fp8(gate_up)
                torch.autograd.grad(packed_out, (gate_up,), torch.ones_like(packed_out))
                if supports_fp8_saved_gate_up(gate_up):
                    packed_out, _, _, _, _ = packed_silu_mul_with_fp8_saved(gate_up)
                    torch.autograd.grad(packed_out, (gate_up,), torch.ones_like(packed_out))
