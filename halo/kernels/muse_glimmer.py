"""Fused Triton kernels for Muse Glimmer's decoder layers: centered RMSNorm, post-norm residual add, sandwich
post-norm + add + pre-norm, fused QK-norm + RoPE with head-first store, and attention sigmoid gating. Every kernel
uses 64-bit offsets with no atomics and falls back to eager PyTorch off CUDA or in fp64."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import (
    muse_glimmer_fused_attn_enabled,
    muse_glimmer_fused_mlp_enabled,
    muse_glimmer_fused_norms_enabled,
)
from halo.kernels.fused_glu import GluCombine

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Single-pass register-resident column ceiling; Muse Glimmer's hidden_size=6656 rounds to 8192.
_MAX_SINGLE_BLOCK = 8192
_LOOP_BLOCK = 2048
# Deterministic partial-reduction groups for trainable norm weight gradients (no fp32 atomics).
_DW_GROUPS = 256
# Chunk size for weight-grad reduction when hidden_size exceeds _MAX_SINGLE_BLOCK.
_WEIGHT_GRAD_ROWS = 4096
_SIGMOID_BLOCK = 1024


def _triton_jit(*args, **kwargs):
    if _HAS_TRITON:
        return triton.jit(*args, **kwargs)
    if args and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _can_run_triton(*tensors: torch.Tensor) -> bool:
    return _HAS_TRITON and all(
        t.is_cuda and type(t.data) is torch.Tensor and t.dtype in _SUPPORTED_DTYPES for t in tensors
    )


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim == 0:
        return tensor.reshape(1, 1)
    if tensor.stride(-1) == 1:
        # Zero-copy 2D view when outer dimensions are compact (e.g. a slice of a packed projection).
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            pass
    return tensor.contiguous().reshape(-1, tensor.shape[-1])


def _require_norm_shapes(x: torch.Tensor, weight: torch.Tensor, name: str) -> None:
    if x.ndim < 1:
        raise ValueError(f"{name}: input must have at least 1 dimension, got shape {tuple(x.shape)}")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(
            f"{name}: weight shape {tuple(weight.shape)} does not match input last dim {x.shape[-1]}"
        )
    if weight.device != x.device:
        raise ValueError(f"{name}: weight on {weight.device} does not match input on {x.device}")


def _require_matching(a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{name_a} shape {tuple(a.shape)} does not match {name_b} shape {tuple(b.shape)}")
    if a.device != b.device:
        raise ValueError(f"{name_a} on {a.device} does not match {name_b} on {b.device}")


def _norm_launch_config(n_cols: int) -> tuple[int, bool, int]:
    if n_cols <= _MAX_SINGLE_BLOCK:
        block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        return block, True, num_warps
    return _LOOP_BLOCK, False, 8


def _qk_launch_config(head_dim: int, has_rope: bool) -> tuple[int, int, int]:
    if has_rope:
        block_half = max(triton.next_power_of_2(max(head_dim // 2, 1)), 16)
        block_d = block_half * 2
    else:
        block_d = max(triton.next_power_of_2(max(head_dim, 1)), 16)
        block_half = max(block_d // 2, 16)
    num_warps = 2 if block_d <= 128 else (4 if block_d <= 512 else 8)
    return block_d, block_half, num_warps


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _chunked_weight_grad(
    grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight_dtype: torch.dtype
) -> torch.Tensor:
    """Chunked fp32 weight gradient for widths above ``_MAX_SINGLE_BLOCK``."""
    n_rows, n_cols = x.shape
    dw = torch.zeros(n_cols, device=x.device, dtype=torch.float32)
    for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
        stop = start + _WEIGHT_GRAD_ROWS
        x_hat = x[start:stop].float() * rstd[start:stop].unsqueeze(-1)
        dw += (grad[start:stop].float() * x_hat).sum(dim=0)
    return dw.to(weight_dtype)


# --------------------------------------------------------------------------------------------------------------------
# M3a: Centered RMSNorm
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit(do_not_specialize=["n_cols", "stride_x", "stride_y"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_cols,
    stride_x,
    stride_y,
    eps,
    BLOCK_N: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    out_dtype = y_ptr.dtype.element_ty

    if SINGLE_BLOCK:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * (1.0 + w)
        tl.store(y_row + cols, y.to(out_dtype), mask=mask)
    else:
        sq_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            sq_acc += x * x
        rstd = tl.rsqrt(tl.sum(sq_acc, axis=0) / n_cols + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (x * rstd) * (1.0 + w)
            tl.store(y_row + cols, y.to(out_dtype), mask=mask)


@_triton_jit(do_not_specialize=["n_cols", "stride_dy", "stride_x", "stride_dx"])
def _centered_rms_norm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_cols,
    stride_dy,
    stride_x,
    stride_dx,
    BLOCK_N: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dy_row = dy_ptr + row * stride_dy
    x_row = x_ptr + row * stride_x
    dx_row = dx_ptr + row * stride_dx
    dx_dtype = dx_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + row)

    if SINGLE_BLOCK:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        m = dy * (1.0 + w)
        x_hat = x * rstd
        c = tl.sum(m * x_hat, axis=0) / n_cols
        dx = rstd * (m - x_hat * c)
        tl.store(dx_row + cols, dx.to(dx_dtype), mask=mask)
    else:
        dot_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dot_acc += dy * (1.0 + w) * (x * rstd)
        c = tl.sum(dot_acc, axis=0) / n_cols
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            m = dy * (1.0 + w)
            x_hat = x * rstd
            dx = rstd * (m - x_hat * c)
            tl.store(dx_row + cols, dx.to(dx_dtype), mask=mask)


@_triton_jit(do_not_specialize=["n_rows", "n_cols", "num_groups", "stride_dy", "stride_x", "stride_dx", "stride_pdw"])
def _centered_rms_norm_bwd_dx_dw_kernel(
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
    stride_dx,
    stride_pdw,
    BLOCK_N: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    one_plus_w = 1.0 + w
    dx_dtype = dx_ptr.dtype.element_ty
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row_i in range(pid, n_rows, num_groups):
        row = row_i.to(tl.int64)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        dw_acc += dy * x_hat
        if COMPUTE_DX:
            m = dy * one_plus_w
            c = tl.sum(m * x_hat, axis=0) / n_cols
            dx = rstd * (m - x_hat * c)
            tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_dtype), mask=mask)

    tl.store(partial_dw_ptr + pid.to(tl.int64) * stride_pdw + cols, dw_acc, mask=mask)


def _centered_rms_norm_bwd_cuda(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, n_cols = x_2d.shape
    if n_rows == 0:
        dx = torch.empty_like(x_2d) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        return dx, dw
    if not need_dx and not need_dw:
        return None, None

    block, single_block, num_warps = _norm_launch_config(n_cols)
    dx = torch.empty_like(x_2d, memory_format=torch.contiguous_format) if need_dx else None
    dw = None

    if need_dw and single_block:
        num_groups = min(n_rows, _DW_GROUPS)
        partial_dw = torch.empty((num_groups, n_cols), device=x_2d.device, dtype=torch.float32)
        dx_buf = dx if dx is not None else x_2d
        _centered_rms_norm_bwd_dx_dw_kernel[(num_groups,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx_buf,
            partial_dw,
            n_rows,
            n_cols,
            num_groups,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_buf.stride(0),
            partial_dw.stride(0),
            BLOCK_N=block,
            COMPUTE_DX=need_dx,
            num_warps=num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
    else:
        if need_dx:
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                dy_2d,
                x_2d,
                weight,
                rstd,
                dx,
                n_cols,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx.stride(0),
                BLOCK_N=block,
                SINGLE_BLOCK=single_block,
                num_warps=num_warps,
            )
        if need_dw:
            dw = _chunked_weight_grad(dy_2d, x_2d, rstd, weight.dtype)
    return dx, dw


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        x_2d = _as_2d(x)
        w = weight.contiguous()
        n_rows, n_cols = x_2d.shape
        if n_rows == 0:
            rstd = torch.empty((0,), device=x.device, dtype=torch.float32)
            ctx.save_for_backward(x_2d, w, rstd)
            ctx.shape = shape
            return torch.empty_like(x)

        y_2d = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block, single_block, num_warps = _norm_launch_config(n_cols)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x_2d,
            w,
            y_2d,
            rstd,
            n_cols,
            x_2d.stride(0),
            y_2d.stride(0),
            float(eps),
            BLOCK_N=block,
            SINGLE_BLOCK=single_block,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, w, rstd)
        ctx.shape = shape
        return y_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        dy_2d = _as_2d(grad_out)
        dx_2d, dw = _centered_rms_norm_bwd_cuda(
            dy_2d,
            x_2d,
            w,
            rstd,
            need_dx=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
        )
        dx = dx_2d.view(ctx.shape) if dx_2d is not None else None
        return dx, dw, None


def _centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    wdtype = _work_dtype(dtype)
    xf = x.to(wdtype)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * rstd) * (1.0 + weight.to(wdtype))).to(dtype)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``((x.float() * rstd) * (1 + weight.float())).to(x.dtype)``, Gemma-2 style. Backward never mutates ``grad_out``
    and skips weight-gradient reduction when ``weight`` is frozen."""
    _require_norm_shapes(x, weight, "centered_rms_norm")
    if _can_run_triton(x, weight):
        return _CenteredRMSNorm.apply(x, weight, float(eps))
    return _centered_rms_norm_eager(x, weight, float(eps))


# --------------------------------------------------------------------------------------------------------------------
# M3a: Fused Post-Norm + Residual Add
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit(do_not_specialize=["n_cols", "stride_s", "stride_r", "stride_h"])
def _fused_post_norm_add_fwd_kernel(
    s_ptr,
    r_ptr,
    w_ptr,
    h_ptr,
    rstd_ptr,
    n_cols,
    stride_s,
    stride_r,
    stride_h,
    eps,
    BLOCK_N: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s_row = s_ptr + row * stride_s
    r_row = r_ptr + row * stride_r
    h_row = h_ptr + row * stride_h
    s_dtype = s_ptr.dtype.element_ty
    h_dtype = h_ptr.dtype.element_ty

    if SINGLE_BLOCK:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(s * s, axis=0) / n_cols + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        norm_s = ((s * rstd) * (1.0 + w)).to(s_dtype).to(tl.float32)
        r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(h_row + cols, (r + norm_s).to(h_dtype), mask=mask)
    else:
        sq_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
            sq_acc += s * s
        rstd = tl.rsqrt(tl.sum(sq_acc, axis=0) / n_cols + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            norm_s = ((s * rstd) * (1.0 + w)).to(s_dtype).to(tl.float32)
            r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(h_row + cols, (r + norm_s).to(h_dtype), mask=mask)


class _FusedPostNormAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, sublayer_out: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, eps_post: float
    ) -> torch.Tensor:
        shape = sublayer_out.shape
        out_dtype = torch.promote_types(sublayer_out.dtype, residual.dtype)
        s_2d, r_2d = _as_2d(sublayer_out), _as_2d(residual)
        w = w_post.contiguous()
        n_rows, n_cols = s_2d.shape
        if n_rows == 0:
            rstd = torch.empty((0,), device=sublayer_out.device, dtype=torch.float32)
            ctx.save_for_backward(s_2d, w, rstd)
            ctx.shape = shape
            ctx.res_dtype = residual.dtype
            return torch.empty(shape, device=sublayer_out.device, dtype=out_dtype)

        h_2d = torch.empty((n_rows, n_cols), device=sublayer_out.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=sublayer_out.device, dtype=torch.float32)
        block, single_block, num_warps = _norm_launch_config(n_cols)
        _fused_post_norm_add_fwd_kernel[(n_rows,)](
            s_2d,
            r_2d,
            w,
            h_2d,
            rstd,
            n_cols,
            s_2d.stride(0),
            r_2d.stride(0),
            h_2d.stride(0),
            float(eps_post),
            BLOCK_N=block,
            SINGLE_BLOCK=single_block,
            num_warps=num_warps,
        )
        ctx.save_for_backward(s_2d, w, rstd)
        ctx.shape = shape
        ctx.res_dtype = residual.dtype
        return h_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        s_2d, w, rstd = ctx.saved_tensors
        dy_2d = _as_2d(grad_out)
        ds_2d, dw = _centered_rms_norm_bwd_cuda(
            dy_2d,
            s_2d,
            w,
            rstd,
            need_dx=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[2],
        )
        ds = ds_2d.view(ctx.shape) if ds_2d is not None else None
        # grad_out is never mutated by the norm backward, so d_residual can alias it safely.
        dr = grad_out.to(ctx.res_dtype) if ctx.needs_input_grad[1] else None
        return ds, dr, dw, None


def fused_post_norm_add(
    sublayer_out: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, eps_post: float
) -> torch.Tensor:
    """Single-pass ``residual + centered_rms_norm(sublayer_out, w_post, eps_post)``."""
    _require_matching(sublayer_out, residual, "sublayer_out", "residual")
    _require_norm_shapes(sublayer_out, w_post, "fused_post_norm_add")
    if _can_run_triton(sublayer_out, residual, w_post):
        return _FusedPostNormAdd.apply(sublayer_out, residual, w_post, float(eps_post))
    return residual + _centered_rms_norm_eager(sublayer_out, w_post, float(eps_post))


# --------------------------------------------------------------------------------------------------------------------
# M3a: Fused Sandwich Post-Norm + Residual Add + Pre-Norm
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit(do_not_specialize=["n_cols", "stride_s", "stride_r", "stride_h", "stride_p"])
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
    stride_h,
    stride_p,
    eps_post,
    eps_pre,
    BLOCK_N: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s_row = s_ptr + row * stride_s
    r_row = r_ptr + row * stride_r
    h_row = h_ptr + row * stride_h
    p_row = p_ptr + row * stride_p
    s_dtype = s_ptr.dtype.element_ty
    h_dtype = h_ptr.dtype.element_ty

    if SINGLE_BLOCK:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.rsqrt(tl.sum(s * s, axis=0) / n_cols + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        norm_s = ((s * rstd_post) * (1.0 + w_post)).to(s_dtype).to(tl.float32)
        r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
        h_rounded = (r + norm_s).to(h_dtype)
        tl.store(h_row + cols, h_rounded, mask=mask)
        # Keep the exact rounded h_mid in registers for pre-norm so forward matches two separate calls.
        h_f32 = tl.where(mask, h_rounded.to(tl.float32), 0.0)
        rstd_pre = tl.rsqrt(tl.sum(h_f32 * h_f32, axis=0) / n_cols + eps_pre)
        tl.store(rstd_pre_ptr + row, rstd_pre)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        pre = (h_f32 * rstd_pre) * (1.0 + w_pre)
        tl.store(p_row + cols, pre.to(h_dtype), mask=mask)
    else:
        sq_post = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
            sq_post += s * s
        rstd_post = tl.rsqrt(tl.sum(sq_post, axis=0) / n_cols + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)

        sq_pre = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
            w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            norm_s = ((s * rstd_post) * (1.0 + w_post)).to(s_dtype).to(tl.float32)
            r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
            h_rounded = (r + norm_s).to(h_dtype)
            tl.store(h_row + cols, h_rounded, mask=mask)
            h_f32 = tl.where(mask, h_rounded.to(tl.float32), 0.0)
            sq_pre += h_f32 * h_f32
        rstd_pre = tl.rsqrt(tl.sum(sq_pre, axis=0) / n_cols + eps_pre)
        tl.store(rstd_pre_ptr + row, rstd_pre)

        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            h_f32 = tl.load(h_row + cols, mask=mask, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            pre = (h_f32 * rstd_pre) * (1.0 + w_pre)
            tl.store(p_row + cols, pre.to(h_dtype), mask=mask)


@_triton_jit(
    do_not_specialize=["n_cols", "stride_dh", "stride_dp", "stride_s", "stride_h", "stride_ds", "stride_dr"]
)
def _fused_post_norm_add_pre_norm_bwd_dx_kernel(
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
    n_cols,
    stride_dh,
    stride_dp,
    stride_s,
    stride_h,
    stride_ds,
    stride_dr,
    BLOCK_N: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
    COMPUTE_DS: tl.constexpr,
    COMPUTE_DR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dh_row = dh_ptr + row * stride_dh
    dp_row = dp_ptr + row * stride_dp
    s_row = s_ptr + row * stride_s
    h_row = h_ptr + row * stride_h
    ds_row = ds_ptr + row * stride_ds
    dr_row = dr_ptr + row * stride_dr
    ds_dtype = ds_ptr.dtype.element_ty
    dr_dtype = dr_ptr.dtype.element_ty
    rstd_pre = tl.load(rstd_pre_ptr + row)
    rstd_post = tl.load(rstd_post_ptr + row)

    if SINGLE_BLOCK:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        dp = tl.load(dp_row + cols, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_row + cols, mask=mask, other=0.0).to(tl.float32)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        m_pre = dp * (1.0 + w_pre)
        h_hat = h * rstd_pre
        c_pre = tl.sum(m_pre * h_hat, axis=0) / n_cols
        d_pre_in = rstd_pre * (m_pre - h_hat * c_pre)

        dh = tl.load(dh_row + cols, mask=mask, other=0.0).to(tl.float32)
        dh_total = dh + d_pre_in
        if COMPUTE_DR:
            tl.store(dr_row + cols, dh_total.to(dr_dtype), mask=mask)
        if COMPUTE_DS:
            s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
            w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            m_post = dh_total * (1.0 + w_post)
            s_hat = s * rstd_post
            c_post = tl.sum(m_post * s_hat, axis=0) / n_cols
            ds = rstd_post * (m_post - s_hat * c_post)
            tl.store(ds_row + cols, ds.to(ds_dtype), mask=mask)
    else:
        dot_pre = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dp = tl.load(dp_row + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_row + cols, mask=mask, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dot_pre += dp * (1.0 + w_pre) * (h * rstd_pre)
        c_pre = tl.sum(dot_pre, axis=0) / n_cols

        dot_post = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dp = tl.load(dp_row + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_row + cols, mask=mask, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dh = tl.load(dh_row + cols, mask=mask, other=0.0).to(tl.float32)
            m_pre = dp * (1.0 + w_pre)
            h_hat = h * rstd_pre
            dh_total = dh + rstd_pre * (m_pre - h_hat * c_pre)
            # Always write dh_total into dr_row (guaranteed allocated on the looped path) for pass 3.
            tl.store(dr_row + cols, dh_total.to(dr_dtype), mask=mask)
            if COMPUTE_DS:
                s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
                w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                dot_post += dh_total * (1.0 + w_post) * (s * rstd_post)

        if COMPUTE_DS:
            c_post = tl.sum(dot_post, axis=0) / n_cols
            for start in range(0, n_cols, BLOCK_N):
                cols = start + tl.arange(0, BLOCK_N)
                mask = cols < n_cols
                dh_total = tl.load(dr_row + cols, mask=mask, other=0.0).to(tl.float32)
                s = tl.load(s_row + cols, mask=mask, other=0.0).to(tl.float32)
                w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                m_post = dh_total * (1.0 + w_post)
                s_hat = s * rstd_post
                ds = rstd_post * (m_post - s_hat * c_post)
                tl.store(ds_row + cols, ds.to(ds_dtype), mask=mask)


@_triton_jit(
    do_not_specialize=[
        "n_rows",
        "n_cols",
        "num_groups",
        "stride_dh",
        "stride_dp",
        "stride_s",
        "stride_h",
        "stride_ds",
        "stride_dr",
        "stride_pdw",
    ]
)
def _fused_post_norm_add_pre_norm_bwd_dx_dw_kernel(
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
    stride_h,
    stride_ds,
    stride_dr,
    stride_pdw,
    BLOCK_N: tl.constexpr,
    COMPUTE_DS: tl.constexpr,
    COMPUTE_DR: tl.constexpr,
    NEED_DW_POST: tl.constexpr,
    NEED_DW_PRE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    one_plus_w_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    one_plus_w_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ds_dtype = ds_ptr.dtype.element_ty
    dr_dtype = dr_ptr.dtype.element_ty
    dw_post_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dw_pre_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row_i in range(pid, n_rows, num_groups):
        row = row_i.to(tl.int64)
        dp = tl.load(dp_ptr + row * stride_dp + cols, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row)
        h_hat = h * rstd_pre
        if NEED_DW_PRE:
            dw_pre_acc += dp * h_hat
        m_pre = dp * one_plus_w_pre
        c_pre = tl.sum(m_pre * h_hat, axis=0) / n_cols
        d_pre_in = rstd_pre * (m_pre - h_hat * c_pre)

        dh = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
        dh_total = dh + d_pre_in
        if COMPUTE_DR:
            tl.store(dr_ptr + row * stride_dr + cols, dh_total.to(dr_dtype), mask=mask)

        if COMPUTE_DS or NEED_DW_POST:
            s = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            s_hat = s * rstd_post
            if NEED_DW_POST:
                dw_post_acc += dh_total * s_hat
            if COMPUTE_DS:
                m_post = dh_total * one_plus_w_post
                c_post = tl.sum(m_post * s_hat, axis=0) / n_cols
                ds = rstd_post * (m_post - s_hat * c_post)
                tl.store(ds_ptr + row * stride_ds + cols, ds.to(ds_dtype), mask=mask)

    pdw_off = pid.to(tl.int64) * stride_pdw + cols
    if NEED_DW_POST:
        tl.store(partial_dw_post_ptr + pdw_off, dw_post_acc, mask=mask)
    if NEED_DW_PRE:
        tl.store(partial_dw_pre_ptr + pdw_off, dw_pre_acc, mask=mask)


class _FusedPostNormAddPreNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        sublayer_out: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        eps_post: float,
        w_pre: torch.Tensor,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = sublayer_out.shape
        out_dtype = torch.promote_types(sublayer_out.dtype, residual.dtype)
        s_2d, r_2d = _as_2d(sublayer_out), _as_2d(residual)
        wp, wpr = w_post.contiguous(), w_pre.contiguous()
        n_rows, n_cols = s_2d.shape
        if n_rows == 0:
            empty_h = torch.empty(shape, device=sublayer_out.device, dtype=out_dtype)
            empty_p = torch.empty(shape, device=sublayer_out.device, dtype=out_dtype)
            empty_r = torch.empty((0,), device=sublayer_out.device, dtype=torch.float32)
            ctx.save_for_backward(s_2d, empty_h.reshape(0, n_cols), wp, wpr, empty_r, empty_r)
            ctx.shape = shape
            ctx.res_dtype = residual.dtype
            return empty_h, empty_p

        h_2d = torch.empty((n_rows, n_cols), device=sublayer_out.device, dtype=out_dtype)
        p_2d = torch.empty((n_rows, n_cols), device=sublayer_out.device, dtype=out_dtype)
        rstd_post = torch.empty((n_rows,), device=sublayer_out.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=sublayer_out.device, dtype=torch.float32)
        block, single_block, num_warps = _norm_launch_config(n_cols)
        _fused_post_norm_add_pre_norm_fwd_kernel[(n_rows,)](
            s_2d,
            r_2d,
            wp,
            wpr,
            h_2d,
            p_2d,
            rstd_post,
            rstd_pre,
            n_cols,
            s_2d.stride(0),
            r_2d.stride(0),
            h_2d.stride(0),
            p_2d.stride(0),
            float(eps_post),
            float(eps_pre),
            BLOCK_N=block,
            SINGLE_BLOCK=single_block,
            num_warps=num_warps,
        )
        ctx.save_for_backward(s_2d, h_2d, wp, wpr, rstd_post, rstd_pre)
        ctx.shape = shape
        ctx.res_dtype = residual.dtype
        return h_2d.view(shape), p_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_h_mid: torch.Tensor | None, grad_pre_normed: torch.Tensor | None):
        s_2d, h_2d, w_post, w_pre, rstd_post, rstd_pre = ctx.saved_tensors
        need_ds = ctx.needs_input_grad[0]
        need_dr = ctx.needs_input_grad[1]
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre = ctx.needs_input_grad[4]

        if not (need_ds or need_dr or need_dw_post or need_dw_pre):
            return None, None, None, None, None, None

        n_rows, n_cols = s_2d.shape
        if n_rows == 0:
            ds = torch.empty(ctx.shape, device=s_2d.device, dtype=s_2d.dtype) if need_ds else None
            dr = torch.empty(ctx.shape, device=s_2d.device, dtype=ctx.res_dtype) if need_dr else None
            dw_post = torch.zeros_like(w_post) if need_dw_post else None
            dw_pre = torch.zeros_like(w_pre) if need_dw_pre else None
            return ds, dr, dw_post, None, dw_pre, None

        dh_2d = _as_2d(grad_h_mid) if grad_h_mid is not None else torch.zeros_like(h_2d)
        dp_2d = _as_2d(grad_pre_normed) if grad_pre_normed is not None else torch.zeros_like(h_2d)

        block, single_block, num_warps = _norm_launch_config(n_cols)
        ds_2d = torch.empty_like(s_2d, memory_format=torch.contiguous_format) if need_ds else None
        # The looped path stores dh_total into dr_2d between passes; always allocate it when not single_block.
        alloc_dr = need_dr or (not single_block and (need_ds or need_dw_post))
        dr_dtype = ctx.res_dtype if single_block else torch.float32
        dr_2d = torch.empty((n_rows, n_cols), device=s_2d.device, dtype=dr_dtype) if alloc_dr else None
        dw_post = None
        dw_pre = None

        if (need_dw_post or need_dw_pre) and single_block:
            num_groups = min(n_rows, _DW_GROUPS)
            pdw_post = (
                torch.empty((num_groups, n_cols), device=s_2d.device, dtype=torch.float32) if need_dw_post else None
            )
            pdw_pre = (
                torch.empty((num_groups, n_cols), device=s_2d.device, dtype=torch.float32) if need_dw_pre else None
            )
            ds_buf = ds_2d if ds_2d is not None else s_2d
            dr_buf = dr_2d if dr_2d is not None else h_2d
            pdw_post_buf = pdw_post if pdw_post is not None else pdw_pre
            pdw_pre_buf = pdw_pre if pdw_pre is not None else pdw_post
            _fused_post_norm_add_pre_norm_bwd_dx_dw_kernel[(num_groups,)](
                dh_2d,
                dp_2d,
                s_2d,
                h_2d,
                w_post,
                w_pre,
                rstd_post,
                rstd_pre,
                ds_buf,
                dr_buf,
                pdw_post_buf,
                pdw_pre_buf,
                n_rows,
                n_cols,
                num_groups,
                dh_2d.stride(0),
                dp_2d.stride(0),
                s_2d.stride(0),
                h_2d.stride(0),
                ds_buf.stride(0),
                dr_buf.stride(0),
                pdw_post_buf.stride(0),
                BLOCK_N=block,
                COMPUTE_DS=need_ds,
                COMPUTE_DR=need_dr,
                NEED_DW_POST=need_dw_post,
                NEED_DW_PRE=need_dw_pre,
                num_warps=num_warps,
            )
            if pdw_post is not None:
                dw_post = pdw_post.sum(dim=0).to(w_post.dtype)
            if pdw_pre is not None:
                dw_pre = pdw_pre.sum(dim=0).to(w_pre.dtype)
        else:
            ds_buf = ds_2d if ds_2d is not None else s_2d
            dr_buf = dr_2d if dr_2d is not None else h_2d
            if need_ds or alloc_dr:
                _fused_post_norm_add_pre_norm_bwd_dx_kernel[(n_rows,)](
                    dh_2d,
                    dp_2d,
                    s_2d,
                    h_2d,
                    w_post,
                    w_pre,
                    rstd_post,
                    rstd_pre,
                    ds_buf,
                    dr_buf,
                    n_cols,
                    dh_2d.stride(0),
                    dp_2d.stride(0),
                    s_2d.stride(0),
                    h_2d.stride(0),
                    ds_buf.stride(0),
                    dr_buf.stride(0),
                    BLOCK_N=block,
                    SINGLE_BLOCK=single_block,
                    COMPUTE_DS=need_ds,
                    COMPUTE_DR=alloc_dr,
                    num_warps=num_warps,
                )
            if need_dw_pre:
                dw_pre = _chunked_weight_grad(dp_2d, h_2d, rstd_pre, w_pre.dtype)
            if need_dw_post:
                dw_post = _chunked_weight_grad(dr_buf, s_2d, rstd_post, w_post.dtype)

        ds = ds_2d.view(ctx.shape) if ds_2d is not None else None
        dr = dr_2d.to(ctx.res_dtype).view(ctx.shape) if need_dr and dr_2d is not None else None
        return ds, dr, dw_post, None, dw_pre, None


def fused_post_norm_add_pre_norm(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``h_mid = residual + centered_rms_norm(sublayer_out, w_post, eps_post)`` and
    ``pre_normed = centered_rms_norm(h_mid, w_pre, eps_pre)``."""
    _require_matching(sublayer_out, residual, "sublayer_out", "residual")
    _require_norm_shapes(sublayer_out, w_post, "fused_post_norm_add_pre_norm (w_post)")
    _require_norm_shapes(sublayer_out, w_pre, "fused_post_norm_add_pre_norm (w_pre)")
    if _can_run_triton(sublayer_out, residual, w_post, w_pre):
        return _FusedPostNormAddPreNorm.apply(
            sublayer_out, residual, w_post, float(eps_post), w_pre, float(eps_pre)
        )
    h_mid = residual + _centered_rms_norm_eager(sublayer_out, w_post, float(eps_post))
    pre_normed = _centered_rms_norm_eager(h_mid, w_pre, float(eps_pre))
    return h_mid, pre_normed


# --------------------------------------------------------------------------------------------------------------------
# M3c: Fused Weightless QK-Norm + Q-Scale + Optional RoPE + Head-First Transpose
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit(
    do_not_specialize=[
        "S",
        "H_q",
        "H_k",
        "D",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_oqb",
        "stride_oqh",
        "stride_oqs",
        "stride_okb",
        "stride_okh",
        "stride_oks",
        "stride_cos_b",
        "stride_cos_s",
        "stride_sin_b",
        "stride_sin_s",
    ]
)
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
    stride_oqh,
    stride_oqs,
    stride_okb,
    stride_okh,
    stride_oks,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    qk_scale_factor,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs % S
    total_heads = H_q + H_k
    out_dtype = oq_ptr.dtype.element_ty

    if h < H_q:
        in_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        out_base = oq_ptr + b * stride_oqb + h * stride_oqh + s * stride_oqs
        scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        in_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        out_base = ok_ptr + b * stride_okb + hk * stride_okh + s * stride_oks
        scale = tl.full([], 1.0, tl.float32)

    if HAS_ROPE:
        half = D // 2
        d0 = tl.arange(0, BLOCK_HALF)
        mask0 = d0 < half
        x0 = tl.load(in_base + d0, mask=mask0, other=0.0).to(tl.float32)
        x1 = tl.load(in_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / D + eps)
        tl.store(rstd_ptr + bs * total_heads + h, rstd)

        u0 = x0 * rstd * scale
        u1 = x1 * rstd * scale

        cos_base = cos_ptr + b * stride_cos_b + s * stride_cos_s
        sin_base = sin_ptr + b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_base + d0, mask=mask0, other=0.0).to(tl.float32)
        s0 = tl.load(sin_base + d0, mask=mask0, other=0.0).to(tl.float32)
        c1 = tl.load(cos_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + half + d0, mask=mask0, other=0.0).to(tl.float32)

        y0 = u0 * c0 - u1 * s0
        y1 = u1 * c1 + u0 * s1
        tl.store(out_base + d0, y0.to(out_dtype), mask=mask0)
        tl.store(out_base + half + d0, y1.to(out_dtype), mask=mask0)
    else:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        x = tl.load(in_base + d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + bs * total_heads + h, rstd)
        y = x * rstd * scale
        tl.store(out_base + d, y.to(out_dtype), mask=mask)


@_triton_jit(
    do_not_specialize=[
        "S",
        "H_q",
        "H_k",
        "D",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_doqb",
        "stride_doqh",
        "stride_doqs",
        "stride_dokb",
        "stride_dokh",
        "stride_doks",
        "stride_dqb",
        "stride_dqs",
        "stride_dqh",
        "stride_dkb",
        "stride_dks",
        "stride_dkh",
        "stride_cos_b",
        "stride_cos_s",
        "stride_sin_b",
        "stride_sin_s",
    ]
)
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
    stride_dqb,
    stride_dqs,
    stride_dqh,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    qk_scale_factor,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs % S
    total_heads = H_q + H_k
    dx_dtype = dq_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + bs * total_heads + h)

    if h < H_q:
        x_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
        dy_base = doq_ptr + b * stride_doqb + h * stride_doqh + s * stride_doqs
        dx_base = dq_ptr + b * stride_dqb + s * stride_dqs + h * stride_dqh
        scale = tl.full([], 1.0, tl.float32) * qk_scale_factor
    else:
        hk = h - H_q
        x_base = k_ptr + b * stride_kb + s * stride_ks + hk * stride_kh
        dy_base = dok_ptr + b * stride_dokb + hk * stride_dokh + s * stride_doks
        dx_base = dk_ptr + b * stride_dkb + s * stride_dks + hk * stride_dkh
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

        # Transpose of y0 = u0*c0 - u1*s0, y1 = u1*c1 + u0*s1.
        m0 = (dy0 * c0 + dy1 * s1) * scale
        m1 = (dy1 * c1 - dy0 * s0) * scale

        x0 = tl.load(x_base + d0, mask=mask0, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + half + d0, mask=mask0, other=0.0).to(tl.float32)
        xh0 = x0 * rstd
        xh1 = x1 * rstd
        dot = tl.sum(m0 * xh0 + m1 * xh1, axis=0) / D
        dx0 = rstd * (m0 - xh0 * dot)
        dx1 = rstd * (m1 - xh1 * dot)
        tl.store(dx_base + d0, dx0.to(dx_dtype), mask=mask0)
        tl.store(dx_base + half + d0, dx1.to(dx_dtype), mask=mask0)
    else:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        dy = tl.load(dy_base + d, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_base + d, mask=mask, other=0.0).to(tl.float32)
        m = dy * scale
        xh = x * rstd
        dot = tl.sum(m * xh, axis=0) / D
        dx = rstd * (m - xh * dot)
        tl.store(dx_base + d, dx.to(dx_dtype), mask=mask)


def _require_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _validate_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> None:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"qk_norm_rope expects 4D q and k [B, S, H, D], got {tuple(q.shape)} and {tuple(k.shape)}")
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        raise ValueError(f"qk_norm_rope shape mismatch between q {tuple(q.shape)} and k {tuple(k.shape)}")
    if q.device != k.device or q.dtype != k.dtype:
        raise ValueError(
            f"qk_norm_rope requires matching device/dtype for q ({q.device}, {q.dtype}) and k ({k.device}, {k.dtype})"
        )
    if (cos is None) != (sin is None):
        raise ValueError("qk_norm_rope requires both cos and sin to be provided, or both None")
    if cos is not None and sin is not None:
        if q.shape[3] % 2 != 0:
            raise ValueError(f"qk_norm_rope with RoPE requires even head_dim, got {q.shape[3]}")
        for label, tensor in (("cos", cos), ("sin", sin)):
            bad_shape = (
                tensor.ndim != 3
                or tensor.shape[0] not in (1, q.shape[0])
                or tensor.shape[1:] != (q.shape[1], q.shape[3])
            )
            if bad_shape:
                raise ValueError(
                    f"qk_norm_rope: {label} shape {tuple(tensor.shape)} incompatible with q shape {tuple(q.shape)}"
                )
            if tensor.device != q.device:
                raise ValueError(f"qk_norm_rope: {label} on {tensor.device} does not match q on {q.device}")


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale_factor: float,
        head_first: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H_q, D = q.shape
        H_k = k.shape[2]
        has_rope = cos is not None
        q = _require_last_dim_contiguous(q)
        k = _require_last_dim_contiguous(k)
        if head_first:
            out_q = torch.empty((B, H_q, S, D), device=q.device, dtype=q.dtype)
            out_k = torch.empty((B, H_k, S, D), device=k.device, dtype=k.dtype)
            oq_sb, oq_sh, oq_ss = out_q.stride(0), out_q.stride(1), out_q.stride(2)
            ok_sb, ok_sh, ok_ss = out_k.stride(0), out_k.stride(1), out_k.stride(2)
        else:
            out_q = torch.empty((B, S, H_q, D), device=q.device, dtype=q.dtype)
            out_k = torch.empty((B, S, H_k, D), device=k.device, dtype=k.dtype)
            oq_sb, oq_sh, oq_ss = out_q.stride(0), out_q.stride(2), out_q.stride(1)
            ok_sb, ok_sh, ok_ss = out_k.stride(0), out_k.stride(2), out_k.stride(1)
        rstd = torch.empty((B * S, H_q + H_k), device=q.device, dtype=torch.float32)

        if B * S > 0 and (H_q + H_k) > 0 and D > 0:
            cos_c = _require_last_dim_contiguous(cos) if has_rope else q
            sin_c = _require_last_dim_contiguous(sin) if has_rope else q
            stride_cos_b = (0 if cos_c.shape[0] == 1 else cos_c.stride(0)) if has_rope else 0
            stride_cos_s = cos_c.stride(1) if has_rope else 0
            stride_sin_b = (0 if sin_c.shape[0] == 1 else sin_c.stride(0)) if has_rope else 0
            stride_sin_s = sin_c.stride(1) if has_rope else 0
            block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
            _qk_norm_rope_fwd_kernel[(B * S, H_q + H_k)](
                q,
                k,
                cos_c,
                sin_c,
                out_q,
                out_k,
                rstd,
                S,
                H_q,
                H_k,
                D,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                oq_sb,
                oq_sh,
                oq_ss,
                ok_sb,
                ok_sh,
                ok_ss,
                stride_cos_b,
                stride_cos_s,
                stride_sin_b,
                stride_sin_s,
                float(eps),
                float(qk_scale_factor),
                HAS_ROPE=has_rope,
                BLOCK_D=block_d,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
            if has_rope:
                ctx.save_for_backward(q, k, cos_c, sin_c, rstd)
            else:
                ctx.save_for_backward(q, k, rstd)
        else:
            if has_rope:
                ctx.save_for_backward(q, k, cos, sin, rstd)
            else:
                ctx.save_for_backward(q, k, rstd)

        ctx.has_rope = has_rope
        ctx.head_first = head_first
        ctx.qk_scale_factor = float(qk_scale_factor)
        return out_q, out_k

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        has_rope = ctx.has_rope
        head_first = ctx.head_first
        if has_rope:
            q, k, cos, sin, rstd = ctx.saved_tensors
        else:
            q, k, rstd = ctx.saved_tensors
            cos = sin = None

        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dcos = has_rope and ctx.needs_input_grad[2]
        need_dsin = has_rope and ctx.needs_input_grad[3]
        if not (need_dq or need_dk or need_dcos or need_dsin):
            return None, None, None, None, None, None, None

        B, S, H_q, D = q.shape
        H_k = k.shape[2]
        if B * S == 0 or (H_q + H_k) == 0 or D == 0:
            dq = torch.empty_like(q) if need_dq else None
            dk = torch.empty_like(k) if need_dk else None
            dcos = torch.zeros_like(cos) if need_dcos else None
            dsin = torch.zeros_like(sin) if need_dsin else None
            return dq, dk, dcos, dsin, None, None, None

        out_q_shape = (B, H_q, S, D) if head_first else (B, S, H_q, D)
        out_k_shape = (B, H_k, S, D) if head_first else (B, S, H_k, D)
        doq = (
            _require_last_dim_contiguous(grad_q)
            if grad_q is not None
            else torch.zeros(out_q_shape, device=q.device, dtype=q.dtype)
        )
        dok = (
            _require_last_dim_contiguous(grad_k)
            if grad_k is not None
            else torch.zeros(out_k_shape, device=k.device, dtype=k.dtype)
        )
        if head_first:
            doq_sb, doq_sh, doq_ss = doq.stride(0), doq.stride(1), doq.stride(2)
            dok_sb, dok_sh, dok_ss = dok.stride(0), dok.stride(1), dok.stride(2)
        else:
            doq_sb, doq_sh, doq_ss = doq.stride(0), doq.stride(2), doq.stride(1)
            dok_sb, dok_sh, dok_ss = dok.stride(0), dok.stride(2), dok.stride(1)

        dq = torch.empty((B, S, H_q, D), device=q.device, dtype=q.dtype)
        dk = torch.empty((B, S, H_k, D), device=k.device, dtype=k.dtype)
        if need_dq or need_dk:
            cos_c = cos if has_rope else q
            sin_c = sin if has_rope else q
            stride_cos_b = (0 if cos_c.shape[0] == 1 else cos_c.stride(0)) if has_rope else 0
            stride_cos_s = cos_c.stride(1) if has_rope else 0
            stride_sin_b = (0 if sin_c.shape[0] == 1 else sin_c.stride(0)) if has_rope else 0
            stride_sin_s = sin_c.stride(1) if has_rope else 0
            block_d, block_half, num_warps = _qk_launch_config(D, has_rope)
            _qk_norm_rope_bwd_kernel[(B * S, H_q + H_k)](
                doq,
                dok,
                q,
                k,
                cos_c,
                sin_c,
                rstd,
                dq,
                dk,
                S,
                H_q,
                H_k,
                D,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                doq_sb,
                doq_sh,
                doq_ss,
                dok_sb,
                dok_sh,
                dok_ss,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                stride_cos_b,
                stride_cos_s,
                stride_sin_b,
                stride_sin_s,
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
            doq_bshd = (doq.transpose(1, 2) if head_first else doq).float()
            dok_bshd = (dok.transpose(1, 2) if head_first else dok).float()
            if need_dcos:
                dcos_f = (doq_bshd * uq).sum(dim=2) + (dok_bshd * uk).sum(dim=2)
                if cos.shape[0] == 1:
                    dcos_f = dcos_f.sum(dim=0, keepdim=True)
                dcos = dcos_f.to(cos.dtype)
            if need_dsin:
                dsin_f = (doq_bshd * _rotate_half(uq)).sum(dim=2) + (dok_bshd * _rotate_half(uk)).sum(dim=2)
                if sin.shape[0] == 1:
                    dsin_f = dsin_f.sum(dim=0, keepdim=True)
                dsin = dsin_f.to(sin.dtype)

        return (dq if need_dq else None), (dk if need_dk else None), dcos, dsin, None, None, None


def _qk_norm_rope_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale_factor: float,
    *,
    head_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    wdtype = _work_dtype(dtype)
    qf = q.to(wdtype)
    kf = k.to(wdtype)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * qk_scale_factor
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf = cos.to(wdtype).unsqueeze(2)
        sf = sin.to(wdtype).unsqueeze(2)
        uq = uq * cf + _rotate_half(uq) * sf
        uk = uk * cf + _rotate_half(uk) * sf
    if head_first:
        return uq.transpose(1, 2).to(dtype).contiguous(), uk.transpose(1, 2).to(dtype).contiguous()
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
    """Fused weightless RMSNorm on ``q [B, S, H_q, D]`` and ``k [B, S, H_k, D]``, ``q`` scaled by
    ``qk_scale_factor``, optional ``rotate_half`` RoPE when ``cos``/``sin`` are provided, stored directly in
    ``[B, H, S, D]`` (``head_first=True``) or ``[B, S, H, D]`` (``head_first=False``) layout."""
    _validate_qk_norm_rope(q, k, cos, sin)
    # Single-block head register path covers all standard head dims up to 2048.
    tensors = (q, k, cos, sin) if cos is not None and sin is not None else (q, k)
    if _can_run_triton(*tensors) and q.shape[3] <= 2048:
        return _QKNormRope.apply(q, k, cos, sin, float(eps), float(qk_scale_factor), bool(head_first))
    return _qk_norm_rope_eager(q, k, cos, sin, float(eps), float(qk_scale_factor), head_first=bool(head_first))


# --------------------------------------------------------------------------------------------------------------------
# M3d: Fused Sigmoid Output Gate Multiply
# --------------------------------------------------------------------------------------------------------------------


@_triton_jit(do_not_specialize=["n_cols", "col_tiles", "stride_a", "stride_g", "stride_out"])
def _sigmoid_mul_fwd_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_cols,
    col_tiles,
    stride_a,
    stride_g,
    stride_out,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // col_tiles
    col_tile = pid % col_tiles
    cols = col_tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    out = a * tl.sigmoid(g)
    tl.store(out_ptr + row * stride_out + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@_triton_jit(
    do_not_specialize=["n_cols", "col_tiles", "stride_dout", "stride_a", "stride_g", "stride_da", "stride_dg"]
)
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
    stride_da,
    stride_dg,
    BLOCK: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // col_tiles
    col_tile = pid % col_tiles
    cols = col_tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if COMPUTE_DA:
        da = dout * s
        tl.store(da_ptr + row * stride_da + cols, da.to(da_ptr.dtype.element_ty), mask=mask)
    if COMPUTE_DG:
        a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        dg = dout * a * s * (1.0 - s)
        tl.store(dg_ptr + row * stride_dg + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _SigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        shape = attn_output.shape
        a_2d = _as_2d(attn_output)
        g_2d = _as_2d(gate)
        n_rows, n_cols = a_2d.shape
        out_2d = torch.empty((n_rows, n_cols), device=a_2d.device, dtype=a_2d.dtype)
        if n_rows > 0 and n_cols > 0:
            col_tiles = triton.cdiv(n_cols, _SIGMOID_BLOCK)
            _sigmoid_mul_fwd_kernel[(n_rows * col_tiles,)](
                a_2d,
                g_2d,
                out_2d,
                n_cols,
                col_tiles,
                a_2d.stride(0),
                g_2d.stride(0),
                out_2d.stride(0),
                BLOCK=_SIGMOID_BLOCK,
                num_warps=4,
            )
        ctx.save_for_backward(a_2d, g_2d)
        ctx.shape = shape
        return out_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, g_2d = ctx.saved_tensors
        need_da = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        if not need_da and not need_dg:
            return None, None
        n_rows, n_cols = a_2d.shape
        da_2d = torch.empty((n_rows, n_cols), device=a_2d.device, dtype=a_2d.dtype) if need_da else None
        dg_2d = torch.empty((n_rows, n_cols), device=g_2d.device, dtype=g_2d.dtype) if need_dg else None
        if n_rows > 0 and n_cols > 0:
            dout_2d = _as_2d(grad_out)
            col_tiles = triton.cdiv(n_cols, _SIGMOID_BLOCK)
            da_buf = da_2d if da_2d is not None else a_2d
            dg_buf = dg_2d if dg_2d is not None else g_2d
            _sigmoid_mul_bwd_kernel[(n_rows * col_tiles,)](
                dout_2d,
                a_2d,
                g_2d,
                da_buf,
                dg_buf,
                n_cols,
                col_tiles,
                dout_2d.stride(0),
                a_2d.stride(0),
                g_2d.stride(0),
                da_buf.stride(0),
                dg_buf.stride(0),
                BLOCK=_SIGMOID_BLOCK,
                COMPUTE_DA=need_da,
                COMPUTE_DG=need_dg,
                num_warps=4,
            )
        da = da_2d.view(ctx.shape) if da_2d is not None else None
        dg = dg_2d.view(ctx.shape) if dg_2d is not None else None
        return da, dg


def _sigmoid_mul_eager(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    wdtype = _work_dtype(attn_output.dtype)
    return (attn_output.to(wdtype) * torch.sigmoid(gate.to(wdtype))).to(attn_output.dtype)


def sigmoid_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Single-pass ``(attn_output.float() * sigmoid(gate.float())).to(attn_output.dtype)``."""
    _require_matching(attn_output, gate, "attn_output", "gate")
    if _can_run_triton(attn_output, gate):
        return _SigmoidMul.apply(attn_output, gate)
    return _sigmoid_mul_eager(attn_output, gate)


# --------------------------------------------------------------------------------------------------------------------
# Load-Time Kernel Warm-Up
# --------------------------------------------------------------------------------------------------------------------


def _muse_glimmer_text_config(model: nn.Module):
    config = getattr(model, "config", None)
    if config is None:
        return None
    model_type = getattr(config, "model_type", None)
    if model_type == "muse_glimmer_text":
        return config
    if model_type == "muse_glimmer":
        return getattr(config, "text_config", None)
    text_config = getattr(config, "text_config", None)
    if getattr(text_config, "model_type", None) == "muse_glimmer_text":
        return text_config
    return None


def _model_cuda_dtypes(model: nn.Module) -> tuple[torch.device | None, torch.dtype | None, torch.dtype | None]:
    device = hidden_dtype = norm_dtype = None
    for name, param in model.named_parameters():
        if not param.is_cuda or param.dtype not in _SUPPORTED_DTYPES:
            continue
        if device is None:
            device = param.device
            hidden_dtype = param.dtype
        if "norm" in name and norm_dtype is None:
            norm_dtype = param.dtype
        if hidden_dtype is not None and norm_dtype is not None:
            break
    return device, hidden_dtype, norm_dtype or hidden_dtype


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Pre-compile every Muse Glimmer Triton kernel (forward and backward, frozen and trainable norm weights, RoPE
    and NoPE) for ``model``'s CUDA device, dtype and geometry so nothing compiles mid-step. Rank-local."""
    if not _HAS_TRITON or not torch.cuda.is_available():
        return
    text_config = _muse_glimmer_text_config(model)
    if text_config is None:
        return
    device, dtype, norm_dtype = _model_cuda_dtypes(model)
    if device is None or dtype is None or norm_dtype is None:
        return

    hidden_size = int(getattr(text_config, "hidden_size", 0) or 0)
    head_dim = int(getattr(text_config, "head_dim", 0) or 0)
    num_q_heads = int(getattr(text_config, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(text_config, "num_key_value_heads", 0) or 0)
    intermediate_size = int(getattr(text_config, "intermediate_size", 0) or 0)
    rms_eps = float(getattr(text_config, "rms_norm_eps", 1e-5))
    post_eps = float(getattr(text_config, "post_norm_eps", 1e-8))
    qk_scale = float(getattr(text_config, "qk_scale_factor", 1.0))

    if hidden_size > 0 and muse_glimmer_fused_norms_enabled():
        # Warm both frozen (LoRA) and trainable (full SFT) backward paths because PEFT freezes weights after load,
        # plus COMPUTE_DR=False for layer 0 whose residual comes straight from a frozen embedding table.
        for weight_grad in (False, True):
            x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
            res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
            res_frozen = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=False)
            w_post = torch.zeros((hidden_size,), device=device, dtype=norm_dtype, requires_grad=weight_grad)
            w_pre = torch.zeros((hidden_size,), device=device, dtype=norm_dtype, requires_grad=weight_grad)
            inputs = (x, w_post) if weight_grad else (x,)

            y = centered_rms_norm(x, w_post, rms_eps)
            torch.autograd.grad(y, inputs, torch.ones_like(y))

            h = fused_post_norm_add(x, res, w_post, post_eps)
            torch.autograd.grad(h, (x, res, w_post) if weight_grad else (x, res), torch.ones_like(h))

            h_mid, pre = fused_post_norm_add_pre_norm(x, res, w_post, post_eps, w_pre, rms_eps)
            grad_targets = (x, res, w_post, w_pre) if weight_grad else (x, res)
            torch.autograd.grad((h_mid, pre), grad_targets, (torch.ones_like(h_mid), torch.ones_like(pre)))

            h_mid_fr, pre_fr = fused_post_norm_add_pre_norm(x, res_frozen, w_post, post_eps, w_pre, rms_eps)
            fr_targets = (x, w_post, w_pre) if weight_grad else (x,)
            torch.autograd.grad((h_mid_fr, pre_fr), fr_targets, (torch.ones_like(h_mid_fr), torch.ones_like(pre_fr)))

    if head_dim > 0 and num_q_heads > 0 and num_kv_heads > 0 and muse_glimmer_fused_attn_enabled():
        q = torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, 2, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
        # Warm both RoPE (39 sliding layers) and NoPE (13 full layers), in both BHSD and BSHD output layouts.
        for head_first in (True, False):
            for c, s in ((cos, sin), (None, None)):
                oq, ok = qk_norm_rope(q, k, c, s, rms_eps, qk_scale, head_first=head_first)
                torch.autograd.grad((oq, ok), (q, k), (torch.ones_like(oq), torch.ones_like(ok)))

        attn_out = torch.zeros((1, 2, num_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        gate = torch.zeros((1, 2, num_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        gated = sigmoid_mul(attn_out, gate)
        torch.autograd.grad(gated, (attn_out, gate), torch.ones_like(gated))

        # Layer 0 with unfrozen LoRA on o_proj/q/k/v and frozen embed_tokens + gate_proj triggers COMPUTE_DG=False.
        gate_frozen = torch.zeros((1, 2, num_q_heads * head_dim), device=device, dtype=dtype, requires_grad=False)
        gated_fr = sigmoid_mul(attn_out, gate_frozen)
        torch.autograd.grad(gated_fr, (attn_out,), torch.ones_like(gated_fr))

    if intermediate_size > 0 and muse_glimmer_fused_mlp_enabled():
        gate = torch.zeros((2, intermediate_size), device=device, dtype=dtype, requires_grad=True)
        up = torch.zeros((2, intermediate_size), device=device, dtype=dtype, requires_grad=True)
        out = GluCombine.silu()(gate, up)
        torch.autograd.grad(out, (gate, up), torch.ones_like(out))
        gate_up = torch.zeros((2, 2 * intermediate_size), device=device, dtype=dtype, requires_grad=True)
        packed_out = GluCombine.silu().packed(gate_up)
        torch.autograd.grad(packed_out, (gate_up,), torch.ones_like(packed_out))
