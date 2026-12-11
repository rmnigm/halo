"""Fused Triton kernels for Gemma 4 decoder layer norms and routing: standalone RMSNorm, post-attention residual + dual
pre-FFN RMSNorm (with optional folded router pre-norm + scale + root_size), dual post-FFN RMSNorm + merge norm +
residual + layer scalar, softmax top-k router scaling, and atomic-free router renorm + per-expert scaling. Every kernel
uses standard Gemma 4 weights (not 1 + w), exact IEEE fp32 ``1 / sqrt``, 64-bit offsets, zero atomics, and exact eager
PyTorch fallbacks off CUDA."""

from __future__ import annotations

import functools

import torch
from torch.autograd.function import once_differentiable

from halo.env import gemma4_fused_router_enabled

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Single-pass register-resident column ceiling; Gemma 4's hidden_size=2816 rounds to 4096.
_MAX_SINGLE_BLOCK = 8192
# Deterministic partial-reduction group cap (4 CTAs/SM fills Hopper/Blackwell HBM without fp32 atomics).
_MAX_DW_GROUPS = 1024
_CTAS_PER_SM = 4
_MAX_ROUTER_EXPERTS = 1024
_MAX_ROUTER_TOPK = 32


def triton_jit(*args, **kwargs):
    if HAS_TRITON:
        return triton.jit(*args, **kwargs)
    return args[0] if (args and callable(args[0]) and not kwargs) else (lambda fn: fn)


def is_triton_eligible(*tensors: torch.Tensor) -> bool:
    return HAS_TRITON and all(
        t.is_cuda and type(t.data) is torch.Tensor and t.dtype in SUPPORTED_DTYPES for t in tensors
    )


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim == 0:
        return tensor.reshape(1, 1)
    if tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            pass
    return tensor.contiguous().reshape(-1, tensor.shape[-1])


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


def _require_scalar(scalar: torch.Tensor, device: torch.device, name: str) -> None:
    if scalar.numel() != 1:
        raise ValueError(f"{name}: expected single-element layer_scalar, got shape {tuple(scalar.shape)}")
    if scalar.device != device:
        raise ValueError(f"{name}: layer_scalar on {scalar.device} does not match input on {device}")


@functools.cache
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def resolve_dw_groups(n_rows: int, device: torch.device) -> int:
    """SM-aligned deterministic partial-reduction group count (4 CTAs/SM fills Hopper/Blackwell HBM, zero atomics)."""
    if n_rows <= 0:
        return 1
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        cap = min(_MAX_DW_GROUPS, max(_sm_count(idx) * _CTAS_PER_SM, 1))
    else:
        cap = _MAX_DW_GROUPS
    return min(n_rows, max(1, min((n_rows + 3) // 4, cap)))


def _norm_launch_config(n_cols: int) -> tuple[int, int]:
    block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
    return block, 4 if block <= 1024 else (8 if block <= 4096 else 16)


def rms_norm_gemma_eager(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    wdtype = _work_dtype(x.dtype)
    xf = x.to(wdtype)
    # Exact IEEE 1 / sqrt matches Gemma4RMSNorm and avoids 1-ULP rsqrt drift.
    rstd = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * rstd
    if weight is not None:
        normed = normed * weight.to(wdtype)
    return normed.to(x.dtype)


def _result_dtype_with_scalar(act_dtype: torch.dtype, scalar: torch.Tensor) -> torch.dtype:
    if scalar.ndim == 0 and act_dtype.is_floating_point and scalar.dtype.is_floating_point:
        return act_dtype
    return torch.promote_types(act_dtype, scalar.dtype)


# --------------------------------------------------------------------------------------------------------------------
# Shared Triton Math Helper
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _rms_dx(dy, x_hat, w, rstd, n_cols):
    m = dy * w
    return rstd * (m - x_hat * (tl.sum(m * x_hat, axis=0) / n_cols))


def reduce_stacked_pdw(
    pdw: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    needs: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Sum stacked fp32 partial weight gradients ``[n_weights, n_groups, n_cols]`` along ``dim=-2`` via PyTorch's
    high-occupancy 2D reduction kernel and cast each needed slice to its weight dtype."""
    dtypes = {w.dtype for w, need in zip(weights, needs, strict=True) if need}
    if not dtypes:
        return (None,) * len(weights)
    if len(dtypes) == 1:
        (dtype,) = dtypes
        dw = pdw.sum(dim=-2).to(dtype)
        return tuple(dw[i] if need else None for i, need in enumerate(needs))
    dw_f = pdw.sum(dim=-2)
    return tuple(dw_f[i].to(w.dtype) if need else None for i, (w, need) in enumerate(zip(weights, needs, strict=True)))


# --------------------------------------------------------------------------------------------------------------------
# 1. Fused Post-Attention RMSNorm + Residual Add + Dual Pre-FFN RMSNorms (+ Optional Router Pre-Norm)
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _post_attn_res_dual_pre_ffn_fwd_kernel(
    attn_ptr,
    res_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    w_router_ptr,
    res_new_ptr,
    y1_ptr,
    y2_ptr,
    router_in_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_cols,
    stride_attn,
    stride_res,
    eps_post,
    eps_pre,
    router_root_scale,
    BLOCK_N: tl.constexpr,
    HAS_ROUTER: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    act_dtype = res_new_ptr.dtype.element_ty

    a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_post = 1.0 / tl.sqrt(tl.sum(a * a, axis=0) / n_cols + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    p = (a * rstd_post * w_post).to(attn_ptr.dtype.element_ty).to(tl.float32)

    r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    res_rounded = (r + p).to(act_dtype)
    tl.store(res_new_ptr + row * n_cols + cols, res_rounded, mask=mask)

    res_f = tl.where(mask, res_rounded.to(tl.float32), 0.0)
    rstd_pre = 1.0 / tl.sqrt(tl.sum(res_f * res_f, axis=0) / n_cols + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    res_hat = res_f * rstd_pre

    w1 = tl.load(w_pre1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y1_ptr + row * n_cols + cols, (res_hat * w1).to(act_dtype), mask=mask)
    w2 = tl.load(w_pre2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y2_ptr + row * n_cols + cols, (res_hat * w2).to(act_dtype), mask=mask)
    if HAS_ROUTER:
        w_r = tl.load(w_router_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r_normed = res_hat.to(act_dtype).to(tl.float32)
        router_in = ((r_normed * w_r).to(act_dtype).to(tl.float32) * router_root_scale).to(act_dtype)
        tl.store(router_in_ptr + row * n_cols + cols, router_in, mask=mask)


@triton_jit(do_not_specialize=["n_rows", "num_groups"])
def _post_attn_res_dual_pre_ffn_bwd_kernel(
    dres_new_ptr,
    dy1_ptr,
    dy2_ptr,
    drouter_in_ptr,
    attn_ptr,
    res_new_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    w_router_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dattn_ptr,
    dres_ptr,
    pdw_post_ptr,
    pdw_pre1_ptr,
    pdw_pre2_ptr,
    pdw_router_ptr,
    n_rows,
    n_cols,
    num_groups,
    stride_dres_new,
    stride_dy1,
    stride_dy2,
    stride_drouter_in,
    stride_attn,
    router_root_scale,
    BLOCK_N: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DR: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    HAS_ROUTER: tl.constexpr = False,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    da_dtype = dattn_ptr.dtype.element_ty
    dr_dtype = dres_ptr.dtype.element_ty

    dw_post_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_pre1_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_pre2_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_router_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if (HAS_ROUTER and COMPUTE_DW) else 0.0
    w1 = tl.load(w_pre1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_pre2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_r = tl.load(w_router_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_ROUTER else 0.0
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DA else 0.0

    for row_i in range(pid, n_rows, num_groups):
        row = z64 + row_i
        res_new = tl.load(res_new_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row)
        res_hat = res_new * rstd_pre

        # y1, y2, and (when enabled) router_in share rstd_pre, so their input gradients fold into one dot reduction.
        dy1 = tl.load(dy1_ptr + row * stride_dy1 + cols, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DW:
            dw_pre1_acc += dy1 * res_hat
        m12 = dy1 * w1

        dy2 = tl.load(dy2_ptr + row * stride_dy2 + cols, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DW:
            dw_pre2_acc += dy2 * res_hat
        m12 = m12 + dy2 * w2

        if HAS_ROUTER:
            dr_in = tl.load(drouter_in_ptr + row * stride_drouter_in + cols, mask=mask, other=0.0).to(tl.float32)
            d_rn = dr_in * router_root_scale
            if COMPUTE_DW:
                dw_router_acc += d_rn * res_hat
            m12 = m12 + d_rn * w_r

        d_pre_in = rstd_pre * (m12 - res_hat * (tl.sum(m12 * res_hat, axis=0) / n_cols))

        dres_total = tl.load(dres_new_ptr + row * stride_dres_new + cols, mask=mask, other=0.0).to(tl.float32)
        dres_total = dres_total + d_pre_in
        if COMPUTE_DR:
            tl.store(dres_ptr + row * n_cols + cols, dres_total.to(dr_dtype), mask=mask)

        if COMPUTE_DA or COMPUTE_DW:
            a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            a_hat = a * rstd_post
            if COMPUTE_DW:
                dw_post_acc += dres_total * a_hat
            if COMPUTE_DA:
                da = _rms_dx(dres_total, a_hat, w_post, rstd_post, n_cols)
                tl.store(dattn_ptr + row * n_cols + cols, da.to(da_dtype), mask=mask)

    if COMPUTE_DW:
        pdw_off = pid.to(tl.int64) * n_cols + cols
        tl.store(pdw_post_ptr + pdw_off, dw_post_acc, mask=mask)
        tl.store(pdw_pre1_ptr + pdw_off, dw_pre1_acc, mask=mask)
        tl.store(pdw_pre2_ptr + pdw_off, dw_pre2_acc, mask=mask)
        if HAS_ROUTER:
            tl.store(pdw_router_ptr + pdw_off, dw_router_acc, mask=mask)


def _launch_op1_fwd(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    *,
    w_router: torch.Tensor | None = None,
    router_root_scale: float = 1.0,
):
    has_router = w_router is not None
    dev, act_dtype = attn_out.device, attn_out.dtype
    a_2d, r_2d = _as_2d(attn_out), _as_2d(residual)
    wp, w1, w2 = w_post_attn.contiguous(), w_pre_1.contiguous(), w_pre_2.contiguous()
    wr = w_router.contiguous() if has_router else w2
    n_rows, n_cols = a_2d.shape
    res_new_2d = torch.empty((n_rows, n_cols), device=dev, dtype=act_dtype)
    y1_2d = torch.empty((n_rows, n_cols), device=dev, dtype=act_dtype)
    y2_2d = torch.empty((n_rows, n_cols), device=dev, dtype=act_dtype)
    router_in_2d = torch.empty((n_rows, n_cols), device=dev, dtype=act_dtype) if has_router else None
    rstd_post = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    rstd_pre = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    if n_rows > 0:
        block, num_warps = _norm_launch_config(n_cols)
        router_in_b = router_in_2d if router_in_2d is not None else y2_2d
        ptrs = (a_2d, r_2d, wp, w1, w2, wr, res_new_2d, y1_2d, y2_2d, router_in_b, rstd_post, rstd_pre)
        dims = (n_cols, a_2d.stride(0), r_2d.stride(0), float(eps_post), float(eps_pre), float(router_root_scale))
        _post_attn_res_dual_pre_ffn_fwd_kernel[(n_rows,)](
            *ptrs, *dims, BLOCK_N=block, HAS_ROUTER=has_router, num_warps=num_warps
        )
    return a_2d, res_new_2d, y1_2d, y2_2d, router_in_2d, wp, w1, w2, wr if has_router else None, rstd_post, rstd_pre


def _launch_op1_bwd(
    a_2d: torch.Tensor,
    res_new_2d: torch.Tensor,
    w_post: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    rstd_post: torch.Tensor,
    rstd_pre: torch.Tensor,
    grad_res_new: torch.Tensor | None,
    grad_y1: torch.Tensor | None,
    grad_y2: torch.Tensor | None,
    need_da: bool,
    need_dr: bool,
    need_dw_post: bool,
    need_dw_pre1: bool,
    need_dw_pre2: bool,
    shape: torch.Size,
    *,
    w_router: torch.Tensor | None = None,
    grad_router_in: torch.Tensor | None = None,
    need_dw_router: bool = False,
    router_root_scale: float = 1.0,
):
    has_router = w_router is not None
    need_dw = need_dw_post or need_dw_pre1 or need_dw_pre2 or (has_router and need_dw_router)
    all_grads_none = (
        grad_res_new is None and grad_y1 is None and grad_y2 is None and (not has_router or grad_router_in is None)
    )
    if all_grads_none or not (need_da or need_dr or need_dw):
        return None, None, None, None, None, None
    n_rows, n_cols = a_2d.shape
    if n_rows == 0:
        return (
            torch.empty(shape, device=a_2d.device, dtype=a_2d.dtype) if need_da else None,
            torch.empty(shape, device=a_2d.device, dtype=a_2d.dtype) if need_dr else None,
            torch.zeros_like(w_post) if need_dw_post else None,
            torch.zeros_like(w_pre1) if need_dw_pre1 else None,
            torch.zeros_like(w_pre2) if need_dw_pre2 else None,
            torch.zeros_like(w_router) if (has_router and need_dw_router) else None,
        )
    dres_new_2d = _as_2d(grad_res_new) if grad_res_new is not None else torch.zeros_like(res_new_2d)
    dy1_2d = _as_2d(grad_y1) if grad_y1 is not None else torch.zeros_like(res_new_2d)
    dy2_2d = _as_2d(grad_y2) if grad_y2 is not None else torch.zeros_like(res_new_2d)
    drouter_in_2d = (
        (_as_2d(grad_router_in) if grad_router_in is not None else torch.zeros_like(res_new_2d))
        if has_router
        else dy2_2d
    )

    block, num_warps = _norm_launch_config(n_cols)
    da_2d = torch.empty_like(a_2d, memory_format=torch.contiguous_format) if need_da else None
    dr_2d = torch.empty((n_rows, n_cols), device=a_2d.device, dtype=a_2d.dtype) if need_dr else None
    num_groups = resolve_dw_groups(n_rows, a_2d.device) if need_dw else n_rows
    pdw = (
        torch.empty((4 if has_router else 3, num_groups, n_cols), device=a_2d.device, dtype=torch.float32)
        if need_dw
        else None
    )

    da_b = da_2d if da_2d is not None else a_2d
    dr_b = dr_2d if dr_2d is not None else res_new_2d
    p_post_b = pdw[0] if pdw is not None else rstd_post
    p_pre1_b = pdw[1] if pdw is not None else rstd_pre
    p_pre2_b = pdw[2] if pdw is not None else rstd_pre
    p_router_b = pdw[3] if (pdw is not None and has_router) else rstd_pre
    w_router_b = w_router if has_router else w_pre2

    ptrs = (
        dres_new_2d,
        dy1_2d,
        dy2_2d,
        drouter_in_2d,
        a_2d,
        res_new_2d,
        w_post,
        w_pre1,
        w_pre2,
        w_router_b,
        rstd_post,
        rstd_pre,
        da_b,
        dr_b,
        p_post_b,
        p_pre1_b,
        p_pre2_b,
        p_router_b,
    )
    dims = (
        n_rows,
        n_cols,
        num_groups,
        dres_new_2d.stride(0),
        dy1_2d.stride(0),
        dy2_2d.stride(0),
        drouter_in_2d.stride(0),
        a_2d.stride(0),
        float(router_root_scale),
    )
    _post_attn_res_dual_pre_ffn_bwd_kernel[(num_groups,)](
        *ptrs,
        *dims,
        BLOCK_N=block,
        COMPUTE_DA=need_da,
        COMPUTE_DR=need_dr,
        COMPUTE_DW=need_dw,
        HAS_ROUTER=has_router,
        num_warps=num_warps,
    )
    dw_post = dw_pre1 = dw_pre2 = dw_router = None
    if pdw is not None:
        weights = (w_post, w_pre1, w_pre2, w_router) if w_router is not None else (w_post, w_pre1, w_pre2)
        needs = (
            (need_dw_post, need_dw_pre1, need_dw_pre2, need_dw_router)
            if w_router is not None
            else (need_dw_post, need_dw_pre1, need_dw_pre2)
        )
        dws = reduce_stacked_pdw(pdw, weights, needs)
        dw_post, dw_pre1, dw_pre2 = dws[:3]
        dw_router = dws[3] if w_router is not None else None
    return (
        da_2d.view(shape) if da_2d is not None else None,
        dr_2d.view(shape) if dr_2d is not None else None,
        dw_post,
        dw_pre1,
        dw_pre2,
        dw_router,
    )


class _FusedPostAttnResDualPreFfn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_1: torch.Tensor,
        w_pre_2: torch.Tensor,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = attn_out.shape
        a_2d, res_new_2d, y1_2d, y2_2d, _, wp, w1, w2, _, rstd_post, rstd_pre = _launch_op1_fwd(
            attn_out, residual, w_post_attn, w_pre_1, w_pre_2, eps_post, eps_pre
        )
        ctx.save_for_backward(a_2d, res_new_2d, wp, w1, w2, rstd_post, rstd_pre)
        ctx.shape = shape
        return res_new_2d.view(shape), y1_2d.view(shape), y2_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_res_new: torch.Tensor | None,
        grad_y1: torch.Tensor | None,
        grad_y2: torch.Tensor | None,
    ):
        a_2d, res_new_2d, w_post, w_pre1, w_pre2, rstd_post, rstd_pre = ctx.saved_tensors
        need_da, need_dr, need_dw_post, need_dw_pre1, need_dw_pre2 = ctx.needs_input_grad[:5]
        da, dr, dw_post, dw_pre1, dw_pre2, _ = _launch_op1_bwd(
            a_2d,
            res_new_2d,
            w_post,
            w_pre1,
            w_pre2,
            rstd_post,
            rstd_pre,
            grad_res_new,
            grad_y1,
            grad_y2,
            need_da,
            need_dr,
            need_dw_post,
            need_dw_pre1,
            need_dw_pre2,
            ctx.shape,
        )
        return da, dr, dw_post, dw_pre1, dw_pre2, None, None


class _FusedPostAttnResDualPreFfnRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_1: torch.Tensor,
        w_pre_2: torch.Tensor,
        w_router: torch.Tensor,
        router_root_scale: float,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = attn_out.shape
        a_2d, res_new_2d, y1_2d, y2_2d, router_in_2d, wp, w1, w2, wr, rstd_post, rstd_pre = _launch_op1_fwd(
            attn_out,
            residual,
            w_post_attn,
            w_pre_1,
            w_pre_2,
            eps_post,
            eps_pre,
            w_router=w_router,
            router_root_scale=router_root_scale,
        )
        assert router_in_2d is not None and wr is not None
        ctx.save_for_backward(a_2d, res_new_2d, wp, w1, w2, wr, rstd_post, rstd_pre)
        ctx.shape = shape
        ctx.router_root_scale = float(router_root_scale)
        return res_new_2d.view(shape), y1_2d.view(shape), y2_2d.view(shape), router_in_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_res_new: torch.Tensor | None,
        grad_y1: torch.Tensor | None,
        grad_y2: torch.Tensor | None,
        grad_router_in: torch.Tensor | None,
    ):
        a_2d, res_new_2d, w_post, w_pre1, w_pre2, w_router, rstd_post, rstd_pre = ctx.saved_tensors
        need_da, need_dr, need_dw_post, need_dw_pre1, need_dw_pre2, need_dw_router = ctx.needs_input_grad[:6]
        da, dr, dw_post, dw_pre1, dw_pre2, dw_router = _launch_op1_bwd(
            a_2d,
            res_new_2d,
            w_post,
            w_pre1,
            w_pre2,
            rstd_post,
            rstd_pre,
            grad_res_new,
            grad_y1,
            grad_y2,
            need_da,
            need_dr,
            need_dw_post,
            need_dw_pre1,
            need_dw_pre2,
            ctx.shape,
            w_router=w_router,
            grad_router_in=grad_router_in,
            need_dw_router=need_dw_router,
            router_root_scale=ctx.router_root_scale,
        )
        return da, dr, dw_post, dw_pre1, dw_pre2, dw_router, None, None, None


def _post_attn_res_dual_pre_ffn_eager(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = rms_norm_gemma_eager(attn_out, w_post_attn, eps_post)
    residual_new = residual + p
    y1 = rms_norm_gemma_eager(residual_new, w_pre_1, eps_pre)
    y2 = rms_norm_gemma_eager(residual_new, w_pre_2, eps_pre)
    return residual_new, y1, y2


def _post_attn_res_dual_pre_ffn_router_eager(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    w_router: torch.Tensor,
    router_root_scale: float,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    residual_new, y1, y2 = _post_attn_res_dual_pre_ffn_eager(
        attn_out, residual, w_post_attn, w_pre_1, w_pre_2, eps_post, eps_pre
    )
    r_normed = rms_norm_gemma_eager(residual_new, None, eps_pre)
    wdtype = _work_dtype(residual_new.dtype)
    r_scaled = (r_normed.to(wdtype) * w_router.to(wdtype)).to(residual_new.dtype)
    router_in = (r_scaled.to(wdtype) * router_root_scale).to(residual_new.dtype)
    return residual_new, y1, y2, router_in


def fused_post_attn_res_dual_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    eps: float,
    *,
    eps_pre: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass Gemma 4 post-attention RMSNorm, residual add, and dual pre-FFN RMSNorms sharing one ``rstd_pre``."""
    _require_matching(attn_out, residual, "attn_out", "residual")
    _require_norm_shapes(attn_out, w_post_attn, "fused_post_attn_res_dual_pre_ffn (w_post_attn)")
    _require_norm_shapes(attn_out, w_pre_1, "fused_post_attn_res_dual_pre_ffn (w_pre_1)")
    _require_norm_shapes(attn_out, w_pre_2, "fused_post_attn_res_dual_pre_ffn (w_pre_2)")
    eps_post_f = float(eps)
    eps_pre_f = eps_post_f if eps_pre is None else float(eps_pre)
    if (
        is_triton_eligible(attn_out, residual, w_post_attn, w_pre_1, w_pre_2)
        and attn_out.dtype == residual.dtype
        and 0 < attn_out.shape[-1] <= _MAX_SINGLE_BLOCK
    ):
        return _FusedPostAttnResDualPreFfn.apply(
            attn_out, residual, w_post_attn, w_pre_1, w_pre_2, eps_post_f, eps_pre_f
        )
    return _post_attn_res_dual_pre_ffn_eager(attn_out, residual, w_post_attn, w_pre_1, w_pre_2, eps_post_f, eps_pre_f)


def fused_post_attn_res_dual_pre_ffn_router(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    w_router: torch.Tensor,
    router_root_scale: float,
    eps_post: float,
    *,
    eps_pre: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass Gemma 4 post-attention RMSNorm, residual add, dual pre-FFN RMSNorms, and folded router pre-norm
    + scale + ``scalar_root_size`` multiply sharing one ``rstd_pre``."""
    _require_matching(attn_out, residual, "attn_out", "residual")
    _require_norm_shapes(attn_out, w_post_attn, "fused_post_attn_res_dual_pre_ffn_router (w_post_attn)")
    _require_norm_shapes(attn_out, w_pre_1, "fused_post_attn_res_dual_pre_ffn_router (w_pre_1)")
    _require_norm_shapes(attn_out, w_pre_2, "fused_post_attn_res_dual_pre_ffn_router (w_pre_2)")
    _require_norm_shapes(attn_out, w_router, "fused_post_attn_res_dual_pre_ffn_router (w_router)")
    eps_post_f = float(eps_post)
    eps_pre_f = eps_post_f if eps_pre is None else float(eps_pre)
    root_scale_f = float(router_root_scale)
    if (
        is_triton_eligible(attn_out, residual, w_post_attn, w_pre_1, w_pre_2, w_router)
        and attn_out.dtype == residual.dtype
        and 0 < attn_out.shape[-1] <= _MAX_SINGLE_BLOCK
    ):
        return _FusedPostAttnResDualPreFfnRouter.apply(
            attn_out, residual, w_post_attn, w_pre_1, w_pre_2, w_router, root_scale_f, eps_post_f, eps_pre_f
        )
    return _post_attn_res_dual_pre_ffn_router_eager(
        attn_out, residual, w_post_attn, w_pre_1, w_pre_2, w_router, root_scale_f, eps_post_f, eps_pre_f
    )


# --------------------------------------------------------------------------------------------------------------------
# 2. Fused Dual Post-FFN RMSNorm + Merge RMSNorm + Residual Add + Layer Scalar
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _ffn_dual_post_norm_res_scalar_fwd_kernel(
    h1_ptr,
    h2_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    w_ffn_ptr,
    scalar_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_m_ptr,
    n_cols,
    stride_h1,
    stride_h2,
    stride_res,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    act_dtype = h1_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    h1 = tl.load(h1_ptr + row * stride_h1 + cols, mask=mask, other=0.0).to(tl.float32)
    rstd1 = 1.0 / tl.sqrt(tl.sum(h1 * h1, axis=0) / n_cols + eps)
    tl.store(rstd1_ptr + row, rstd1)
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    a = (h1 * rstd1 * w1).to(act_dtype).to(tl.float32)

    h2 = tl.load(h2_ptr + row * stride_h2 + cols, mask=mask, other=0.0).to(tl.float32)
    rstd2 = 1.0 / tl.sqrt(tl.sum(h2 * h2, axis=0) / n_cols + eps)
    tl.store(rstd2_ptr + row, rstd2)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = (h2 * rstd2 * w2).to(act_dtype).to(tl.float32)

    m_rounded = (a + b).to(act_dtype)
    m_f = tl.where(mask, m_rounded.to(tl.float32), 0.0)
    rstd_m = 1.0 / tl.sqrt(tl.sum(m_f * m_f, axis=0) / n_cols + eps)
    tl.store(rstd_m_ptr + row, rstd_m)
    w_ffn = tl.load(w_ffn_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    c = (m_f * rstd_m * w_ffn).to(act_dtype).to(tl.float32)

    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    pre_scale = (res + c).to(act_dtype).to(tl.float32)
    scalar = tl.load(scalar_ptr).to(tl.float32)
    tl.store(out_ptr + row * n_cols + cols, (pre_scale * scalar).to(out_dtype), mask=mask)


@triton_jit(do_not_specialize=["n_rows", "num_groups"])
def _ffn_dual_post_norm_res_scalar_bwd_kernel(
    dout_ptr,
    h1_ptr,
    h2_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    w_ffn_ptr,
    scalar_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_m_ptr,
    dh1_ptr,
    dh2_ptr,
    dres_ptr,
    pdw1_ptr,
    pdw2_ptr,
    pdw_ffn_ptr,
    pdscalar_ptr,
    n_rows,
    n_cols,
    num_groups,
    stride_dout,
    stride_h1,
    stride_h2,
    stride_res,
    BLOCK_N: tl.constexpr,
    COMPUTE_DH1: tl.constexpr,
    COMPUTE_DH2: tl.constexpr,
    COMPUTE_DR: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    COMPUTE_DSCALAR: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    act_dtype = h1_ptr.dtype.element_ty
    scalar = tl.load(scalar_ptr).to(tl.float32)

    dw1_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw2_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_ffn_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dscalar_acc = tl.full([], 0.0, tl.float32) if COMPUTE_DSCALAR else 0.0
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_ffn = tl.load(w_ffn_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    for row_i in range(pid, n_rows, num_groups):
        row = z64 + row_i
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        d_c = dout * scalar
        if COMPUTE_DR:
            tl.store(dres_ptr + row * n_cols + cols, d_c.to(act_dtype), mask=mask)

        if COMPUTE_DH1 or COMPUTE_DH2 or COMPUTE_DW or COMPUTE_DSCALAR:
            h1 = tl.load(h1_ptr + row * stride_h1 + cols, mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row)
            h1_hat = h1 * rstd1
            a = (h1_hat * w1).to(act_dtype).to(tl.float32)

            h2 = tl.load(h2_ptr + row * stride_h2 + cols, mask=mask, other=0.0).to(tl.float32)
            rstd2 = tl.load(rstd2_ptr + row)
            h2_hat = h2 * rstd2
            b = (h2_hat * w2).to(act_dtype).to(tl.float32)

            m_f = tl.where(mask, (a + b).to(act_dtype).to(tl.float32), 0.0)
            rstd_m = tl.load(rstd_m_ptr + row)
            m_hat = m_f * rstd_m

            if COMPUTE_DSCALAR:
                c = (m_hat * w_ffn).to(act_dtype).to(tl.float32)
                res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
                pre_scale = (res + c).to(act_dtype).to(tl.float32)
                dscalar_acc += tl.sum(dout * pre_scale, axis=0)

            if COMPUTE_DW:
                dw_ffn_acc += d_c * m_hat

            if COMPUTE_DH1 or COMPUTE_DH2 or COMPUTE_DW:
                d_m = _rms_dx(d_c, m_hat, w_ffn, rstd_m, n_cols)
                if COMPUTE_DW:
                    dw1_acc += d_m * h1_hat
                    dw2_acc += d_m * h2_hat
                if COMPUTE_DH1:
                    dh1 = _rms_dx(d_m, h1_hat, w1, rstd1, n_cols)
                    tl.store(dh1_ptr + row * n_cols + cols, dh1.to(act_dtype), mask=mask)
                if COMPUTE_DH2:
                    dh2 = _rms_dx(d_m, h2_hat, w2, rstd2, n_cols)
                    tl.store(dh2_ptr + row * n_cols + cols, dh2.to(act_dtype), mask=mask)

    if COMPUTE_DW:
        pdw_off = pid.to(tl.int64) * n_cols + cols
        tl.store(pdw1_ptr + pdw_off, dw1_acc, mask=mask)
        tl.store(pdw2_ptr + pdw_off, dw2_acc, mask=mask)
        tl.store(pdw_ffn_ptr + pdw_off, dw_ffn_acc, mask=mask)
    if COMPUTE_DSCALAR:
        tl.store(pdscalar_ptr + pid.to(tl.int64), dscalar_acc)


class _FusedFfnDualPostNormResScalar(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h1: torch.Tensor,
        h2: torch.Tensor,
        residual: torch.Tensor,
        w_post1: torch.Tensor,
        w_post2: torch.Tensor,
        w_post_ffn: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        shape, dev, act_dtype = h1.shape, h1.device, h1.dtype
        out_dtype = _result_dtype_with_scalar(act_dtype, layer_scalar)
        h1_2d, h2_2d, res_2d = _as_2d(h1), _as_2d(h2), _as_2d(residual)
        w1, w2, w_ffn = w_post1.contiguous(), w_post2.contiguous(), w_post_ffn.contiguous()
        scalar = layer_scalar.contiguous()
        n_rows, n_cols = h1_2d.shape
        out_2d = torch.empty((n_rows, n_cols), device=dev, dtype=out_dtype)
        rstd1 = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        rstd2 = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        if n_rows > 0:
            block, num_warps = _norm_launch_config(n_cols)
            ptrs = (h1_2d, h2_2d, res_2d, w1, w2, w_ffn, scalar, out_2d, rstd1, rstd2, rstd_m)
            dims = (n_cols, h1_2d.stride(0), h2_2d.stride(0), res_2d.stride(0), float(eps))
            _ffn_dual_post_norm_res_scalar_fwd_kernel[(n_rows,)](*ptrs, *dims, BLOCK_N=block, num_warps=num_warps)
        res_saved = res_2d if ctx.needs_input_grad[6] else None
        ctx.save_for_backward(h1_2d, h2_2d, res_saved, w1, w2, w_ffn, scalar, rstd1, rstd2, rstd_m)
        ctx.shape = shape
        ctx.scalar_shape = layer_scalar.shape
        return out_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        h1_2d, h2_2d, res_saved, w1, w2, w_ffn, scalar, rstd1, rstd2, rstd_m = ctx.saved_tensors
        need_dh1, need_dh2, need_dr, need_dw1, need_dw2, need_dw_ffn, need_dscalar = ctx.needs_input_grad[:7]
        need_dw = need_dw1 or need_dw2 or need_dw_ffn
        if grad_out is None or not (need_dh1 or need_dh2 or need_dr or need_dw or need_dscalar):
            return None, None, None, None, None, None, None, None
        assert not need_dscalar or res_saved is not None
        res_b = res_saved if res_saved is not None else h1_2d
        n_rows, n_cols = h1_2d.shape
        if n_rows == 0:
            return (
                torch.empty(ctx.shape, device=h1_2d.device, dtype=h1_2d.dtype) if need_dh1 else None,
                torch.empty(ctx.shape, device=h2_2d.device, dtype=h2_2d.dtype) if need_dh2 else None,
                torch.empty(ctx.shape, device=res_b.device, dtype=res_b.dtype) if need_dr else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                torch.zeros_like(w_ffn) if need_dw_ffn else None,
                torch.zeros(ctx.scalar_shape, device=scalar.device, dtype=scalar.dtype) if need_dscalar else None,
                None,
            )
        dout_2d = _as_2d(grad_out)
        block, num_warps = _norm_launch_config(n_cols)
        dh1_2d = torch.empty((n_rows, n_cols), device=h1_2d.device, dtype=h1_2d.dtype) if need_dh1 else None
        dh2_2d = torch.empty((n_rows, n_cols), device=h2_2d.device, dtype=h2_2d.dtype) if need_dh2 else None
        dr_2d = torch.empty((n_rows, n_cols), device=res_b.device, dtype=res_b.dtype) if need_dr else None
        num_groups = resolve_dw_groups(n_rows, h1_2d.device) if (need_dw or need_dscalar) else n_rows
        pdw = torch.empty((3, num_groups, n_cols), device=h1_2d.device, dtype=torch.float32) if need_dw else None
        pdscalar = torch.empty((num_groups,), device=h1_2d.device, dtype=torch.float32) if need_dscalar else None

        dh1_b = dh1_2d if dh1_2d is not None else h1_2d
        dh2_b = dh2_2d if dh2_2d is not None else h2_2d
        dr_b = dr_2d if dr_2d is not None else res_b
        pdw1_b = pdw[0] if pdw is not None else rstd1
        pdw2_b = pdw[1] if pdw is not None else rstd2
        pdw_ffn_b = pdw[2] if pdw is not None else rstd_m
        pdscalar_b = pdscalar if pdscalar is not None else rstd_m

        ptrs = (
            dout_2d,
            h1_2d,
            h2_2d,
            res_b,
            w1,
            w2,
            w_ffn,
            scalar,
            rstd1,
            rstd2,
            rstd_m,
            dh1_b,
            dh2_b,
            dr_b,
            pdw1_b,
            pdw2_b,
            pdw_ffn_b,
            pdscalar_b,
        )
        dims = (n_rows, n_cols, num_groups, dout_2d.stride(0), h1_2d.stride(0), h2_2d.stride(0), res_b.stride(0))
        _ffn_dual_post_norm_res_scalar_bwd_kernel[(num_groups,)](
            *ptrs,
            *dims,
            BLOCK_N=block,
            COMPUTE_DH1=need_dh1,
            COMPUTE_DH2=need_dh2,
            COMPUTE_DR=need_dr,
            COMPUTE_DW=need_dw,
            COMPUTE_DSCALAR=need_dscalar,
            num_warps=num_warps,
        )
        dw1, dw2, dw_ffn = (
            reduce_stacked_pdw(pdw, (w1, w2, w_ffn), (need_dw1, need_dw2, need_dw_ffn))
            if pdw is not None
            else (None, None, None)
        )
        return (
            dh1_2d.view(ctx.shape) if dh1_2d is not None else None,
            dh2_2d.view(ctx.shape) if dh2_2d is not None else None,
            dr_2d.view(ctx.shape) if dr_2d is not None else None,
            dw1,
            dw2,
            dw_ffn,
            pdscalar.sum().reshape(ctx.scalar_shape).to(scalar.dtype)
            if (need_dscalar and pdscalar is not None)
            else None,
            None,
        )


def _ffn_dual_post_norm_res_scalar_eager(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    a = rms_norm_gemma_eager(h1, w_post1, eps)
    b = rms_norm_gemma_eager(h2, w_post2, eps)
    c = rms_norm_gemma_eager(a + b, w_post_ffn, eps)
    return (residual + c) * layer_scalar


def fused_ffn_dual_post_norm_res_scalar(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Single-pass Gemma 4 dual post-FFN RMSNorms, merge RMSNorm, residual add, and ``layer_scalar`` multiply.
    Recomputes intermediate norms in registers during backward, avoiding four ``[B, S, H]`` saved activations."""
    _require_matching(h1, h2, "h1", "h2")
    _require_matching(h1, residual, "h1", "residual")
    _require_norm_shapes(h1, w_post1, "fused_ffn_dual_post_norm_res_scalar (w_post1)")
    _require_norm_shapes(h2, w_post2, "fused_ffn_dual_post_norm_res_scalar (w_post2)")
    _require_norm_shapes(h1, w_post_ffn, "fused_ffn_dual_post_norm_res_scalar (w_post_ffn)")
    _require_scalar(layer_scalar, h1.device, "fused_ffn_dual_post_norm_res_scalar")
    eps_f = float(eps)
    if (
        is_triton_eligible(h1, h2, residual, w_post1, w_post2, w_post_ffn, layer_scalar)
        and h1.dtype == h2.dtype == residual.dtype
        and 0 < h1.shape[-1] <= _MAX_SINGLE_BLOCK
    ):
        return _FusedFfnDualPostNormResScalar.apply(
            h1, h2, residual, w_post1, w_post2, w_post_ffn, layer_scalar, eps_f
        )
    return _ffn_dual_post_norm_res_scalar_eager(h1, h2, residual, w_post1, w_post2, w_post_ffn, layer_scalar, eps_f)


# --------------------------------------------------------------------------------------------------------------------
# 3. Fused Gemma 4 Router Softmax + Top-K + Renorm + Per-Expert Scale
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _router_topk_fwd_kernel(
    logits_ptr,
    scale_ptr,
    weights_ptr,
    idx_ptr,
    r_topk_ptr,
    n_experts,
    stride_logits,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    e_cols = tl.arange(0, BLOCK_E)
    e_mask = e_cols < n_experts

    z = tl.load(logits_ptr + row * stride_logits + e_cols, mask=e_mask, other=-float("inf")).to(tl.float32)
    z_max = tl.max(z, axis=0)
    exps = tl.where(e_mask, tl.exp(z - z_max), 0.0)
    probs = exps / tl.sum(exps, axis=0)

    # Mask out-of-range slots strictly below valid probabilities (>= 0.0) and picked slots at -1.0.
    work = tl.where(e_mask, probs, -2.0)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K
    idxs = tl.zeros((BLOCK_K,), dtype=tl.int64)
    vals = tl.zeros((BLOCK_K,), dtype=tl.float32)
    sum_p = tl.full([], 0.0, tl.float32)
    for j in tl.static_range(TOP_K):
        idx_j = tl.argmax(work, axis=0, tie_break_left=True)
        idx_j = tl.maximum(0, tl.minimum(idx_j, n_experts - 1))
        val_j = tl.sum(tl.where(e_cols == idx_j, work, 0.0), axis=0)
        sum_p += val_j
        idxs = tl.where(k_offs == j, idx_j.to(tl.int64), idxs)
        vals = tl.where(k_offs == j, val_j, vals)
        work = tl.where(e_cols == idx_j, -1.0, work)

    inv_sum = 1.0 / sum_p
    r_vals = vals * inv_sum
    tl.store(idx_ptr + row * TOP_K + k_offs, idxs, mask=k_mask)
    tl.store(r_topk_ptr + row * TOP_K + k_offs, r_vals, mask=k_mask)
    idxs_clamped = tl.maximum(0, tl.minimum(idxs, n_experts - 1))
    scales = tl.load(scale_ptr + idxs_clamped, mask=k_mask, other=0.0).to(tl.float32)
    tl.store(weights_ptr + row * TOP_K + k_offs, (r_vals * scales).to(weights_ptr.dtype.element_ty), mask=k_mask)


@triton_jit(do_not_specialize=["n_rows", "num_groups"])
def _router_topk_bwd_kernel(
    grad_w_ptr,
    idx_ptr,
    r_topk_ptr,
    scale_ptr,
    dlogits_ptr,
    pdscale_ptr,
    n_rows,
    n_experts,
    num_groups,
    stride_grad,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE_DLOGITS: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    e_cols = tl.arange(0, BLOCK_E)
    e_mask = e_cols < n_experts
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K
    dlogits_dtype = dlogits_ptr.dtype.element_ty
    dscale_acc = tl.zeros((BLOCK_E,), dtype=tl.float32) if COMPUTE_DSCALE else 0.0

    for row_i in range(pid, n_rows, num_groups):
        row = z64 + row_i
        # Because top-k renorm r = p_I / sum(p_I) is homogeneous of degree 0 in p, the full-softmax
        # baseline sum_i p_i * dp_i vanishes identically: dz[idx_j] = r_j * (dr_j - sum_m r_m * dr_m).
        c_renorm = tl.full([], 0.0, tl.float32)
        if COMPUTE_DLOGITS:
            idxs = tl.load(idx_ptr + row * TOP_K + k_offs, mask=k_mask, other=0).to(tl.int64)
            idxs = tl.maximum(0, tl.minimum(idxs, n_experts - 1))
            r_k = tl.load(r_topk_ptr + row * TOP_K + k_offs, mask=k_mask, other=0.0)
            g_k = tl.load(grad_w_ptr + row * stride_grad + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            s_k = tl.load(scale_ptr + idxs, mask=k_mask, other=0.0).to(tl.float32)
            c_renorm = tl.sum((g_k * s_k) * r_k, axis=0)

        dz_row = tl.zeros((BLOCK_E,), dtype=tl.float32) if COMPUTE_DLOGITS else 0.0
        for j in tl.static_range(TOP_K):
            idx_j = tl.load(idx_ptr + row * TOP_K + j).to(tl.int64)
            idx_j = tl.maximum(0, tl.minimum(idx_j, n_experts - 1)).to(tl.int32)
            r_j = tl.load(r_topk_ptr + row * TOP_K + j)
            g_j = tl.load(grad_w_ptr + row * stride_grad + j).to(tl.float32)
            if COMPUTE_DSCALE:
                dscale_acc += tl.where(e_cols == idx_j, g_j * r_j, 0.0)
            if COMPUTE_DLOGITS:
                s_j = tl.load(scale_ptr + idx_j).to(tl.float32)
                dz_j = r_j * (g_j * s_j - c_renorm)
                dz_row += tl.where(e_cols == idx_j, dz_j, 0.0)

        if COMPUTE_DLOGITS:
            tl.store(dlogits_ptr + row * n_experts + e_cols, dz_row.to(dlogits_dtype), mask=e_mask)

    if COMPUTE_DSCALE:
        tl.store(pdscale_ptr + pid.to(tl.int64) * n_experts + e_cols, dscale_acc, mask=e_mask)


class _FusedGemma4RouterTopK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, logits: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int, out_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape, dev = logits.shape, logits.device
        logits_2d = _as_2d(logits)
        scale = per_expert_scale.contiguous()
        n_rows, n_experts = logits_2d.shape
        weights_2d = torch.empty((n_rows, top_k), device=dev, dtype=out_dtype)
        idx_2d = torch.empty((n_rows, top_k), device=dev, dtype=torch.int64)
        r_topk_2d = torch.empty((n_rows, top_k), device=dev, dtype=torch.float32)
        if n_rows > 0:
            block_e = max(triton.next_power_of_2(max(n_experts, 1)), 16)
            block_k = max(triton.next_power_of_2(max(top_k, 1)), 16)
            num_warps = 2 if block_e <= 128 else (4 if block_e <= 512 else 8)
            _router_topk_fwd_kernel[(n_rows,)](
                logits_2d,
                scale,
                weights_2d,
                idx_2d,
                r_topk_2d,
                n_experts,
                logits_2d.stride(0),
                TOP_K=top_k,
                BLOCK_E=block_e,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        ctx.mark_non_differentiable(idx_2d)
        ctx.save_for_backward(idx_2d, r_topk_2d, scale)
        ctx.logits_shape = shape
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        return weights_2d.view(*shape[:-1], top_k), idx_2d.view(*shape[:-1], top_k)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights: torch.Tensor | None, _grad_idx: torch.Tensor | None = None):
        idx_2d, r_topk_2d, scale = ctx.saved_tensors
        need_dlogits, need_dscale = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_weights is None or not (need_dlogits or need_dscale):
            return None, None, None, None
        n_rows = idx_2d.shape[0]
        n_experts = scale.shape[0]
        if n_rows == 0:
            return (
                torch.empty(ctx.logits_shape, device=scale.device, dtype=ctx.logits_dtype) if need_dlogits else None,
                torch.zeros_like(scale) if need_dscale else None,
                None,
                None,
            )
        grad_2d = _as_2d(grad_weights)
        block_e = max(triton.next_power_of_2(max(n_experts, 1)), 16)
        block_k = max(triton.next_power_of_2(max(ctx.top_k, 1)), 16)
        num_warps = 2 if block_e <= 128 else (4 if block_e <= 512 else 8)
        num_groups = resolve_dw_groups(n_rows, scale.device) if need_dscale else n_rows
        dlogits_2d = (
            torch.empty((n_rows, n_experts), device=scale.device, dtype=ctx.logits_dtype) if need_dlogits else None
        )
        pdscale = (
            torch.empty((num_groups, n_experts), device=scale.device, dtype=torch.float32) if need_dscale else None
        )
        dlogits_b = dlogits_2d if dlogits_2d is not None else grad_2d
        pdscale_b = pdscale if pdscale is not None else r_topk_2d
        _router_topk_bwd_kernel[(num_groups,)](
            grad_2d,
            idx_2d,
            r_topk_2d,
            scale,
            dlogits_b,
            pdscale_b,
            n_rows,
            n_experts,
            num_groups,
            grad_2d.stride(0),
            TOP_K=ctx.top_k,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            COMPUTE_DLOGITS=need_dlogits,
            COMPUTE_DSCALE=need_dscale,
            num_warps=num_warps,
        )
        return (
            dlogits_2d.view(ctx.logits_shape) if dlogits_2d is not None else None,
            pdscale.sum(dim=0).to(scale.dtype) if pdscale is not None else None,
            None,
            None,
        )


def _router_topk_eager(
    logits: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int, out_dtype: torch.dtype
) -> tuple[None, torch.Tensor, torch.Tensor]:
    wdtype = _work_dtype(logits.dtype)
    probs = torch.softmax(logits.to(wdtype), dim=-1)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = (top_k_weights * per_expert_scale[top_k_index].to(wdtype)).to(out_dtype)
    return None, top_k_weights, top_k_index


def fused_gemma4_router_topk(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[None, torch.Tensor, torch.Tensor]:
    """Fused fp32 softmax, top-k, renormalization, and ``per_expert_scale`` multiply for ``Gemma4TextRouter``.
    Returns ``(None, top_k_weights, top_k_index)`` so the unused ``[N, E]`` softmax tensor is never materialized."""
    _require_norm_shapes(logits, per_expert_scale, "fused_gemma4_router_topk")
    n_experts = logits.shape[-1]
    if top_k < 1 or top_k > n_experts:
        raise ValueError(f"fused_gemma4_router_topk: top_k={top_k} out of range [1, {n_experts}]")
    target_dtype = torch.promote_types(logits.dtype, per_expert_scale.dtype) if out_dtype is None else out_dtype
    if (
        is_triton_eligible(logits, per_expert_scale)
        and target_dtype in SUPPORTED_DTYPES
        and n_experts <= _MAX_ROUTER_EXPERTS
        and top_k <= _MAX_ROUTER_TOPK
    ):
        top_k_weights, top_k_index = _FusedGemma4RouterTopK.apply(logits, per_expert_scale, int(top_k), target_dtype)
        return None, top_k_weights, top_k_index
    return _router_topk_eager(logits, per_expert_scale, int(top_k), target_dtype)


# --------------------------------------------------------------------------------------------------------------------
# 4. Fused Gemma 4 Router Top-K Renorm + Per-Expert Scale (Zero-Atomic Backward)
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _router_renorm_scale_fwd_kernel(
    probs_ptr,
    idx_ptr,
    scale_ptr,
    weights_ptr,
    r_topk_ptr,
    inv_s_ptr,
    n_experts,
    stride_probs,
    stride_idx,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K

    p = tl.load(probs_ptr + row * stride_probs + k_offs, mask=k_mask, other=0.0).to(tl.float32)
    idxs = tl.load(idx_ptr + row * stride_idx + k_offs, mask=k_mask, other=0).to(tl.int64)
    idxs = tl.maximum(0, tl.minimum(idxs, n_experts - 1))

    s = tl.sum(p, axis=0)
    nonzero = s != 0.0
    safe_s = tl.where(nonzero, s, 1.0)
    r = tl.where(k_mask & nonzero, p / safe_s, 0.0)
    inv_s = tl.where(nonzero, 1.0 / safe_s, 0.0)

    tl.store(r_topk_ptr + row * TOP_K + k_offs, r, mask=k_mask)
    tl.store(inv_s_ptr + row, inv_s)
    scales = tl.load(scale_ptr + idxs, mask=k_mask, other=0.0).to(tl.float32)
    tl.store(weights_ptr + row * TOP_K + k_offs, (r * scales).to(weights_ptr.dtype.element_ty), mask=k_mask)


@triton_jit(do_not_specialize=["n_rows", "num_groups"])
def _router_renorm_scale_bwd_kernel(
    grad_w_ptr,
    idx_ptr,
    r_topk_ptr,
    inv_s_ptr,
    scale_ptr,
    dp_ptr,
    pdscale_ptr,
    n_rows,
    n_experts,
    num_groups,
    stride_grad,
    stride_idx,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE_DP: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    e_cols = tl.arange(0, BLOCK_E)
    e_mask = e_cols < n_experts
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K
    dp_dtype = dp_ptr.dtype.element_ty
    dscale_acc = tl.zeros((BLOCK_E,), dtype=tl.float32) if COMPUTE_DSCALE else 0.0

    for row_i in range(pid, n_rows, num_groups):
        row = z64 + row_i
        if COMPUTE_DP:
            idxs = tl.load(idx_ptr + row * stride_idx + k_offs, mask=k_mask, other=0).to(tl.int64)
            idxs = tl.maximum(0, tl.minimum(idxs, n_experts - 1))
            r_k = tl.load(r_topk_ptr + row * TOP_K + k_offs, mask=k_mask, other=0.0)
            g_k = tl.load(grad_w_ptr + row * stride_grad + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            sc_k = tl.load(scale_ptr + idxs, mask=k_mask, other=0.0).to(tl.float32)
            inv_s = tl.load(inv_s_ptr + row)
            d_r = g_k * sc_k
            dot = tl.sum(d_r * r_k, axis=0)
            d_p = (d_r - dot) * inv_s
            tl.store(dp_ptr + row * TOP_K + k_offs, d_p.to(dp_dtype), mask=k_mask)

        if COMPUTE_DSCALE:
            for j in tl.static_range(TOP_K):
                idx_j = tl.load(idx_ptr + row * stride_idx + j).to(tl.int64)
                idx_j = tl.maximum(0, tl.minimum(idx_j, n_experts - 1)).to(tl.int32)
                r_j = tl.load(r_topk_ptr + row * TOP_K + j)
                g_j = tl.load(grad_w_ptr + row * stride_grad + j).to(tl.float32)
                dscale_acc += tl.where(e_cols == idx_j, g_j * r_j, 0.0)

    if COMPUTE_DSCALE:
        tl.store(pdscale_ptr + pid.to(tl.int64) * n_experts + e_cols, dscale_acc, mask=e_mask)


class _FusedGemma4RouterRenormScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        top_k_probs: torch.Tensor,
        top_k_index: torch.Tensor,
        per_expert_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        shape, dev = top_k_probs.shape, top_k_probs.device
        probs_2d = _as_2d(top_k_probs)
        idx_2d = _as_2d(top_k_index)
        scale = per_expert_scale.contiguous()
        n_rows, top_k = probs_2d.shape
        n_experts = scale.shape[0]
        weights_2d = torch.empty((n_rows, top_k), device=dev, dtype=out_dtype)
        r_topk_2d = torch.empty((n_rows, top_k), device=dev, dtype=torch.float32)
        inv_s = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        if n_rows > 0:
            block_k = max(triton.next_power_of_2(max(top_k, 1)), 16)
            num_warps = 1 if block_k <= 32 else 2
            _router_renorm_scale_fwd_kernel[(n_rows,)](
                probs_2d,
                idx_2d,
                scale,
                weights_2d,
                r_topk_2d,
                inv_s,
                n_experts,
                probs_2d.stride(0),
                idx_2d.stride(0),
                TOP_K=top_k,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        ctx.save_for_backward(idx_2d, r_topk_2d, inv_s, scale)
        ctx.probs_shape = shape
        ctx.probs_dtype = top_k_probs.dtype
        ctx.top_k = top_k
        return weights_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights: torch.Tensor | None):
        idx_2d, r_topk_2d, inv_s, scale = ctx.saved_tensors
        need_dp, need_dscale = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        if grad_weights is None or not (need_dp or need_dscale):
            return None, None, None, None
        n_rows = idx_2d.shape[0]
        n_experts = scale.shape[0]
        if n_rows == 0:
            return (
                torch.empty(ctx.probs_shape, device=scale.device, dtype=ctx.probs_dtype) if need_dp else None,
                None,
                torch.zeros_like(scale) if need_dscale else None,
                None,
            )
        grad_2d = _as_2d(grad_weights)
        block_e = max(triton.next_power_of_2(max(n_experts, 1)), 16)
        block_k = max(triton.next_power_of_2(max(ctx.top_k, 1)), 16)
        num_warps = (
            (2 if block_e <= 128 else (4 if block_e <= 512 else 8)) if need_dscale else (1 if block_k <= 32 else 2)
        )
        num_groups = resolve_dw_groups(n_rows, scale.device) if need_dscale else n_rows
        dp_2d = torch.empty((n_rows, ctx.top_k), device=scale.device, dtype=ctx.probs_dtype) if need_dp else None
        pdscale = (
            torch.empty((num_groups, n_experts), device=scale.device, dtype=torch.float32) if need_dscale else None
        )
        dp_b = dp_2d if dp_2d is not None else grad_2d
        pdscale_b = pdscale if pdscale is not None else r_topk_2d
        _router_renorm_scale_bwd_kernel[(num_groups,)](
            grad_2d,
            idx_2d,
            r_topk_2d,
            inv_s,
            scale,
            dp_b,
            pdscale_b,
            n_rows,
            n_experts,
            num_groups,
            grad_2d.stride(0),
            idx_2d.stride(0),
            TOP_K=ctx.top_k,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            COMPUTE_DP=need_dp,
            COMPUTE_DSCALE=need_dscale,
            num_warps=num_warps,
        )
        return (
            dp_2d.view(ctx.probs_shape) if dp_2d is not None else None,
            None,
            pdscale.sum(dim=0).to(scale.dtype) if pdscale is not None else None,
            None,
        )


def _router_renorm_scale_eager(
    top_k_probs: torch.Tensor,
    top_k_index: torch.Tensor,
    per_expert_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    wdtype = (
        torch.float64
        if (top_k_probs.dtype == torch.float64 or per_expert_scale.dtype == torch.float64)
        else torch.float32
    )
    p = top_k_probs.to(wdtype)
    s = p.sum(dim=-1, keepdim=True)
    nonzero = s != 0
    safe_s = torch.where(nonzero, s, torch.ones_like(s))
    r = torch.where(nonzero, p / safe_s, torch.zeros_like(p))
    return (r * per_expert_scale[top_k_index.long()].to(wdtype)).to(out_dtype)


def fused_gemma4_router_renorm_scale(
    top_k_probs: torch.Tensor,
    top_k_index: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Atomic-free fused top-k renormalization and ``per_expert_scale`` gather-multiply for ``Gemma4TextRouter``.
    Keeps PyTorch's exact ``softmax`` + ``topk`` untouched while eliminating contended atomic scatter-add backward."""
    if top_k_probs.ndim < 1:
        raise ValueError(
            f"fused_gemma4_router_renorm_scale: top_k_probs must be at least 1D, got shape {tuple(top_k_probs.shape)}"
        )
    _require_matching(top_k_probs, top_k_index, "top_k_probs", "top_k_index")
    if per_expert_scale.ndim != 1:
        raise ValueError(
            f"fused_gemma4_router_renorm_scale: per_expert_scale must be 1D, got shape {tuple(per_expert_scale.shape)}"
        )
    if per_expert_scale.device != top_k_probs.device:
        raise ValueError(
            f"fused_gemma4_router_renorm_scale: per_expert_scale on {per_expert_scale.device} "
            f"does not match top_k_probs on {top_k_probs.device}"
        )
    top_k = top_k_probs.shape[-1]
    n_experts = per_expert_scale.shape[0]
    if top_k < 1:
        raise ValueError(f"fused_gemma4_router_renorm_scale: top_k must be >= 1, got {top_k}")
    if n_experts < 1:
        raise ValueError(
            f"fused_gemma4_router_renorm_scale: per_expert_scale must be non-empty, "
            f"got shape {tuple(per_expert_scale.shape)}"
        )
    target_dtype = torch.promote_types(top_k_probs.dtype, per_expert_scale.dtype) if out_dtype is None else out_dtype
    if (
        is_triton_eligible(top_k_probs, per_expert_scale)
        and top_k_index.is_cuda
        and type(top_k_index.data) is torch.Tensor
        and top_k_index.dtype in (torch.int64, torch.int32)
        and target_dtype in SUPPORTED_DTYPES
        and n_experts <= _MAX_ROUTER_EXPERTS
        and top_k <= _MAX_ROUTER_TOPK
    ):
        return _FusedGemma4RouterRenormScale.apply(top_k_probs, top_k_index, per_expert_scale, target_dtype)
    return _router_renorm_scale_eager(top_k_probs, top_k_index, per_expert_scale, target_dtype)


# --------------------------------------------------------------------------------------------------------------------
# 5. Standalone Fused Gemma 4 RMSNorm (Zero-Atomic Deterministic Backward)
# --------------------------------------------------------------------------------------------------------------------


@triton_jit
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_cols,
    stride_x,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    y_dtype = y_ptr.dtype.element_ty

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * n_cols + cols, (x * rstd * w).to(y_dtype), mask=mask)


@triton_jit(do_not_specialize=["n_rows", "num_groups"])
def _rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    pdw_ptr,
    n_rows,
    n_cols,
    num_groups,
    stride_dy,
    stride_x,
    BLOCK_N: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    dx_dtype = dx_ptr.dtype.element_ty

    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32) if COMPUTE_DW else 0.0
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DX else 0.0

    for row_i in range(pid, n_rows, num_groups):
        row = z64 + row_i
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        if COMPUTE_DW:
            dw_acc += dy * x_hat
        if COMPUTE_DX:
            dx = _rms_dx(dy, x_hat, w, rstd, n_cols)
            tl.store(dx_ptr + row * n_cols + cols, dx.to(dx_dtype), mask=mask)

    if COMPUTE_DW:
        tl.store(pdw_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=mask)


class _FusedGemma4RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape, dev, act_dtype = x.shape, x.device, x.dtype
        x_2d = _as_2d(x)
        w = weight.contiguous()
        n_rows, n_cols = x_2d.shape
        y_2d = torch.empty((n_rows, n_cols), device=dev, dtype=act_dtype)
        rstd = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        if n_rows > 0:
            block, num_warps = _norm_launch_config(n_cols)
            _rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                w,
                y_2d,
                rstd,
                n_cols,
                x_2d.stride(0),
                float(eps),
                BLOCK_N=block,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_2d, w, rstd)
        ctx.shape = shape
        return y_2d.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor | None):
        x_2d, w, rstd = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_y is None or not (need_dx or need_dw):
            return None, None, None
        n_rows, n_cols = x_2d.shape
        if n_rows == 0:
            return (
                torch.empty(ctx.shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None,
                torch.zeros_like(w) if need_dw else None,
                None,
            )
        dy_2d = _as_2d(grad_y)
        block, num_warps = _norm_launch_config(n_cols)
        dx_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
        num_groups = resolve_dw_groups(n_rows, x_2d.device) if need_dw else n_rows
        pdw = torch.empty((num_groups, n_cols), device=x_2d.device, dtype=torch.float32) if need_dw else None
        dx_b = dx_2d if dx_2d is not None else x_2d
        pdw_b = pdw if pdw is not None else rstd
        _rms_norm_bwd_kernel[(num_groups,)](
            dy_2d,
            x_2d,
            w,
            rstd,
            dx_b,
            pdw_b,
            n_rows,
            n_cols,
            num_groups,
            dy_2d.stride(0),
            x_2d.stride(0),
            BLOCK_N=block,
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            num_warps=num_warps,
        )
        return (
            dx_2d.view(ctx.shape) if dx_2d is not None else None,
            pdw.sum(dim=0).to(w.dtype) if pdw is not None else None,
            None,
        )


def fused_gemma4_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Gemma 4 RMSNorm (standard ``weight``, not ``1 + weight``) with deterministic zero-atomic backward."""
    _require_norm_shapes(x, weight, "fused_gemma4_rms_norm")
    eps_f = float(eps)
    if is_triton_eligible(x, weight) and 0 < x.shape[-1] <= _MAX_SINGLE_BLOCK:
        return _FusedGemma4RMSNorm.apply(x, weight, eps_f)
    return rms_norm_gemma_eager(x, weight, eps_f)


# --------------------------------------------------------------------------------------------------------------------
# Load-Time Kernel Warm-Up
# --------------------------------------------------------------------------------------------------------------------


def warm_gemma4_norm_kernels(
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    num_experts: int = 128,
    top_k: int = 8,
    norm_dtype: torch.dtype | None = None,
    scalar_dtype: torch.dtype | None = None,
    warm_router: bool = False,
    warm_router_pre: bool = True,
) -> None:
    """Pre-compile every Gemma 4 Triton norm/router kernel variant (forward and backward, trainable and frozen
    weights/scalar, layer 0 and inner layers) on ``device`` so nothing compiles mid-step. Rank-local."""
    if not HAS_TRITON or device.type != "cuda" or not torch.cuda.is_available():
        return
    if dtype not in SUPPORTED_DTYPES or not (0 < hidden_size <= _MAX_SINGLE_BLOCK):
        return
    w_dtype = norm_dtype if (norm_dtype is not None and norm_dtype in SUPPORTED_DTYPES) else dtype
    s_dtype = scalar_dtype if (scalar_dtype is not None and scalar_dtype in SUPPORTED_DTYPES) else w_dtype

    def _zeros(shape, dt, req_grad=True):
        return torch.zeros(shape, device=device, dtype=dt, requires_grad=req_grad)

    with torch.inference_mode(False), torch.enable_grad():
        for x_grad, w_grad in ((True, False), (True, True), (False, True)):
            x_norm = _zeros((2, hidden_size), dtype, x_grad)
            w_norm = _zeros((hidden_size,), w_dtype, w_grad)
            y_norm = fused_gemma4_rms_norm(x_norm, w_norm, 1e-6)
            targets = (*((x_norm,) if x_grad else ()), *((w_norm,) if w_grad else ()))
            torch.autograd.grad(y_norm, targets, torch.ones_like(y_norm))

        for w_grad in (False, True):
            w_post = _zeros((hidden_size,), w_dtype, w_grad)
            w_pre1 = _zeros((hidden_size,), w_dtype, w_grad)
            w_pre2 = _zeros((hidden_size,), w_dtype, w_grad)
            for r_grad in (True, False):
                attn_out = _zeros((2, hidden_size), dtype)
                res = _zeros((2, hidden_size), dtype, r_grad)
                res_new, y1, y2 = fused_post_attn_res_dual_pre_ffn(attn_out, res, w_post, w_pre1, w_pre2, 1e-6)
                targets = (attn_out, *((res,) if r_grad else ()), *((w_post, w_pre1, w_pre2) if w_grad else ()))
                torch.autograd.grad(
                    (res_new, y1, y2), targets, (torch.ones_like(res_new), torch.ones_like(y1), torch.ones_like(y2))
                )

            if warm_router_pre:
                w_router = _zeros((hidden_size,), w_dtype, w_grad)
                root_scale = hidden_size**-0.5
                for r_grad in (True, False):
                    attn_out = _zeros((2, hidden_size), dtype)
                    res = _zeros((2, hidden_size), dtype, r_grad)
                    res_new, y1, y2, r_in = fused_post_attn_res_dual_pre_ffn_router(
                        attn_out, res, w_post, w_pre1, w_pre2, w_router, root_scale, 1e-6
                    )
                    targets = (
                        attn_out,
                        *((res,) if r_grad else ()),
                        *((w_post, w_pre1, w_pre2, w_router) if w_grad else ()),
                    )
                    torch.autograd.grad(
                        (res_new, y1, y2, r_in),
                        targets,
                        (torch.ones_like(res_new), torch.ones_like(y1), torch.ones_like(y2), torch.ones_like(r_in)),
                    )

            w_p1 = _zeros((hidden_size,), w_dtype, w_grad)
            w_p2 = _zeros((hidden_size,), w_dtype, w_grad)
            w_ffn = _zeros((hidden_size,), w_dtype, w_grad)
            for s_grad in (False, True):
                h1 = _zeros((2, hidden_size), dtype)
                h2 = _zeros((2, hidden_size), dtype)
                res = _zeros((2, hidden_size), dtype)
                scalar = torch.ones((1,), device=device, dtype=s_dtype, requires_grad=s_grad)
                out = fused_ffn_dual_post_norm_res_scalar(h1, h2, res, w_p1, w_p2, w_ffn, scalar, 1e-6)
                targets = (
                    h1,
                    h2,
                    res,
                    *((w_p1, w_p2, w_ffn) if w_grad else ()),
                    *((scalar,) if s_grad else ()),
                )
                torch.autograd.grad(out, targets, torch.ones_like(out))

        if 0 < top_k <= num_experts <= _MAX_ROUTER_EXPERTS and top_k <= _MAX_ROUTER_TOPK:
            idx = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0).expand(2, top_k).contiguous()
            for p_grad, s_grad in ((True, False), (True, True), (False, True)):
                p = torch.full((2, top_k), 1.0 / top_k, device=device, dtype=torch.float32, requires_grad=p_grad)
                scale = torch.ones((num_experts,), device=device, dtype=w_dtype, requires_grad=s_grad)
                weights = fused_gemma4_router_renorm_scale(p, idx, scale, out_dtype=torch.float32)
                targets = (*((p,) if p_grad else ()), *((scale,) if s_grad else ()))
                torch.autograd.grad(weights, targets, torch.ones_like(weights))

        if (
            (warm_router or gemma4_fused_router_enabled())
            and 0 < top_k <= num_experts <= _MAX_ROUTER_EXPERTS
            and top_k <= _MAX_ROUTER_TOPK
        ):
            default_out_dtype = torch.promote_types(dtype, w_dtype)
            router_out_dtypes = (
                (default_out_dtype,) if default_out_dtype == torch.float32 else (default_out_dtype, torch.float32)
            )
            for out_dt in router_out_dtypes:
                for s_grad in (False, True):
                    logits = _zeros((2, num_experts), dtype)
                    scale = torch.ones((num_experts,), device=device, dtype=w_dtype, requires_grad=s_grad)
                    _, weights, _ = fused_gemma4_router_topk(logits, scale, top_k, out_dtype=out_dt)
                    torch.autograd.grad(weights, (logits, scale) if s_grad else (logits,), torch.ones_like(weights))
