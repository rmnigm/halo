#!/usr/bin/env python
"""GPU parity, VRAM savings, zero-spill, warmup compile-stability, and microbenchmark verification for Gemma 4 fused
norm and router kernels at H=2816, E=128, k=8 across N=2048, 8192, 16384 in bf16."""

from __future__ import annotations

import gc
import statistics

import torch
import torch.nn.functional as F

from halo.kernels import gemma4_norms as kernels
from halo.kernels.gemma4_norms import (
    fused_ffn_dual_post_norm_res_scalar,
    fused_gemma4_rms_norm,
    fused_gemma4_router_renorm_scale,
    fused_gemma4_router_topk,
    fused_post_attn_res_dual_pre_ffn,
    fused_post_attn_res_dual_pre_ffn_router,
    warm_gemma4_norm_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_HIDDEN = 2816
_NUM_EXPERTS = 128
_TOP_K = 8
_EPS = 1e-6
_SEQ_LENS = (2048, 8192, 16384)
_FP32_REL_TOL = 2e-5
_BF16_REL_TOL = 3e-3
_EAGER_ERROR_RATIO_MAX = 2.0
_BENCH_WARMUP = 5
_BENCH_ITERS = 20


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float = _EPS) -> torch.Tensor:
    wdtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wdtype)
    rstd = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * rstd
    if w is not None:
        normed = normed * w.to(wdtype)
    return normed.to(x.dtype)


def _ref_post_attn_res_dual_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = _ref_rms_norm(attn_out, w_post)
    res_new = residual + p
    return res_new, _ref_rms_norm(res_new, w_pre1), _ref_rms_norm(res_new, w_pre2)


def _ref_post_attn_res_dual_pre_ffn_router(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    w_router: torch.Tensor,
    router_root_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res_new, y1, y2 = _ref_post_attn_res_dual_pre_ffn(attn_out, residual, w_post, w_pre1, w_pre2)
    r_normed = _ref_rms_norm(res_new, None)
    wdtype = torch.float64 if res_new.dtype == torch.float64 else torch.float32
    r_scaled = (r_normed.to(wdtype) * w_router.to(wdtype)).to(res_new.dtype)
    router_in = (r_scaled.to(wdtype) * router_root_scale).to(res_new.dtype)
    return res_new, y1, y2, router_in


def _ref_ffn_dual_post_norm_res_scalar(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_p1: torch.Tensor,
    w_p2: torch.Tensor,
    w_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
) -> torch.Tensor:
    a = _ref_rms_norm(h1, w_p1)
    b = _ref_rms_norm(h2, w_p2)
    c = _ref_rms_norm(a + b, w_ffn)
    return (residual + c) * layer_scalar


def _ref_router_topk(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    wdtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    probs = F.softmax(logits.to(wdtype), dim=-1)
    # Use stable descending sort so ties break by lowest index, matching Triton's tie_break_left=True.
    idx = torch.argsort(probs, dim=-1, descending=True, stable=True)[:, :top_k]
    w = probs.gather(-1, idx)
    w = w / w.sum(dim=-1, keepdim=True)
    target_dtype = torch.promote_types(logits.dtype, per_expert_scale.dtype) if out_dtype is None else out_dtype
    return (w * per_expert_scale[idx].to(wdtype)).to(target_dtype), idx


def _ref_router_renorm_scale(
    top_k_probs: torch.Tensor,
    top_k_index: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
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
    target_dtype = torch.promote_types(top_k_probs.dtype, per_expert_scale.dtype) if out_dtype is None else out_dtype
    return (r * per_expert_scale[top_k_index.long()].to(wdtype)).to(target_dtype)


def _iter_compiled_kernels(jit_fn) -> list:
    compiled = []
    device_caches = getattr(jit_fn, "device_caches", None)
    if isinstance(device_caches, dict):
        for entry in device_caches.values():
            sub = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(sub, dict):
                compiled.extend(sub.values())
    if compiled:
        return compiled
    cache = getattr(jit_fn, "cache", None)
    if not isinstance(cache, dict):
        return []
    for entry in cache.values():
        if isinstance(entry, dict):
            compiled.extend(entry.values())
        else:
            compiled.append(entry)
    return compiled


def _total_compiled_count() -> int:
    all_kernels = (
        kernels._rms_norm_fwd_kernel,
        kernels._rms_norm_bwd_kernel,
        kernels._post_attn_res_dual_pre_ffn_fwd_kernel,
        kernels._post_attn_res_dual_pre_ffn_bwd_kernel,
        kernels._ffn_dual_post_norm_res_scalar_fwd_kernel,
        kernels._ffn_dual_post_norm_res_scalar_bwd_kernel,
        kernels._router_topk_fwd_kernel,
        kernels._router_topk_bwd_kernel,
        kernels._router_renorm_scale_fwd_kernel,
        kernels._router_renorm_scale_bwd_kernel,
    )
    return sum(len(_iter_compiled_kernels(k)) for k in all_kernels)


def _assert_bounded(got: torch.Tensor, eager: torch.Tensor, exact: torch.Tensor, tol: float, label: str) -> None:
    assert (got.shape, got.dtype) == (eager.shape, eager.dtype), f"{label}: shape/dtype mismatch"
    err_fused = fro_rel_err(got, exact)
    err_eager = fro_rel_err(eager, exact)
    limit = max(tol, _EAGER_ERROR_RATIO_MAX * err_eager)
    assert err_fused <= limit, f"{label}: fused_err={err_fused:.3e} > limit={limit:.3e} (eager_err={err_eager:.3e})"


def _check_op1_parity(device: torch.device, dtype: torch.dtype, n_rows: int, hidden: int, trainable_w: bool) -> None:
    gen = torch.Generator(device=device).manual_seed(101 + n_rows + hidden)
    a0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    r0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    wp0 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.35
    w10 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.55
    w20 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 0.25
    gr0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    g10 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    g20 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, dt):
        a = a0.to(dt).detach().requires_grad_(True)
        r = r0.to(dt).detach().requires_grad_(True)
        wp = wp0.to(dt).detach().requires_grad_(trainable_w)
        w1 = w10.to(dt).detach().requires_grad_(trainable_w)
        w2 = w20.to(dt).detach().requires_grad_(trainable_w)
        rn, y1, y2 = fn(a, r, wp, w1, w2)
        targets = (a, r, *((wp, w1, w2) if trainable_w else ()))
        grads = torch.autograd.grad((rn, y1, y2), targets, (gr0.to(dt), g10.to(dt), g20.to(dt)))
        return (rn, y1, y2), grads

    fused_outs, fused_grads = _run(lambda *x: fused_post_attn_res_dual_pre_ffn(*x, _EPS), dtype)
    eager_outs, eager_grads = _run(_ref_post_attn_res_dual_pre_ffn, dtype)
    exact_outs, exact_grads = _run(_ref_post_attn_res_dual_pre_ffn, torch.float64)
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL

    for name, got, eager, exact in zip(("res_new", "y1", "y2"), fused_outs, eager_outs, exact_outs, strict=True):
        _assert_bounded(got, eager, exact, tol, f"op1[{dtype},N={n_rows},H={hidden}].{name}")
    grad_names = ("d_attn", "d_res", *(("dw_post", "dw_pre1", "dw_pre2") if trainable_w else ()))
    for name, got, eager, exact in zip(grad_names, fused_grads, eager_grads, exact_grads, strict=True):
        _assert_bounded(got, eager, exact, tol, f"op1[{dtype},N={n_rows},H={hidden}].{name}")


def _check_op1_router_parity(
    device: torch.device,
    dtype: torch.dtype,
    n_rows: int,
    hidden: int,
    trainable_w: bool,
    trainable_r: bool = True,
) -> None:
    gen = torch.Generator(device=device).manual_seed(151 + n_rows + hidden)
    root_scale = hidden**-0.5
    a0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    r0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    wp0 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.35
    w10 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.55
    w20 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 0.25
    wr0 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.85
    gr0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    g10 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    g20 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    grtr0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, dt):
        a = a0.to(dt).detach().requires_grad_(True)
        r = r0.to(dt).detach().requires_grad_(trainable_r)
        wp = wp0.to(dt).detach().requires_grad_(trainable_w)
        w1 = w10.to(dt).detach().requires_grad_(trainable_w)
        w2 = w20.to(dt).detach().requires_grad_(trainable_w)
        wr = wr0.to(dt).detach().requires_grad_(trainable_w)
        rn, y1, y2, r_in = fn(a, r, wp, w1, w2, wr, root_scale)
        targets = (a, *((r,) if trainable_r else ()), *((wp, w1, w2, wr) if trainable_w else ()))
        grads = torch.autograd.grad((rn, y1, y2, r_in), targets, (gr0.to(dt), g10.to(dt), g20.to(dt), grtr0.to(dt)))
        return (rn, y1, y2, r_in), grads

    fused_outs, fused_grads = _run(lambda *x: fused_post_attn_res_dual_pre_ffn_router(*x, _EPS), dtype)
    eager_outs, eager_grads = _run(_ref_post_attn_res_dual_pre_ffn_router, dtype)
    exact_outs, exact_grads = _run(_ref_post_attn_res_dual_pre_ffn_router, torch.float64)
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL

    for name, got, eager, exact in zip(
        ("res_new", "y1", "y2", "router_in"), fused_outs, eager_outs, exact_outs, strict=True
    ):
        _assert_bounded(got, eager, exact, tol, f"op1_router[{dtype},N={n_rows},H={hidden}].{name}")
    grad_names = (
        "d_attn",
        *(("d_res",) if trainable_r else ()),
        *(("dw_post", "dw_pre1", "dw_pre2", "dw_router") if trainable_w else ()),
    )
    for name, got, eager, exact in zip(grad_names, fused_grads, eager_grads, exact_grads, strict=True):
        _assert_bounded(got, eager, exact, tol, f"op1_router[{dtype},N={n_rows},H={hidden}].{name}")


def _check_op2_parity(
    device: torch.device,
    dtype: torch.dtype,
    n_rows: int,
    hidden: int,
    trainable_w: bool,
    trainable_scalar: bool,
) -> None:
    gen = torch.Generator(device=device).manual_seed(202 + n_rows + hidden)
    h10 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    h20 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    r0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    w10 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.4
    w20 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 0.3
    wf0 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.6
    s0 = torch.tensor([0.8], device=device, dtype=torch.float32)
    go0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, dt):
        h1 = h10.to(dt).detach().requires_grad_(True)
        h2 = h20.to(dt).detach().requires_grad_(True)
        r = r0.to(dt).detach().requires_grad_(True)
        w1 = w10.to(dt).detach().requires_grad_(trainable_w)
        w2 = w20.to(dt).detach().requires_grad_(trainable_w)
        wf = wf0.to(dt).detach().requires_grad_(trainable_w)
        s = s0.to(dt).detach().requires_grad_(trainable_scalar)
        out = fn(h1, h2, r, w1, w2, wf, s)
        targets = (h1, h2, r, *((w1, w2, wf) if trainable_w else ()), *((s,) if trainable_scalar else ()))
        grads = torch.autograd.grad(out, targets, go0.to(dt))
        return out, grads

    fused_out, fused_grads = _run(lambda *x: fused_ffn_dual_post_norm_res_scalar(*x, _EPS), dtype)
    eager_out, eager_grads = _run(_ref_ffn_dual_post_norm_res_scalar, dtype)
    exact_out, exact_grads = _run(_ref_ffn_dual_post_norm_res_scalar, torch.float64)
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL

    _assert_bounded(fused_out, eager_out, exact_out, tol, f"op2[{dtype},N={n_rows},H={hidden}].out")
    grad_names = (
        "d_h1",
        "d_h2",
        "d_res",
        *(("dw1", "dw2", "dw_ffn") if trainable_w else ()),
        *(("d_scalar",) if trainable_scalar else ()),
    )
    for name, got, eager, exact in zip(grad_names, fused_grads, eager_grads, exact_grads, strict=True):
        _assert_bounded(got, eager, exact, tol, f"op2[{dtype},N={n_rows},H={hidden}].{name}")


def _check_router_parity(
    device: torch.device,
    dtype: torch.dtype,
    n_rows: int,
    trainable_scale: bool,
    *,
    out_dtype: torch.dtype | None = None,
) -> None:
    gen = torch.Generator(device=device).manual_seed(303 + n_rows)
    logits0 = torch.randn((n_rows, _NUM_EXPERTS), generator=gen, device=device, dtype=torch.float32) * 2.5
    scale0 = torch.randn((_NUM_EXPERTS,), generator=gen, device=device, dtype=torch.float32) * 0.25 + 1.0
    gw0 = torch.randn((n_rows, _TOP_K), generator=gen, device=device, dtype=torch.float32)

    def _run_fused(dt, out_dt):
        z = logits0.to(dt).detach().requires_grad_(True)
        s = scale0.to(dt).detach().requires_grad_(trainable_scale)
        probs, w, idx = fused_gemma4_router_topk(z, s, _TOP_K, out_dtype=out_dt)
        assert probs is None
        targets = (z, s) if trainable_scale else (z,)
        return w, idx, torch.autograd.grad(w, targets, gw0.to(w.dtype))

    def _run_ref(dt, out_dt):
        z = logits0.to(dt).detach().requires_grad_(True)
        s = scale0.to(dt).detach().requires_grad_(trainable_scale)
        w, idx = _ref_router_topk(z, s, _TOP_K, out_dtype=out_dt)
        targets = (z, s) if trainable_scale else (z,)
        return w, idx, torch.autograd.grad(w, targets, gw0.to(w.dtype))

    wf, idxf, gradsf = _run_fused(dtype, out_dtype)
    wr, idxr, gradsr = _run_ref(dtype, out_dtype)
    we, _, gradse = _run_ref(torch.float64, torch.float64)
    assert torch.equal(idxf, idxr), f"router[{dtype},out={out_dtype},N={n_rows}]: top_k_index mismatch"
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL
    _assert_bounded(wf, wr, we, tol, f"router[{dtype},out={out_dtype},N={n_rows}].weights")
    for name, got, eager, exact in zip(("d_logits", "d_scale")[: len(gradsf)], gradsf, gradsr, gradse, strict=True):
        _assert_bounded(got, eager, exact, tol, f"router[{dtype},out={out_dtype},N={n_rows}].{name}")


def _check_rms_norm_parity(
    device: torch.device,
    dtype: torch.dtype,
    n_rows: int,
    hidden: int,
    trainable_x: bool,
    trainable_w: bool,
    *,
    weight_dtype: torch.dtype | None = None,
) -> None:
    w_dt = dtype if weight_dtype is None else weight_dtype
    gen = torch.Generator(device=device).manual_seed(404 + n_rows + hidden)
    x0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)
    w0 = torch.randn((hidden,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.4
    gy0 = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, x_dt, wt_dt):
        x = x0.to(x_dt).detach().requires_grad_(trainable_x)
        w = w0.to(wt_dt).detach().requires_grad_(trainable_w)
        y = fn(x, w)
        targets = (*((x,) if trainable_x else ()), *((w,) if trainable_w else ()))
        grads = torch.autograd.grad(y, targets, gy0.to(y.dtype))
        return y, grads

    yf, gradsf = _run(lambda xi, wi: fused_gemma4_rms_norm(xi, wi, _EPS), dtype, w_dt)
    yr, gradsr = _run(_ref_rms_norm, dtype, w_dt)
    ye, gradse = _run(_ref_rms_norm, torch.float64, torch.float64)
    tol = _FP32_REL_TOL if (dtype == torch.float32 and w_dt == torch.float32) else _BF16_REL_TOL
    label = f"rms_norm[{dtype},w={w_dt},N={n_rows},H={hidden},gx={trainable_x},gw={trainable_w}]"
    _assert_bounded(yf, yr, ye, tol, f"{label}.y")
    grad_names = (*(("dx",) if trainable_x else ()), *(("dw",) if trainable_w else ()))
    for name, got, eager, exact in zip(grad_names, gradsf, gradsr, gradse, strict=True):
        _assert_bounded(got, eager, exact, tol, f"{label}.{name}")


def _check_router_renorm_scale_parity(
    device: torch.device,
    p_dtype: torch.dtype,
    s_dtype: torch.dtype,
    n_rows: int,
    trainable_p: bool,
    trainable_scale: bool,
    *,
    out_dtype: torch.dtype | None = None,
    idx_dtype: torch.dtype = torch.int64,
    duplicate_indices: bool = False,
    zero_rows: bool = False,
) -> None:
    gen = torch.Generator(device=device).manual_seed(505 + n_rows)
    logits0 = torch.randn((n_rows, _NUM_EXPERTS), generator=gen, device=device, dtype=torch.float32) * 2.0
    probs_full = F.softmax(logits0, dim=-1)
    p0, idx0 = torch.topk(probs_full, k=_TOP_K, dim=-1)
    if duplicate_indices:
        idx0 = torch.randint(0, 4, (n_rows, _TOP_K), generator=gen, device=device, dtype=torch.int64)
    idx = idx0.to(idx_dtype)
    if zero_rows and n_rows >= 2:
        p0 = p0.clone()
        p0[0].zero_()
        p0[1].zero_()
        p0[1, 0] = 0.5
        p0[1, 1] = -0.5
    scale0 = torch.randn((_NUM_EXPERTS,), generator=gen, device=device, dtype=torch.float32) * 0.25 + 1.0
    gw0 = torch.randn((n_rows, _TOP_K), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, p_dt, sc_dt, out_dt):
        p = p0.to(p_dt).detach().requires_grad_(trainable_p)
        s = scale0.to(sc_dt).detach().requires_grad_(trainable_scale)
        w = fn(p, idx, s, out_dtype=out_dt)
        targets = (*((p,) if trainable_p else ()), *((s,) if trainable_scale else ()))
        grads = torch.autograd.grad(w, targets, gw0.to(w.dtype))
        return w, grads

    wf, gradsf = _run(fused_gemma4_router_renorm_scale, p_dtype, s_dtype, out_dtype)
    wr, gradsr = _run(_ref_router_renorm_scale, p_dtype, s_dtype, out_dtype)
    we, gradse = _run(_ref_router_renorm_scale, torch.float64, torch.float64, torch.float64)

    low_prec = torch.bfloat16 in (p_dtype, s_dtype, wf.dtype)
    tol = _BF16_REL_TOL if low_prec else _FP32_REL_TOL
    label = (
        f"router_renorm[{p_dtype},{s_dtype},out={out_dtype},idx={idx_dtype},"
        f"N={n_rows},gp={trainable_p},gs={trainable_scale}]"
    )
    assert torch.isfinite(wf).all(), f"{label}: non-finite output"
    _assert_bounded(wf, wr, we, tol, f"{label}.weights")
    if zero_rows and n_rows >= 2:
        assert torch.equal(wf[0], torch.zeros_like(wf[0]))
        assert torch.equal(wf[1], torch.zeros_like(wf[1]))
    grad_names = (*(("d_probs",) if trainable_p else ()), *(("d_scale",) if trainable_scale else ()))
    for name, got, eager, exact in zip(grad_names, gradsf, gradsr, gradse, strict=True):
        assert torch.isfinite(got).all(), f"{label}.{name}: non-finite grad"
        _assert_bounded(got, eager, exact, tol, f"{label}.{name}")
        if zero_rows and n_rows >= 2 and name == "d_probs":
            assert torch.equal(got[0], torch.zeros_like(got[0]))
            assert torch.equal(got[1], torch.zeros_like(got[1]))


def _measure_fwd_bwd_ms(fn) -> float:
    for _ in range(_BENCH_WARMUP):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(_BENCH_ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def _measure_saved_vram_bytes(fn) -> int:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    delta = torch.cuda.memory_allocated() - base
    del out
    gc.collect()
    torch.cuda.empty_cache()
    return delta


@gpu_test_main(exact_world_size=1)
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}

    def _check_warmup_and_compile_stability():
        warm_gemma4_norm_kernels(
            _HIDDEN,
            torch.bfloat16,
            device,
            num_experts=_NUM_EXPERTS,
            top_k=_TOP_K,
            warm_router=True,
            warm_router_pre=True,
        )
        compiled_after_warmup = _total_compiled_count()
        assert compiled_after_warmup >= 14, (
            f"expected >= 14 compiled kernels after warmup, got {compiled_after_warmup}"
        )
        for n_rows in (2048, 8192):
            _check_rms_norm_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_x=True, trainable_w=True)
            _check_rms_norm_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_x=True, trainable_w=False)
            _check_rms_norm_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_x=False, trainable_w=True)
            _check_op1_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_w=True)
            _check_op1_router_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_w=True)
            _check_op2_parity(device, torch.bfloat16, n_rows, _HIDDEN, trainable_w=True, trainable_scalar=False)
            _check_router_parity(device, torch.bfloat16, n_rows, trainable_scale=True, out_dtype=None)
            _check_router_parity(device, torch.bfloat16, n_rows, trainable_scale=True, out_dtype=torch.float32)
            _check_router_renorm_scale_parity(
                device,
                torch.float32,
                torch.bfloat16,
                n_rows,
                trainable_p=True,
                trainable_scale=True,
                out_dtype=torch.float32,
            )
            _check_router_renorm_scale_parity(
                device,
                torch.float32,
                torch.bfloat16,
                n_rows,
                trainable_p=True,
                trainable_scale=False,
                out_dtype=torch.float32,
            )
        assert _total_compiled_count() == compiled_after_warmup, (
            f"mid-run Triton recompile detected: {compiled_after_warmup} -> {_total_compiled_count()}"
        )

    def _check_zero_register_spills():
        spills = {}
        for name, jit_fn in (
            ("rms_norm_fwd", kernels._rms_norm_fwd_kernel),
            ("rms_norm_bwd", kernels._rms_norm_bwd_kernel),
            ("op1_fwd", kernels._post_attn_res_dual_pre_ffn_fwd_kernel),
            ("op1_bwd", kernels._post_attn_res_dual_pre_ffn_bwd_kernel),
            ("op2_fwd", kernels._ffn_dual_post_norm_res_scalar_fwd_kernel),
            ("op2_bwd", kernels._ffn_dual_post_norm_res_scalar_bwd_kernel),
            ("router_fwd", kernels._router_topk_fwd_kernel),
            ("router_bwd", kernels._router_topk_bwd_kernel),
            ("router_renorm_fwd", kernels._router_renorm_scale_fwd_kernel),
            ("router_renorm_bwd", kernels._router_renorm_scale_bwd_kernel),
        ):
            compiled = _iter_compiled_kernels(jit_fn)
            assert compiled, f"{name}: no compiled kernel found"
            max_spills = max(int(getattr(c, "n_spills", 0)) for c in compiled)
            spills[name] = max_spills
        log(f"  Triton register spills at H={_HIDDEN}, E={_NUM_EXPERTS}, k={_TOP_K}: {spills}")
        assert all(v == 0 for v in spills.values()), f"Triton register spills detected: {spills}"

    def _check_full_parity_matrix():
        for dtype in (torch.float32, torch.bfloat16):
            for hidden in (300, _HIDDEN):
                for trainable_x, trainable_w in ((True, True), (True, False), (False, True)):
                    _check_rms_norm_parity(
                        device, dtype, 128, hidden, trainable_x=trainable_x, trainable_w=trainable_w
                    )
                for trainable_w in (True, False):
                    _check_op1_parity(device, dtype, 128, hidden, trainable_w=trainable_w)
                    _check_op1_router_parity(device, dtype, 128, hidden, trainable_w=trainable_w)
                for trainable_w, trainable_s in ((True, False), (True, True), (False, False)):
                    _check_op2_parity(
                        device, dtype, 128, hidden, trainable_w=trainable_w, trainable_scalar=trainable_s
                    )
            for trainable_s in (True, False):
                for out_dt in (None, torch.float32):
                    _check_router_parity(device, dtype, 128, trainable_scale=trainable_s, out_dtype=out_dt)
        _check_rms_norm_parity(
            device, torch.bfloat16, 128, _HIDDEN, trainable_x=True, trainable_w=True, weight_dtype=torch.float32
        )
        for p_dt, s_dt, out_dt in (
            (torch.float32, torch.bfloat16, torch.float32),
            (torch.float32, torch.float32, None),
            (torch.bfloat16, torch.bfloat16, None),
            (torch.bfloat16, torch.bfloat16, torch.float32),
        ):
            for trainable_p, trainable_s in ((True, True), (True, False), (False, True)):
                _check_router_renorm_scale_parity(
                    device, p_dt, s_dt, 128, trainable_p=trainable_p, trainable_scale=trainable_s, out_dtype=out_dt
                )
        _check_router_renorm_scale_parity(
            device,
            torch.float32,
            torch.bfloat16,
            128,
            trainable_p=True,
            trainable_scale=True,
            out_dtype=torch.float32,
            idx_dtype=torch.int32,
        )
        _check_router_renorm_scale_parity(
            device,
            torch.float32,
            torch.float32,
            128,
            trainable_p=True,
            trainable_scale=True,
            duplicate_indices=True,
        )
        _check_router_renorm_scale_parity(
            device,
            torch.float32,
            torch.float32,
            128,
            trainable_p=True,
            trainable_scale=True,
            zero_rows=True,
        )
        # Empty-batch CUDA paths for standalone RMSNorm and router renorm+scale kernels.
        x_empty = torch.empty((0, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
        w_empty = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        y_empty = fused_gemma4_rms_norm(x_empty, w_empty, _EPS)
        assert y_empty.shape == (0, _HIDDEN)
        dx_e, dw_e = torch.autograd.grad(y_empty, (x_empty, w_empty), torch.empty_like(y_empty))
        assert dx_e.shape == (0, _HIDDEN) and torch.equal(dw_e, torch.zeros_like(w_empty))

        p_empty = torch.empty((0, _TOP_K), device=device, dtype=torch.float32, requires_grad=True)
        idx_empty = torch.empty((0, _TOP_K), device=device, dtype=torch.int64)
        sc_empty = torch.ones((_NUM_EXPERTS,), device=device, dtype=torch.bfloat16, requires_grad=True)
        rw_empty = fused_gemma4_router_renorm_scale(p_empty, idx_empty, sc_empty, out_dtype=torch.float32)
        assert rw_empty.shape == (0, _TOP_K)
        dp_e, dsc_e = torch.autograd.grad(rw_empty, (p_empty, sc_empty), torch.empty_like(rw_empty))
        assert dp_e.shape == (0, _TOP_K) and torch.equal(dsc_e, torch.zeros_like(sc_empty))

        # Clamped index safety against NaN logits when n_experts < BLOCK_E (100 < 128).
        nan_logits = torch.full((4, 100), float("nan"), device=device, dtype=torch.bfloat16, requires_grad=True)
        nan_scale = torch.ones((100,), device=device, dtype=torch.bfloat16, requires_grad=True)
        _, nan_w, nan_idx = fused_gemma4_router_topk(nan_logits, nan_scale, _TOP_K, out_dtype=torch.float32)
        assert int(nan_idx.min().item()) >= 0 and int(nan_idx.max().item()) < 100
        torch.autograd.grad(nan_w, (nan_logits, nan_scale), torch.ones_like(nan_w))
        torch.cuda.synchronize()

        _check_op1_router_parity(device, torch.bfloat16, 128, _HIDDEN, trainable_w=True, trainable_r=False)
        gen = torch.Generator(device=device).manual_seed(707)
        gc_inputs = (
            torch.randn((2, 3, 12), generator=gen, device=device, dtype=torch.float64, requires_grad=True),
            torch.randn((2, 3, 12), generator=gen, device=device, dtype=torch.float64, requires_grad=True),
            (torch.randn((12,), generator=gen, device=device, dtype=torch.float64) * 0.3 + 0.5).requires_grad_(True),
            (torch.randn((12,), generator=gen, device=device, dtype=torch.float64) * 0.3 + 0.4).requires_grad_(True),
            (torch.randn((12,), generator=gen, device=device, dtype=torch.float64) * 0.3 - 0.3).requires_grad_(True),
            (torch.randn((12,), generator=gen, device=device, dtype=torch.float64) * 0.3 + 0.9).requires_grad_(True),
        )
        assert torch.autograd.gradcheck(
            lambda a, r, wp, w1, w2, wr: fused_post_attn_res_dual_pre_ffn_router(a, r, wp, w1, w2, wr, 12**-0.5, _EPS),
            gc_inputs,
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        assert torch.autograd.gradcheck(
            lambda xi, wi: fused_gemma4_rms_norm(xi, wi, _EPS),
            (gc_inputs[0], gc_inputs[2]),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        gc_p = (torch.rand((3, 4), generator=gen, device=device, dtype=torch.float64) + 0.1).requires_grad_(True)
        gc_idx = torch.tensor([[1, 1, 3, 1], [0, 5, 5, 2], [6, 4, 2, 0]], device=device, dtype=torch.int64)
        gc_sc = (torch.randn((7,), generator=gen, device=device, dtype=torch.float64) * 0.3 + 0.9).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda p, sc: fused_gemma4_router_renorm_scale(p, gc_idx, sc),
            (gc_p, gc_sc),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def _check_vram_savings():
        n_rows = 16384
        h1 = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
        h2 = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        w2 = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        wf = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        wr = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        s = torch.ones((1,), device=device, dtype=torch.bfloat16)
        root_scale = _HIDDEN**-0.5

        op1_rtr_eager_bytes = _measure_saved_vram_bytes(
            lambda: _ref_post_attn_res_dual_pre_ffn_router(h1, res, w1, w2, wf, wr, root_scale)
        )
        op1_rtr_fused_bytes = _measure_saved_vram_bytes(
            lambda: fused_post_attn_res_dual_pre_ffn_router(h1, res, w1, w2, wf, wr, root_scale, _EPS)
        )
        op1_rtr_saved_mib = (op1_rtr_eager_bytes - op1_rtr_fused_bytes) / (1024**2)
        metrics["op1_router_saved_mib_16k"] = round(op1_rtr_saved_mib, 2)
        log(
            f"  Op1+router saved activation VRAM at N=16384, H=2816: eager={op1_rtr_eager_bytes / 1024**2:.1f} MiB, "
            f"fused={op1_rtr_fused_bytes / 1024**2:.1f} MiB "
            f"(saved {op1_rtr_saved_mib:.1f} MiB/layer, ~{op1_rtr_saved_mib * 30 / 1024:.2f} GiB/30L)"
        )
        assert op1_rtr_saved_mib > 200.0, (
            f"expected >200 MiB/layer saved for Op1+router at N=16384, got {op1_rtr_saved_mib:.1f} MiB"
        )

        eager_bytes = _measure_saved_vram_bytes(lambda: _ref_ffn_dual_post_norm_res_scalar(h1, h2, res, w1, w2, wf, s))
        fused_bytes = _measure_saved_vram_bytes(
            lambda: fused_ffn_dual_post_norm_res_scalar(h1, h2, res, w1, w2, wf, s, _EPS)
        )
        saved_mib = (eager_bytes - fused_bytes) / (1024**2)
        metrics["op2_saved_mib_16k"] = round(saved_mib, 2)
        log(
            f"  Op2 saved activation VRAM at N=16384, H=2816: eager={eager_bytes / 1024**2:.1f} MiB, "
            f"fused={fused_bytes / 1024**2:.1f} MiB "
            f"(saved {saved_mib:.1f} MiB/layer, ~{saved_mib * 30 / 1024:.2f} GiB/30L)"
        )
        # Eager saves a, b, m, c (~352 MiB at N=16384); fused saves only output + 3 rstd vectors (~88 MiB).
        assert saved_mib > 200.0, f"expected >200 MiB/layer saved at N=16384, got {saved_mib:.1f} MiB"

    def _run_microbench():
        root_scale = _HIDDEN**-0.5
        for n_rows in _SEQ_LENS:
            a = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
            r = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
            h1 = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
            h2 = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
            w = torch.ones((_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
            s = torch.ones((1,), device=device, dtype=torch.bfloat16)
            g = torch.randn((n_rows, _HIDDEN), device=device, dtype=torch.bfloat16)
            z = torch.randn((n_rows, _NUM_EXPERTS), device=device, dtype=torch.bfloat16, requires_grad=True)
            es = torch.ones((_NUM_EXPERTS,), device=device, dtype=torch.bfloat16, requires_grad=True)
            gw_fp32 = torch.randn((n_rows, _TOP_K), device=device, dtype=torch.float32)
            with torch.no_grad():
                p_topk_0, idx_topk = torch.topk(F.softmax(z.float(), dim=-1), k=_TOP_K, dim=-1)
            p_topk = p_topk_0.detach().requires_grad_(True)

            def _rms_eager():
                y = _ref_rms_norm(a, w)
                torch.autograd.grad(y, (a, w), g)

            def _rms_fused():
                y = fused_gemma4_rms_norm(a, w, _EPS)
                torch.autograd.grad(y, (a, w), g)

            def _op1_eager():
                rn, y1, y2 = _ref_post_attn_res_dual_pre_ffn(a, r, w, w, w)
                torch.autograd.grad((rn, y1, y2), (a, r, w), (g, g, g))

            def _op1_fused():
                rn, y1, y2 = fused_post_attn_res_dual_pre_ffn(a, r, w, w, w, _EPS)
                torch.autograd.grad((rn, y1, y2), (a, r, w), (g, g, g))

            def _op1_router_eager():
                rn, y1, y2, r_in = _ref_post_attn_res_dual_pre_ffn_router(a, r, w, w, w, w, root_scale)
                torch.autograd.grad((rn, y1, y2, r_in), (a, r, w), (g, g, g, g))

            def _op1_router_fused():
                rn, y1, y2, r_in = fused_post_attn_res_dual_pre_ffn_router(a, r, w, w, w, w, root_scale, _EPS)
                torch.autograd.grad((rn, y1, y2, r_in), (a, r, w), (g, g, g, g))

            def _op2_eager():
                out = _ref_ffn_dual_post_norm_res_scalar(h1, h2, r, w, w, w, s)
                torch.autograd.grad(out, (h1, h2, r, w), g)

            def _op2_fused():
                out = fused_ffn_dual_post_norm_res_scalar(h1, h2, r, w, w, w, s, _EPS)
                torch.autograd.grad(out, (h1, h2, r, w), g)

            def _router_eager():
                rw, _ = _ref_router_topk(z, es, _TOP_K, out_dtype=torch.float32)
                torch.autograd.grad(rw, (z, es), gw_fp32)

            def _router_fused():
                _, rw, _ = fused_gemma4_router_topk(z, es, _TOP_K, out_dtype=torch.float32)
                torch.autograd.grad(rw, (z, es), gw_fp32)

            def _router_renorm_eager():
                rw = _ref_router_renorm_scale(p_topk, idx_topk, es, out_dtype=torch.float32)
                torch.autograd.grad(rw, (p_topk, es), gw_fp32)

            def _router_renorm_fused():
                rw = fused_gemma4_router_renorm_scale(p_topk, idx_topk, es, out_dtype=torch.float32)
                torch.autograd.grad(rw, (p_topk, es), gw_fp32)

            trms_e, trms_f = _measure_fwd_bwd_ms(_rms_eager), _measure_fwd_bwd_ms(_rms_fused)
            t1_e, t1_f = _measure_fwd_bwd_ms(_op1_eager), _measure_fwd_bwd_ms(_op1_fused)
            t1r_e, t1r_f = _measure_fwd_bwd_ms(_op1_router_eager), _measure_fwd_bwd_ms(_op1_router_fused)
            t2_e, t2_f = _measure_fwd_bwd_ms(_op2_eager), _measure_fwd_bwd_ms(_op2_fused)
            tr_e, tr_f = _measure_fwd_bwd_ms(_router_eager), _measure_fwd_bwd_ms(_router_fused)
            trr_e, trr_f = _measure_fwd_bwd_ms(_router_renorm_eager), _measure_fwd_bwd_ms(_router_renorm_fused)
            metrics[f"rms_norm_speedup_{n_rows}"] = round(trms_e / trms_f, 2)
            metrics[f"op1_speedup_{n_rows}"] = round(t1_e / t1_f, 2)
            metrics[f"op1_router_speedup_{n_rows}"] = round(t1r_e / t1r_f, 2)
            metrics[f"op2_speedup_{n_rows}"] = round(t2_e / t2_f, 2)
            metrics[f"router_speedup_{n_rows}"] = round(tr_e / tr_f, 2)
            metrics[f"router_renorm_speedup_{n_rows}"] = round(trr_e / trr_f, 2)
            log(
                f"  N={n_rows:5d}: rms {trms_e:.2f}->{trms_f:.2f}ms ({trms_e / trms_f:.2f}x) | "
                f"op1 {t1_e:.2f}->{t1_f:.2f}ms ({t1_e / t1_f:.2f}x) | "
                f"op1+rtr {t1r_e:.2f}->{t1r_f:.2f}ms ({t1r_e / t1r_f:.2f}x) | "
                f"op2 {t2_e:.2f}->{t2_f:.2f}ms ({t2_e / t2_f:.2f}x) | "
                f"router {tr_e:.2f}->{tr_f:.2f}ms ({tr_e / tr_f:.2f}x) | "
                f"renorm {trr_e:.2f}->{trr_f:.2f}ms ({trr_e / trr_f:.2f}x)"
            )

    record_check(checks, "warmup_and_compile_stability", _check_warmup_and_compile_stability)
    record_check(checks, "zero_register_spills", _check_zero_register_spills)
    record_check(checks, "full_parity_matrix", _check_full_parity_matrix)
    record_check(checks, "vram_savings", _check_vram_savings)
    record_check(checks, "microbench", _run_microbench)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
