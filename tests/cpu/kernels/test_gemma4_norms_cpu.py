"""CPU parity and contract tests for Gemma 4 fused norm/router kernels and decoder-layer patches."""

from __future__ import annotations

import copy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_pinned
from halo.kernels import gemma4_norms as gemma4_norms_mod
from halo.kernels.gemma4_norms import (
    fused_ffn_dual_post_norm_res_scalar,
    fused_gemma4_rms_norm,
    fused_gemma4_router_renorm_scale,
    fused_gemma4_router_topk,
    fused_post_attn_res_dual_pre_ffn,
    fused_post_attn_res_dual_pre_ffn_router,
)
from halo.models.families import gemma4 as gemma4_family
from halo.models.families.gemma4 import apply_gemma4_patches, resolve_sublayer_recompute_layers

_EPS = 1e-6


def _ref_rms_norm_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)


def _ref_post_attn_res_dual_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    eps: float = _EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = _ref_rms_norm_gemma(attn_out, w_post_attn, eps)
    residual_new = residual + p
    y1 = _ref_rms_norm_gemma(residual_new, w_pre_1, eps)
    y2 = _ref_rms_norm_gemma(residual_new, w_pre_2, eps)
    return residual_new, y1, y2


def _ref_post_attn_res_dual_pre_ffn_router(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_1: torch.Tensor,
    w_pre_2: torch.Tensor,
    w_router: torch.Tensor,
    router_root_scale: float,
    eps_post: float = _EPS,
    *,
    eps_pre: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eps_pre_f = eps_post if eps_pre is None else eps_pre
    p = _ref_rms_norm_gemma(attn_out, w_post_attn, eps_post)
    residual_new = residual + p
    y1 = _ref_rms_norm_gemma(residual_new, w_pre_1, eps_pre_f)
    y2 = _ref_rms_norm_gemma(residual_new, w_pre_2, eps_pre_f)
    r_normed = F.rms_norm(residual_new.float(), (residual_new.shape[-1],), None, eps_pre_f).to(residual_new.dtype)
    router_in = ((r_normed * w_router.to(residual_new.dtype)) * router_root_scale).to(residual_new.dtype)
    return residual_new, y1, y2, router_in


def _ref_ffn_dual_post_norm_res_scalar(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float = _EPS,
) -> torch.Tensor:
    a = _ref_rms_norm_gemma(h1, w_post1, eps)
    b = _ref_rms_norm_gemma(h2, w_post2, eps)
    c = _ref_rms_norm_gemma(a + b, w_post_ffn, eps)
    return (residual + c) * layer_scalar


def _ref_router_topk(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(logits.float(), dim=-1)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    target_dtype = torch.promote_types(logits.dtype, per_expert_scale.dtype) if out_dtype is None else out_dtype
    top_k_weights = (top_k_weights * per_expert_scale[top_k_index].float()).to(target_dtype)
    return top_k_weights, top_k_index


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


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    return (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 7, 17), (1, 5, 300), (2, 4, 2816)])
@pytest.mark.parametrize("trainable_weights", [True, False])
def test_fused_post_attn_res_dual_pre_ffn_parity(dtype, shape, trainable_weights):
    torch.manual_seed(42)
    hidden = shape[-1]
    attn_0 = torch.randn(shape, dtype=dtype)
    res_0 = torch.randn(shape, dtype=dtype)
    # Non-unit weights catch any accidental Gemma-2 (1 + w) offset.
    wp_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.25
    w1_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.4
    w2_0 = torch.randn(hidden, dtype=dtype) * 0.3 - 0.35

    def _run(fn):
        a = attn_0.clone().requires_grad_(True)
        r = res_0.clone().requires_grad_(True)
        wp = wp_0.clone().requires_grad_(trainable_weights)
        w1 = w1_0.clone().requires_grad_(trainable_weights)
        w2 = w2_0.clone().requires_grad_(trainable_weights)
        r_new, y1, y2 = fn(a, r, wp, w1, w2, _EPS)
        torch.manual_seed(99)
        g_r = torch.randn_like(r_new)
        g_1 = torch.randn_like(y1)
        g_2 = torch.randn_like(y2)
        (r_new * g_r + y1 * g_1 + y2 * g_2).sum().backward()
        return (r_new, y1, y2), (a.grad, r.grad, wp.grad, w1.grad, w2.grad)

    outs_fused, grads_fused = _run(fused_post_attn_res_dual_pre_ffn)
    outs_ref, grads_ref = _run(_ref_post_attn_res_dual_pre_ffn)
    atol, rtol = _tol(dtype)

    for got, want in zip(outs_fused, outs_ref, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
    for got, want in zip(grads_fused, grads_ref, strict=True):
        if want is None:
            assert got is None
        else:
            assert got is not None and got.dtype == want.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 7, 17), (1, 5, 300), (2, 4, 2816)])
@pytest.mark.parametrize("trainable_weights", [True, False])
def test_fused_post_attn_res_dual_pre_ffn_router_parity(dtype, shape, trainable_weights):
    torch.manual_seed(43)
    hidden = shape[-1]
    root_scale = hidden**-0.5
    attn_0 = torch.randn(shape, dtype=dtype)
    res_0 = torch.randn(shape, dtype=dtype)
    wp_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.25
    w1_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.4
    w2_0 = torch.randn(hidden, dtype=dtype) * 0.3 - 0.35
    wr_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.8

    def _run(fn):
        a = attn_0.clone().requires_grad_(True)
        r = res_0.clone().requires_grad_(True)
        wp = wp_0.clone().requires_grad_(trainable_weights)
        w1 = w1_0.clone().requires_grad_(trainable_weights)
        w2 = w2_0.clone().requires_grad_(trainable_weights)
        wr = wr_0.clone().requires_grad_(trainable_weights)
        r_new, y1, y2, r_in = fn(a, r, wp, w1, w2, wr, root_scale, _EPS)
        torch.manual_seed(101)
        g_r = torch.randn_like(r_new)
        g_1 = torch.randn_like(y1)
        g_2 = torch.randn_like(y2)
        g_router = torch.randn_like(r_in)
        (r_new * g_r + y1 * g_1 + y2 * g_2 + r_in * g_router).sum().backward()
        return (r_new, y1, y2, r_in), (a.grad, r.grad, wp.grad, w1.grad, w2.grad, wr.grad)

    outs_fused, grads_fused = _run(fused_post_attn_res_dual_pre_ffn_router)
    outs_ref, grads_ref = _run(_ref_post_attn_res_dual_pre_ffn_router)
    atol, rtol = _tol(dtype)

    for got, want in zip(outs_fused, outs_ref, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
    for got, want in zip(grads_fused, grads_ref, strict=True):
        if want is None:
            assert got is None
        else:
            assert got is not None and got.dtype == want.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("eps_pre", [None, 1e-5])
def test_fused_post_attn_res_dual_pre_ffn_router_gradcheck(eps_pre):
    torch.manual_seed(17)
    hidden = 12
    root_scale = hidden**-0.5
    inputs = (
        torch.randn((2, 3, hidden), dtype=torch.float64, requires_grad=True),
        torch.randn((2, 3, hidden), dtype=torch.float64, requires_grad=True),
        (torch.randn(hidden, dtype=torch.float64) * 0.3 + 0.5).requires_grad_(True),
        (torch.randn(hidden, dtype=torch.float64) * 0.3 + 0.4).requires_grad_(True),
        (torch.randn(hidden, dtype=torch.float64) * 0.3 - 0.3).requires_grad_(True),
        (torch.randn(hidden, dtype=torch.float64) * 0.3 + 0.9).requires_grad_(True),
    )
    assert torch.autograd.gradcheck(
        lambda a, r, wp, w1, w2, wr: fused_post_attn_res_dual_pre_ffn_router(
            a, r, wp, w1, w2, wr, root_scale, _EPS, eps_pre=eps_pre
        ),
        inputs,
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 5, 17), (1, 4, 300), (2, 3, 2816)])
@pytest.mark.parametrize("trainable_weights", [True, False])
@pytest.mark.parametrize("scalar_spec", [("param_1d", True, (1,)), ("param_0d", True, ()), ("buffer_1d", False, (1,))])
def test_fused_ffn_dual_post_norm_res_scalar_parity(dtype, shape, trainable_weights, scalar_spec):
    _, scalar_trainable, scalar_shape = scalar_spec
    torch.manual_seed(123)
    hidden = shape[-1]
    h1_0 = torch.randn(shape, dtype=dtype)
    h2_0 = torch.randn(shape, dtype=dtype)
    res_0 = torch.randn(shape, dtype=dtype)
    w1_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.2
    w2_0 = torch.randn(hidden, dtype=dtype) * 0.3 - 0.15
    wf_0 = torch.randn(hidden, dtype=dtype) * 0.3 + 0.5
    s_0 = torch.full(scalar_shape, 0.75, dtype=dtype)

    def _run(fn):
        h1 = h1_0.clone().requires_grad_(True)
        h2 = h2_0.clone().requires_grad_(True)
        r = res_0.clone().requires_grad_(True)
        w1 = w1_0.clone().requires_grad_(trainable_weights)
        w2 = w2_0.clone().requires_grad_(trainable_weights)
        wf = wf_0.clone().requires_grad_(trainable_weights)
        s = s_0.clone().requires_grad_(scalar_trainable)
        out = fn(h1, h2, r, w1, w2, wf, s, _EPS)
        torch.manual_seed(77)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        return out, (h1.grad, h2.grad, r.grad, w1.grad, w2.grad, wf.grad, s.grad)

    out_fused, grads_fused = _run(fused_ffn_dual_post_norm_res_scalar)
    out_ref, grads_ref = _run(_ref_ffn_dual_post_norm_res_scalar)
    atol, rtol = _tol(dtype)

    assert out_fused.dtype == out_ref.dtype and out_fused.shape == out_ref.shape
    torch.testing.assert_close(out_fused, out_ref, atol=atol, rtol=rtol)
    for got, want in zip(grads_fused, grads_ref, strict=True):
        if want is None:
            assert got is None
        else:
            assert got is not None and got.dtype == want.dtype and got.shape == want.shape
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape_k", [((2, 8, 128), 8), ((9, 12), 3)])
@pytest.mark.parametrize("trainable_scale", [True, False])
@pytest.mark.parametrize("out_dtype", [None, torch.float32])
def test_fused_gemma4_router_topk_parity(dtype, shape_k, trainable_scale, out_dtype):
    shape, top_k = shape_k
    n_experts = shape[-1]
    torch.manual_seed(7)
    # Scale logits so top-k rankings are well-separated and deterministic across dtypes.
    logits_0 = torch.randn(shape, dtype=dtype) * 2.0
    scale_0 = torch.randn(n_experts, dtype=dtype) * 0.25 + 1.0

    logits_f = logits_0.clone().requires_grad_(True)
    scale_f = scale_0.clone().requires_grad_(trainable_scale)
    router_probs, w_fused, idx_fused = fused_gemma4_router_topk(logits_f, scale_f, top_k, out_dtype=out_dtype)
    assert router_probs is None

    logits_r = logits_0.clone().requires_grad_(True)
    scale_r = scale_0.clone().requires_grad_(trainable_scale)
    w_ref, idx_ref = _ref_router_topk(logits_r, scale_r, top_k, out_dtype=out_dtype)

    expected_w_dtype = torch.float32 if out_dtype == torch.float32 else dtype
    assert w_fused.dtype == expected_w_dtype == w_ref.dtype
    assert torch.equal(idx_fused, idx_ref)
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(w_fused, w_ref, atol=atol, rtol=rtol)

    torch.manual_seed(55)
    grad_w = torch.randn_like(w_fused)
    w_fused.backward(grad_w)
    w_ref.backward(grad_w)

    assert logits_f.grad is not None and logits_r.grad is not None
    assert logits_f.grad.dtype == logits_r.grad.dtype == dtype
    torch.testing.assert_close(logits_f.grad, logits_r.grad, atol=atol, rtol=rtol)
    # Unselected experts receive zero gradient because top-k renorm cancels the softmax partition function.
    selected_mask = torch.zeros_like(logits_f.grad, dtype=torch.bool)
    selected_mask.scatter_(-1, idx_fused, True)
    torch.testing.assert_close(
        logits_f.grad[~selected_mask], torch.zeros_like(logits_f.grad[~selected_mask]), atol=1e-6, rtol=0.0
    )

    if trainable_scale:
        assert scale_f.grad is not None and scale_r.grad is not None
        assert scale_f.grad.dtype == scale_r.grad.dtype == dtype
        torch.testing.assert_close(scale_f.grad, scale_r.grad, atol=atol, rtol=rtol)
    else:
        assert scale_f.grad is None


@pytest.mark.parametrize(
    "dtypes", [(torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)]
)
@pytest.mark.parametrize("shape_e", [((2, 7, 8), 128), ((9, 3), 12), ((4,), 8)])
@pytest.mark.parametrize("req_grads", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("out_dtype", [None, torch.float32])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_fused_gemma4_router_renorm_scale_parity(dtypes, shape_e, req_grads, out_dtype, idx_dtype):
    p_dtype, s_dtype = dtypes
    shape, n_experts = shape_e
    req_p, req_s = req_grads
    torch.manual_seed(19)
    probs_0 = torch.rand(shape, dtype=p_dtype) + 0.05
    idx_0 = torch.randint(0, n_experts, shape, dtype=idx_dtype)
    scale_0 = torch.randn(n_experts, dtype=s_dtype) * 0.25 + 1.0

    p_f = probs_0.clone().requires_grad_(req_p)
    s_f = scale_0.clone().requires_grad_(req_s)
    w_f = fused_gemma4_router_renorm_scale(p_f, idx_0, s_f, out_dtype=out_dtype)

    p_r = probs_0.clone().requires_grad_(req_p)
    s_r = scale_0.clone().requires_grad_(req_s)
    w_r = _ref_router_renorm_scale(p_r, idx_0, s_r, out_dtype=out_dtype)

    expected_dtype = torch.promote_types(p_dtype, s_dtype) if out_dtype is None else out_dtype
    assert w_f.dtype == expected_dtype == w_r.dtype
    assert w_f.shape == shape
    low_prec = torch.bfloat16 in (p_dtype, s_dtype, expected_dtype)
    atol, rtol = _tol(torch.bfloat16 if low_prec else torch.float32)
    torch.testing.assert_close(w_f, w_r, atol=atol, rtol=rtol)

    if req_p or req_s:
        torch.manual_seed(61)
        grad_w = torch.randn_like(w_f)
        w_f.backward(grad_w)
        w_r.backward(grad_w)
        if req_p:
            assert p_f.grad is not None and p_r.grad is not None and p_f.grad.dtype == p_dtype
            torch.testing.assert_close(p_f.grad, p_r.grad, atol=atol, rtol=rtol)
        else:
            assert p_f.grad is None
        if req_s:
            assert s_f.grad is not None and s_r.grad is not None and s_f.grad.dtype == s_dtype
            torch.testing.assert_close(s_f.grad, s_r.grad, atol=atol, rtol=rtol)
        else:
            assert s_f.grad is None


@pytest.mark.parametrize("duplicate_indices", [False, True])
def test_fused_gemma4_router_renorm_scale_gradcheck(duplicate_indices):
    torch.manual_seed(23)
    n_experts, top_k = 7, 4
    probs = (torch.rand((3, top_k), dtype=torch.float64) + 0.1).requires_grad_(True)
    if duplicate_indices:
        idx = torch.tensor([[1, 1, 3, 1], [0, 5, 5, 2], [6, 6, 6, 6]], dtype=torch.int64)
    else:
        idx = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 0], [6, 4, 2, 1]], dtype=torch.int64)
    scale = (torch.randn(n_experts, dtype=torch.float64) * 0.3 + 0.9).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p, s: fused_gemma4_router_renorm_scale(p, idx, s),
        (probs, scale),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_fused_gemma4_router_renorm_scale_zero_row_and_duplicates():
    # Row 0: normal with duplicate indices [2, 2, 5, 2]; Row 1: all zeros (s == 0); Row 2: cancelling sum (s == 0).
    probs = torch.tensor(
        [[0.4, 0.2, 0.3, 0.1], [0.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    idx = torch.tensor([[2, 2, 5, 2], [0, 1, 2, 3], [4, 4, 1, 0]], dtype=torch.int64)
    scale = torch.tensor([0.5, 0.8, 1.2, 0.9, 1.1, 1.5], dtype=torch.float32, requires_grad=True)
    out = fused_gemma4_router_renorm_scale(probs, idx, scale)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[1], torch.zeros(4))
    torch.testing.assert_close(out[2], torch.zeros(4))

    grad_w = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    out.backward(grad_w)
    assert probs.grad is not None and scale.grad is not None
    assert torch.isfinite(probs.grad).all() and torch.isfinite(scale.grad).all()
    torch.testing.assert_close(probs.grad[1], torch.zeros(4))
    torch.testing.assert_close(probs.grad[2], torch.zeros(4))
    # Duplicate index 2 appears at slots 0, 1, 3 of row 0 with r = [0.4, 0.2, 0.1] and g = [1.0, 2.0, 4.0].
    expected_dscale_2 = 1.0 * 0.4 + 2.0 * 0.2 + 4.0 * 0.1
    torch.testing.assert_close(scale.grad[2], torch.tensor(expected_dscale_2))
    torch.testing.assert_close(scale.grad[5], torch.tensor(3.0 * 0.3))
    torch.testing.assert_close(scale.grad[0], torch.tensor(0.0))


def test_fused_gemma4_router_renorm_scale_empty_and_invalid():
    for empty_shape in ((0, 8), (2, 0, 8)):
        for req_p, req_s in ((True, True), (True, False), (False, True)):
            p = torch.empty(empty_shape, dtype=torch.float32, requires_grad=req_p)
            idx = torch.empty(empty_shape, dtype=torch.int64)
            s = torch.ones(16, dtype=torch.float32, requires_grad=req_s)
            out = fused_gemma4_router_renorm_scale(p, idx, s)
            assert out.shape == empty_shape and out.dtype == torch.float32
            out.backward(torch.empty_like(out))
            if req_p:
                assert p.grad is not None and p.grad.shape == empty_shape
            else:
                assert p.grad is None
            if req_s:
                assert s.grad is not None and torch.equal(s.grad, torch.zeros_like(s))
            else:
                assert s.grad is None

    with pytest.raises(ValueError, match="at least 1D"):
        fused_gemma4_router_renorm_scale(torch.tensor(1.0), torch.tensor(0), torch.ones(4))
    with pytest.raises(ValueError, match="does not match"):
        fused_gemma4_router_renorm_scale(torch.ones(2, 4), torch.zeros(2, 3, dtype=torch.int64), torch.ones(8))
    with pytest.raises(ValueError, match="1D"):
        fused_gemma4_router_renorm_scale(torch.ones(2, 4), torch.zeros(2, 4, dtype=torch.int64), torch.ones(2, 4))
    with pytest.raises(ValueError, match="top_k"):
        fused_gemma4_router_renorm_scale(torch.empty(2, 0), torch.empty(2, 0, dtype=torch.int64), torch.ones(8))
    with pytest.raises(ValueError, match="non-empty"):
        fused_gemma4_router_renorm_scale(torch.ones(2, 4), torch.zeros(2, 4, dtype=torch.int64), torch.empty(0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mixed_weight", [False, True])
@pytest.mark.parametrize("shape", [(17,), (5, 300), (2, 4, 2816)])
@pytest.mark.parametrize("req_grads", [(True, True), (True, False), (False, True), (False, False)])
def test_fused_gemma4_rms_norm_parity(dtype, mixed_weight, shape, req_grads):
    req_x, req_w = req_grads
    w_dtype = torch.float32 if mixed_weight else dtype
    torch.manual_seed(31)
    hidden = shape[-1]
    x_0 = torch.randn(shape, dtype=dtype)
    # Non-unit weights catch any accidental Gemma-2 (1 + w) offset.
    w_0 = torch.randn(hidden, dtype=w_dtype) * 0.3 + 0.35

    x_f = x_0.clone().requires_grad_(req_x)
    w_f = w_0.clone().requires_grad_(req_w)
    y_f = fused_gemma4_rms_norm(x_f, w_f, _EPS)

    x_r = x_0.clone().requires_grad_(req_x)
    w_r = w_0.clone().requires_grad_(req_w)
    y_r = _ref_rms_norm_gemma(x_r, w_r, _EPS)

    assert y_f.dtype == dtype == y_r.dtype
    assert y_f.shape == shape
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(y_f, y_r, atol=atol, rtol=rtol)

    if req_x or req_w:
        torch.manual_seed(67)
        grad_y = torch.randn_like(y_f)
        y_f.backward(grad_y)
        y_r.backward(grad_y)
        if req_x:
            assert x_f.grad is not None and x_r.grad is not None and x_f.grad.dtype == dtype
            torch.testing.assert_close(x_f.grad, x_r.grad, atol=atol, rtol=rtol)
        else:
            assert x_f.grad is None
        if req_w:
            assert w_f.grad is not None and w_r.grad is not None and w_f.grad.dtype == w_dtype
            torch.testing.assert_close(w_f.grad, w_r.grad, atol=atol, rtol=rtol)
        else:
            assert w_f.grad is None


def test_fused_gemma4_rms_norm_gradcheck():
    torch.manual_seed(37)
    x = torch.randn((2, 3, 12), dtype=torch.float64, requires_grad=True)
    w = (torch.randn(12, dtype=torch.float64) * 0.3 + 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda xi, wi: fused_gemma4_rms_norm(xi, wi, _EPS),
        (x, w),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_fused_gemma4_rms_norm_empty_and_invalid():
    for empty_shape in ((0, 64), (2, 0, 64)):
        for req_x, req_w in ((True, True), (True, False), (False, True)):
            x = torch.empty(empty_shape, dtype=torch.float32, requires_grad=req_x)
            w = torch.ones(64, dtype=torch.float32, requires_grad=req_w)
            y = fused_gemma4_rms_norm(x, w, _EPS)
            assert y.shape == empty_shape and y.dtype == torch.float32
            y.backward(torch.empty_like(y))
            if req_x:
                assert x.grad is not None and x.grad.shape == empty_shape
            else:
                assert x.grad is None
            if req_w:
                assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))
            else:
                assert w.grad is None

    with pytest.raises(ValueError, match="fused_gemma4_rms_norm"):
        fused_gemma4_rms_norm(torch.randn(2, 8), torch.ones(4), _EPS)
    with pytest.raises(ValueError, match="fused_gemma4_rms_norm"):
        fused_gemma4_rms_norm(torch.randn(2, 8), torch.ones(2, 8), _EPS)
    with pytest.raises(ValueError, match="fused_gemma4_rms_norm"):
        fused_gemma4_rms_norm(torch.tensor(1.0), torch.ones(1), _EPS)


def test_result_dtype_with_scalar_matches_torch_result_type():
    dtypes = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
    for act_dt in dtypes:
        for s_dt in dtypes:
            for shape in ((), (1,)):
                scalar = torch.ones(shape, dtype=s_dt)
                want = torch.result_type(torch.empty((1,), dtype=act_dt), scalar)
                got = gemma4_norms_mod._result_dtype_with_scalar(act_dt, scalar)
                assert got == want, f"act={act_dt}, scalar=({shape}, {s_dt}): got {got}, want {want}"


def test_empty_batch_and_invalid_inputs():
    empty = torch.empty((0, 64), dtype=torch.float32, requires_grad=True)
    res = torch.empty((0, 64), dtype=torch.float32, requires_grad=True)
    w = torch.ones(64, dtype=torch.float32, requires_grad=True)
    s = torch.ones((1,), dtype=torch.float32, requires_grad=True)
    r_new, y1, y2 = fused_post_attn_res_dual_pre_ffn(empty, res, w, w, w, _EPS)
    assert r_new.shape == y1.shape == y2.shape == (0, 64)
    r_new_r, y1_r, y2_r, router_in = fused_post_attn_res_dual_pre_ffn_router(empty, res, w, w, w, w, 64**-0.5, _EPS)
    assert r_new_r.shape == y1_r.shape == y2_r.shape == router_in.shape == (0, 64)
    out = fused_ffn_dual_post_norm_res_scalar(empty, res, r_new, w, w, w, s, _EPS)
    assert out.shape == (0, 64)

    with pytest.raises(ValueError, match="w_router"):
        fused_post_attn_res_dual_pre_ffn_router(
            torch.randn(2, 8),
            torch.randn(2, 8),
            torch.ones(8),
            torch.ones(8),
            torch.ones(8),
            torch.ones(4),
            8**-0.5,
            _EPS,
        )
    with pytest.raises(ValueError, match="top_k"):
        fused_gemma4_router_topk(torch.randn(2, 8), torch.ones(8), 9)
    with pytest.raises(ValueError, match="layer_scalar"):
        fused_ffn_dual_post_norm_res_scalar(
            torch.randn(2, 8),
            torch.randn(2, 8),
            torch.randn(2, 8),
            torch.ones(8),
            torch.ones(8),
            torch.ones(8),
            torch.ones(2),
            _EPS,
        )


def test_backward_occupancy_config():
    assert gemma4_norms_mod._MAX_DW_GROUPS == 1024
    assert gemma4_norms_mod._CTAS_PER_SM == 4
    with patch.object(gemma4_norms_mod, "_sm_count", return_value=132):
        # Hopper 132 SMs * 4 CTAs/SM = 528 groups at N=8192; capped at ceil(n_rows/4) for small N.
        assert gemma4_norms_mod.resolve_dw_groups(8192, torch.device("cuda", 0)) == 528
        assert gemma4_norms_mod.resolve_dw_groups(16, torch.device("cuda", 0)) == 4
        assert gemma4_norms_mod.resolve_dw_groups(0, torch.device("cuda", 0)) == 1
    with patch.object(gemma4_norms_mod, "_sm_count", return_value=512):
        assert gemma4_norms_mod.resolve_dw_groups(16384, torch.device("cuda", 0)) == 1024
    if gemma4_norms_mod.HAS_TRITON:
        assert gemma4_norms_mod._norm_launch_config(2816) == (4096, 8)


def test_sublayer_recompute_budget_formula():
    gb = 1024**3
    # B300 (288 GiB): 2k, 8k, and 16k tokens all fit with ZERO recompute; 32k rescues OOM.
    assert resolve_sublayer_recompute_layers(2048, 30, 2816, 288 * gb) == 0
    assert resolve_sublayer_recompute_layers(8192, 30, 2816, 288 * gb) == 0
    assert resolve_sublayer_recompute_layers(16384, 30, 2816, 288 * gb) == 0
    k_b300_32k = resolve_sublayer_recompute_layers(32768, 30, 2816, 288 * gb)
    assert 1 <= k_b300_32k <= 30

    # B200 (192 GiB): 8k fits, 16k rescues with partial sublayer recompute.
    assert resolve_sublayer_recompute_layers(8192, 30, 2816, 192 * gb) == 0
    k_b200_16k = resolve_sublayer_recompute_layers(16384, 30, 2816, 192 * gb)
    assert 1 <= k_b200_16k < 30

    # H100 (80 GiB): 4k fits, 8k rescues.
    assert resolve_sublayer_recompute_layers(4096, 30, 2816, 80 * gb) == 0
    k_h100_8k = resolve_sublayer_recompute_layers(8192, 30, 2816, 80 * gb)
    assert 1 <= k_h100_8k <= 30


# --------------------------------------------------------------------------------------------------------------------
# Synthetic Gemma4TextDecoderLayer / Gemma4TextRouter End-to-End Parity & Fallback Tests
# --------------------------------------------------------------------------------------------------------------------


class _SyntheticRMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = _EPS, *, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.randn(hidden) * 0.2 + 0.8)
        else:
            self.weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float() if (self.with_scale and self.weight is not None) else None
        return F.rms_norm(x.float(), (x.shape[-1],), w, self.eps).to(x.dtype)


class _SyntheticAttention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.calls = 0

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, position_ids=None, **kwargs):
        self.calls += 1
        return self.proj(hidden_states), None


class _SyntheticMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate = nn.Linear(hidden, inter, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))


class _SyntheticExperts(nn.Module):
    def __init__(self, hidden: int, num_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden, hidden) * 0.05)
        self.calls = 0

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        self.calls += 1
        assert hidden_states.ndim == 2
        out = torch.zeros_like(hidden_states)
        for k in range(top_k_index.shape[1]):
            w_k = self.weight[top_k_index[:, k]]
            proj = torch.bmm(hidden_states.unsqueeze(1), w_k).squeeze(1)
            out = out + proj * top_k_weights[:, k : k + 1].to(hidden_states.dtype)
        return out


class Gemma4TextRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        self.norm = _SyntheticRMSNorm(hidden, with_scale=False)
        self.proj = nn.Linear(hidden, num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(hidden))
        self.per_expert_scale = nn.Parameter(torch.randn(num_experts) * 0.2 + 1.0)
        self.scalar_root_size = hidden**-0.5
        self.top_k = top_k
        self.original_calls = 0

    def forward(self, hidden_states: torch.Tensor):
        self.original_calls += 1
        x = self.norm(hidden_states)
        x = x * self.scale * self.scalar_root_size
        logits = self.proj(x).reshape(-1, self.proj.out_features)
        probs = F.softmax(logits.float(), dim=-1)
        top_k_weights, top_k_index = torch.topk(probs, k=self.top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = (top_k_weights * self.per_expert_scale[top_k_index].float()).to(logits.dtype)
        return probs, top_k_weights, top_k_index


class Gemma4TextDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.enable_moe_block = True
        self.hidden_size_per_layer_input = 0
        self.input_layernorm = _SyntheticRMSNorm(hidden)
        self.self_attn = _SyntheticAttention(hidden)
        self.post_attention_layernorm = _SyntheticRMSNorm(hidden)
        self.pre_feedforward_layernorm = _SyntheticRMSNorm(hidden)
        self.mlp = _SyntheticMLP(hidden, inter)
        self.post_feedforward_layernorm_1 = _SyntheticRMSNorm(hidden)
        self.router = Gemma4TextRouter(hidden, num_experts, top_k)
        self.pre_feedforward_layernorm_2 = _SyntheticRMSNorm(hidden)
        self.experts = _SyntheticExperts(hidden, num_experts)
        self.post_feedforward_layernorm_2 = _SyntheticRMSNorm(hidden)
        self.post_feedforward_layernorm = _SyntheticRMSNorm(hidden)
        self.register_buffer("layer_scalar", torch.tensor([0.85]))
        self.original_calls = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        self.original_calls += 1
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, _ = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids, **kwargs)
        h = self.post_attention_layernorm(h)
        residual = residual + h

        h1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))
        _, top_k_weights, top_k_index = self.router(residual)
        h2_in = self.pre_feedforward_layernorm_2(residual).reshape(-1, residual.shape[-1])
        h2 = self.experts(h2_in, top_k_index, top_k_weights).reshape(residual.shape)
        h2 = self.post_feedforward_layernorm_2(h2)

        out = self.post_feedforward_layernorm(h1 + h2)
        out = residual + out
        if per_layer_input is not None:
            out = out + per_layer_input
        return out * self.layer_scalar


class _SyntheticGemma4Model(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 32, inter: int = 48, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_text",
            hidden_size=hidden,
            num_experts=num_experts,
            top_k_experts=top_k,
        )
        self.layers = nn.ModuleList(
            [Gemma4TextDecoderLayer(hidden, inter, num_experts, top_k, i) for i in range(num_layers)]
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, **kwargs)
        return hidden_states


def test_decoder_layer_patched_vs_unpatched_and_fallbacks():
    torch.manual_seed(11)
    model_ref = _SyntheticGemma4Model(num_layers=2, hidden=32, inter=48, num_experts=8, top_k=2)
    model_opt = copy.deepcopy(model_ref)

    # Non-Gemma-4 model returns False and is untouched.
    other = nn.Sequential(nn.Linear(4, 4))
    other.config = SimpleNamespace(model_type="qwen3")
    assert apply_gemma4_patches(other) is False

    # Patching is idempotent.
    assert apply_gemma4_patches(model_opt) is True
    forward_after_first = Gemma4TextDecoderLayer.forward
    assert apply_gemma4_patches(model_opt) is True
    assert Gemma4TextDecoderLayer.forward is forward_after_first

    x_0 = torch.randn(2, 6, 32)
    grad_0 = torch.randn_like(x_0)

    # HALO_GEMMA4_LAYER_OPT=0 runs the original forward verbatim.
    with env_pinned("HALO_GEMMA4_LAYER_OPT", "0"), env_pinned("HALO_GEMMA4_FUSED_ROUTER", "0"):
        x_ref = x_0.clone().requires_grad_(True)
        out_ref = model_ref(x_ref)
        out_ref.backward(grad_0)
    assert all(layer.original_calls == 1 for layer in model_ref.layers)

    # HALO_GEMMA4_LAYER_OPT=1 runs the fused decoder layer path with exact forward/backward parity.
    with env_pinned("HALO_GEMMA4_LAYER_OPT", "1"), env_pinned("HALO_GEMMA4_FUSED_ROUTER", "1"):
        x_opt = x_0.clone().requires_grad_(True)
        out_opt = model_opt(x_opt)
        out_opt.backward(grad_0)
    assert all(layer.original_calls == 0 for layer in model_opt.layers)
    assert all(layer.router.original_calls == 0 for layer in model_opt.layers)

    torch.testing.assert_close(out_opt, out_ref, atol=1e-5, rtol=1e-5)
    assert x_opt.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_opt), (_, p_ref) in zip(model_opt.named_parameters(), model_ref.named_parameters(), strict=True):
        assert p_opt.grad is not None and p_ref.grad is not None, name
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    # Fallback when per_layer_input is provided (must execute original forward).
    with env_pinned("HALO_GEMMA4_LAYER_OPT", "1"):
        pli = torch.randn_like(x_0)
        out_pli = model_opt(x_0.clone().requires_grad_(True), per_layer_input=pli)
        out_pli.sum().backward()
    assert all(layer.original_calls == 1 for layer in model_opt.layers)

    # Fallback when output_attentions=True or past_key_values is not None.
    with env_pinned("HALO_GEMMA4_LAYER_OPT", "1"):
        model_opt.layers[0](x_0.clone().requires_grad_(True), output_attentions=True)
        model_opt.layers[0](x_0.clone().requires_grad_(True), past_key_values=object())
    assert model_opt.layers[0].original_calls == 3


def test_sublayer_oom_gc_checkpoints_attn_and_mlp_never_experts():
    torch.manual_seed(29)
    model_plain = _SyntheticGemma4Model(num_layers=2, hidden=32, inter=48, num_experts=8, top_k=2)
    model_gc = copy.deepcopy(model_plain)
    assert apply_gemma4_patches(model_plain) is True
    assert apply_gemma4_patches(model_gc) is True

    # Force a tight VRAM budget on model_gc so layer 0 recomputes self_attn and mlp, while layer 1 does not.
    for layer in model_gc.layers:
        setattr(layer, gemma4_family._TOTAL_VRAM_OVERRIDE_ATTR, 1)

    x_0 = torch.randn(2, 6, 32)
    grad_0 = torch.randn_like(x_0)

    with env_pinned("HALO_GEMMA4_LAYER_OPT", "1"), env_pinned("HALO_GEMMA4_SUBLAYER_OOM_GC", "0"):
        x_p = x_0.clone().requires_grad_(True)
        out_p = model_plain(x_p)
        out_p.backward(grad_0)

    # Patch resolve_sublayer_recompute_plan so layer 0 recomputes ("pre_ep") and layer 1 stays direct ("none").
    with (
        env_pinned("HALO_GEMMA4_LAYER_OPT", "1"),
        env_pinned("HALO_GEMMA4_SUBLAYER_OOM_GC", "1"),
        patch.object(gemma4_family, "resolve_sublayer_recompute_plan", return_value=("pre_ep", "none")),
    ):
        x_g = x_0.clone().requires_grad_(True)
        out_g = model_gc(x_g)
        out_g.backward(grad_0)

    # Layer 0: self_attn and mlp ran twice (fwd + recompute), experts ran ONCE (never checkpointed!).
    assert model_gc.layers[0].self_attn.calls == 2
    assert model_gc.layers[0].mlp.calls == 2
    assert model_gc.layers[0].experts.calls == 1
    # Layer 1: outside recompute prefix -> every sublayer ran once.
    assert model_gc.layers[1].self_attn.calls == 1
    assert model_gc.layers[1].mlp.calls == 1
    assert model_gc.layers[1].experts.calls == 1

    torch.testing.assert_close(out_g, out_p, atol=1e-5, rtol=1e-5)
    assert x_g.grad is not None and x_p.grad is not None
    torch.testing.assert_close(x_g.grad, x_p.grad, atol=1e-5, rtol=1e-5)
    for (name, p_g), (_, p_p) in zip(model_gc.named_parameters(), model_plain.named_parameters(), strict=True):
        assert p_g.grad is not None and p_p.grad is not None, name
        torch.testing.assert_close(p_g.grad, p_p.grad, atol=1e-5, rtol=1e-5)


def test_reduce_stacked_pdw():
    torch.manual_seed(7)
    pdw = torch.randn((3, 5, 37), dtype=torch.float32)

    # 1. All needed weights share one dtype (single fused sum + cast path).
    w_same = (
        torch.empty(37, dtype=torch.bfloat16),
        torch.empty(37, dtype=torch.bfloat16),
        torch.empty(37, dtype=torch.bfloat16),
    )
    got_same = gemma4_norms_mod.reduce_stacked_pdw(pdw, w_same, (True, True, True))
    want_same = pdw.sum(dim=-2).to(torch.bfloat16)
    for i, dw in enumerate(got_same):
        assert dw is not None and dw.dtype == torch.bfloat16
        assert torch.equal(dw, want_same[i])

    # 2. Mixed weight dtypes (all needed).
    w_mixed = (
        torch.empty(37, dtype=torch.bfloat16),
        torch.empty(37, dtype=torch.float32),
        torch.empty(37, dtype=torch.float16),
    )
    got_mixed = gemma4_norms_mod.reduce_stacked_pdw(pdw, w_mixed, (True, True, True))
    want_fp32 = pdw.sum(dim=-2)
    for i, (dw, w) in enumerate(zip(got_mixed, w_mixed, strict=True)):
        assert dw is not None and dw.dtype == w.dtype
        assert torch.equal(dw, want_fp32[i].to(w.dtype))

    # 3. Partial needs: all False, same-dtype subset of mixed weights, and mixed-dtype subset.
    assert gemma4_norms_mod.reduce_stacked_pdw(pdw, w_mixed, (False, False, False)) == (None, None, None)

    w_partial_same = (
        torch.empty(37, dtype=torch.bfloat16),
        torch.empty(37, dtype=torch.bfloat16),
        torch.empty(37, dtype=torch.float32),
    )
    got_ps = gemma4_norms_mod.reduce_stacked_pdw(pdw, w_partial_same, (True, True, False))
    assert got_ps[0] is not None and got_ps[1] is not None and got_ps[2] is None
    assert got_ps[0].dtype == got_ps[1].dtype == torch.bfloat16
    assert torch.equal(got_ps[0], want_fp32[0].to(torch.bfloat16))
    assert torch.equal(got_ps[1], want_fp32[1].to(torch.bfloat16))

    got_pm = gemma4_norms_mod.reduce_stacked_pdw(pdw, w_mixed, (True, False, True))
    assert got_pm[0] is not None and got_pm[1] is None and got_pm[2] is not None
    assert got_pm[0].dtype == torch.bfloat16 and got_pm[2].dtype == torch.float16
    assert torch.equal(got_pm[0], want_fp32[0].to(torch.bfloat16))
    assert torch.equal(got_pm[2], want_fp32[2].to(torch.float16))


def test_hidden_size_zero_falls_back_to_eager(monkeypatch):
    """Op1, Op1+router, Op2, and RMSNorm must bypass Triton and fall back to eager when hidden_size == 0."""
    monkeypatch.setattr(gemma4_norms_mod, "is_triton_eligible", lambda *ts: True)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Triton path must not run when hidden_size == 0")

    monkeypatch.setattr(gemma4_norms_mod._FusedPostAttnResDualPreFfn, "apply", _forbid)
    monkeypatch.setattr(gemma4_norms_mod._FusedPostAttnResDualPreFfnRouter, "apply", _forbid)
    monkeypatch.setattr(gemma4_norms_mod._FusedFfnDualPostNormResScalar, "apply", _forbid)
    monkeypatch.setattr(gemma4_norms_mod._FusedGemma4RMSNorm, "apply", _forbid)

    x = torch.empty((2, 3, 0), dtype=torch.float32)
    w = torch.empty((0,), dtype=torch.float32)
    s = torch.ones((1,), dtype=torch.float32)

    r_new, y1, y2 = fused_post_attn_res_dual_pre_ffn(x, x, w, w, w, _EPS)
    assert r_new.shape == y1.shape == y2.shape == (2, 3, 0)

    r_new_r, y1_r, y2_r, r_in = fused_post_attn_res_dual_pre_ffn_router(x, x, w, w, w, w, 1.0, _EPS)
    assert r_new_r.shape == y1_r.shape == y2_r.shape == r_in.shape == (2, 3, 0)

    out = fused_ffn_dual_post_norm_res_scalar(x, x, x, w, w, w, s, _EPS)
    assert out.shape == (2, 3, 0)

    y = fused_gemma4_rms_norm(x, w, _EPS)
    assert y.shape == (2, 3, 0)


def test_op2_skips_saving_residual_when_layer_scalar_frozen_or_no_grad(monkeypatch):
    """Op2 must only save ``res_2d`` when ``ctx.needs_input_grad[6]`` is True (not when frozen or under ``no_grad``)."""
    pytest.importorskip("triton")

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *_a, **_kw: None

    monkeypatch.setattr(gemma4_norms_mod, "is_triton_eligible", lambda *ts: True)
    monkeypatch.setattr(gemma4_norms_mod, "_ffn_dual_post_norm_res_scalar_fwd_kernel", _NoopKernel())
    monkeypatch.setattr(gemma4_norms_mod, "_ffn_dual_post_norm_res_scalar_bwd_kernel", _NoopKernel())

    for scalar_req_grad in (False, True):
        h1 = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
        h2 = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
        w2 = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
        wf = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
        scalar = torch.ones((1,), dtype=torch.bfloat16, requires_grad=scalar_req_grad)

        packed: list[torch.Tensor] = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (packed.append(t), t)[1], lambda t: t):
            out = fused_ffn_dual_post_norm_res_scalar(h1, h2, res, w1, w2, wf, scalar, _EPS)
        res_ptrs = {t.data_ptr() for t in packed}
        if scalar_req_grad:
            assert res.data_ptr() in res_ptrs
        else:
            assert res.data_ptr() not in res_ptrs
        out.backward(torch.ones_like(out))
        assert h1.grad is not None and h2.grad is not None and res.grad is not None
        assert (scalar.grad is not None) is scalar_req_grad

    # Under torch.no_grad(), no tensors (including res_2d) are saved even when layer_scalar.requires_grad=True.
    h1 = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    h2 = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
    wf = torch.ones((32,), dtype=torch.bfloat16, requires_grad=True)
    scalar = torch.ones((1,), dtype=torch.bfloat16, requires_grad=True)
    packed_ng: list[torch.Tensor] = []
    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: (packed_ng.append(t), t)[1], lambda t: t):
        out_ng = fused_ffn_dual_post_norm_res_scalar(h1, h2, res, w1, w2, wf, scalar, _EPS)
    assert out_ng.grad_fn is None and packed_ng == []

    # Backward asserts res_saved is present whenever need_dscalar is True.
    dummy_2d = torch.zeros((4, 32), dtype=torch.bfloat16)
    dummy_1d = torch.zeros((32,), dtype=torch.bfloat16)
    dummy_rstd = torch.ones((4,), dtype=torch.float32)
    bad_ctx = SimpleNamespace(
        saved_tensors=(
            dummy_2d,
            dummy_2d,
            None,
            dummy_1d,
            dummy_1d,
            dummy_1d,
            scalar,
            dummy_rstd,
            dummy_rstd,
            dummy_rstd,
        ),
        needs_input_grad=(True, True, True, True, True, True, True, False),
        shape=(4, 32),
        scalar_shape=(1,),
    )
    with pytest.raises(AssertionError):
        gemma4_norms_mod._FusedFfnDualPostNormResScalar.backward(bad_ctx, torch.ones_like(dummy_2d))


_TRITON_INTERPRET_NORMS_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
from halo.kernels import gemma4_norms as gn

gn.is_triton_eligible = lambda *ts: all(t.dtype in gn.SUPPORTED_DTYPES for t in ts)
gn.resolve_dw_groups = lambda n_rows, _dev: min(n_rows, 3)

# 1. Op2 backward through real Triton kernels with frozen layer_scalar (res_saved is None) and trainable layer_scalar
eps = 1e-6
def ref_rms(x, w):
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps).to(x.dtype)

for scalar_grad in (False, True):
    torch.manual_seed(11)
    h1_0 = torch.randn((2, 5, 36), dtype=torch.bfloat16)
    h2_0 = torch.randn((2, 5, 36), dtype=torch.bfloat16)
    res_0 = torch.randn((2, 5, 36), dtype=torch.bfloat16)
    w1_0 = torch.randn((36,), dtype=torch.bfloat16) * 0.3 + 0.4
    w2_0 = torch.randn((36,), dtype=torch.bfloat16) * 0.3 - 0.2
    wf_0 = torch.randn((36,), dtype=torch.bfloat16) * 0.3 + 0.5
    sc_0 = torch.tensor([0.75], dtype=torch.bfloat16)
    g_out = torch.randn_like(h1_0)

    h1 = h1_0.clone().requires_grad_(True)
    h2 = h2_0.clone().requires_grad_(True)
    res = res_0.clone().requires_grad_(True)
    w1 = w1_0.clone().requires_grad_(True)
    w2 = w2_0.clone().requires_grad_(True)
    wf = wf_0.clone().requires_grad_(True)
    sc = sc_0.clone().requires_grad_(scalar_grad)
    out = gn.fused_ffn_dual_post_norm_res_scalar(h1, h2, res, w1, w2, wf, sc, eps)
    out.backward(g_out)

    h1_r = h1_0.clone().requires_grad_(True)
    h2_r = h2_0.clone().requires_grad_(True)
    res_r = res_0.clone().requires_grad_(True)
    w1_r = w1_0.clone().requires_grad_(True)
    w2_r = w2_0.clone().requires_grad_(True)
    wf_r = wf_0.clone().requires_grad_(True)
    sc_r = sc_0.clone().requires_grad_(scalar_grad)
    out_r = (res_r + ref_rms(ref_rms(h1_r, w1_r) + ref_rms(h2_r, w2_r), wf_r)) * sc_r
    out_r.backward(g_out)

    torch.testing.assert_close(out, out_r, atol=3e-2, rtol=3e-2)
    for got, want in ((h1.grad, h1_r.grad), (h2.grad, h2_r.grad), (res.grad, res_r.grad),
                      (w1.grad, w1_r.grad), (w2.grad, w2_r.grad), (wf.grad, wf_r.grad)):
        torch.testing.assert_close(got, want, atol=4e-2, rtol=4e-2)
    if scalar_grad:
        torch.testing.assert_close(sc.grad, sc_r.grad, atol=4e-2, rtol=4e-2)
    else:
        assert sc.grad is None

# 2. Op1 (with router), RMSNorm, RouterRenormScale backward through _reduce_stacked_pdw / pdw.sum(dim=0)
a_in = torch.randn((2, 4, 36), dtype=torch.bfloat16, requires_grad=True)
r_in = torch.randn((2, 4, 36), dtype=torch.bfloat16, requires_grad=True)
wp_in = (torch.randn((36,), dtype=torch.bfloat16) * 0.3 + 0.5).requires_grad_(True)
w1_in = (torch.randn((36,), dtype=torch.bfloat16) * 0.3 + 0.4).requires_grad_(True)
w2_in = (torch.randn((36,), dtype=torch.bfloat16) * 0.3 - 0.2).requires_grad_(True)
wr_in = (torch.randn((36,), dtype=torch.float32) * 0.3 + 0.8).requires_grad_(True)
rn, y1, y2, rtr = gn.fused_post_attn_res_dual_pre_ffn_router(a_in, r_in, wp_in, w1_in, w2_in, wr_in, 36**-0.5, eps)
(rn.sum() + y1.sum() + y2.sum() + rtr.sum()).backward()
assert wp_in.grad is not None and wp_in.grad.dtype == torch.bfloat16
assert wr_in.grad is not None and wr_in.grad.dtype == torch.float32

x = torch.randn((2, 4, 36), dtype=torch.float32, requires_grad=True)
w = (torch.randn((36,), dtype=torch.float32) * 0.3 + 0.5).requires_grad_(True)
y = gn.fused_gemma4_rms_norm(x, w, eps)
y.sum().backward()
assert x.grad is not None and w.grad is not None

p = (torch.rand((6, 4), dtype=torch.float32) + 0.1).requires_grad_(True)
idx = torch.randint(0, 12, (6, 4), dtype=torch.int64)
sc_e = torch.ones((12,), dtype=torch.bfloat16, requires_grad=True)
rw = gn.fused_gemma4_router_renorm_scale(p, idx, sc_e, out_dtype=torch.float32)
rw.sum().backward()
assert p.grad is not None and sc_e.grad is not None and sc_e.grad.dtype == torch.bfloat16

print("TRITON_INTERPRET_NORMS_OK")
"""


def test_triton_norms_interpreter_parity():
    if not gemma4_norms_mod.HAS_TRITON:
        pytest.skip("Triton not installed")
    result = subprocess.run(
        [sys.executable, "-c", _TRITON_INTERPRET_NORMS_SCRIPT],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "TRITON_INTERPRET_NORMS_OK" in result.stdout


def test_warm_gemma4_norm_kernels_warms_router_renorm_scale_all_grad_combos(monkeypatch):
    """P2 #3: warm_gemma4_norm_kernels must warm (True, False), (True, True), AND (False, True) for router_renorm."""
    seen_renorm: list[tuple[bool, bool]] = []

    def _spy_renorm(p, idx, scale, *, out_dtype=None):
        seen_renorm.append((p.requires_grad, scale.requires_grad))
        return gemma4_norms_mod._router_renorm_scale_eager(p, idx, scale, out_dtype or torch.float32)

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_full = torch.full
    orig_arange = torch.arange

    def _cpu_dev(kwargs):
        kw = dict(kwargs)
        if "device" in kw:
            kw["device"] = torch.device("cpu")
        return kw

    monkeypatch.setattr(gemma4_norms_mod, "HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **_cpu_dev(kw)))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: orig_ones(*a, **_cpu_dev(kw)))
    monkeypatch.setattr(torch, "full", lambda *a, **kw: orig_full(*a, **_cpu_dev(kw)))
    monkeypatch.setattr(torch, "arange", lambda *a, **kw: orig_arange(*a, **_cpu_dev(kw)))
    monkeypatch.setattr(gemma4_norms_mod, "fused_gemma4_router_renorm_scale", _spy_renorm)

    gemma4_norms_mod.warm_gemma4_norm_kernels(
        32, torch.bfloat16, torch.device("cuda", 0), num_experts=16, top_k=4, warm_router=False, warm_router_pre=False
    )
    assert seen_renorm == [(True, False), (True, True), (False, True)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
