#!/usr/bin/env python
"""CPU eager fallback and autograd checks for Muse Glimmer's fused kernels: forward parity, finite-difference
gradcheck across all 5 ops (RoPE/NoPE, trainable/frozen weights), non-clobbering residual gradients, odd/non-contiguous
and empty shapes, validation errors, and env-var defaults."""

from __future__ import annotations

import pytest
import torch

from halo.env import (
    env_pinned,
    muse_glimmer_fused_attn_enabled,
    muse_glimmer_fused_mlp_enabled,
    muse_glimmer_fused_norms_enabled,
)
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm,
    qk_norm_rope,
    sigmoid_mul,
)


def _ref_centered_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    wd = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wd)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * rstd) * (1.0 + w.to(wd))).to(x.dtype)


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    wd = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf = q.to(wd), k.to(wd)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * scale
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf = cos.to(wd).unsqueeze(2), sin.to(wd).unsqueeze(2)
        uq = uq * cf + _ref_rotate_half(uq) * sf
        uk = uk * cf + _ref_rotate_half(uk) * sf
    return uq.transpose(1, 2).to(q.dtype), uk.transpose(1, 2).to(k.dtype)


@pytest.mark.parametrize("weight_requires_grad", [False, True], ids=["frozen", "trainable"])
@pytest.mark.parametrize("shape", [(2, 7, 13), (3, 16)], ids=["3d_odd", "2d_even"])
def test_centered_rms_norm_forward_and_gradcheck(shape, weight_requires_grad):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    w = (torch.randn(shape[-1], dtype=torch.float64) * 0.2).requires_grad_(weight_requires_grad)
    eps = 1e-5

    out = centered_rms_norm(x, w, eps)
    expected = _ref_centered_rms_norm(x, w, eps)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)

    if weight_requires_grad:
        assert torch.autograd.gradcheck(lambda a, b: centered_rms_norm(a, b, eps), (x, w))
    else:
        assert torch.autograd.gradcheck(lambda a: centered_rms_norm(a, w, eps), (x,))
        out.sum().backward()
        assert w.grad is None


def test_centered_rms_norm_never_clobbers_residual_branch_gradient():
    """Post-norm added directly to a residual shares ``grad_out`` via ``AddBackward``."""
    torch.manual_seed(1)
    residual = torch.randn(2, 5, 19, dtype=torch.float64, requires_grad=True)
    sublayer = torch.randn(2, 5, 19, dtype=torch.float64, requires_grad=True)
    w = (torch.randn(19, dtype=torch.float64) * 0.1).requires_grad_(False)
    cotangent = torch.randn(2, 5, 19, dtype=torch.float64)
    cotangent_copy = cotangent.clone()

    out = residual + centered_rms_norm(sublayer, w, 1e-8)
    out.backward(cotangent)
    assert torch.equal(cotangent, cotangent_copy)
    torch.testing.assert_close(residual.grad, cotangent_copy, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("weight_requires_grad", [False, True], ids=["frozen", "trainable"])
def test_fused_post_norm_add_forward_and_gradcheck(weight_requires_grad):
    torch.manual_seed(2)
    s = torch.randn(2, 5, 17, dtype=torch.float64, requires_grad=True)
    r = torch.randn(2, 5, 17, dtype=torch.float64, requires_grad=True)
    w = (torch.randn(17, dtype=torch.float64) * 0.2).requires_grad_(weight_requires_grad)
    eps = 1e-8

    out = fused_post_norm_add(s, r, w, eps)
    expected = r + _ref_centered_rms_norm(s, w, eps)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)

    if weight_requires_grad:
        assert torch.autograd.gradcheck(lambda a, b, c: fused_post_norm_add(a, b, c, eps), (s, r, w))
    else:
        assert torch.autograd.gradcheck(lambda a, b: fused_post_norm_add(a, b, w, eps), (s, r))
        out.sum().backward()
        assert w.grad is None


@pytest.mark.parametrize("weight_requires_grad", [False, True], ids=["frozen", "trainable"])
def test_fused_post_norm_add_pre_norm_forward_and_gradcheck(weight_requires_grad):
    torch.manual_seed(3)
    s = torch.randn(2, 4, 15, dtype=torch.float64, requires_grad=True)
    r = torch.randn(2, 4, 15, dtype=torch.float64, requires_grad=True)
    w_post = (torch.randn(15, dtype=torch.float64) * 0.2).requires_grad_(weight_requires_grad)
    w_pre = (torch.randn(15, dtype=torch.float64) * 0.2).requires_grad_(weight_requires_grad)
    eps_post, eps_pre = 1e-8, 1e-5

    h_mid, pre = fused_post_norm_add_pre_norm(s, r, w_post, eps_post, w_pre, eps_pre)
    ref_h = r + _ref_centered_rms_norm(s, w_post, eps_post)
    ref_p = _ref_centered_rms_norm(ref_h, w_pre, eps_pre)
    torch.testing.assert_close(h_mid, ref_h, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(pre, ref_p, atol=1e-12, rtol=1e-12)

    if weight_requires_grad:
        assert torch.autograd.gradcheck(
            lambda a, b, wp, wpr: fused_post_norm_add_pre_norm(a, b, wp, eps_post, wpr, eps_pre),
            (s, r, w_post, w_pre),
        )
    else:
        assert torch.autograd.gradcheck(
            lambda a, b: fused_post_norm_add_pre_norm(a, b, w_post, eps_post, w_pre, eps_pre),
            (s, r),
        )
        (h_mid.sum() + pre.sum()).backward()
        assert w_post.grad is None and w_pre.grad is None


@pytest.mark.parametrize("has_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("broadcast_batch", [False, True], ids=["batched_cos", "broadcast_cos"])
def test_qk_norm_rope_forward_and_gradcheck(has_rope, broadcast_batch):
    torch.manual_seed(4)
    B, S, H_q, H_k, D = 2, 5, 4, 2, 8
    q = torch.randn(B, S, H_q, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, S, H_k, D, dtype=torch.float64, requires_grad=True)
    if has_rope:
        cos_b = 1 if broadcast_batch else B
        angles = torch.randn(cos_b, S, D // 2, dtype=torch.float64)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    else:
        cos = sin = None

    eps, scale = 1e-5, 3.87
    oq, ok = qk_norm_rope(q, k, cos, sin, eps, scale)
    ref_q, ref_k = _ref_qk_norm_rope(q, k, cos, sin, eps, scale)
    assert oq.shape == (B, H_q, S, D)
    assert ok.shape == (B, H_k, S, D)
    torch.testing.assert_close(oq, ref_q, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ok, ref_k, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda a, b: qk_norm_rope(a, b, cos, sin, eps, scale), (q, k))


def test_sigmoid_mul_forward_and_gradcheck():
    torch.manual_seed(5)
    a = torch.randn(2, 7, 13, dtype=torch.float64, requires_grad=True)
    g = torch.randn(2, 7, 13, dtype=torch.float64, requires_grad=True)

    out = sigmoid_mul(a, g)
    expected = a * torch.sigmoid(g)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(sigmoid_mul, (a, g))


def test_non_contiguous_and_empty_inputs():
    torch.manual_seed(6)
    # Sliced non-contiguous views (strided across dim 1 and dim 2).
    x_full = torch.randn(2, 10, 34, dtype=torch.bfloat16)
    r_full = torch.randn(2, 10, 34, dtype=torch.bfloat16)
    x = x_full[:, ::2, ::2].requires_grad_(True)
    r = r_full[:, ::2, ::2].requires_grad_(True)
    w_post = torch.randn(17, dtype=torch.bfloat16) * 0.1
    w_pre = torch.randn(17, dtype=torch.bfloat16) * 0.1
    assert not x.is_contiguous()

    h_mid, pre = fused_post_norm_add_pre_norm(x, r, w_post, 1e-8, w_pre, 1e-5)
    assert h_mid.shape == x.shape and pre.shape == x.shape
    (h_mid.float().sum() + pre.float().sum()).backward()
    assert x.grad is not None and r.grad is not None

    # Empty tensors (0 tokens).
    empty_x = torch.empty(2, 0, 16, dtype=torch.bfloat16, requires_grad=True)
    empty_r = torch.empty(2, 0, 16, dtype=torch.bfloat16, requires_grad=True)
    w16 = torch.zeros(16, dtype=torch.bfloat16, requires_grad=True)
    assert centered_rms_norm(empty_x, w16, 1e-5).shape == (2, 0, 16)
    assert fused_post_norm_add(empty_x, empty_r, w16, 1e-8).shape == (2, 0, 16)
    eh, ep = fused_post_norm_add_pre_norm(empty_x, empty_r, w16, 1e-8, w16, 1e-5)
    assert eh.shape == (2, 0, 16) and ep.shape == (2, 0, 16)

    empty_q = torch.empty(2, 0, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    empty_k = torch.empty(2, 0, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    empty_c = torch.empty(2, 0, 8, dtype=torch.bfloat16)
    eq, ek = qk_norm_rope(empty_q, empty_k, empty_c, empty_c, 1e-5, 3.87)
    assert eq.shape == (2, 4, 0, 8) and ek.shape == (2, 2, 0, 8)
    assert sigmoid_mul(empty_x, empty_r).shape == (2, 0, 16)


def test_validation_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="weight shape"):
        centered_rms_norm(torch.randn(2, 16), torch.randn(15), 1e-5)
    with pytest.raises(ValueError, match="does not match"):
        fused_post_norm_add(torch.randn(2, 16), torch.randn(3, 16), torch.randn(16), 1e-8)
    with pytest.raises(ValueError, match="both cos and sin"):
        qk_norm_rope(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 2, 8), torch.ones(1, 2, 8), None, 1e-5, 3.87)
    with pytest.raises(ValueError, match="even head_dim"):
        qk_norm_rope(
            torch.randn(1, 2, 4, 7),
            torch.randn(1, 2, 2, 7),
            torch.ones(1, 2, 7),
            torch.zeros(1, 2, 7),
            1e-5,
            3.87,
        )
    with pytest.raises(ValueError, match="does not match"):
        sigmoid_mul(torch.randn(2, 4, 8), torch.randn(2, 4, 16))


def test_env_helpers_default_on_and_toggle():
    for var, reader in (
        ("HALO_MUSE_GLIMMER_FUSED_NORMS", muse_glimmer_fused_norms_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_MLP", muse_glimmer_fused_mlp_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_ATTN", muse_glimmer_fused_attn_enabled),
    ):
        with env_pinned(var, ""):
            assert reader() is True
        with env_pinned(var, "0"):
            assert reader() is False
        with env_pinned(var, "1"):
            assert reader() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
