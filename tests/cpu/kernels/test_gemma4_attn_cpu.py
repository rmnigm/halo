"""CPU parity, fp64 gradcheck, and TRITON_INTERPRET kernel tests for ``halo.kernels.gemma4_attn``."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

from halo.kernels import gemma4_attn as ga
from halo.kernels import gemma4_norms as gn
from halo.kernels.gemma4_attn import (
    fused_gemma4_qkv_prep,
    fused_qk_norm_rope_transpose,
    warm_gemma4_attn_kernels,
)

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except ImportError:
    GPUTarget = None  # type: ignore[assignment,misc]
    ASTSource = None  # type: ignore[assignment,misc]

_EPS = 1e-6


def _build_gemma4_rope(
    batch: int,
    seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    *,
    proportional: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer_type = "full_attention" if proportional else "sliding_attention"
    cfg = Gemma4TextConfig(
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=head_dim,
        global_head_dim=head_dim,
        attention_k_eq_v=proportional,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
        },
    )
    rotary = Gemma4TextRotaryEmbedding(cfg)
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch, -1)
    dummy = torch.empty((batch, seq_len, 1), dtype=dtype)
    cos, sin = rotary(dummy, position_ids, layer_type=layer_type)
    if proportional:
        # Confirm non-rotary dimensions carry cos=1, sin=0 in proportional RoPE.
        rot_half = int(0.25 * head_dim // 2)
        assert torch.all(cos[..., rot_half : head_dim // 2] == 1)
        assert torch.all(sin[..., rot_half : head_dim // 2] == 0)
    return cos, sin


def _ref_gemma4_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = _EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    q_norm = Gemma4RMSNorm(head_dim, eps=eps, with_scale=True)
    k_norm = Gemma4RMSNorm(head_dim, eps=eps, with_scale=True)
    v_norm = Gemma4RMSNorm(head_dim, eps=eps, with_scale=False)
    q_norm._parameters["weight"] = w_q
    k_norm._parameters["weight"] = w_k

    q_out = apply_rotary_pos_emb(q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    k_out = apply_rotary_pos_emb(k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    v_src = k if v is None else v
    v_out = v_norm(v_src).transpose(1, 2)
    return q_out, k_out, v_out


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    return (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("mode", "batch", "seq_len", "h_q", "h_kv", "head_dim", "k_eq_v"),
    [
        ("sliding_256", 2, 11, 16, 8, 256, False),
        ("global_512_keqv", 2, 9, 16, 2, 512, True),
    ],
)
@pytest.mark.parametrize("trainable_weights", [True, False])
@pytest.mark.parametrize("out_layout", ["bhsd", "bshd"])
def test_fused_gemma4_qkv_prep_matches_transformers(
    dtype, mode, batch, seq_len, h_q, h_kv, head_dim, k_eq_v, trainable_weights, out_layout
):
    del mode
    torch.manual_seed(42)
    q0 = torch.randn((batch, seq_len, h_q, head_dim), dtype=dtype)
    k0 = torch.randn((batch, seq_len, h_kv, head_dim), dtype=dtype)
    v0 = None if k_eq_v else torch.randn((batch, seq_len, h_kv, head_dim), dtype=dtype)
    # Non-unit weights catch any accidental Gemma-2 (1 + w) offset.
    wq0 = torch.randn((head_dim,), dtype=dtype) * 0.3 + 0.35
    wk0 = torch.randn((head_dim,), dtype=dtype) * 0.3 - 0.25
    cos, sin = _build_gemma4_rope(batch, seq_len, head_dim, dtype, proportional=k_eq_v)

    if out_layout == "bshd":
        gq = torch.randn((batch, seq_len, h_q, head_dim), dtype=dtype).transpose(1, 2)
        gk = torch.randn((batch, seq_len, h_kv, head_dim), dtype=dtype).transpose(1, 2)
        gv = torch.randn((batch, seq_len, h_kv, head_dim), dtype=dtype).transpose(1, 2)
    else:
        gq = torch.randn((batch, h_q, seq_len, head_dim), dtype=dtype)
        gk = torch.randn((batch, h_kv, seq_len, head_dim), dtype=dtype)
        gv = torch.randn((batch, h_kv, seq_len, head_dim), dtype=dtype)

    def _run(fn):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = None if k_eq_v else v0.clone().requires_grad_(True)
        wq = wq0.clone().requires_grad_(trainable_weights)
        wk = wk0.clone().requires_grad_(trainable_weights)
        qo, ko, vo = fn(q, k, v, wq, wk, cos, sin, _EPS)
        (qo * gq).sum().add((ko * gk).sum()).add((vo * gv).sum()).backward()
        return (qo, ko, vo), (q.grad, k.grad, None if v is None else v.grad, wq.grad, wk.grad)

    outs_fused, grads_fused = _run(lambda *a: fused_gemma4_qkv_prep(*a, out_layout=out_layout))
    outs_ref, grads_ref = _run(_ref_gemma4_qkv)
    atol, rtol = _tol(dtype)

    for got, want in zip(outs_fused, outs_ref, strict=True):
        if out_layout == "bhsd":
            assert got.is_contiguous()
        else:
            assert got.transpose(1, 2).is_contiguous()
            assert got.transpose(1, 2).contiguous().data_ptr() == got.data_ptr()
        assert got.dtype == want.dtype and got.shape == want.shape
        if dtype == torch.bfloat16:
            torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    for got, want in zip(grads_fused, grads_ref, strict=True):
        if want is None:
            assert got is None
        else:
            assert got is not None and got.dtype == want.dtype and got.shape == want.shape
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [256, 512])
@pytest.mark.parametrize("trainable_weight", [True, False])
def test_fused_qk_norm_rope_transpose_matches_transformers(dtype, head_dim, trainable_weight):
    torch.manual_seed(11)
    batch, seq_len, n_heads = 2, 7, 16
    x0 = torch.randn((batch, seq_len, n_heads, head_dim), dtype=dtype)
    w0 = torch.randn((head_dim,), dtype=dtype) * 0.3 + 0.4
    cos, sin = _build_gemma4_rope(batch, seq_len, head_dim, dtype, proportional=(head_dim == 512))

    xf = x0.clone().requires_grad_(True)
    wf = w0.clone().requires_grad_(trainable_weight)
    out_fused = fused_qk_norm_rope_transpose(xf, wf, cos, sin, _EPS)

    xr = x0.clone().requires_grad_(True)
    wr = w0.clone().requires_grad_(trainable_weight)
    norm = Gemma4RMSNorm(head_dim, eps=_EPS, with_scale=True)
    norm._parameters["weight"] = wr
    out_ref = apply_rotary_pos_emb(norm(xr), cos, sin, unsqueeze_dim=2).transpose(1, 2)

    assert out_fused.is_contiguous()
    atol, rtol = _tol(dtype)
    if dtype == torch.bfloat16:
        torch.testing.assert_close(out_fused, out_ref, atol=1e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(out_fused, out_ref, atol=atol, rtol=rtol)

    torch.manual_seed(13)
    grad_out = torch.randn_like(out_ref)
    out_fused.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(xf.grad, xr.grad, atol=atol, rtol=rtol)
    if trainable_weight:
        torch.testing.assert_close(wf.grad, wr.grad, atol=atol, rtol=rtol)
    else:
        assert wf.grad is None


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("out_layout", ["bhsd", "bshd"])
def test_fused_gemma4_qkv_prep_fp64_gradcheck(k_eq_v, out_layout):
    torch.manual_seed(3)
    batch, seq_len, h_q, h_kv, head_dim = 2, 3, 2, 2, 6
    q = torch.randn((batch, seq_len, h_q, head_dim), dtype=torch.float64, requires_grad=True)
    k = torch.randn((batch, seq_len, h_kv, head_dim), dtype=torch.float64, requires_grad=True)
    wq = (torch.randn((head_dim,), dtype=torch.float64) * 0.4 + 0.5).requires_grad_(True)
    wk = (torch.randn((head_dim,), dtype=torch.float64) * 0.4 - 0.3).requires_grad_(True)
    # Asymmetric cos/sin across halves tests the general adjoint of rotate_half.
    cos = torch.randn((batch, seq_len, head_dim), dtype=torch.float64)
    sin = torch.randn((batch, seq_len, head_dim), dtype=torch.float64)

    if k_eq_v:
        assert torch.autograd.gradcheck(
            lambda q_, k_, wq_, wk_: fused_gemma4_qkv_prep(
                q_, k_, None, wq_, wk_, cos, sin, _EPS, out_layout=out_layout
            ),
            (q, k, wq, wk),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        v = torch.randn((batch, seq_len, h_kv, head_dim), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, wq_, wk_: fused_gemma4_qkv_prep(
                q_, k_, v_, wq_, wk_, cos, sin, _EPS, out_layout=out_layout
            ),
            (q, k, v, wq, wk),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


def test_fused_qk_norm_rope_transpose_fp64_gradcheck():
    torch.manual_seed(5)
    batch, seq_len, n_heads, head_dim = 2, 3, 2, 6
    x = torch.randn((batch, seq_len, n_heads, head_dim), dtype=torch.float64, requires_grad=True)
    w = (torch.randn((head_dim,), dtype=torch.float64) * 0.4 + 0.3).requires_grad_(True)
    cos = torch.randn((batch, seq_len, head_dim), dtype=torch.float64)
    sin = torch.randn((batch, seq_len, head_dim), dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x_, w_: fused_qk_norm_rope_transpose(x_, w_, cos, sin, _EPS),
        (x, w),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_broadcast_rope_mixed_dtypes_and_non_contiguous_inputs():
    torch.manual_seed(21)
    batch, seq_len, h_q, h_kv, head_dim = 3, 5, 4, 2, 32
    qkv = torch.randn((batch, seq_len, h_q + 2 * h_kv, head_dim), dtype=torch.bfloat16)
    q = qkv[:, :, :h_q, :]
    k = qkv[:, :, h_q : h_q + h_kv, :]
    v = qkv[:, :, h_q + h_kv :, :]
    assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()

    wq = torch.randn((head_dim,), dtype=torch.float32) * 0.3 + 0.5
    wk = torch.randn((head_dim,), dtype=torch.float32) * 0.3 - 0.2
    cos_1 = torch.randn((1, seq_len, head_dim), dtype=torch.bfloat16).cos()
    sin_1 = torch.randn((1, seq_len, head_dim), dtype=torch.bfloat16).sin()

    qo_bcast, ko_bcast, vo_bcast = fused_gemma4_qkv_prep(q, k, v, wq, wk, cos_1, sin_1, _EPS)
    qo_ref, ko_ref, vo_ref = _ref_gemma4_qkv(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        wq,
        wk,
        cos_1.expand(batch, -1, -1),
        sin_1.expand(batch, -1, -1),
        _EPS,
    )
    assert torch.equal(qo_bcast, qo_ref)
    assert torch.equal(ko_bcast, ko_ref)
    assert torch.equal(vo_bcast, vo_ref)


def test_empty_batch_seq_invalid_inputs_and_cpu_warmup():
    for empty_shape in ((0, 4, 4, 16), (2, 0, 4, 16)):
        batch, seq_len, h_q, head_dim = empty_shape
        for out_layout in ("bhsd", "bshd"):
            q = torch.empty(empty_shape, dtype=torch.float32, requires_grad=True)
            k = torch.empty((batch, seq_len, 2, head_dim), dtype=torch.float32, requires_grad=True)
            v = torch.empty((batch, seq_len, 2, head_dim), dtype=torch.float32, requires_grad=True)
            wq = torch.ones((head_dim,), dtype=torch.float32, requires_grad=True)
            wk = torch.ones((head_dim,), dtype=torch.float32, requires_grad=True)
            cos = torch.ones((batch, seq_len, head_dim), dtype=torch.float32)
            sin = torch.zeros((batch, seq_len, head_dim), dtype=torch.float32)
            qo, ko, vo = fused_gemma4_qkv_prep(q, k, v, wq, wk, cos, sin, _EPS, out_layout=out_layout)
            assert qo.shape == (batch, h_q, seq_len, head_dim)
            assert ko.shape == vo.shape == (batch, 2, seq_len, head_dim)
            if out_layout == "bshd":
                assert qo.transpose(1, 2).is_contiguous()
                assert ko.transpose(1, 2).is_contiguous()
                assert vo.transpose(1, 2).is_contiguous()
            (qo.sum() + ko.sum() + vo.sum()).backward()
            assert torch.equal(wq.grad, torch.zeros_like(wq))
            assert torch.equal(wk.grad, torch.zeros_like(wk))

        out_qk = fused_qk_norm_rope_transpose(q, wq, cos, sin, _EPS)
        assert out_qk.shape == (batch, h_q, seq_len, head_dim)

    # Odd head_dim
    with pytest.raises(ValueError, match="even"):
        fused_gemma4_qkv_prep(
            torch.randn(1, 2, 2, 15),
            torch.randn(1, 2, 2, 15),
            None,
            torch.ones(15),
            torch.ones(15),
            torch.ones(1, 2, 15),
            torch.zeros(1, 2, 15),
            _EPS,
        )
    with pytest.raises(ValueError, match="even"):
        fused_qk_norm_rope_transpose(
            torch.randn(1, 2, 2, 15),
            torch.ones(15),
            torch.ones(1, 2, 15),
            torch.zeros(1, 2, 15),
            _EPS,
        )
    # Mismatched v shape
    with pytest.raises(ValueError, match="does not match k"):
        fused_gemma4_qkv_prep(
            torch.randn(1, 2, 4, 16),
            torch.randn(1, 2, 2, 16),
            torch.randn(1, 2, 3, 16),
            torch.ones(16),
            torch.ones(16),
            torch.ones(1, 2, 16),
            torch.zeros(1, 2, 16),
            _EPS,
        )
    # Mismatched cos/sin shape
    with pytest.raises(ValueError, match="cos/sin shape"):
        fused_gemma4_qkv_prep(
            torch.randn(2, 3, 4, 16),
            torch.randn(2, 3, 2, 16),
            None,
            torch.ones(16),
            torch.ones(16),
            torch.ones(2, 4, 16),
            torch.zeros(2, 4, 16),
            _EPS,
        )
    # Mismatched weight shape
    with pytest.raises(ValueError, match="weight shape"):
        fused_qk_norm_rope_transpose(
            torch.randn(1, 2, 4, 16),
            torch.ones(32),
            torch.ones(1, 2, 16),
            torch.zeros(1, 2, 16),
            _EPS,
        )

    # Invalid out_layout
    with pytest.raises(ValueError, match="out_layout"):
        fused_gemma4_qkv_prep(
            torch.randn(1, 2, 4, 16),
            torch.randn(1, 2, 2, 16),
            None,
            torch.ones(16),
            torch.ones(16),
            torch.ones(1, 2, 16),
            torch.zeros(1, 2, 16),
            _EPS,
            out_layout="nhwc",  # type: ignore[arg-type]
        )

    # CPU warmup is a clean no-op without touching CUDA.
    warm_gemma4_attn_kernels((256, 512), torch.bfloat16, torch.device("cpu"))
    warm_gemma4_attn_kernels((256, 512), torch.bfloat16, torch.device("cpu"), warm_bshd=True)

    # Attention kernels share gemma4_norms helpers (including 4-CTA/SM resolve_dw_groups and reduce_stacked_pdw).
    assert ga.resolve_dw_groups is gn.resolve_dw_groups
    assert ga.reduce_stacked_pdw is gn.reduce_stacked_pdw


_TRITON_INTERPRET_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, apply_rotary_pos_emb
from halo.kernels import gemma4_attn as ga

# Exercise the real Triton kernels on CPU via Triton's interpreter.
ga.is_triton_eligible = lambda *tensors: all(t.dtype in ga.SUPPORTED_DTYPES for t in tensors)
# Force multi-token-per-group deterministic partial reduction (num_groups < n_tokens).
ga.resolve_dw_groups = lambda n_tokens, _device: min(n_tokens, 3)

eps = 1e-6

def ref_qkv(q, k, v, wq, wk, cos, sin):
    d = q.shape[-1]
    qn = Gemma4RMSNorm(d, eps=eps, with_scale=True)
    kn = Gemma4RMSNorm(d, eps=eps, with_scale=True)
    vn = Gemma4RMSNorm(d, eps=eps, with_scale=False)
    qn._parameters["weight"] = wq
    kn._parameters["weight"] = wk
    qo = apply_rotary_pos_emb(qn(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    ko = apply_rotary_pos_emb(kn(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    vo = vn(k if v is None else v).transpose(1, 2)
    return qo, ko, vo

# 1. Sliding (non-pow2 even D=36) & Global k_eq_v=True (D=64) in fp32 and bf16 with transposed grads & asymmetric cos/sin
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 4e-2)):
    for k_eq_v, (B, S, Hq, Hkv, D) in ((False, (2, 5, 4, 2, 36)), (True, (2, 4, 4, 2, 64))):
        torch.manual_seed(101)
        qkv_buf = torch.randn((B, S, Hq + (Hkv if k_eq_v else 2 * Hkv), D), dtype=dtype)
        q0 = qkv_buf[:, :, :Hq, :]
        k0 = qkv_buf[:, :, Hq : Hq + Hkv, :]
        v0 = None if k_eq_v else qkv_buf[:, :, Hq + Hkv :, :]
        wq0 = torch.randn((D,), dtype=dtype) * 0.3 + 0.4
        wk0 = torch.randn((D,), dtype=dtype) * 0.3 - 0.25
        # Sliced & broadcast cos/sin for B>1 when k_eq_v=True, full [B, S, D] when k_eq_v=False
        cos_full = torch.randn((1 if k_eq_v else B, S + 2, D), dtype=dtype)[:, :S, :].cos()
        sin_full = torch.randn((1 if k_eq_v else B, S + 2, D), dtype=dtype)[:, :S, :].sin()

        # Transposed upstream grads [B, H, S, D] (as FlashAttention backward emits)
        torch.manual_seed(202)
        gq = torch.randn((B, S, Hq, D), dtype=dtype).transpose(1, 2)
        gk = torch.randn((B, S, Hkv, D), dtype=dtype).transpose(1, 2)
        gv = torch.randn((B, S, Hkv, D), dtype=dtype).transpose(1, 2)
        assert not gq.is_contiguous() and gq.stride(-1) == 1
        assert ga._ensure_last_contig(gq).data_ptr() == gq.data_ptr()

        for out_layout in ("bhsd", "bshd"):
            for wq_grad, wk_grad in ((True, True), (True, False), (False, False)):
                qf = q0.detach().clone().requires_grad_(True)
                kf = k0.detach().clone().requires_grad_(True)
                vf = None if k_eq_v else v0.detach().clone().requires_grad_(True)
                wqf = wq0.clone().requires_grad_(wq_grad)
                wkf = wk0.clone().requires_grad_(wk_grad)
                qo, ko, vo = ga.fused_gemma4_qkv_prep(qf, kf, vf, wqf, wkf, cos_full, sin_full, eps, out_layout=out_layout)
                if out_layout == "bhsd":
                    assert qo.is_contiguous() and ko.is_contiguous() and vo.is_contiguous()
                else:
                    assert qo.transpose(1, 2).is_contiguous() and ko.transpose(1, 2).is_contiguous() and vo.transpose(1, 2).is_contiguous()
                    assert qo.transpose(1, 2).contiguous().data_ptr() == qo.data_ptr()
                    assert ko.transpose(1, 2).contiguous().data_ptr() == ko.data_ptr()
                    assert vo.transpose(1, 2).contiguous().data_ptr() == vo.data_ptr()
                torch.autograd.backward((qo, ko, vo), (gq, gk, gv))

                qr = q0.detach().clone().requires_grad_(True)
                kr = k0.detach().clone().requires_grad_(True)
                vr = None if k_eq_v else v0.detach().clone().requires_grad_(True)
                wqr = wq0.clone().requires_grad_(wq_grad)
                wkr = wk0.clone().requires_grad_(wk_grad)
                qo_r, ko_r, vo_r = ref_qkv(qr, kr, vr, wqr, wkr, cos_full.expand(B, -1, -1), sin_full.expand(B, -1, -1))
                torch.autograd.backward((qo_r, ko_r, vo_r), (gq, gk, gv))

                torch.testing.assert_close(qo, qo_r, atol=tol, rtol=tol)
                torch.testing.assert_close(ko, ko_r, atol=tol, rtol=tol)
                torch.testing.assert_close(vo, vo_r, atol=tol, rtol=tol)
                torch.testing.assert_close(qf.grad, qr.grad, atol=tol, rtol=tol)
                torch.testing.assert_close(kf.grad, kr.grad, atol=tol, rtol=tol)
                if not k_eq_v:
                    torch.testing.assert_close(vf.grad, vr.grad, atol=tol, rtol=tol)
                if wq_grad:
                    torch.testing.assert_close(wqf.grad, wqr.grad, atol=tol, rtol=tol)
                else:
                    assert wqf.grad is None
                if wk_grad:
                    torch.testing.assert_close(wkf.grad, wkr.grad, atol=tol, rtol=tol)
                else:
                    assert wkf.grad is None

# 2. Partial gradient flags: only v requires grad (COMPUTE_DQ=COMPUTE_DK=COMPUTE_DW=False, COMPUTE_DV=True)
torch.manual_seed(303)
q_no = torch.randn((2, 4, 3, 20), dtype=torch.float32)
k_no = torch.randn((2, 4, 2, 20), dtype=torch.float32)
v_only = torch.randn((2, 4, 2, 20), dtype=torch.float32, requires_grad=True)
wq_no = torch.ones((20,), dtype=torch.float32)
wk_no = torch.ones((20,), dtype=torch.float32)
cos_no = torch.randn((2, 4, 20), dtype=torch.float32)
sin_no = torch.randn((2, 4, 20), dtype=torch.float32)
_, _, vo_only = ga.fused_gemma4_qkv_prep(q_no, k_no, v_only, wq_no, wk_no, cos_no, sin_no, eps)
gv_only = torch.randn_like(vo_only)
vo_only.backward(gv_only)
v_ref_in = v_only.detach().clone().requires_grad_(True)
_, _, vo_only_r = ref_qkv(q_no, k_no, v_ref_in, wq_no, wk_no, cos_no, sin_no)
vo_only_r.backward(gv_only)
torch.testing.assert_close(v_only.grad, v_ref_in.grad, atol=1e-5, rtol=1e-5)

# 3. k_eq_v=True with ONLY grad_v_out (grad_q_out=None, grad_k_out=None)
k_vonly = torch.randn((2, 4, 2, 20), dtype=torch.float32, requires_grad=True)
wq_t = torch.randn((20,), dtype=torch.float32, requires_grad=True)
wk_t = torch.randn((20,), dtype=torch.float32, requires_grad=True)
_, _, vo_keqv = ga.fused_gemma4_qkv_prep(q_no, k_vonly, None, wq_t, wk_t, cos_no, sin_no, eps)
vo_keqv.backward(gv_only)
k_vonly_r = k_vonly.detach().clone().requires_grad_(True)
_, _, vo_keqv_r = ref_qkv(q_no, k_vonly_r, None, wq_t.detach(), wk_t.detach(), cos_no, sin_no)
vo_keqv_r.backward(gv_only)
torch.testing.assert_close(k_vonly.grad, k_vonly_r.grad, atol=1e-5, rtol=1e-5)
assert torch.equal(wq_t.grad, torch.zeros_like(wq_t))
assert torch.equal(wk_t.grad, torch.zeros_like(wk_t))

# 4. Deterministic bitwise-identical dw across repeated calls
def run_dw():
    q_d = q_no.clone().requires_grad_(True)
    k_d = k_no.clone().requires_grad_(True)
    v_d = v_only.detach().clone().requires_grad_(True)
    wq_d = torch.randn((20,), dtype=torch.float32) * 0.2 + 0.5
    wk_d = torch.randn((20,), dtype=torch.float32) * 0.2 - 0.3
    torch.manual_seed(404)
    wq_d = (torch.randn((20,), dtype=torch.float32) * 0.2 + 0.5).requires_grad_(True)
    wk_d = (torch.randn((20,), dtype=torch.float32) * 0.2 - 0.3).requires_grad_(True)
    qo_d, ko_d, vo_d = ga.fused_gemma4_qkv_prep(q_d, k_d, v_d, wq_d, wk_d, cos_no, sin_no, eps)
    (qo_d.sum() + ko_d.sum() + vo_d.sum()).backward()
    return wq_d.grad, wk_d.grad

dwq1, dwk1 = run_dw()
dwq2, dwk2 = run_dw()
assert torch.equal(dwq1, dwq2) and torch.equal(dwk1, dwk2)

# 5. Standalone fused_qk_norm_rope_transpose through Triton interpreter (trainable + frozen, non-pow2 D=36, fp32 & bf16)
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 4e-2)):
    torch.manual_seed(505)
    x0 = torch.randn((2, 5, 4, 36), dtype=dtype)
    w0 = torch.randn((36,), dtype=dtype) * 0.3 + 0.5
    cos_s = torch.randn((1, 5, 36), dtype=dtype).cos()
    sin_s = torch.randn((1, 5, 36), dtype=dtype).sin()
    g_out = torch.randn((2, 5, 4, 36), dtype=dtype).transpose(1, 2)
    for w_grad in (True, False):
        xf = x0.clone().requires_grad_(True)
        wf = w0.clone().requires_grad_(w_grad)
        of = ga.fused_qk_norm_rope_transpose(xf, wf, cos_s, sin_s, eps)
        of.backward(g_out)

        xr = x0.clone().requires_grad_(True)
        wr = w0.clone().requires_grad_(w_grad)
        nm = Gemma4RMSNorm(36, eps=eps, with_scale=True)
        nm._parameters["weight"] = wr
        o_r = apply_rotary_pos_emb(nm(xr), cos_s.expand(2, -1, -1), sin_s.expand(2, -1, -1), unsqueeze_dim=2).transpose(1, 2)
        o_r.backward(g_out)

        torch.testing.assert_close(of, o_r, atol=tol, rtol=tol)
        torch.testing.assert_close(xf.grad, xr.grad, atol=tol, rtol=tol)
        if w_grad:
            torch.testing.assert_close(wf.grad, wr.grad, atol=tol, rtol=tol)
        else:
            assert wf.grad is None

# 6. Empty batch through Triton autograd functions
for out_layout in ("bhsd", "bshd"):
    q_e = torch.empty((0, 4, 4, 16), dtype=torch.float32, requires_grad=True)
    k_e = torch.empty((0, 4, 2, 16), dtype=torch.float32, requires_grad=True)
    wq_e = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    wk_e = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    cos_e = torch.ones((0, 4, 16), dtype=torch.float32)
    sin_e = torch.zeros((0, 4, 16), dtype=torch.float32)
    qo_e, ko_e, vo_e = ga.fused_gemma4_qkv_prep(q_e, k_e, None, wq_e, wk_e, cos_e, sin_e, eps, out_layout=out_layout)
    (qo_e.sum() + ko_e.sum() + vo_e.sum()).backward()
    assert qo_e.shape == (0, 4, 4, 16) and ko_e.shape == vo_e.shape == (0, 2, 4, 16)
    if out_layout == "bshd":
        assert qo_e.transpose(1, 2).is_contiguous()
        assert ko_e.transpose(1, 2).is_contiguous()
        assert vo_e.transpose(1, 2).is_contiguous()
    assert torch.equal(wq_e.grad, torch.zeros_like(wq_e)) and torch.equal(wk_e.grad, torch.zeros_like(wk_e))
o_qe = ga.fused_qk_norm_rope_transpose(q_e, wq_e, cos_e, sin_e, eps)
o_qe.sum().backward()
assert o_qe.shape == (0, 4, 4, 16)

print("TRITON_INTERPRET_ALL_OK")
"""


def test_triton_kernels_cpu_interpreter_parity():
    pytest.importorskip("triton")
    result = subprocess.run(
        [sys.executable, "-c", _TRITON_INTERPRET_SCRIPT],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "TRITON_INTERPRET_ALL_OK" in result.stdout


def test_fwd_kernels_disable_fp_fusion_and_emit_no_bf16_fma(monkeypatch):
    if not ga.HAS_TRITON:
        pytest.skip("Triton not installed")

    recorded: dict[str, dict] = {}

    def _spy(name: str):
        class _Launcher:
            def __getitem__(self, _grid):
                def _launch(*_args, **kwargs):
                    recorded[name] = dict(kwargs)

                return _launch

        return _Launcher()

    monkeypatch.setattr(
        ga, "is_triton_eligible", lambda *tensors: all(t.dtype in ga.SUPPORTED_DTYPES for t in tensors)
    )
    monkeypatch.setattr(ga, "_gemma4_qkv_prep_fwd_kernel", _spy("qkv_fwd"))
    monkeypatch.setattr(ga, "_qk_norm_rope_transpose_fwd_kernel", _spy("qk_fwd"))

    q = torch.randn((1, 2, 4, 16), dtype=torch.bfloat16)
    k = torch.randn((1, 2, 2, 16), dtype=torch.bfloat16)
    v = torch.randn((1, 2, 2, 16), dtype=torch.bfloat16)
    wq = torch.ones((16,), dtype=torch.bfloat16)
    wk = torch.ones((16,), dtype=torch.bfloat16)
    cos = torch.ones((1, 2, 16), dtype=torch.bfloat16)
    sin = torch.zeros((1, 2, 16), dtype=torch.bfloat16)

    fused_gemma4_qkv_prep(q, k, v, wq, wk, cos, sin, _EPS)
    fused_qk_norm_rope_transpose(q, wq, cos, sin, _EPS)
    assert recorded["qkv_fwd"].get("enable_fp_fusion") is False
    assert recorded["qk_fwd"].get("enable_fp_fusion") is False

    # Restore real kernels and verify offline SM90 PTX compilation emits zero bf16 FMA contraction.
    monkeypatch.undo()
    if GPUTarget is None or ASTSource is None:
        return

    target = GPUTarget("cuda", 90, 32)
    qkv_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "wq_ptr": "*bf16",
        "wk_ptr": "*bf16",
        "cos_ptr": "*bf16",
        "sin_ptr": "*bf16",
        "q_out_ptr": "*bf16",
        "k_out_ptr": "*bf16",
        "v_out_ptr": "*bf16",
        "rstd_q_ptr": "*fp32",
        "rstd_k_ptr": "*fp32",
        "rstd_v_ptr": "*fp32",
        "S": "i32",
        "H_q": "i32",
        "H_kv": "i32",
        "half_d": "i32",
        "stride_qb": "i32",
        "stride_qs": "i32",
        "stride_qh": "i32",
        "stride_kb": "i32",
        "stride_ks": "i32",
        "stride_kh": "i32",
        "stride_vb": "i32",
        "stride_vs": "i32",
        "stride_vh": "i32",
        "stride_cos_b": "i32",
        "stride_cos_s": "i32",
        "stride_sin_b": "i32",
        "stride_sin_s": "i32",
        "eps": "fp32",
        "K_EQ_V": "constexpr",
        "OUT_BSHD": "constexpr",
        "BLOCK_HALF": "constexpr",
    }
    for block_half, k_eq_v in ((128, False), (256, True)):
        compiled = ga.triton.compile(
            ASTSource(
                fn=ga._gemma4_qkv_prep_fwd_kernel,
                signature=qkv_sig,
                constexprs={"K_EQ_V": k_eq_v, "OUT_BSHD": False, "BLOCK_HALF": block_half},
            ),
            target=target,
            options={"enable_fp_fusion": False, "num_warps": 4},
        )
        ptx = compiled.asm["ptx"]
        assert "fma" not in ptx, f"Unexpected FMA in qkv_fwd SM90 PTX (BLOCK_HALF={block_half})"
        assert ".local" not in ptx, f"Unexpected register spill in qkv_fwd SM90 PTX (BLOCK_HALF={block_half})"

    qk_sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "cos_ptr": "*bf16",
        "sin_ptr": "*bf16",
        "out_ptr": "*bf16",
        "rstd_ptr": "*fp32",
        "S": "i32",
        "H": "i32",
        "half_d": "i32",
        "stride_xb": "i32",
        "stride_xs": "i32",
        "stride_xh": "i32",
        "stride_cos_b": "i32",
        "stride_cos_s": "i32",
        "stride_sin_b": "i32",
        "stride_sin_s": "i32",
        "eps": "fp32",
        "BLOCK_HALF": "constexpr",
    }
    compiled_qk = ga.triton.compile(
        ASTSource(fn=ga._qk_norm_rope_transpose_fwd_kernel, signature=qk_sig, constexprs={"BLOCK_HALF": 128}),
        target=target,
        options={"enable_fp_fusion": False, "num_warps": 4},
    )
    ptx_qk = compiled_qk.asm["ptx"]
    assert "fma" not in ptx_qk, "Unexpected FMA in qk_fwd SM90 PTX"
    assert ".local" not in ptx_qk, "Unexpected register spill in qk_fwd SM90 PTX"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
