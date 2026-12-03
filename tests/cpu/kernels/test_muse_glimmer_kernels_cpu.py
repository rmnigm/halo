#!/usr/bin/env python
"""CPU eager fallback and autograd checks for Muse Glimmer's fused kernels: forward parity, finite-difference
gradcheck across all 5 ops (RoPE/NoPE, trainable/frozen weights), non-clobbering residual gradients, odd/non-contiguous
and empty shapes, validation errors, and env-var defaults."""

from __future__ import annotations

import copy
import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.distributed.fsdp import FSDPModule
from transformers.integrations import flash_attention as flash_attention_integration
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import (
    DEFAULT_SELECTIVE_GC_BUDGET_FRACTION,
    env_pinned,
    muse_glimmer_fused_attn_enabled,
    muse_glimmer_fused_mlp_enabled,
    muse_glimmer_fused_norms_enabled,
    muse_glimmer_sparse_head_enabled,
    selective_gc_budget_fraction,
)
from halo.kernels import muse_glimmer as muse_glimmer_kernels
from halo.kernels.frozen_lora_linear import PackedLinearWithLoRA
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm,
    qk_norm_rope,
    sigmoid_mul,
    warm_muse_glimmer_kernels,
)
from halo.kernels.muse_glimmer_head import _SPARSE_COMPACTION_MIN_TOKENS
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.packed_lora import (
    forward_packed_projections,
    is_fsdp_module,
    resolve_packable_projections,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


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
    *,
    head_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    wd = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf = q.to(wd), k.to(wd)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * scale
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf = cos.to(wd).unsqueeze(2), sin.to(wd).unsqueeze(2)
        uq = uq * cf + _ref_rotate_half(uq) * sf
        uk = uk * cf + _ref_rotate_half(uk) * sf
    if head_first:
        return uq.transpose(1, 2).to(q.dtype), uk.transpose(1, 2).to(k.dtype)
    return uq.to(q.dtype), uk.to(k.dtype)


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


@pytest.mark.parametrize("head_first", [True, False], ids=["bhsd", "bshd"])
@pytest.mark.parametrize("has_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("broadcast_batch", [False, True], ids=["batched_cos", "broadcast_cos"])
def test_qk_norm_rope_forward_and_gradcheck(head_first, has_rope, broadcast_batch):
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
    oq, ok = qk_norm_rope(q, k, cos, sin, eps, scale, head_first=head_first)
    ref_q, ref_k = _ref_qk_norm_rope(q, k, cos, sin, eps, scale, head_first=head_first)
    expected_q_shape = (B, H_q, S, D) if head_first else (B, S, H_q, D)
    expected_k_shape = (B, H_k, S, D) if head_first else (B, S, H_k, D)
    assert oq.shape == expected_q_shape
    assert ok.shape == expected_k_shape
    torch.testing.assert_close(oq, ref_q, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ok, ref_k, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        lambda a, b: qk_norm_rope(a, b, cos, sin, eps, scale, head_first=head_first), (q, k)
    )


def test_sigmoid_mul_forward_and_gradcheck():
    torch.manual_seed(5)
    a = torch.randn(2, 7, 13, dtype=torch.float64, requires_grad=True)
    g = torch.randn(2, 7, 13, dtype=torch.float64, requires_grad=True)

    out = sigmoid_mul(a, g)
    expected = a * torch.sigmoid(g)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(sigmoid_mul, (a, g))


def test_sigmoid_mul_strided_gate_forward_and_gradcheck():
    torch.manual_seed(15)
    a = torch.randn(2, 5, 13, dtype=torch.float64, requires_grad=True)
    packed = torch.randn(2, 5, 32, dtype=torch.float64)
    g = packed[..., 19:].requires_grad_(True)
    assert not g.is_contiguous() and g.stride(-1) == 1

    out = sigmoid_mul(a, g)
    torch.testing.assert_close(out, a * torch.sigmoid(g), atol=1e-12, rtol=1e-12)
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


def _unique_storage_bytes(module: torch.nn.Module, extra_tensors: tuple[torch.Tensor, ...] = ()) -> int:
    seen: dict[int, int] = {}
    for param in module.parameters():
        st = param.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
    for t in extra_tensors:
        st = t.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values())


def test_packed_linear_with_lora_gradcheck_and_edge_shapes():
    torch.manual_seed(7)
    x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    packed_w = torch.randn(9, 6, dtype=torch.float64, requires_grad=False)
    a0 = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
    wb0 = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    a1 = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    wb1 = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    specs = ((0, 4, 2.0), (4, 5, 0.75))

    out = PackedLinearWithLoRA.apply(x, packed_w, specs, a0, wb0, a1, wb1)
    expected_base = torch.nn.functional.linear(x, packed_w)
    expected_lora = torch.cat([2.0 * (a0 @ wb0.t()), 0.75 * (a1 @ wb1.t())], dim=-1)
    torch.testing.assert_close(out, expected_base + expected_lora, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        lambda x_, a0_, wb0_, a1_, wb1_: PackedLinearWithLoRA.apply(x_, packed_w, specs, a0_, wb0_, a1_, wb1_),
        (x, a0, wb0, a1, wb1),
    )

    # 1D and 0-token inputs.
    x1d = torch.randn(6, dtype=torch.float64, requires_grad=True)
    a1d = torch.randn(2, dtype=torch.float64, requires_grad=True)
    out1d = PackedLinearWithLoRA.apply(x1d, packed_w, ((0, 4, 1.5),), a1d, wb0.detach())
    assert out1d.shape == (9,)
    out1d.sum().backward()
    assert x1d.grad.shape == (6,) and a1d.grad.shape == (2,)

    x0 = torch.empty(2, 0, 6, dtype=torch.float64, requires_grad=True)
    a0_empty = torch.empty(2, 0, 2, dtype=torch.float64, requires_grad=True)
    wb0_empty = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    out0 = PackedLinearWithLoRA.apply(x0, packed_w, ((0, 4, 1.5),), a0_empty, wb0_empty)
    assert out0.shape == (2, 0, 9)
    out0.sum().backward()
    assert torch.equal(wb0_empty.grad, torch.zeros_like(wb0_empty))


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["no_dropout", "dropout_0.05"])
def test_zero_copy_packing_plain_and_lora_parity(tmp_path, lora_dropout):
    torch.manual_seed(11)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    for p in base_model.parameters():
        p.requires_grad_(False)

    # 1. Plain frozen nn.Linear packing on MLP and Attention.
    layer0 = base_model.model.language_model.layers[0]
    mlp_plain = copy.deepcopy(layer0.mlp)
    attn_plain = copy.deepcopy(layer0.self_attn)
    ref_mlp_sd = {k: v.clone() for k, v in mlp_plain.state_dict().items()}
    mlp_bytes_before = _unique_storage_bytes(mlp_plain)
    attn_bytes_before = _unique_storage_bytes(attn_plain)

    x = torch.randn(2, 6, base_model.config.text_config.hidden_size, dtype=torch.float32, requires_grad=True)
    mlp_projs = (mlp_plain.gate_proj, mlp_plain.up_proj)
    packed_mlp_w, mlp_dims, mlp_flags = resolve_packable_projections(
        mlp_plain, muse_glimmer_family._PACKED_MLP_ATTR, mlp_projs, x, require_cuda=False
    )
    assert mlp_plain._halo_packed_gate_up_w is packed_mlp_w
    assert mlp_plain.gate_proj.weight.data.data_ptr() == packed_mlp_w.data_ptr()
    assert mlp_plain.up_proj.weight.data.data_ptr() == packed_mlp_w[mlp_dims[0] :].data_ptr()
    assert _unique_storage_bytes(mlp_plain, (packed_mlp_w,)) == mlp_bytes_before
    for k, v in mlp_plain.state_dict().items():
        assert torch.equal(v, ref_mlp_sd[k])

    gate_up = forward_packed_projections(x, packed_mlp_w, mlp_projs, mlp_dims, mlp_flags)
    ref_gate_up = torch.cat([layer0.mlp.gate_proj(x), layer0.mlp.up_proj(x)], dim=-1)
    torch.testing.assert_close(gate_up, ref_gate_up, atol=1e-5, rtol=1e-5)

    attn_projs = (attn_plain.q_proj, attn_plain.k_proj, attn_plain.v_proj, attn_plain.gate_proj)
    packed_attn_w, attn_dims, attn_flags = resolve_packable_projections(
        attn_plain, muse_glimmer_family._PACKED_ATTN_ATTR, attn_projs, x, require_cuda=False
    )
    assert attn_plain._halo_packed_qkvg_w is packed_attn_w
    assert _unique_storage_bytes(attn_plain, (packed_attn_w,)) == attn_bytes_before
    qkvg = forward_packed_projections(x, packed_attn_w, attn_projs, attn_dims, attn_flags)
    ref_qkvg = torch.cat(
        [
            layer0.self_attn.q_proj(x),
            layer0.self_attn.k_proj(x),
            layer0.self_attn.v_proj(x),
            layer0.self_attn.gate_proj(x),
        ],
        dim=-1,
    )
    torch.testing.assert_close(qkvg, ref_qkvg, atol=1e-5, rtol=1e-5)

    # save_pretrained + from_pretrained works cleanly with disjoint packed views in state_dict.
    save_model = copy.deepcopy(base_model)
    save_mlp = save_model.model.language_model.layers[0].mlp
    save_projs = (save_mlp.gate_proj, save_mlp.up_proj)
    resolve_packable_projections(save_mlp, muse_glimmer_family._PACKED_MLP_ATTR, save_projs, x, require_cuda=False)
    save_dir = tmp_path / "packed_save"
    save_model.save_pretrained(save_dir)
    reloaded = type(save_model).from_pretrained(save_dir)
    assert torch.equal(reloaded.model.language_model.layers[0].mlp.gate_proj.weight, save_mlp.gate_proj.weight)
    assert torch.equal(reloaded.model.language_model.layers[0].mlp.up_proj.weight, save_mlp.up_proj.weight)

    # 2. PEFT LoraLinear (including attn gate_proj without LoRA!) with lora_dropout=0.0 and 0.05.
    lora_pattern = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    torch.manual_seed(19)
    peft_model = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=4, lora_alpha=12, lora_dropout=lora_dropout, target_modules=lora_pattern),
    ).train()
    # Non-zero lora_B exercises both da/lora_A grads and lora_dropout RNG masks.
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    ref_peft = copy.deepcopy(peft_model)

    for module_name in ("mlp", "self_attn"):
        mod = getattr(peft_model.base_model.model.model.language_model.layers[0], module_name)
        ref_mod = getattr(ref_peft.base_model.model.model.language_model.layers[0], module_name)
        projs = (
            (mod.gate_proj, mod.up_proj)
            if module_name == "mlp"
            else (mod.q_proj, mod.k_proj, mod.v_proj, mod.gate_proj)
        )
        ref_projs = (
            (ref_mod.gate_proj, ref_mod.up_proj)
            if module_name == "mlp"
            else (ref_mod.q_proj, ref_mod.k_proj, ref_mod.v_proj, ref_mod.gate_proj)
        )
        cache_attr = (
            muse_glimmer_family._PACKED_MLP_ATTR if module_name == "mlp" else muse_glimmer_family._PACKED_ATTN_ATTR
        )

        bytes_before = _unique_storage_bytes(mod)
        sd_before = {k: v.clone() for k, v in mod.state_dict().items()}

        x_ref = x.detach().clone().requires_grad_(True)
        x_pack = x.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 6, sum(p.out_features for p in ref_projs))

        torch.manual_seed(1234)
        ref_out = torch.cat([p(x_ref) for p in ref_projs], dim=-1)
        ref_out.backward(cot)

        torch.manual_seed(1234)
        packed_info = resolve_packable_projections(mod, cache_attr, projs, x_pack, require_cuda=False)
        assert packed_info is not None
        packed_w, out_dims, is_lora_flags = packed_info
        assert _unique_storage_bytes(mod, (packed_w,)) == bytes_before
        for k, v in mod.state_dict().items():
            assert torch.equal(v, sd_before[k])

        pack_out = forward_packed_projections(x_pack, packed_w, projs, out_dims, is_lora_flags)
        pack_out.backward(cot)

        torch.testing.assert_close(pack_out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x_pack.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        ref_params = dict(ref_mod.named_parameters())
        checked_non_zero = False
        for pname, param in mod.named_parameters():
            ref_grad = ref_params[pname].grad
            if ref_grad is not None:
                assert param.grad is not None, pname
                torch.testing.assert_close(param.grad, ref_grad, atol=1e-5, rtol=1e-5, msg=pname)
                if ref_grad.norm() > 0:
                    checked_non_zero = True
            else:
                assert param.grad is None, pname
        assert checked_non_zero, f"no non-zero LoRA gradients checked on {module_name}"


def test_zero_copy_packing_guards_and_fallbacks():
    torch.manual_seed(21)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    for p in base_model.parameters():
        p.requires_grad_(False)
    lora_pattern = r".*language_model\.layers\.0\.mlp\.(gate_proj|up_proj)"
    peft_model = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=lora_pattern),
    ).train()
    mlp = peft_model.base_model.model.model.language_model.layers[0].mlp
    projs = (mlp.gate_proj, mlp.up_proj)
    x = torch.randn(1, 4, base_model.config.text_config.hidden_size)

    # Trainable base weight is refused.
    mlp.gate_proj.base_layer.weight.requires_grad_(True)
    assert (
        resolve_packable_projections(mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x, require_cuda=False) is None
    )
    mlp.gate_proj.base_layer.weight.requires_grad_(False)

    # Pack once, then verify guards invalidate cleanly.
    packed_w, out_dims, is_lora_flags = resolve_packable_projections(
        mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x, require_cuda=False
    )
    assert packed_w is mlp._halo_packed_gate_up_w

    # Hook on proj or base_layer refuses fused path.
    hook = mlp.gate_proj.register_forward_hook(lambda *_a: None)
    try:
        assert (
            resolve_packable_projections(mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x, require_cuda=False)
            is None
        )
    finally:
        hook.remove()

    # Merged / disabled adapters refuse fused path.
    mlp.gate_proj.merge()
    try:
        assert (
            resolve_packable_projections(mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x, require_cuda=False)
            is None
        )
    finally:
        mlp.gate_proj.unmerge()

    mlp.gate_proj.enable_adapters(False)
    try:
        assert (
            resolve_packable_projections(mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x, require_cuda=False)
            is None
        )
    finally:
        mlp.gate_proj.enable_adapters(True)

    # Weight cast/reallocation invalidates stale packed tensor and repacks on new dtype.
    mlp_fp16 = copy.deepcopy(mlp).half()
    x_fp16 = x.half()
    repacked_w, _, _ = resolve_packable_projections(
        mlp_fp16,
        muse_glimmer_family._PACKED_MLP_ATTR,
        (mlp_fp16.gate_proj, mlp_fp16.up_proj),
        x_fp16,
        require_cuda=False,
        fp8_mode="off",
    )
    assert repacked_w.dtype == torch.float16
    assert repacked_w.data_ptr() != packed_w.data_ptr()
    assert mlp_fp16.gate_proj.base_layer.weight.data.data_ptr() == repacked_w.data_ptr()

    # lora_bias=True falls back smoothly via extra_deltas and matches PEFT.
    peft_bias = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=4, lora_alpha=8, lora_bias=True, target_modules=lora_pattern),
    ).train()
    mlp_bias = peft_bias.base_model.model.model.language_model.layers[0].mlp
    bias_projs = (mlp_bias.gate_proj, mlp_bias.up_proj)
    bw, bdims, bflags = resolve_packable_projections(
        mlp_bias, muse_glimmer_family._PACKED_MLP_ATTR, bias_projs, x, require_cuda=False
    )
    torch.testing.assert_close(
        forward_packed_projections(x, bw, bias_projs, bdims, bflags),
        torch.cat([mlp_bias.gate_proj(x), mlp_bias.up_proj(x)], dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_packed_weights_safetensors_merge_and_apply_cleanup(tmp_path):
    """Packed weights stay safe for ``safetensors.torch.save_file`` (plain frozen and PEFT ``merge_and_unload()``)
    and drop their packed cache cleanly on ``.to(dtype=...)`` and ``.cpu()`` without leaving aliased storages."""
    torch.manual_seed(31)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16)
    for p in base_model.parameters():
        p.requires_grad_(False)

    layer0 = base_model.model.language_model.layers[0]
    x_bf16 = torch.randn(1, 4, base_model.config.text_config.hidden_size, dtype=torch.bfloat16)

    # 1. Plain frozen nn.Linear packing -> state_dict() has disjoint storages and save_file succeeds.
    mlp_projs = (layer0.mlp.gate_proj, layer0.mlp.up_proj)
    attn_projs = (
        layer0.self_attn.q_proj,
        layer0.self_attn.k_proj,
        layer0.self_attn.v_proj,
        layer0.self_attn.gate_proj,
    )
    packed_mlp, _, _ = resolve_packable_projections(
        layer0.mlp, muse_glimmer_family._PACKED_MLP_ATTR, mlp_projs, x_bf16, require_cuda=False, fp8_mode="off"
    )
    packed_attn, _, _ = resolve_packable_projections(
        layer0.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR, attn_projs, x_bf16, require_cuda=False, fp8_mode="off"
    )
    sd = base_model.state_dict()
    mlp_ptrs = {
        sd["model.language_model.layers.0.mlp.gate_proj.weight"].untyped_storage().data_ptr(),
        sd["model.language_model.layers.0.mlp.up_proj.weight"].untyped_storage().data_ptr(),
    }
    assert len(mlp_ptrs) == 2
    assert packed_mlp.untyped_storage().data_ptr() not in mlp_ptrs
    attn_ptrs = {
        sd[f"model.language_model.layers.0.self_attn.{name}.weight"].untyped_storage().data_ptr()
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj")
    }
    assert len(attn_ptrs) == 4
    assert packed_attn.untyped_storage().data_ptr() not in attn_ptrs

    plain_path = tmp_path / "plain_packed.safetensors"
    safetensors_save_file(sd, str(plain_path))
    reloaded_plain = safetensors_load_file(str(plain_path))
    assert torch.equal(
        reloaded_plain["model.language_model.layers.0.mlp.gate_proj.weight"], layer0.mlp.gate_proj.weight
    )
    assert torch.equal(
        reloaded_plain["model.language_model.layers.0.self_attn.v_proj.weight"], layer0.self_attn.v_proj.weight
    )

    # 2. .to(dtype=torch.float32) and .cpu() clear packed caches and keep storages unaliased.
    base_model.to(dtype=torch.float32)
    assert not hasattr(layer0.mlp, muse_glimmer_family._PACKED_MLP_ATTR)
    assert not hasattr(layer0.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR)

    x_fp32 = x_bf16.float()
    resolve_packable_projections(
        layer0.mlp, muse_glimmer_family._PACKED_MLP_ATTR, mlp_projs, x_fp32, require_cuda=False
    )
    resolve_packable_projections(
        layer0.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR, attn_projs, x_fp32, require_cuda=False
    )
    assert hasattr(layer0.mlp, muse_glimmer_family._PACKED_MLP_ATTR)
    assert hasattr(layer0.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR)

    base_model.cpu()
    assert not hasattr(layer0.mlp, muse_glimmer_family._PACKED_MLP_ATTR)
    assert not hasattr(layer0.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR)
    assert layer0.mlp.gate_proj.weight.storage_offset() == 0
    assert layer0.mlp.up_proj.weight.storage_offset() == 0
    safetensors_save_file(base_model.state_dict(), str(tmp_path / "post_cpu.safetensors"))

    # 3. PEFT LoRA packed -> merge_and_unload() -> save_file & save_pretrained succeed with merged values.
    lora_pattern = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    peft_model = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=lora_pattern),
    ).train()
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)

    peft_layer0 = peft_model.base_model.model.model.language_model.layers[0]
    resolve_packable_projections(
        peft_layer0.mlp,
        muse_glimmer_family._PACKED_MLP_ATTR,
        (peft_layer0.mlp.gate_proj, peft_layer0.mlp.up_proj),
        x_fp32,
        require_cuda=False,
    )
    resolve_packable_projections(
        peft_layer0.self_attn,
        muse_glimmer_family._PACKED_ATTN_ATTR,
        (
            peft_layer0.self_attn.q_proj,
            peft_layer0.self_attn.k_proj,
            peft_layer0.self_attn.v_proj,
            peft_layer0.self_attn.gate_proj,
        ),
        x_fp32,
        require_cuda=False,
    )
    merged = peft_model.merge_and_unload()
    merged_path = tmp_path / "merged.safetensors"
    safetensors_save_file(merged.state_dict(), str(merged_path))
    save_dir = tmp_path / "merged_hf"
    merged.save_pretrained(save_dir)
    reloaded_hf = type(merged).from_pretrained(save_dir)
    assert torch.equal(
        reloaded_hf.model.language_model.layers[0].mlp.gate_proj.weight,
        merged.model.language_model.layers[0].mlp.gate_proj.weight,
    )


def test_packed_multi_adapter_preserves_input_dtype_parity():
    """Mixed-dtype active adapters (bf16 + fp32) each cast from the original input ``x`` without overwriting it."""
    torch.manual_seed(37)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16)
    for p in base_model.parameters():
        p.requires_grad_(False)
    lora_pattern = r".*language_model\.layers\.0\.mlp\.(gate_proj|up_proj)"
    peft_model = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=lora_pattern),
        adapter_name="adapter_bf16",
    )
    peft_model.add_adapter(
        "adapter_fp32",
        LoraConfig(r=4, lora_alpha=12, lora_dropout=0.0, target_modules=lora_pattern),
    )
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.normal_(std=0.1)
            if "adapter_bf16" in name:
                param.data = param.data.to(torch.bfloat16)
            elif "adapter_fp32" in name:
                param.data = param.data.to(torch.float32)

    mlp = peft_model.base_model.model.model.language_model.layers[0].mlp
    for order in (["adapter_bf16", "adapter_fp32"], ["adapter_fp32", "adapter_bf16"]):
        for proj in (mlp.gate_proj, mlp.up_proj):
            proj.set_adapter(order)
        peft_model.train()
        peft_model.zero_grad(set_to_none=True)

        ref_mlp = copy.deepcopy(mlp)
        x_ref = torch.randn(2, 5, base_model.config.text_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        x_pack = x_ref.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 5, mlp.gate_proj.out_features + mlp.up_proj.out_features, dtype=torch.bfloat16)

        ref_out = torch.cat([ref_mlp.gate_proj(x_ref), ref_mlp.up_proj(x_ref)], dim=-1)
        ref_out.backward(cot)

        projs = (mlp.gate_proj, mlp.up_proj)
        packed_w, out_dims, is_lora_flags = resolve_packable_projections(
            mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs, x_pack, require_cuda=False, fp8_mode="off"
        )
        pack_out = forward_packed_projections(x_pack, packed_w, projs, out_dims, is_lora_flags)
        pack_out.backward(cot)

        torch.testing.assert_close(pack_out, ref_out, atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(x_pack.grad, x_ref.grad, atol=5e-2, rtol=2e-2)
        ref_params = dict(ref_mlp.named_parameters())
        for name, param in mlp.named_parameters():
            if ref_params[name].grad is None:
                assert param.grad is None, name
            else:
                torch.testing.assert_close(param.grad, ref_params[name].grad, atol=5e-2, rtol=2e-2, msg=name)

    # On fp32 base: ["adapter_fp32", "adapter_bf16"] matches eager PEFT to fp32 tolerance (1e-5), and
    # ["adapter_bf16", "adapter_fp32"] proves fp32 input x is NOT truncated to bf16 before reaching adapter_fp32.
    fp32_mlp = copy.deepcopy(mlp).float()
    for name, param in fp32_mlp.named_parameters():
        if "adapter_bf16" in name:
            param.data = param.data.to(torch.bfloat16)
    for proj in (fp32_mlp.gate_proj, fp32_mlp.up_proj):
        proj.set_adapter(["adapter_fp32", "adapter_bf16"])
    ref_fp32_mlp = copy.deepcopy(fp32_mlp)
    x_fp32_ref = torch.randn(2, 5, base_model.config.text_config.hidden_size, dtype=torch.float32, requires_grad=True)
    x_fp32_pack = x_fp32_ref.detach().clone().requires_grad_(True)
    cot_fp32 = torch.randn(2, 5, fp32_mlp.gate_proj.out_features + fp32_mlp.up_proj.out_features, dtype=torch.float32)
    ref_fp32_out = torch.cat([ref_fp32_mlp.gate_proj(x_fp32_ref), ref_fp32_mlp.up_proj(x_fp32_ref)], dim=-1)
    ref_fp32_out.backward(cot_fp32)
    projs_fp32 = (fp32_mlp.gate_proj, fp32_mlp.up_proj)
    pw_fp32, dims_fp32, flags_fp32 = resolve_packable_projections(
        fp32_mlp, muse_glimmer_family._PACKED_MLP_ATTR, projs_fp32, x_fp32_pack, require_cuda=False
    )
    pack_fp32_out = forward_packed_projections(x_fp32_pack, pw_fp32, projs_fp32, dims_fp32, flags_fp32)
    pack_fp32_out.backward(cot_fp32)
    torch.testing.assert_close(pack_fp32_out, ref_fp32_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_fp32_pack.grad, x_fp32_ref.grad, atol=1e-5, rtol=1e-5)

    for proj in projs_fp32:
        proj.set_adapter(["adapter_bf16", "adapter_fp32"])
    x_fp32_order2 = x_fp32_ref.detach().clone().requires_grad_(True)
    out_order2 = forward_packed_projections(x_fp32_order2, pw_fp32, projs_fp32, dims_fp32, flags_fp32)
    expected_parts = []
    for proj in projs_fp32:
        res = proj.base_layer(x_fp32_order2)
        for name in proj.active_adapters:
            x_cast = proj._cast_input_dtype(x_fp32_order2, proj.lora_A[name].weight.dtype)
            res = res + proj.lora_B[name](proj.lora_A[name](x_cast)) * float(proj.scaling[name])
        expected_parts.append(res)
    torch.testing.assert_close(out_order2, torch.cat(expected_parts, dim=-1), atol=1e-5, rtol=1e-5)


def test_resolve_packable_projections_rejects_fsdp2_module():
    """FSDP2-wrapped modules carrying ``FSDPModule`` in their MRO are never in-place packed."""
    torch.manual_seed(41)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    for p in base_model.parameters():
        p.requires_grad_(False)
    mlp = copy.deepcopy(base_model.model.language_model.layers[0].mlp)
    x = torch.randn(1, 3, base_model.config.text_config.hidden_size)

    # 1. Owner itself wrapped as FSDPModule.
    fsdp_owner = copy.deepcopy(mlp)
    fsdp_owner.__class__ = type("FSDPMuseGlimmerTextMLP", (FSDPModule, type(fsdp_owner)), {})
    assert is_fsdp_module(fsdp_owner)
    assert (
        resolve_packable_projections(
            fsdp_owner,
            muse_glimmer_family._PACKED_MLP_ATTR,
            (fsdp_owner.gate_proj, fsdp_owner.up_proj),
            x,
            require_cuda=False,
        )
        is None
    )

    # 2. Child projection wrapped as FSDPModule (not nn.Linear exact type, and _is_fsdp_module True).
    fsdp_proj = copy.deepcopy(mlp)
    fsdp_proj.gate_proj.__class__ = type("FSDPLinear", (FSDPModule, type(fsdp_proj.gate_proj)), {})
    assert is_fsdp_module(fsdp_proj.gate_proj)
    assert (
        resolve_packable_projections(
            fsdp_proj,
            muse_glimmer_family._PACKED_MLP_ATTR,
            (fsdp_proj.gate_proj, fsdp_proj.up_proj),
            x,
            require_cuda=False,
        )
        is None
    )


def test_warm_muse_glimmer_kernels_covers_layer0_frozen_residual_and_gate():
    """Layer 0 with frozen embed_tokens/gate_proj produces COMPUTE_DR=False and COMPUTE_DG=False backward graphs."""
    torch.manual_seed(43)
    s = torch.randn(2, 16, dtype=torch.float64, requires_grad=True)
    res_frozen = torch.randn(2, 16, dtype=torch.float64, requires_grad=False)
    w_post = (torch.randn(16, dtype=torch.float64) * 0.1).requires_grad_(False)
    w_pre = (torch.randn(16, dtype=torch.float64) * 0.1).requires_grad_(False)
    h_mid, pre = fused_post_norm_add_pre_norm(s, res_frozen, w_post, 1e-8, w_pre, 1e-5)
    (ds,) = torch.autograd.grad((h_mid, pre), (s,), (torch.ones_like(h_mid), torch.ones_like(pre)))
    assert ds.shape == s.shape

    a = torch.randn(2, 16, dtype=torch.float64, requires_grad=True)
    g_frozen = torch.randn(2, 16, dtype=torch.float64, requires_grad=False)
    gated = sigmoid_mul(a, g_frozen)
    (da,) = torch.autograd.grad(gated, (a,), torch.ones_like(gated))
    torch.testing.assert_close(da, torch.sigmoid(g_frozen), atol=1e-12, rtol=1e-12)

    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    seen_res_req_grad: list[bool] = []
    seen_gate_req_grad: list[bool] = []
    orig_sandwich = muse_glimmer_kernels.fused_post_norm_add_pre_norm
    orig_sigmoid = muse_glimmer_kernels.sigmoid_mul

    def spy_sandwich(sublayer_out, residual, *args, **kwargs):
        seen_res_req_grad.append(residual.requires_grad)
        return orig_sandwich(sublayer_out, residual, *args, **kwargs)

    def spy_sigmoid(attn_output, gate):
        seen_gate_req_grad.append(gate.requires_grad)
        return orig_sigmoid(attn_output, gate)

    with (
        patch.object(muse_glimmer_kernels, "_HAS_TRITON", True),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(
            muse_glimmer_kernels,
            "_model_cuda_dtypes",
            return_value=(torch.device("cpu"), torch.float32, torch.float32),
        ),
        patch.object(muse_glimmer_kernels, "fused_post_norm_add_pre_norm", side_effect=spy_sandwich),
        patch.object(muse_glimmer_kernels, "sigmoid_mul", side_effect=spy_sigmoid),
    ):
        warm_muse_glimmer_kernels(model)

    assert False in seen_res_req_grad and True in seen_res_req_grad
    assert False in seen_gate_req_grad and True in seen_gate_req_grad


def test_decoder_layer_patch_preserves_signature_and_output_attentions_fallback():
    """``_patch_decoder_layer`` preserves upstream positional parameters and falls back when ``output_attentions=True``."""
    cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    orig_params = tuple(inspect.signature(cls.forward).parameters)
    orig_forward = cls.forward
    called_original: list[dict] = []
    called_sandwich: list[bool] = []

    def spy_original(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        called_original.append(dict(kwargs))
        return hidden_states

    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        device = torch.device("cpu")

        @property
        def data(self):
            return torch.empty(0)

    try:
        cls.forward = spy_original
        muse_glimmer_family._patch_decoder_layer()
        assert tuple(inspect.signature(cls.forward).parameters) == orig_params
        # Unwrap GradientCheckpointingLayer wrapper -> takes_legacy_cache_names -> patched forward.
        inner_fn = cls.forward.__wrapped__.__wrapped__.__wrapped__
        assert tuple(inspect.signature(inner_fn, follow_wrapped=False).parameters) == orig_params

        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().eval()
        layer = model.model.language_model.layers[0]
        fake_x = _FakeCudaTensor()
        with (
            patch.object(muse_glimmer_family, "_can_fuse_sandwich_norm", return_value=True),
            patch.object(
                muse_glimmer_family,
                "run_sandwich_decoder_block",
                side_effect=lambda *a, **kw: called_sandwich.append(True) or fake_x,
            ),
        ):
            assert layer(fake_x, None, None, None, None, output_attentions=False) is fake_x
            assert len(called_sandwich) == 1 and not called_original
            assert layer(fake_x, None, None, None, None, output_attentions=True) is fake_x
            assert len(called_sandwich) == 1
            assert len(called_original) == 1 and called_original[0]["output_attentions"] is True
    finally:
        cls.forward = orig_forward


def test_bshd_flash_attention_dispatch_preserves_kwargs():
    class _DummyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
            self.is_causal = True
            self.attention_dropout = 0.1
            self.scaling = 0.25
            self.layer_idx = 3
            self.config = SimpleNamespace(_attn_implementation="flash_attention_4")

    q = torch.randn(2, 5, 4, 8, dtype=torch.float32)
    k = torch.randn(2, 5, 2, 8, dtype=torch.float32)
    v = torch.randn(2, 5, 2, 8, dtype=torch.float32)
    pos = torch.arange(5).unsqueeze(0).expand(2, -1)
    dummy = _DummyAttn().train()
    captured = {}

    def fake_flash_fwd(query, key, value, attn_mask, **kwargs):
        captured["shapes"] = (query.shape, key.shape, value.shape)
        captured["attn_mask"] = attn_mask
        captured["kwargs"] = kwargs
        return torch.zeros_like(query)

    call_kwargs = {"sliding_window": 128, "position_ids": pos}
    with patch.object(flash_attention_integration, "_flash_attention_forward", side_effect=fake_flash_fwd):
        out = muse_glimmer_family._run_bshd_flash_attention(dummy, q, k, v, None, call_kwargs)
    assert out.shape == q.shape
    assert captured["shapes"] == ((2, 5, 4, 8), (2, 5, 2, 8), (2, 5, 2, 8))
    assert captured["kwargs"]["query_length"] == 5
    assert captured["kwargs"]["is_causal"] is True
    assert captured["kwargs"]["dropout"] == 0.1
    assert captured["kwargs"]["softmax_scale"] == 0.25
    assert captured["kwargs"]["sliding_window"] == 128
    assert captured["kwargs"]["target_dtype"] == torch.bfloat16
    assert captured["kwargs"]["attn_implementation"] == "flash_attention_4"
    assert captured["kwargs"]["layer_idx"] == 3
    assert torch.equal(captured["kwargs"]["position_ids"], pos)


def test_env_helpers_default_on_and_toggle():
    for var, reader in (
        ("HALO_MUSE_GLIMMER_FUSED_NORMS", muse_glimmer_fused_norms_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_MLP", muse_glimmer_fused_mlp_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_ATTN", muse_glimmer_fused_attn_enabled),
        ("HALO_MUSE_GLIMMER_SPARSE_HEAD", muse_glimmer_sparse_head_enabled),
    ):
        with env_pinned(var, ""):
            assert reader() is True
        with env_pinned(var, "0"):
            assert reader() is False
        with env_pinned(var, "1"):
            assert reader() is True

    assert DEFAULT_SELECTIVE_GC_BUDGET_FRACTION == 0.90
    assert _SPARSE_COMPACTION_MIN_TOKENS == 128
    with env_pinned("HALO_SELECTIVE_GC_BUDGET_FRACTION", ""):
        assert selective_gc_budget_fraction() == 0.90
    with env_pinned("HALO_SELECTIVE_GC_BUDGET_FRACTION", "0.85"):
        assert selective_gc_budget_fraction() == 0.85
    for bad in ("1.5", "0"):
        with env_pinned("HALO_SELECTIVE_GC_BUDGET_FRACTION", bad):
            assert selective_gc_budget_fraction() == 0.90


def test_attention_patch_falls_back_when_qk_norm_has_hooks():
    cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    orig_forward = cls.forward
    called_original: list[bool] = []
    called_qk_rope: list[bool] = []
    try:
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train().float()
        attn = model.model.language_model.layers[0].self_attn
        hidden_size = model.config.text_config.hidden_size
        head_dim = model.config.text_config.head_dim

        def stub_original(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            called_original.append(True)
            return hidden_states, None

        cls.forward = stub_original
        muse_glimmer_family._patch_attention()

        x = torch.randn(1, 4, hidden_size, dtype=torch.float32)
        cos = torch.ones(1, 4, head_dim, dtype=torch.float32)
        sin = torch.zeros(1, 4, head_dim, dtype=torch.float32)

        def stub_qk_rope(q, k, *args, **kwargs):
            called_qk_rope.append(True)
            return q.transpose(1, 2), k.transpose(1, 2)

        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(muse_glimmer_family, "qk_norm_rope", side_effect=stub_qk_rope),
            patch.object(muse_glimmer_family, "sigmoid_mul", side_effect=lambda a, g: a),
            patch.object(muse_glimmer_family, "resolve_packable_projections", return_value=None),
            patch.object(muse_glimmer_family, "run_packed_projection", return_value=None),
        ):
            attn(x, position_embeddings=(cos, sin), attention_mask=None)
            assert len(called_qk_rope) == 1 and not called_original

            handle = attn.qk_norm.register_forward_hook(lambda *_a: None)
            try:
                attn(x, position_embeddings=(cos, sin), attention_mask=None)
            finally:
                handle.remove()
            assert len(called_qk_rope) == 1 and len(called_original) == 1
    finally:
        cls.forward = orig_forward


def test_warm_muse_glimmer_kernels_warms_bf16_alongside_fp32_params(monkeypatch):
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    seen_dtypes: set[torch.dtype] = set()

    def spy_centered(x, weight, eps):
        seen_dtypes.add(x.dtype)
        return x * (1.0 + weight.to(x.dtype))

    monkeypatch.setattr(muse_glimmer_kernels, "_HAS_TRITON", True)
    monkeypatch.setattr(muse_glimmer_kernels, "_device_supports_bf16", lambda _dev: True)
    monkeypatch.setattr(
        muse_glimmer_kernels,
        "_model_cuda_dtypes",
        lambda _m: (torch.device("cpu"), torch.float32, torch.float32),
    )
    monkeypatch.setattr(muse_glimmer_kernels, "centered_rms_norm", spy_centered)
    monkeypatch.setattr(muse_glimmer_kernels, "fused_post_norm_add", lambda x, r, w, e: x + r + w.to(x.dtype))
    monkeypatch.setattr(
        muse_glimmer_kernels,
        "fused_post_norm_add_pre_norm",
        lambda x, r, wp, ep, wpr, epr: (x + r + wp.to(x.dtype), x + wpr.to(x.dtype)),
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_ATTN", "0"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_MLP", "0"),
    ):
        warm_muse_glimmer_kernels(model)
    assert seen_dtypes == {torch.float32, torch.bfloat16}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
