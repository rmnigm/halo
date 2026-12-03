#!/usr/bin/env python
"""CUDA Triton parity, non-clobbering, determinism, warm-up and tiny-model checks for Muse Glimmer's fused kernels
at release shapes (H=6656, H_q=32, H_k=2, D=128, qk_scale_factor=3.87, S=1024 and odd S=4097)."""

from __future__ import annotations

import copy
from unittest.mock import patch

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.env import env_pinned, muse_glimmer_sparse_head_enabled
from halo.kernels import muse_glimmer as kernels
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, supports_frozen_fp8_device
from halo.kernels.fused_glu import GluCombine
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm,
    qk_norm_rope,
    sigmoid_mul,
    warm_muse_glimmer_kernels,
)
from halo.kernels.muse_glimmer_head import _SPARSE_COMPACTION_MIN_TOKENS, fused_muse_head_loss
from halo.models.attention.selection import flash_kernel, preferred_flash_impl
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.families.muse_glimmer_head import _PACKED_LM_HEAD_ATTR, apply_muse_glimmer_head_patch
from halo.models.head_transform import MuseHeadTransform
from halo.models.packed_lora import FrozenFP8PackedBase, restore_all_packed_base_weights
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

RELEASE_H = 6656
RELEASE_HQ = 32
RELEASE_HK = 2
RELEASE_D = 128
RELEASE_QK_SCALE = 3.87
RELEASE_RMS_EPS = 1e-5
RELEASE_POST_EPS = 1e-8
SEQ_LENGTHS = (1024, 4097)
DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))

_KERNEL_FUNCTIONS = (
    kernels._centered_rms_norm_fwd_kernel,
    kernels._centered_rms_norm_bwd_dx_kernel,
    kernels._centered_rms_norm_bwd_dx_dw_kernel,
    kernels._fused_post_norm_add_fwd_kernel,
    kernels._fused_post_norm_add_pre_norm_fwd_kernel,
    kernels._fused_post_norm_add_pre_norm_bwd_dx_kernel,
    kernels._fused_post_norm_add_pre_norm_bwd_dx_dw_kernel,
    kernels._qk_norm_rope_fwd_kernel,
    kernels._qk_norm_rope_bwd_kernel,
    kernels._sigmoid_mul_fwd_kernel,
    kernels._sigmoid_mul_bwd_kernel,
)


def _ref_centered_rms_norm_fp32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd) * (1.0 + w.float())


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_qk_norm_rope_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    scale: float,
    *,
    head_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    qf, kf = q.float(), k.float()
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * scale
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf = cos.float().unsqueeze(2), sin.float().unsqueeze(2)
        uq = uq * cf + _ref_rotate_half(uq) * sf
        uk = uk * cf + _ref_rotate_half(uk) * sf
    if head_first:
        return uq.transpose(1, 2), uk.transpose(1, 2)
    return uq, uk


def _assert_close_rel(actual: torch.Tensor, reference: torch.Tensor, tol: float, label: str) -> None:
    err = fro_rel_err(actual, reference)
    assert err < tol, f"{label}: fro_rel_err={err:.3e} >= {tol:.3e}"


def test_centered_rms_norm_parity(dtype: torch.dtype, tol: float, hidden: int = RELEASE_H) -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    for seq in SEQ_LENGTHS:
        for train_w in (False, True):
            base_x = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            base_w = torch.randn(hidden, generator=gen, device="cuda", dtype=dtype) * 0.2
            cot = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            cot_snap = cot.clone()

            x = base_x.clone().requires_grad_(True)
            w = base_w.clone().requires_grad_(train_w)
            y = centered_rms_norm(x, w, RELEASE_RMS_EPS)
            y.backward(cot)
            assert torch.equal(cot, cot_snap), "centered_rms_norm mutated grad_out"

            rx = base_x.float().requires_grad_(True)
            rw = base_w.float().requires_grad_(train_w)
            ry = _ref_centered_rms_norm_fp32(rx, rw, RELEASE_RMS_EPS)
            ry.backward(cot.float())

            tag = f"centered_rms_norm[{dtype}, S={seq}, H={hidden}, train_w={train_w}]"
            _assert_close_rel(y, ry, tol, f"{tag} fwd")
            _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
            if train_w:
                _assert_close_rel(w.grad, rw.grad, tol, f"{tag} dw")
            else:
                assert w.grad is None, f"{tag} unexpectedly populated frozen w.grad"


def test_post_norm_add_non_clobbering_and_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(13)
    for seq in SEQ_LENGTHS:
        for train_w in (False, True):
            base_s = torch.randn(1, seq, RELEASE_H, generator=gen, device="cuda", dtype=dtype)
            base_r = torch.randn(1, seq, RELEASE_H, generator=gen, device="cuda", dtype=dtype)
            base_w = torch.randn(RELEASE_H, generator=gen, device="cuda", dtype=dtype) * 0.2
            cot = torch.randn(1, seq, RELEASE_H, generator=gen, device="cuda", dtype=dtype)
            cot_snap = cot.clone()

            # Check fused_post_norm_add directly.
            s = base_s.clone().requires_grad_(True)
            r = base_r.clone().requires_grad_(True)
            w = base_w.clone().requires_grad_(train_w)
            out = fused_post_norm_add(s, r, w, RELEASE_POST_EPS)
            out.backward(cot)
            assert torch.equal(cot, cot_snap), "fused_post_norm_add mutated grad_out"

            rs = base_s.clone().float().requires_grad_(True)
            rr = base_r.clone().float().requires_grad_(True)
            rw = base_w.clone().float().requires_grad_(train_w)
            rout = rr + _ref_centered_rms_norm_fp32(rs, rw, RELEASE_POST_EPS)
            rout.backward(cot.float())

            tag = f"fused_post_norm_add[{dtype}, S={seq}, train_w={train_w}]"
            _assert_close_rel(out, rout, tol, f"{tag} fwd")
            _assert_close_rel(s.grad, rs.grad, tol, f"{tag} ds")
            _assert_close_rel(r.grad, rr.grad, tol, f"{tag} dr")
            if train_w:
                _assert_close_rel(w.grad, rw.grad, tol, f"{tag} dw")
            else:
                assert w.grad is None

            # Also verify standalone residual + centered_rms_norm(s, w, eps) never clobbers residual.grad.
            s2 = base_s.clone().requires_grad_(True)
            r2 = base_r.clone().requires_grad_(True)
            w2 = base_w.clone().requires_grad_(train_w)
            (r2 + centered_rms_norm(s2, w2, RELEASE_POST_EPS)).backward(cot)
            assert torch.equal(r2.grad, cot_snap), "standalone post-norm clobbered residual.grad"


def test_sandwich_post_norm_add_pre_norm_parity(dtype: torch.dtype, tol: float, hidden: int = RELEASE_H) -> None:
    gen = torch.Generator(device="cuda").manual_seed(17)
    for seq in SEQ_LENGTHS:
        for train_w in (False, True):
            base_s = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            base_r = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            base_wp = torch.randn(hidden, generator=gen, device="cuda", dtype=dtype) * 0.2
            base_wpr = torch.randn(hidden, generator=gen, device="cuda", dtype=dtype) * 0.2
            cot_h = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            cot_p = torch.randn(1, seq, hidden, generator=gen, device="cuda", dtype=dtype)
            cot_h_snap, cot_p_snap = cot_h.clone(), cot_p.clone()

            s = base_s.clone().requires_grad_(True)
            r = base_r.clone().requires_grad_(True)
            wp = base_wp.clone().requires_grad_(train_w)
            wpr = base_wpr.clone().requires_grad_(train_w)
            h_mid, pre = fused_post_norm_add_pre_norm(s, r, wp, RELEASE_POST_EPS, wpr, RELEASE_RMS_EPS)
            torch.autograd.backward((h_mid, pre), (cot_h, cot_p))
            assert torch.equal(cot_h, cot_h_snap) and torch.equal(cot_p, cot_p_snap)

            rs = base_s.float().requires_grad_(True)
            rr = base_r.float().requires_grad_(True)
            rwp = base_wp.float().requires_grad_(train_w)
            rwpr = base_wpr.float().requires_grad_(train_w)
            rh = rr + _ref_centered_rms_norm_fp32(rs, rwp, RELEASE_POST_EPS)
            rp = _ref_centered_rms_norm_fp32(rh, rwpr, RELEASE_RMS_EPS)
            torch.autograd.backward((rh, rp), (cot_h.float(), cot_p.float()))

            tag = f"sandwich[{dtype}, S={seq}, H={hidden}, train_w={train_w}]"
            _assert_close_rel(h_mid, rh, tol, f"{tag} h_mid")
            _assert_close_rel(pre, rp, tol, f"{tag} pre")
            _assert_close_rel(s.grad, rs.grad, tol, f"{tag} ds")
            _assert_close_rel(r.grad, rr.grad, tol, f"{tag} dr")
            if train_w:
                _assert_close_rel(wp.grad, rwp.grad, tol, f"{tag} dw_post")
                _assert_close_rel(wpr.grad, rwpr.grad, tol, f"{tag} dw_pre")
            else:
                assert wp.grad is None and wpr.grad is None


def test_qk_norm_rope_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(19)
    for seq in SEQ_LENGTHS:
        for head_first in (True, False):
            for has_rope in (True, False):
                base_q = torch.randn(1, seq, RELEASE_HQ, RELEASE_D, generator=gen, device="cuda", dtype=dtype)
                base_k = torch.randn(1, seq, RELEASE_HK, RELEASE_D, generator=gen, device="cuda", dtype=dtype)
                if has_rope:
                    angles = torch.randn(1, seq, RELEASE_D // 2, generator=gen, device="cuda", dtype=torch.float32)
                    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
                    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)
                else:
                    cos = sin = None
                q_shape = (1, RELEASE_HQ, seq, RELEASE_D) if head_first else (1, seq, RELEASE_HQ, RELEASE_D)
                k_shape = (1, RELEASE_HK, seq, RELEASE_D) if head_first else (1, seq, RELEASE_HK, RELEASE_D)
                cot_q = torch.randn(q_shape, generator=gen, device="cuda", dtype=dtype)
                cot_k = torch.randn(k_shape, generator=gen, device="cuda", dtype=dtype)

                q = base_q.clone().requires_grad_(True)
                k = base_k.clone().requires_grad_(True)
                oq, ok = qk_norm_rope(q, k, cos, sin, RELEASE_RMS_EPS, RELEASE_QK_SCALE, head_first=head_first)
                torch.autograd.backward((oq, ok), (cot_q, cot_k))

                rq = base_q.float().requires_grad_(True)
                rk = base_k.float().requires_grad_(True)
                roq, rok = _ref_qk_norm_rope_fp32(
                    rq, rk, cos, sin, RELEASE_RMS_EPS, RELEASE_QK_SCALE, head_first=head_first
                )
                torch.autograd.backward((roq, rok), (cot_q.float(), cot_k.float()))

                tag = f"qk_norm_rope[{dtype}, S={seq}, head_first={head_first}, rope={has_rope}]"
                assert oq.shape == q_shape
                assert ok.shape == k_shape
                _assert_close_rel(oq, roq, tol, f"{tag} oq")
                _assert_close_rel(ok, rok, tol, f"{tag} ok")
                _assert_close_rel(q.grad, rq.grad, tol, f"{tag} dq")
                _assert_close_rel(k.grad, rk.grad, tol, f"{tag} dk")


def test_sigmoid_mul_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(23)
    width = RELEASE_HQ * RELEASE_D
    total_qkvg = width + 2 * RELEASE_HK * RELEASE_D + width
    for seq in SEQ_LENGTHS:
        for strided_gate in (False, True):
            base_a = torch.randn(1, seq, width, generator=gen, device="cuda", dtype=dtype)
            base_g = torch.randn(1, seq, width, generator=gen, device="cuda", dtype=dtype)
            cot = torch.randn(1, seq, width, generator=gen, device="cuda", dtype=dtype)

            a = base_a.clone().requires_grad_(True)
            if strided_gate:
                packed_buf = torch.randn(1, seq, total_qkvg, generator=gen, device="cuda", dtype=dtype)
                with torch.no_grad():
                    packed_buf[..., total_qkvg - width :].copy_(base_g)
                g = packed_buf[..., total_qkvg - width :].detach().requires_grad_(True)
                assert not g.is_contiguous() and g.stride(-1) == 1
            else:
                g = base_g.clone().requires_grad_(True)
            out = sigmoid_mul(a, g)
            out.backward(cot)

            ra = base_a.float().requires_grad_(True)
            rg = base_g.float().requires_grad_(True)
            rout = ra * torch.sigmoid(rg)
            rout.backward(cot.float())

            tag = f"sigmoid_mul[{dtype}, S={seq}, strided_gate={strided_gate}]"
            _assert_close_rel(out, rout, tol, f"{tag} fwd")
            _assert_close_rel(a.grad, ra.grad, tol, f"{tag} da")
            _assert_close_rel(g.grad, rg.grad, tol, f"{tag} dg")


def test_bitwise_determinism() -> None:
    gen = torch.Generator(device="cuda").manual_seed(29)
    s = torch.randn(1, 1024, RELEASE_H, generator=gen, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(1, 1024, RELEASE_H, generator=gen, device="cuda", dtype=torch.bfloat16)
    wp = torch.randn(RELEASE_H, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.2
    wpr = torch.randn(RELEASE_H, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.2
    cot_h = torch.randn_like(s)
    cot_p = torch.randn_like(s)

    def run_once():
        s_, r_, wp_, wpr_ = (t.clone().requires_grad_(True) for t in (s, r, wp, wpr))
        h, p = fused_post_norm_add_pre_norm(s_, r_, wp_, RELEASE_POST_EPS, wpr_, RELEASE_RMS_EPS)
        torch.autograd.backward((h, p), (cot_h, cot_p))
        return h, p, s_.grad, r_.grad, wp_.grad, wpr_.grad

    first, second = run_once(), run_once()
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b), "non-deterministic CUDA kernel output"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def test_warmup_prevents_mid_step_recompilation() -> None:
    class _DummyTextConfig:
        model_type = "muse_glimmer_text"
        hidden_size = RELEASE_H
        head_dim = RELEASE_D
        num_attention_heads = RELEASE_HQ
        num_key_value_heads = RELEASE_HK
        intermediate_size = 19968
        rms_norm_eps = RELEASE_RMS_EPS
        post_norm_eps = RELEASE_POST_EPS
        qk_scale_factor = RELEASE_QK_SCALE

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _DummyTextConfig()
            self.norm_w = torch.nn.Parameter(torch.zeros(RELEASE_H, device="cuda", dtype=torch.bfloat16))

    _clear_kernel_caches()
    assert _compiled_binaries() == 0
    warm_muse_glimmer_kernels(_DummyModel())
    warm_count = _compiled_binaries()
    assert warm_count > 0, "warm_muse_glimmer_kernels compiled nothing"

    for seq in (1, 37, 512, 1024, 4097):
        for train_w in (False, True):
            x = torch.randn(1, seq, RELEASE_H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            res = torch.randn_like(x, requires_grad=True)
            wp = torch.zeros(RELEASE_H, device="cuda", dtype=torch.bfloat16, requires_grad=train_w)
            wpr = torch.zeros(RELEASE_H, device="cuda", dtype=torch.bfloat16, requires_grad=train_w)
            y = centered_rms_norm(x, wp, RELEASE_RMS_EPS)
            y.sum().backward()
            h = fused_post_norm_add(x.detach().requires_grad_(), res.detach().requires_grad_(), wp, RELEASE_POST_EPS)
            h.sum().backward()
            hm, pr = fused_post_norm_add_pre_norm(
                x.detach().requires_grad_(), res.detach().requires_grad_(), wp, RELEASE_POST_EPS, wpr, RELEASE_RMS_EPS
            )
            (hm.sum() + pr.sum()).backward()
        q = torch.randn(1, seq, RELEASE_HQ, RELEASE_D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, seq, RELEASE_HK, RELEASE_D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cos = torch.ones(1, seq, RELEASE_D, device="cuda", dtype=torch.bfloat16)
        sin = torch.zeros(1, seq, RELEASE_D, device="cuda", dtype=torch.bfloat16)
        for head_first in (True, False):
            for c, s in ((cos, sin), (None, None)):
                oq, ok = qk_norm_rope(q, k, c, s, RELEASE_RMS_EPS, RELEASE_QK_SCALE, head_first=head_first)
                (oq.sum() + ok.sum()).backward()
        a = torch.randn(1, seq, RELEASE_HQ * RELEASE_D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn_like(a, requires_grad=True)
        sigmoid_mul(a, g).sum().backward()
        g_packed = torch.randn(1, seq, 8704, device="cuda", dtype=torch.bfloat16)
        sigmoid_mul(a, g_packed[..., 4608:].detach().requires_grad_(True)).sum().backward()
        gate_up = torch.randn(seq, 2 * 19968, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        GluCombine.silu().packed(gate_up).sum().backward()

    assert _compiled_binaries() == warm_count, (
        f"recompiled {_compiled_binaries() - warm_count} kernel binaries after warm-up"
    )


def _unique_cuda_storage_bytes(model: torch.nn.Module) -> int:
    seen: dict[int, int] = {}
    for param in model.parameters():
        st = param.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
    for module in model.modules():
        for attr in (muse_glimmer_family._PACKED_MLP_ATTR, muse_glimmer_family._PACKED_ATTN_ATTR):
            packed = getattr(module, attr, None)
            if isinstance(packed, torch.Tensor):
                st = packed.untyped_storage()
                seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values())


def test_tiny_muse_glimmer_model_and_lora_parity() -> None:
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().float().train()
    base_model.config._attn_implementation = base_model.config.text_config._attn_implementation = "sdpa"
    ids = torch.randint(0, base_model.config.text_config.vocab_size, (2, 16), device="cuda")

    def run_step(model, flag: str, seed: int = 1234):
        model.zero_grad()
        torch.manual_seed(seed)
        with (
            env_pinned("HALO_MUSE_GLIMMER_FUSED_NORMS", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_MLP", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_ATTN", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", "0"),
            env_pinned("HALO_FROZEN_FP8_BASE", "off"),
        ):
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return loss.item(), grads

    eager_loss, eager_grads = run_step(copy.deepcopy(base_model), "0")
    fused_loss, fused_grads = run_step(copy.deepcopy(base_model), "1")
    assert abs(fused_loss - eager_loss) <= 1e-4 * abs(eager_loss), (fused_loss, eager_loss)
    assert fused_grads.keys() == eager_grads.keys()
    for name, ref_grad in eager_grads.items():
        if ref_grad.norm() > 0:
            _assert_close_rel(fused_grads[name], ref_grad, 1e-4, f"tiny_model grad {name}")

    # Verify frozen-base zero-copy packing for both plain nn.Linear and PEFT LoRA (with and without dropout).
    lora_pattern = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    frozen_base = copy.deepcopy(base_model)
    for p in frozen_base.parameters():
        p.requires_grad_(False)

    # Plain frozen nn.Linear model packs base weights with zero extra VRAM.
    plain_frozen = copy.deepcopy(frozen_base)
    plain_bytes_before = _unique_cuda_storage_bytes(plain_frozen)
    plain_sd_before = {k: v.detach().clone() for k, v in plain_frozen.state_dict().items()}
    with (
        env_pinned("HALO_MUSE_GLIMMER_FUSED_NORMS", "1"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_MLP", "1"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_ATTN", "1"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", "0"),
        env_pinned("HALO_FROZEN_FP8_BASE", "off"),
    ):
        plain_out = plain_frozen(input_ids=ids, labels=ids, use_cache=False).loss
    with (
        env_pinned("HALO_MUSE_GLIMMER_FUSED_NORMS", "0"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_MLP", "0"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_ATTN", "0"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", "0"),
        env_pinned("HALO_FROZEN_FP8_BASE", "off"),
    ):
        ref_plain_out = copy.deepcopy(frozen_base)(input_ids=ids, labels=ids, use_cache=False).loss
    assert abs(plain_out.item() - ref_plain_out.item()) <= 1e-4 * max(abs(ref_plain_out.item()), 1.0)
    assert _unique_cuda_storage_bytes(plain_frozen) == plain_bytes_before
    for k, v in plain_frozen.state_dict().items():
        assert torch.equal(v, plain_sd_before[k]), f"state_dict mismatch on {k}"

    def _assert_bf16_not_worse_than_eager(
        fused_grads: dict[str, torch.Tensor],
        eager_grads: dict[str, torch.Tensor],
        fp32_grads: dict[str, torch.Tensor],
        tag: str,
    ) -> None:
        for name, ref_fp32 in fp32_grads.items():
            if ref_fp32.norm() == 0:
                continue
            fused_err = fro_rel_err(fused_grads[name], ref_fp32)
            eager_err = fro_rel_err(eager_grads[name], ref_fp32)
            bound = max(2e-2, 1.6 * eager_err)
            assert fused_err <= bound, (
                f"{tag} {name}: fused_vs_fp32={fused_err:.3e} > bound={bound:.3e} (eager_vs_fp32={eager_err:.3e})"
            )

    for lora_dropout in (0.0, 0.05):
        torch.manual_seed(7)
        peft_fp32 = get_peft_model(
            copy.deepcopy(frozen_base).float(),
            LoraConfig(r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=lora_pattern),
        ).float()
        # Non-zero lora_B exercises lora_A grads, da, and lora_dropout RNG parity.
        with torch.no_grad():
            for pname, param in peft_fp32.named_parameters():
                if "lora_B" in pname:
                    param.normal_(std=0.05)

        peft_fp32_unpacked = copy.deepcopy(peft_fp32)
        peft_fp32_packed = copy.deepcopy(peft_fp32)
        bytes_fp32_before = _unique_cuda_storage_bytes(peft_fp32_packed)
        sd_fp32_before = {k: v.detach().clone() for k, v in peft_fp32_packed.state_dict().items()}

        eager_fp32_loss, eager_fp32_grads = run_step(peft_fp32_unpacked, "0", seed=77)
        fused_fp32_loss, fused_fp32_grads = run_step(peft_fp32_packed, "1", seed=77)
        assert _unique_cuda_storage_bytes(peft_fp32_packed) == bytes_fp32_before, (
            f"zero-copy packing grew storage on float32, dropout={lora_dropout}"
        )
        for k, v in peft_fp32_packed.state_dict().items():
            assert torch.equal(v, sd_fp32_before[k]), f"state_dict changed on {k}"
        for layer in peft_fp32_packed.base_model.model.model.language_model.layers:
            mlp_packed = getattr(layer.mlp, muse_glimmer_family._PACKED_MLP_ATTR, None)
            attn_packed = getattr(layer.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR, None)
            assert isinstance(mlp_packed, torch.Tensor)
            assert isinstance(attn_packed, torch.Tensor)
            assert layer.mlp.gate_proj.base_layer.weight.data.data_ptr() == mlp_packed.data_ptr()
            assert layer.self_attn.q_proj.base_layer.weight.data.data_ptr() == attn_packed.data_ptr()
        lora_names = [n for n in fused_fp32_grads if "lora_" in n]
        assert lora_names, "no LoRA gradients flowed through patched Muse Glimmer modules"
        assert any("lora_A" in n and fused_fp32_grads[n].norm() > 0 for n in lora_names)
        if lora_dropout == 0.0:
            assert abs(fused_fp32_loss - eager_fp32_loss) <= 1e-4 * max(abs(eager_fp32_loss), 1.0), (
                lora_dropout,
                fused_fp32_loss,
                eager_fp32_loss,
            )
            for name in lora_names:
                if eager_fp32_grads[name].norm() > 0:
                    _assert_close_rel(
                        fused_fp32_grads[name],
                        eager_fp32_grads[name],
                        1e-4,
                        f"lora grad[float32, dropout={lora_dropout}] {name}",
                    )
        else:
            # Stateless Philox dropout uses its own RNG stream, so verify deterministic replay + checkpointing parity.
            replay_loss, replay_grads = run_step(peft_fp32_packed, "1", seed=77)
            assert replay_loss == fused_fp32_loss
            for name in lora_names:
                assert torch.equal(replay_grads[name], fused_fp32_grads[name]), name
            peft_fp32_gc = copy.deepcopy(peft_fp32)
            peft_fp32_gc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_loss, gc_grads = run_step(peft_fp32_gc, "1", seed=77)
            assert abs(gc_loss - fused_fp32_loss) <= 1e-4 * max(abs(fused_fp32_loss), 1.0)
            for name in lora_names:
                if fused_fp32_grads[name].norm() > 0:
                    _assert_close_rel(gc_grads[name], fused_fp32_grads[name], 1e-4, f"gc philox {name}")

        # In bf16, compare both fused and eager against the fp32 reference (eager bf16 gradients are noisy).
        peft_bf16 = copy.deepcopy(peft_fp32).bfloat16()
        peft_bf16_unpacked = copy.deepcopy(peft_bf16)
        bytes_bf16_before = _unique_cuda_storage_bytes(peft_bf16)
        sd_bf16_before = {k: v.detach().clone() for k, v in peft_bf16.state_dict().items()}

        eager_bf16_loss, eager_bf16_grads = run_step(peft_bf16_unpacked, "0", seed=77)
        fused_bf16_loss, fused_bf16_grads = run_step(peft_bf16, "1", seed=77)
        assert _unique_cuda_storage_bytes(peft_bf16) == bytes_bf16_before, (
            f"zero-copy packing grew storage on bfloat16, dropout={lora_dropout}"
        )
        for k, v in peft_bf16.state_dict().items():
            assert torch.equal(v, sd_bf16_before[k]), f"state_dict changed on {k}"
        for layer in peft_bf16.base_model.model.model.language_model.layers:
            mlp_packed = getattr(layer.mlp, muse_glimmer_family._PACKED_MLP_ATTR, None)
            attn_packed = getattr(layer.self_attn, muse_glimmer_family._PACKED_ATTN_ATTR, None)
            assert isinstance(mlp_packed, torch.Tensor)
            assert isinstance(attn_packed, torch.Tensor)
            assert layer.mlp.gate_proj.base_layer.weight.data.data_ptr() == mlp_packed.data_ptr()
            assert layer.self_attn.q_proj.base_layer.weight.data.data_ptr() == attn_packed.data_ptr()
        assert any("lora_A" in n and fused_bf16_grads[n].norm() > 0 for n in lora_names)
        if lora_dropout == 0.0:
            assert abs(fused_bf16_loss - eager_bf16_loss) <= 2e-2 * max(abs(eager_bf16_loss), 1.0), (
                lora_dropout,
                fused_bf16_loss,
                eager_bf16_loss,
            )
            _assert_bf16_not_worse_than_eager(
                {n: fused_bf16_grads[n] for n in lora_names},
                {n: eager_bf16_grads[n] for n in lora_names},
                {n: eager_fp32_grads[n] for n in lora_names},
                f"lora grad[bfloat16, dropout={lora_dropout}]",
            )
        else:
            replay_bf16_loss, replay_bf16_grads = run_step(peft_bf16, "1", seed=77)
            assert replay_bf16_loss == fused_bf16_loss
            for name in lora_names:
                assert torch.equal(replay_bf16_grads[name], fused_bf16_grads[name]), name

    # Verify BSHD direct flash-attention path matches unpatched flash attention when a flash backend is installed.
    flash_impl = preferred_flash_impl()
    try:
        flash_kernel(flash_impl)
        has_flash = True
    except ImportError:
        has_flash = False
    if has_flash:
        torch.manual_seed(9)
        flash_ref_fp32 = get_peft_model(
            copy.deepcopy(frozen_base).float(),
            LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=lora_pattern),
        ).float()
        with torch.no_grad():
            for pname, param in flash_ref_fp32.named_parameters():
                if "lora_B" in pname:
                    param.normal_(std=0.05)
        _, ref_fp32_flash_grads = run_step(copy.deepcopy(flash_ref_fp32), "0", seed=99)

        flash_peft = copy.deepcopy(flash_ref_fp32).bfloat16()
        flash_peft.base_model.model.config._attn_implementation = (
            flash_peft.base_model.model.config.text_config._attn_implementation
        ) = flash_impl
        eager_flash_loss, eager_flash_grads = run_step(copy.deepcopy(flash_peft), "0", seed=99)
        fused_flash_loss, fused_flash_grads = run_step(flash_peft, "1", seed=99)
        assert abs(fused_flash_loss - eager_flash_loss) <= 2e-2 * max(abs(eager_flash_loss), 1.0)
        _assert_bf16_not_worse_than_eager(
            fused_flash_grads, eager_flash_grads, ref_fp32_flash_grads, "flash lora grad"
        )


def test_fused_muse_head_loss_parity(dtype: torch.dtype, tol: float) -> None:
    assert _SPARSE_COMPACTION_MIN_TOKENS == 128
    assert muse_glimmer_sparse_head_enabled() is True
    batch, seq, hidden, vocab = 1, _SPARSE_COMPACTION_MIN_TOKENS + 1, 256, 512
    cfg = MuseGlimmerTextConfig(
        hidden_size=hidden,
        vocab_size=vocab,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=5.0,
    )
    transform = MuseHeadTransform.transform(cfg)

    gen = torch.Generator(device="cuda").manual_seed(31)
    base_h = torch.randn(batch, seq, hidden, generator=gen, device="cuda", dtype=dtype) * 2.5
    base_w = torch.randn(vocab, hidden, generator=gen, device="cuda", dtype=dtype) * 0.5
    labels = torch.randint(0, vocab, (batch, seq), generator=gen, device="cuda", dtype=torch.long)
    with torch.no_grad():
        top_ids = (base_h[:, :-1, :].float() @ base_w.float().T).argmax(dim=-1)
    pos = torch.arange(seq - 1, device="cuda")
    # Make ~1/3 of shifted tokens match top-1 and mask 1/2 with -100 so accuracy is non-vacuous and masking matters.
    labels[:, 1:] = torch.where(pos % 3 == 0, top_ids, labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])

    shift_targets = labels[:, 1:].reshape(-1)
    valid_mask = shift_targets != LABEL_IGNORE_INDEX
    valid_count = int(valid_mask.sum().item())
    assert 0 < valid_count < shift_targets.numel()

    for train_w in (False, True):
        for sparse_compaction in (False, True):
            explicit_items = (
                torch.tensor(valid_count + 512, device="cuda", dtype=torch.long)
                if sparse_compaction
                else valid_count + 512
            )
            for num_items_in_batch in (None, explicit_items):
                h = base_h.clone().requires_grad_(True)
                w = base_w.clone().requires_grad_(train_w)
                loss, token_acc = fused_muse_head_loss(
                    h,
                    w,
                    labels,
                    output_multiplier=transform.logit_scale,
                    softcap=transform.softcap,
                    num_items_in_batch=num_items_in_batch,
                    sparse_compaction=sparse_compaction,
                )
                loss.backward()

                ref_head = torch.nn.Linear(hidden, vocab, bias=False, device="cuda", dtype=torch.float32)
                with torch.no_grad():
                    ref_head.weight.copy_(base_w.float())
                ref_head.weight.requires_grad_(train_w)
                rx = base_h.clone().float().requires_grad_(True)
                ref_logits = transform.project(ref_head, rx[:, :-1, :]).reshape(-1, vocab)
                ref_loss_sum = F.cross_entropy(
                    ref_logits, shift_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
                )
                denom = (
                    float(
                        num_items_in_batch.item()
                        if isinstance(num_items_in_batch, torch.Tensor)
                        else num_items_in_batch
                    )
                    if num_items_in_batch is not None
                    else float(valid_count)
                )
                ref_loss = ref_loss_sum / denom
                ref_loss.backward()
                with torch.no_grad():
                    ref_acc = ((ref_logits.argmax(dim=-1) == shift_targets) & valid_mask).sum().float() / float(
                        valid_count
                    )
                assert 0.2 < ref_acc.item() < 0.5, f"non-vacuous accuracy premise failed: {ref_acc.item()}"

                tag = (
                    f"fused_muse_head_loss[{dtype}, train_w={train_w}, sparse={sparse_compaction}, "
                    f"num_items={num_items_in_batch is not None}]"
                )
                assert abs(loss.item() - ref_loss.item()) <= tol * max(abs(ref_loss.item()), 1.0), (
                    f"{tag} loss: actual={loss.item():.6f} vs ref={ref_loss.item():.6f}"
                )
                acc_tol = 1e-4 if dtype == torch.float32 else 2e-2
                assert abs(token_acc.item() - ref_acc.item()) <= acc_tol, (
                    f"{tag} token_accuracy: actual={token_acc.item():.6f} vs ref={ref_acc.item():.6f}"
                )
                assert torch.count_nonzero(h.grad[:, -1, :]) == 0, f"{tag} non-zero grad on unshifted last token"
                _assert_close_rel(h.grad[:, :-1, :], rx.grad[:, :-1, :], tol, f"{tag} d_hidden")
                if train_w:
                    _assert_close_rel(w.grad, ref_head.weight.grad, tol, f"{tag} d_weight")
                else:
                    assert w.grad is None, f"{tag} unexpectedly populated frozen weight.grad"


def test_tiny_muse_glimmer_head_and_sandwich_parity() -> None:
    apply_muse_glimmer_patches()
    apply_muse_glimmer_head_patch()
    torch.manual_seed(101)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().float().train()
    base_model.config._attn_implementation = base_model.config.text_config._attn_implementation = "sdpa"
    vocab = base_model.config.text_config.vocab_size
    num_layers = base_model.config.text_config.num_hidden_layers
    ids = torch.randint(0, vocab, (2, 16), device="cuda")
    labels = ids.clone()
    labels[:, :6] = LABEL_IGNORE_INDEX

    def run_step(model, flag: str):
        model.zero_grad()
        with (
            env_pinned("HALO_MUSE_GLIMMER_FUSED_NORMS", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_MLP", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_ATTN", flag),
            env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", flag),
            env_pinned("HALO_MUSE_GLIMMER_SPARSE_HEAD", "0"),
            patch.object(
                muse_glimmer_family,
                "run_sandwich_decoder_block",
                wraps=muse_glimmer_family.run_sandwich_decoder_block,
            ) as sandwich_spy,
        ):
            out = model(input_ids=ids, labels=labels, use_cache=False)
            out.loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return out, grads, sandwich_spy.call_count

    eager_out, eager_grads, eager_sandwich_calls = run_step(copy.deepcopy(base_model), "0")
    assert eager_sandwich_calls == 0, f"expected 0 sandwich calls when disabled, got {eager_sandwich_calls}"
    assert eager_out.logits is not None
    shift_targets = labels[:, 1:].reshape(-1)
    valid_mask = shift_targets != LABEL_IGNORE_INDEX
    eager_acc = (
        (eager_out.logits[:, :-1, :].detach().reshape(-1, vocab).argmax(dim=-1) == shift_targets) & valid_mask
    ).sum().float() / valid_mask.sum().clamp(min=1).float()

    fused_out, fused_grads, fused_sandwich_calls = run_step(copy.deepcopy(base_model), "1")
    assert fused_sandwich_calls == num_layers, (
        f"expected {num_layers} sandwich decoder calls, got {fused_sandwich_calls}"
    )
    assert fused_out.logits is None, "fused head path should not materialize [B, S, V] logits"
    assert fused_out.token_accuracy is not None
    assert abs(fused_out.loss.item() - eager_out.loss.item()) <= 1e-4 * max(abs(eager_out.loss.item()), 1.0), (
        fused_out.loss.item(),
        eager_out.loss.item(),
    )
    assert abs(fused_out.token_accuracy.item() - eager_acc.item()) <= 1e-4, (
        fused_out.token_accuracy.item(),
        eager_acc.item(),
    )
    assert fused_grads.keys() == eager_grads.keys()
    for name, ref_grad in eager_grads.items():
        if ref_grad.norm() > 0:
            _assert_close_rel(fused_grads[name], ref_grad, 1e-4, f"head_sandwich grad {name}")

    # A forward hook on a sandwich norm must fall back that layer to upstream so the hook still fires.
    hooked_model = copy.deepcopy(base_model)
    hook_calls = 0

    def _count_hook(_module, _inputs, _output):
        nonlocal hook_calls
        hook_calls += 1

    handle = hooked_model.model.language_model.layers[0].post_attention_layernorm.register_forward_hook(_count_hook)
    try:
        hooked_out, hooked_grads, hooked_sandwich_calls = run_step(hooked_model, "1")
    finally:
        handle.remove()
    assert hook_calls == 1, f"expected post_attention_layernorm hook to fire once, got {hook_calls}"
    assert hooked_sandwich_calls == num_layers - 1, (
        f"expected {num_layers - 1} sandwich calls with 1 hooked layer, got {hooked_sandwich_calls}"
    )
    assert abs(hooked_out.loss.item() - eager_out.loss.item()) <= 1e-4 * max(abs(eager_out.loss.item()), 1.0)
    for name, ref_grad in eager_grads.items():
        if ref_grad.norm() > 0:
            _assert_close_rel(hooked_grads[name], ref_grad, 1e-4, f"hooked_sandwich grad {name}")

    # Gradient checkpointing on MuseGlimmerTextDecoderLayer must stay active through patch_layer_forward.
    gc_model = copy.deepcopy(base_model)
    gc_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gc_out, gc_grads, gc_sandwich_calls = run_step(gc_model, "1")
    assert gc_sandwich_calls == 2 * num_layers, (
        f"expected {2 * num_layers} sandwich calls under gradient checkpointing, got {gc_sandwich_calls}"
    )
    assert abs(gc_out.loss.item() - eager_out.loss.item()) <= 1e-4 * max(abs(eager_out.loss.item()), 1.0)
    for name, ref_grad in eager_grads.items():
        if ref_grad.norm() > 0:
            _assert_close_rel(gc_grads[name], ref_grad, 1e-4, f"gc_sandwich grad {name}")


def test_frozen_fp8_muse_head_loss_and_restoration() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        print("SKIP: GPU compute capability < (9, 0)")
        return

    apply_muse_glimmer_head_patch()
    batch, seq, hidden, vocab = 1, _SPARSE_COMPACTION_MIN_TOKENS + 33, 256, 512
    cfg = MuseGlimmerTextConfig(
        hidden_size=hidden,
        vocab_size=vocab,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=5.0,
    )
    transform = MuseHeadTransform.transform(cfg)

    gen = torch.Generator(device="cuda").manual_seed(41)
    base_h = torch.randn(batch, seq, hidden, generator=gen, device="cuda", dtype=torch.bfloat16) * 2.0
    base_w = torch.randn(vocab, hidden, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.4
    labels = torch.randint(0, vocab, (batch, seq), generator=gen, device="cuda", dtype=torch.long)
    labels[:, 1::2] = LABEL_IGNORE_INDEX
    shift_targets = labels[:, 1:].reshape(-1)
    valid_mask = shift_targets != LABEL_IGNORE_INDEX
    valid_count = int(valid_mask.sum().item())

    ref_head = torch.nn.Linear(hidden, vocab, bias=False, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        ref_head.weight.copy_(base_w.float())
    ref_head.weight.requires_grad_(False)
    rx = base_h.clone().float().requires_grad_(True)
    ref_logits = transform.project(ref_head, rx[:, :-1, :]).reshape(-1, vocab)
    ref_loss = F.cross_entropy(ref_logits, shift_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / float(
        valid_count
    )
    ref_loss.backward()
    with torch.no_grad():
        ref_acc = ((ref_logits.argmax(dim=-1) == shift_targets) & valid_mask).sum().float() / float(valid_count)

    fp8_w = FrozenFP8Weight.from_tensor(base_w)
    empty_w = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    for bwd_mode in ("fp8_bwd", "bf16_bwd"):
        for sparse_compaction in (False, True):
            h = base_h.clone().requires_grad_(True)
            loss, acc = fused_muse_head_loss(
                h,
                empty_w,
                labels,
                output_multiplier=transform.logit_scale,
                softcap=transform.softcap,
                sparse_compaction=sparse_compaction,
                fp8_weight=fp8_w,
                fp8_bwd_mode=bwd_mode,
            )
            loss.backward()
            tag = f"fp8_head[{bwd_mode}, sparse={sparse_compaction}]"
            assert abs(loss.item() - ref_loss.item()) <= 5e-2 * max(abs(ref_loss.item()), 1.0), (
                f"{tag} loss: {loss.item():.6f} vs {ref_loss.item():.6f}"
            )
            assert abs(acc.item() - ref_acc.item()) <= 5e-2, f"{tag} acc: {acc.item():.6f} vs {ref_acc.item():.6f}"
            assert torch.count_nonzero(h.grad[:, -1, :]) == 0
            _assert_close_rel(h.grad[:, :-1, :], rx.grad[:, :-1, :], 8e-2, f"{tag} dx")

    # End-to-end model lifecycle: frozen BF16 lm_head quantizes lazily, frees BF16 storage, and restores cleanly.
    torch.manual_seed(43)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().bfloat16().train()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    model.lm_head.weight.requires_grad_(False)
    orig_w = model.lm_head.weight.detach().clone()
    ids = torch.randint(0, model.config.text_config.vocab_size, (2, 16), device="cuda")

    with env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", "1"), env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"):
        out = model(input_ids=ids, labels=ids, use_cache=False)
        out.loss.backward()
    assert isinstance(getattr(model, _PACKED_LM_HEAD_ATTR, None), FrozenFP8PackedBase)
    assert model.lm_head.weight.numel() == 0
    assert model.state_dict()["lm_head.weight"].shape == orig_w.shape
    assert restore_all_packed_base_weights(model) >= 1
    assert model.lm_head.weight.shape == orig_w.shape
    assert not hasattr(model, _PACKED_LM_HEAD_ATTR)
    _assert_close_rel(model.lm_head.weight, orig_w, 5e-2, "restored lm_head.weight")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        head_tol = 1e-4 if dtype == torch.float32 else tol
        record_check(checks, f"centered_rms_norm[{dtype}]", lambda d=dtype, t=tol: test_centered_rms_norm_parity(d, t))
        record_check(
            checks,
            f"centered_rms_norm_looped[{dtype}]",
            lambda d=dtype, t=tol: test_centered_rms_norm_parity(d, t, hidden=10000),
        )
        record_check(
            checks,
            f"post_norm_add[{dtype}]",
            lambda d=dtype, t=tol: test_post_norm_add_non_clobbering_and_parity(d, t),
        )
        record_check(
            checks,
            f"sandwich_norm[{dtype}]",
            lambda d=dtype, t=tol: test_sandwich_post_norm_add_pre_norm_parity(d, t),
        )
        record_check(
            checks,
            f"sandwich_norm_looped[{dtype}]",
            lambda d=dtype, t=tol: test_sandwich_post_norm_add_pre_norm_parity(d, t, hidden=10000),
        )
        record_check(checks, f"qk_norm_rope[{dtype}]", lambda d=dtype, t=tol: test_qk_norm_rope_parity(d, t))
        record_check(checks, f"sigmoid_mul[{dtype}]", lambda d=dtype, t=tol: test_sigmoid_mul_parity(d, t))
        record_check(
            checks,
            f"fused_muse_head_loss[{dtype}]",
            lambda d=dtype, t=head_tol: test_fused_muse_head_loss_parity(d, t),
        )
    record_check(checks, "bitwise_determinism", test_bitwise_determinism)
    record_check(checks, "warmup_no_recompile", test_warmup_prevents_mid_step_recompilation)
    record_check(checks, "tiny_model_and_lora", test_tiny_muse_glimmer_model_and_lora_parity)
    record_check(checks, "tiny_head_and_sandwich", test_tiny_muse_glimmer_head_and_sandwich_parity)
    record_check(checks, "frozen_fp8_head_and_restore", test_frozen_fp8_muse_head_loss_and_restoration)
    return {"checks": checks}


if __name__ == "__main__":
    run()
