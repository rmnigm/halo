"""CPU parity and contract tests for Gemma 4 attention patching, router pre-norm folding, `_router_top_k`, and
load-time kernel warm-up in ``halo.models.families.gemma4``."""

from __future__ import annotations

import copy
import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForCausalLM,
    Gemma4TextAttention,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
    Gemma4TextRouter,
    KVSharingDict,
)

from halo import env as halo_env
from halo.env import env_pinned
from halo.kernels.gemma4_attn import fused_gemma4_qkv_prep, fused_qk_norm_rope_transpose
from halo.kernels.gemma4_norms import (
    fused_gemma4_rms_norm,
    fused_gemma4_router_renorm_scale,
    fused_post_attn_res_dual_pre_ffn,
    fused_post_attn_res_dual_pre_ffn_router,
)
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.families import gemma4 as gemma4_family
from halo.models.families.gemma4 import (
    apply_gemma4_patches,
    warm_gemma4_kernels,
)
from tests.common.fake_cuda import CudaLike


def _tiny_gemma4_config(
    *,
    num_layers: int = 2,
    hidden_size: int = 64,
    num_kv_shared_layers: int = 0,
    layer_types: list[str] | None = None,
    enable_moe_block: bool = True,
) -> Gemma4TextConfig:
    if layer_types is None:
        layer_types = (
            ["sliding_attention", "full_attention"] if num_layers == 2 else ["sliding_attention"] * num_layers
        )
    return Gemma4TextConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=96,
        moe_intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        sliding_window=8,
        attention_k_eq_v=True,
        layer_types=layer_types,
        num_kv_shared_layers=num_kv_shared_layers,
        enable_moe_block=enable_moe_block,
        num_experts=8,
        top_k_experts=2,
        hidden_size_per_layer_input=0,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
        },
        _attn_implementation="eager",
    )


def _rope_for(
    cfg: Gemma4TextConfig, hidden_states: torch.Tensor, layer_type: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary = Gemma4TextRotaryEmbedding(cfg)
    batch, seq_len, _ = hidden_states.shape
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch, -1)
    return rotary(hidden_states, position_ids, layer_type=layer_type)


def _init_non_unit_norms(module: torch.nn.Module) -> None:
    """Randomize norm weights and router scales away from 1.0 to catch missing-scale or (1 + w) bugs."""
    for name, param in module.named_parameters():
        if "norm" in name or name.endswith(".scale") or name == "scale" or "per_expert_scale" in name:
            with torch.no_grad():
                param.copy_(torch.randn_like(param) * 0.2 + 0.85)


def test_apply_patches_targets_text_attention_and_never_vision_or_audio():
    assert apply_gemma4_patches() is True
    assert getattr(modeling_gemma4.Gemma4TextDecoderLayer.forward, gemma4_family._PATCHED_ATTR, False) or (
        modeling_gemma4.Gemma4TextDecoderLayer.__dict__.get(gemma4_family._PATCHED_ATTR, False)
    )
    assert modeling_gemma4.Gemma4TextAttention.__dict__.get(gemma4_family._PATCHED_ATTR, False) is True
    assert modeling_gemma4.Gemma4TextRouter.__dict__.get(gemma4_family._PATCHED_ATTR, False) is True
    # Vision and audio attention classes must never be touched.
    assert not modeling_gemma4.Gemma4VisionAttention.__dict__.get(gemma4_family._PATCHED_ATTR, False)
    assert not modeling_gemma4.Gemma4AudioAttention.__dict__.get(gemma4_family._PATCHED_ATTR, False)
    assert not getattr(modeling_gemma4.Gemma4VisionAttention.forward, gemma4_family._PATCHED_ATTR, False)
    assert not getattr(modeling_gemma4.Gemma4AudioAttention.forward, gemma4_family._PATCHED_ATTR, False)


@pytest.mark.parametrize("layer_idx", [0, 1], ids=["sliding_v_proj", "global_k_eq_v"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gemma4_text_attention_fused_parity(layer_idx, dtype):
    apply_gemma4_patches()
    torch.manual_seed(17 + layer_idx)
    cfg = _tiny_gemma4_config(num_layers=2)
    attn_ref = Gemma4TextAttention(cfg, layer_idx=layer_idx).to(dtype).train()
    _init_non_unit_norms(attn_ref)
    attn_opt = copy.deepcopy(attn_ref)

    x_0 = torch.randn(2, 7, cfg.hidden_size, dtype=dtype)
    grad_0 = torch.randn_like(x_0)
    cos, sin = _rope_for(cfg, x_0, attn_ref.layer_type)
    shared_ref, shared_opt = KVSharingDict(), KVSharingDict()

    with env_pinned("HALO_GEMMA4_FUSED_ATTN", "0"):
        x_ref = x_0.clone().requires_grad_(True)
        out_ref, _ = attn_ref(x_ref, (cos, sin), attention_mask=None, shared_kv_states=shared_ref)
        out_ref.backward(grad_0)

    seen_v_is_none: list[bool] = []

    def _spy_qkv(*args, **kwargs):
        seen_v_is_none.append(args[2] is None)
        return fused_gemma4_qkv_prep(*args, **kwargs)

    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        patch.object(gemma4_family, "fused_gemma4_qkv_prep", side_effect=_spy_qkv),
    ):
        x_opt = x_0.clone().requires_grad_(True)
        out_opt, _ = attn_opt(x_opt, (cos, sin), attention_mask=None, shared_kv_states=shared_opt)
        out_opt.backward(grad_0)

    assert seen_v_is_none == [layer_idx == 1]
    assert attn_opt.layer_type in shared_opt
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(out_opt, out_ref, atol=atol, rtol=rtol)
    assert x_opt.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
    for (name, p_opt), (_, p_ref) in zip(attn_opt.named_parameters(), attn_ref.named_parameters(), strict=True):
        assert p_opt.grad is not None and p_ref.grad is not None, name
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=atol, rtol=rtol)


def test_gemma4_text_attention_kv_shared_store_and_reuse_parity():
    apply_gemma4_patches()
    torch.manual_seed(31)
    cfg = _tiny_gemma4_config(
        num_layers=4,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    store_ref = Gemma4TextAttention(cfg, layer_idx=0).train()
    reuse_ref = Gemma4TextAttention(cfg, layer_idx=2).train()
    assert store_ref.store_full_length_kv and not store_ref.is_kv_shared_layer
    assert reuse_ref.is_kv_shared_layer and not reuse_ref.store_full_length_kv
    _init_non_unit_norms(store_ref)
    _init_non_unit_norms(reuse_ref)
    store_opt, reuse_opt = copy.deepcopy(store_ref), copy.deepcopy(reuse_ref)

    x_0 = torch.randn(2, 6, cfg.hidden_size)
    grad_0 = torch.randn_like(x_0)
    cos, sin = _rope_for(cfg, x_0, "sliding_attention")

    with env_pinned("HALO_GEMMA4_FUSED_ATTN", "0"):
        x_ref = x_0.clone().requires_grad_(True)
        shared_ref = KVSharingDict()
        h_ref, _ = store_ref(x_ref, (cos, sin), attention_mask=None, shared_kv_states=shared_ref)
        out_ref, _ = reuse_ref(h_ref, (cos, sin), attention_mask=None, shared_kv_states=shared_ref)
        out_ref.backward(grad_0)

    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        patch.object(gemma4_family, "fused_gemma4_qkv_prep", wraps=fused_gemma4_qkv_prep) as qkv_spy,
        patch.object(gemma4_family, "fused_qk_norm_rope_transpose", wraps=fused_qk_norm_rope_transpose) as qk_spy,
    ):
        x_opt = x_0.clone().requires_grad_(True)
        shared_opt = KVSharingDict()
        h_opt, _ = store_opt(x_opt, (cos, sin), attention_mask=None, shared_kv_states=shared_opt)
        out_opt, _ = reuse_opt(h_opt, (cos, sin), attention_mask=None, shared_kv_states=shared_opt)
        out_opt.backward(grad_0)

    assert qkv_spy.call_count == 1
    assert qk_spy.call_count == 1
    torch.testing.assert_close(out_opt, out_ref, atol=2.5e-5, rtol=2.5e-5)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=2.5e-5, rtol=2.5e-5)
    for mod_opt, mod_ref in ((store_opt, store_ref), (reuse_opt, reuse_ref)):
        for (name, p_opt), (_, p_ref) in zip(mod_opt.named_parameters(), mod_ref.named_parameters(), strict=True):
            assert p_opt.grad is not None and p_ref.grad is not None, name
            torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=2.5e-5, rtol=2.5e-5)


def test_gemma4_attention_bshd_layout_selection_on_hopper():
    apply_gemma4_patches()
    torch.manual_seed(5)
    cfg_no_share = _tiny_gemma4_config(num_layers=2, num_kv_shared_layers=0)
    cfg_no_share._attn_implementation = SDPA_FLEX_SLIDING
    sliding_no_share = Gemma4TextAttention(cfg_no_share, layer_idx=0).to(torch.bfloat16).train()
    global_no_share = Gemma4TextAttention(cfg_no_share, layer_idx=1).to(torch.bfloat16).train()

    cfg_eager = _tiny_gemma4_config(num_layers=2, num_kv_shared_layers=0)
    cfg_eager._attn_implementation = "eager"
    sliding_eager = Gemma4TextAttention(cfg_eager, layer_idx=0).to(torch.bfloat16).train()

    cfg_shared = _tiny_gemma4_config(
        num_layers=4,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    cfg_shared._attn_implementation = SDPA_FLEX_SLIDING
    sliding_store_shared = Gemma4TextAttention(cfg_shared, layer_idx=0).to(torch.bfloat16).train()

    x_bf16 = torch.randn(1, 5, cfg_no_share.hidden_size, dtype=torch.bfloat16)
    cos_s, sin_s = _rope_for(cfg_no_share, x_bf16, "sliding_attention")
    cos_g, sin_g = _rope_for(cfg_no_share, x_bf16, "full_attention")

    class _PlainCudaLike(CudaLike):
        @property
        def data(self):
            return self.as_subclass(torch.Tensor)

    def _run_layout(
        attn,
        cos,
        sin,
        *,
        x_in: torch.Tensor = x_bf16,
        cuda_like: bool = True,
        hopper: bool = True,
        fa3: str = "1",
        deterministic: bool = False,
        attention_mask: torch.Tensor | None = None,
        extra_kwargs: dict | None = None,
    ) -> str:
        seen: list[str] = []

        def _spy(q, k, v, q_w, k_w, c, s, eps, *, out_layout="bhsd"):
            seen.append(out_layout)
            plain = [t.as_subclass(torch.Tensor) if isinstance(t, CudaLike) else t for t in (q, k, v)]
            return fused_gemma4_qkv_prep(plain[0], plain[1], plain[2], q_w, k_w, c, s, eps, out_layout=out_layout)

        def _stub_attn_iface(module, q_s, k_s, v_s, mask, **kw):
            out = q_s if q_s.shape[1] == x_in.shape[1] else q_s.transpose(1, 2)
            return out.as_subclass(torch.Tensor), None

        x_arg = x_in.as_subclass(_PlainCudaLike) if cuda_like else x_in
        with (
            env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
            env_pinned("HALO_SLIDING_FA3", fa3),
            patch.object(gemma4_family, "is_hopper_gpu", return_value=hopper),
            patch.object(torch, "are_deterministic_algorithms_enabled", return_value=deterministic),
            patch.object(gemma4_family, "fused_gemma4_qkv_prep", side_effect=_spy),
            patch.object(modeling_gemma4.ALL_ATTENTION_FUNCTIONS, "get_interface", return_value=_stub_attn_iface),
        ):
            attn(
                x_arg,
                (cos, sin),
                attention_mask=attention_mask,
                shared_kv_states=KVSharingDict(),
                **(extra_kwargs or {}),
            )
        assert len(seen) == 1
        return seen[0]

    assert _run_layout(sliding_no_share, cos_s, sin_s) == "bshd"
    # Non-CUDA, fp32, masked, non-SDPA_FLEX_SLIDING, and return_shared_kv_states=True stay on bhsd.
    assert _run_layout(sliding_no_share, cos_s, sin_s, cuda_like=False) == "bhsd"
    sliding_fp32 = Gemma4TextAttention(cfg_no_share, layer_idx=0).to(torch.float32).train()
    x_fp32 = x_bf16.float()
    cos_f, sin_f = _rope_for(cfg_no_share, x_fp32, "sliding_attention")
    assert _run_layout(sliding_fp32, cos_f, sin_f, x_in=x_fp32) == "bhsd"
    assert (
        _run_layout(sliding_no_share, cos_s, sin_s, attention_mask=torch.ones(1, 1, 5, 5, dtype=torch.bool)) == "bhsd"
    )
    assert _run_layout(sliding_eager, cos_s, sin_s) == "bhsd"
    assert _run_layout(sliding_no_share, cos_s, sin_s, extra_kwargs={"return_shared_kv_states": True}) == "bhsd"
    # Existing Hopper / FA3 / determinism / global / kv-sharing guards.
    assert _run_layout(sliding_no_share, cos_s, sin_s, hopper=False) == "bhsd"
    assert _run_layout(sliding_no_share, cos_s, sin_s, fa3="0") == "bhsd"
    assert _run_layout(sliding_no_share, cos_s, sin_s, deterministic=True) == "bhsd"
    assert _run_layout(global_no_share, cos_g, sin_g) == "bhsd"
    assert _run_layout(sliding_store_shared, cos_s, sin_s) == "bhsd"


def test_gemma4_attention_fallback_guards():
    apply_gemma4_patches()
    torch.manual_seed(9)
    cfg = _tiny_gemma4_config(num_layers=2)
    attn = Gemma4TextAttention(cfg, layer_idx=0).train()
    x = torch.randn(1, 5, cfg.hidden_size)
    cos, sin = _rope_for(cfg, x, "sliding_attention")

    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        patch.object(gemma4_family, "fused_gemma4_qkv_prep", side_effect=AssertionError("must fall back")),
        patch.object(gemma4_family, "fused_qk_norm_rope_transpose", side_effect=AssertionError("must fall back")),
    ):
        # 1. Eval mode falls back.
        attn.eval()
        attn(x, (cos, sin), attention_mask=None, shared_kv_states=KVSharingDict())
        attn.train()

        # 2. cos.requires_grad=True falls back.
        attn(x, (cos.clone().requires_grad_(True), sin), attention_mask=None, shared_kv_states=KVSharingDict())

        # 3. Hooks on q_norm / k_norm / v_norm fall back.
        for norm_mod in (attn.q_norm, attn.k_norm, attn.v_norm):
            fired = []
            handle = norm_mod.register_forward_hook(lambda _m, _i, _o, _f=fired: _f.append(True))
            try:
                attn(x, (cos, sin), attention_mask=None, shared_kv_states=KVSharingDict())
                assert fired == [True]
            finally:
                handle.remove()

        # 4. Mismatched epsilon falls back.
        orig_eps = attn.k_norm.eps
        try:
            attn.k_norm.eps = orig_eps * 10.0
            attn(x, (cos, sin), attention_mask=None, shared_kv_states=KVSharingDict())
        finally:
            attn.k_norm.eps = orig_eps

        # 5. Cache and deprecated past_key_values both fall back without duplicate-kwarg errors.
        class _DummyCache:
            def __init__(self):
                self.updates = 0

            def update(self, k, v, _layer_idx, kwargs=None):
                self.updates += 1
                return k, v

        c1, c2 = _DummyCache(), _DummyCache()
        attn(x, (cos, sin), attention_mask=None, shared_kv_states=KVSharingDict(), cache=c1)
        assert c1.updates == 1
        attn(x, (cos, sin), attention_mask=None, shared_kv_states=KVSharingDict(), past_key_values=c2)
        assert c2.updates == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_hf_router_top_k_and_fp32_weights_parity(dtype):
    apply_gemma4_patches()
    torch.manual_seed(23)
    cfg = _tiny_gemma4_config(num_layers=2)
    router_ref = Gemma4TextRouter(cfg).to(dtype).train()
    _init_non_unit_norms(router_ref)
    router_opt = copy.deepcopy(router_ref)

    # Real HF Gemma4TextRouter has no `.top_k` attribute — only `config.top_k_experts`.
    assert not hasattr(router_opt, "top_k")
    assert gemma4_family._router_top_k(router_opt) == cfg.top_k_experts

    x_0 = torch.randn(10, cfg.hidden_size, dtype=dtype) * 2.0
    with env_pinned("HALO_GEMMA4_FUSED_ROUTER", "0"):
        x_ref = x_0.clone().requires_grad_(True)
        probs_ref, w_ref, idx_ref = router_ref(x_ref)
        assert probs_ref is not None
        assert w_ref.dtype == torch.float32
        grad_w = torch.randn_like(w_ref)
        w_ref.backward(grad_w)

    with env_pinned("HALO_GEMMA4_FUSED_ROUTER", "1"):
        assert gemma4_family._can_fuse_router(router_opt, x_0) is True
        x_opt = x_0.clone().requires_grad_(True)
        probs_opt, w_opt, idx_opt = router_opt(x_opt)
        assert probs_opt is None
        assert w_opt.dtype == torch.float32
        w_opt.backward(grad_w)

    assert torch.equal(idx_opt, idx_ref)
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(w_opt, w_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
    for (name, p_opt), (_, p_ref) in zip(router_opt.named_parameters(), router_ref.named_parameters(), strict=True):
        assert p_opt.grad is not None and p_ref.grad is not None, name
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=atol, rtol=rtol)

    # Forward hook on router disables fusion and fires the hook cleanly.
    hook_calls = []
    handle = router_opt.register_forward_hook(lambda _m, _i, out: hook_calls.append(out[0]))
    try:
        with env_pinned("HALO_GEMMA4_FUSED_ROUTER", "1"):
            assert gemma4_family._can_fuse_router(router_opt, x_0) is False
            probs_hook, _, _ = router_opt(x_0.clone())
        assert probs_hook is not None and len(hook_calls) == 1
    finally:
        handle.remove()


@pytest.mark.parametrize("fused_router", ["0", "1"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decoder_layer_router_prenorm_folding_parity_and_hook_fallback(fused_router, dtype):
    torch.manual_seed(41)
    cfg = _tiny_gemma4_config(num_layers=2)
    model_ref = Gemma4ForCausalLM(cfg).to(dtype).train()
    for layer in model_ref.model.layers:
        _init_non_unit_norms(layer)
        with torch.no_grad():
            layer.layer_scalar.fill_(0.75)
    model_opt = copy.deepcopy(model_ref)
    assert apply_gemma4_patches(model_opt) is True

    x_0 = torch.randn(2, 6, cfg.hidden_size, dtype=dtype)
    grad_0 = torch.randn_like(x_0) * 0.05
    cos, sin = _rope_for(cfg, x_0, "sliding_attention")

    layer_ref: Gemma4TextDecoderLayer = model_ref.model.layers[0]
    layer_opt: Gemma4TextDecoderLayer = model_opt.model.layers[0]

    with (
        env_pinned("HALO_GEMMA4_LAYER_OPT", "0"),
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "0"),
        env_pinned("HALO_GEMMA4_FUSED_ROUTER", "0"),
    ):
        x_ref = x_0.clone().requires_grad_(True)
        out_ref = layer_ref(x_ref, shared_kv_states=KVSharingDict(), position_embeddings=(cos, sin))
        out_ref.backward(grad_0)

    with (
        env_pinned("HALO_GEMMA4_LAYER_OPT", "1"),
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        env_pinned("HALO_GEMMA4_FUSED_ROUTER", fused_router),
        patch.object(gemma4_family, "fused_gemma4_rms_norm", wraps=fused_gemma4_rms_norm) as input_norm_spy,
        patch.object(
            gemma4_family,
            "fused_gemma4_router_renorm_scale",
            wraps=fused_gemma4_router_renorm_scale,
        ) as router_renorm_spy,
        patch.object(
            gemma4_family,
            "fused_post_attn_res_dual_pre_ffn_router",
            wraps=fused_post_attn_res_dual_pre_ffn_router,
        ) as folded_spy,
        patch.object(
            gemma4_family,
            "fused_post_attn_res_dual_pre_ffn",
            side_effect=AssertionError("should use folded router kernel"),
        ),
    ):
        x_opt = x_0.clone().requires_grad_(True)
        out_opt = layer_opt(x_opt, shared_kv_states=KVSharingDict(), position_embeddings=(cos, sin))
        out_opt.backward(grad_0)

    assert input_norm_spy.call_count == 1
    assert router_renorm_spy.call_count == (1 if fused_router == "0" else 0)
    assert folded_spy.call_count == 1
    atol, rtol = (1e-4, 1e-4) if dtype == torch.float32 else (5e-2, 5e-2)
    torch.testing.assert_close(out_opt, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
    for (name, p_opt), (_, p_ref) in zip(layer_opt.named_parameters(), layer_ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_opt.grad is None, name
        else:
            assert p_opt.grad is not None, name
            torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=atol, rtol=rtol)

    # Attaching a hook on router (e.g. output_router_logits=True) must fall back to non-folded pre-FFN + self.router.
    captured_router_out = []
    handle = layer_opt.router.register_forward_hook(lambda _m, _i, out: captured_router_out.append(out))
    try:
        with (
            env_pinned("HALO_GEMMA4_LAYER_OPT", "1"),
            env_pinned("HALO_GEMMA4_FUSED_ROUTER", "0"),
            patch.object(
                gemma4_family,
                "fused_post_attn_res_dual_pre_ffn",
                wraps=fused_post_attn_res_dual_pre_ffn,
            ) as non_folded_spy,
            patch.object(
                gemma4_family,
                "fused_post_attn_res_dual_pre_ffn_router",
                side_effect=AssertionError("hooked router must not fold"),
            ),
        ):
            out_hooked = layer_opt(x_0.clone(), shared_kv_states=KVSharingDict(), position_embeddings=(cos, sin))
        assert non_folded_spy.call_count == 1
        assert len(captured_router_out) == 1
        torch.testing.assert_close(out_hooked, out_ref, atol=atol, rtol=rtol)
    finally:
        handle.remove()


def test_warm_gemma4_kernels_collects_per_layer_head_dims_and_gates_attn():
    cfg = _tiny_gemma4_config(num_layers=2, num_kv_shared_layers=0)
    dummy_model = SimpleNamespace(
        config=cfg,
        named_parameters=lambda: (),
        named_buffers=lambda: (),
    )
    cuda_dev = torch.device("cuda", 0)

    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        env_pinned("HALO_SLIDING_FA3", "1"),
        env_pinned("HALO_GEMMA4_FUSED_ROUTER", "0"),
        patch.object(gemma4_family, "warm_gemma4_norm_kernels") as norm_warm,
        patch.object(gemma4_family, "warm_gemma4_attn_kernels") as attn_warm,
        patch.object(gemma4_family, "is_hopper_gpu", return_value=True),
    ):
        warm_gemma4_kernels(dummy_model, dtype=torch.bfloat16, device=cuda_dev)

    norm_warm.assert_called_once()
    assert norm_warm.call_args.kwargs["warm_router_pre"] is True
    attn_warm.assert_called_once()
    assert attn_warm.call_args.args == ((32, 64), torch.bfloat16, cuda_dev)
    assert attn_warm.call_args.kwargs["warm_standalone_qk"] is False
    assert attn_warm.call_args.kwargs["warm_bshd"] is True

    # HALO_GEMMA4_FUSED_ATTN=0 skips attention kernel warm-up.
    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "0"),
        patch.object(gemma4_family, "warm_gemma4_norm_kernels") as norm_warm2,
        patch.object(gemma4_family, "warm_gemma4_attn_kernels") as attn_warm2,
    ):
        warm_gemma4_kernels(dummy_model, dtype=torch.bfloat16, device=cuda_dev)
    norm_warm2.assert_called_once()
    attn_warm2.assert_not_called()


def test_gemma4_router_scale_cache_and_legacy_cache_fallbacks():
    """Verify scalar root_scale weakref cache invalidation, router training guard, mixed-dtype warm-up, and legacy
    cache argument fallbacks."""
    assert not hasattr(halo_env, "gemma4_mlp_overlap_enabled")
    assert not hasattr(gemma4_family, "_SyncSideStreamBwd")

    apply_gemma4_patches()
    cfg = _tiny_gemma4_config(num_layers=4, num_kv_shared_layers=0)
    layer = Gemma4TextDecoderLayer(cfg, layer_idx=0).train()
    x = torch.randn(1, 5, cfg.hidden_size)
    cos, sin = _rope_for(cfg, x, "sliding_attention")

    # Multi-element root_scale rejected; scalar tensor cached via weakref and invalidated on mutation or reassignment.
    eps_pre = gemma4_family._norm_epsilon(layer.pre_feedforward_layernorm)
    assert eps_pre is not None
    orig_root = layer.router.scalar_root_size
    try:
        layer.router.scalar_root_size = torch.tensor([1.0, 2.0])
        assert gemma4_family._can_fold_router_prenorm(layer, x, eps_pre) is False
        scalar_t = torch.tensor(0.25)
        layer.router.scalar_root_size = scalar_t
        assert gemma4_family._can_fold_router_prenorm(layer, x, eps_pre) is True
        assert gemma4_family._cached_router_root_scale(layer.router) == pytest.approx(0.25)
        cache_entry_1 = getattr(layer.router, gemma4_family._ROUTER_ROOT_SCALE_CACHE_ATTR)
        assert isinstance(cache_entry_1[0], weakref.ReferenceType)
        assert cache_entry_1[0]() is scalar_t
        assert cache_entry_1[1:] == (scalar_t._version, 0.25)
        scalar_t.mul_(2.0)
        assert gemma4_family._cached_router_root_scale(layer.router) == pytest.approx(0.5)
        cache_entry_2 = getattr(layer.router, gemma4_family._ROUTER_ROOT_SCALE_CACHE_ATTR)
        assert cache_entry_2[1] != cache_entry_1[1] and cache_entry_2[2] == pytest.approx(0.5)
        old_ref = cache_entry_2[0]
        layer.router.scalar_root_size = torch.tensor(0.875)
        del scalar_t, cache_entry_1, cache_entry_2
        gc.collect()
        assert old_ref() is None
        assert gemma4_family._cached_router_root_scale(layer.router) == pytest.approx(0.875)
    finally:
        layer.router.scalar_root_size = orig_root

    with env_pinned("HALO_GEMMA4_FUSED_ROUTER", "1"):
        layer.router.eval()
        assert gemma4_family._can_fuse_router(layer.router, x) is False
        layer.router.train()
        assert gemma4_family._can_fuse_router(layer.router, x) is True

    # warm_gemma4_kernels also warms (norm_dtype=target_dtype, scalar_dtype=target_dtype) when fp32 norms exist.
    cuda_dev = torch.device("cuda", 0)
    mixed_model = SimpleNamespace(config=cfg, named_parameters=lambda: (), named_buffers=lambda: ())
    with (
        env_pinned("HALO_GEMMA4_FUSED_ATTN", "1"),
        env_pinned("HALO_SLIDING_FA3", "1"),
        patch.object(
            gemma4_family,
            "_infer_model_cuda_device_and_dtypes",
            return_value=(cuda_dev, torch.bfloat16, torch.float32, torch.float32),
        ),
        patch.object(gemma4_family, "warm_gemma4_norm_kernels") as norm_warm,
        patch.object(gemma4_family, "warm_gemma4_attn_kernels") as attn_warm,
        patch.object(gemma4_family, "is_hopper_gpu", return_value=False),
    ):
        warm_gemma4_kernels(mixed_model, dtype=torch.bfloat16, device=cuda_dev)
    assert norm_warm.call_count == 2
    assert norm_warm.call_args_list[0].kwargs["norm_dtype"] == torch.float32
    assert norm_warm.call_args_list[0].kwargs["scalar_dtype"] == torch.float32
    assert norm_warm.call_args_list[1].kwargs["norm_dtype"] == torch.bfloat16
    assert norm_warm.call_args_list[1].kwargs["scalar_dtype"] == torch.bfloat16
    assert attn_warm.call_count == 2
    assert attn_warm.call_args_list[0].kwargs["norm_dtype"] == torch.float32
    assert attn_warm.call_args_list[1].kwargs["norm_dtype"] == torch.bfloat16

    class _LegacyCacheAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []

        def forward(
            self,
            hidden_states,
            position_embeddings=None,
            attention_mask=None,
            shared_kv_states=None,
            past_key_values=None,
        ):
            self.seen.append(past_key_values)
            return hidden_states, None

    legacy_attn = _LegacyCacheAttn().train()
    legacy_wrapped = gemma4_family._build_attention_forward(_LegacyCacheAttn.forward)
    sentinel_pos, sentinel_kw = object(), object()
    legacy_wrapped(legacy_attn, x, (cos, sin), None, KVSharingDict(), sentinel_pos)
    legacy_wrapped(legacy_attn, x, (cos, sin), None, KVSharingDict(), past_key_values=sentinel_kw)
    assert legacy_attn.seen == [sentinel_pos, sentinel_kw]

    class _DummyCache:
        def __init__(self):
            self.updates = 0

        def update(self, k, v, _layer_idx, kwargs=None):
            self.updates += 1
            return k, v

    c_pos, c_kw = _DummyCache(), _DummyCache()
    layer(x, None, KVSharingDict(), (cos, sin), None, None, c_pos)
    layer(x, shared_kv_states=KVSharingDict(), position_embeddings=(cos, sin), past_key_values=c_kw)
    assert c_pos.updates == 1 and c_kw.updates == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
