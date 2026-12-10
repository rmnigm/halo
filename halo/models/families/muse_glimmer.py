"""Muse Glimmer's fused CUDA forwards for its 52 decoder layers: centered and unweighted RMSNorms, sandwich residual
norms, zero-copy packed frozen-base projections with PEFT LoRA deltas, SiLU GLU with NVFP4 backward, and BSHD
FlashAttention in-place QK-norm/RoPE + sigmoid output gating."""

from __future__ import annotations

import functools
import inspect
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.integrations import flash_attention as flash_attention_integration
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import frozen_fp8_base_enabled, muse_glimmer_kernels_enabled
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, warm_frozen_fp8_kernels
from halo.kernels.frozen_nvfp4_linear import warm_frozen_nvfp4_kernels
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.lora_dropout_linear import (
    SUPPORTED_DTYPES,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_PACKED_SILU_MUL_FP8,
    X_SRC_SIGMOID_MUL,
    is_plain_tensor,
    warm_lora_dropout_kernels,
)
from halo.kernels.muse_glimmer import (
    can_fuse_qkvg_norm_rope_inplace,
    centered_rms_norm,
    centered_rms_norm_with_fp8,
    centered_rms_norm_with_rstd,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm_with_fp8,
    fused_post_norm_add_pre_norm_with_rstd,
    packed_silu_mul_fused,
    qk_norm_rope,
    qkvg_split_norm_rope_inplace,
    sigmoid_mul,
    sigmoid_mul_with_fp8,
    supports_fp8_saved_gate_up,
    warm_muse_glimmer_kernels,
)
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_BN,
    fp8_weight_uses_nvfp4_bwd,
    warm_muse_glimmer_glu_nvfp4_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.packed_lora import (
    FrozenQuantizedPackedBase,
    forward_packed_projections,
    has_module_hooks,
    resolve_packable_projections,
    run_packed_projection,
)
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_SILU_PROBE_ATTR = "_halo_is_silu"
_PACKED_MLP_ATTR = "_halo_packed_gate_up_w"
_PACKED_DOWN_ATTR = "_halo_packed_down_w"
_PACKED_ATTN_ATTR = "_halo_packed_qkvg_w"
_PACKED_OUT_ATTR = "_halo_packed_o_w"
_PENDING_X_SOURCE_ATTR = "_halo_pending_x_source"
_PENDING_FP8_ATTR = "_halo_pending_prequant_fp8"
_PENDING_PACKED_INFO_ATTR = "_halo_pending_packed_info"
_MLP_CLASS_NAMES = ("MuseGlimmerTextMLP", "MuseGlimmerMLP")
_SANDWICH_NORM_ATTRS = ("post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
_SILU_GLU = GluCombine.silu()


def _can_accept_x_source(module: nn.Module) -> bool:
    patched = getattr(type(module).forward, _PATCHED_ATTR, False)
    return not has_module_hooks(module) and "forward" not in module.__dict__ and patched


def _resolve_fp8_consumer(owner: nn.Module, cache_attr: str, projs: tuple[nn.Module, ...], x: torch.Tensor):
    if not x.is_cuda or not muse_glimmer_kernels_enabled() or not frozen_fp8_base_enabled() or has_module_hooks(owner):
        return None
    info = resolve_packable_projections(owner, cache_attr, projs, x)
    ok = (
        info is not None
        and isinstance(info[0], FrozenQuantizedPackedBase)
        and isinstance(info[0].weight, FrozenFP8Weight)
    )
    return info if ok else None


def _uses_nvfp4_bwd(cache: object) -> bool:
    return (
        isinstance(cache, FrozenQuantizedPackedBase)
        and isinstance(cache.weight, FrozenFP8Weight)
        and fp8_weight_uses_nvfp4_bwd(cache.weight)
    )


def _cached_nvfp4_weight(owner: nn.Module, attr: str) -> FrozenFP8Weight | None:
    cache = getattr(owner, attr, None)
    return cache.weight if _uses_nvfp4_bwd(cache) else None


def _resolve_glu_nvfp4_weight(owner: nn.Module, width: int) -> FrozenFP8Weight | None:
    if not muse_glimmer_kernels_enabled() or width <= 0 or width % GLU_NVFP4_BN != 0:
        return None
    return _cached_nvfp4_weight(owner, _PACKED_MLP_ATTR)


def _is_weightless_norm(norm: torch.nn.Module) -> bool:
    return getattr(norm, "weight", None) is None or not getattr(norm, "with_scale", True)


def _can_fuse_attention(module: nn.Module, hidden_states: torch.Tensor, position_embeddings, cache) -> bool:
    ok_x = muse_glimmer_kernels_enabled() and hidden_states.is_cuda and hidden_states.dtype in SUPPORTED_DTYPES
    ok_norm = cache is None and _is_weightless_norm(module.qk_norm) and not has_module_hooks(module.qk_norm)
    return ok_x and ok_norm and (position_embeddings is None or position_embeddings[0].shape[-1] == module.head_dim)


def _norm_epsilon(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    if eps is None:
        raise AttributeError(f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`.")
    return float(eps)


def _verify_forward_prefix(cls: type, expected: tuple[str, ...], label: str, *, exact: bool = False) -> None:
    params = tuple(inspect.signature(cls.forward).parameters)
    if (len(params) != len(expected) or params[0] != expected[0]) if exact else (params[: len(expected)] != expected):
        raise RuntimeError(f"{cls.__qualname__}.forward takes {params}, but {label} expects {expected}.")


def _install_patch(cls: type, forward) -> bool:
    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _resolve_mlp_class() -> type:
    for name in _MLP_CLASS_NAMES:
        if isinstance(cls := getattr(modeling_muse_glimmer, name, None), type):
            return cls
    raise AttributeError(f"modeling_muse_glimmer defines none of {_MLP_CLASS_NAMES}.")


def _is_silu_mlp(module: nn.Module) -> bool:
    is_silu = getattr(module, _SILU_PROBE_ATTR, None)
    if is_silu is None:
        is_silu = is_silu_activation(getattr(module, "act_fn", None))
        setattr(module, _SILU_PROBE_ATTR, is_silu)
    return is_silu


def _pop_pending(module: nn.Module):
    d = module.__dict__
    return d.pop(_PENDING_X_SOURCE_ATTR, None), d.pop(_PENDING_FP8_ATTR, None), d.pop(_PENDING_PACKED_INFO_ATTR, None)


def _patch_centered_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_forward_prefix(cls, ("self", "hidden_states"), "centered RMSNorm", exact=True)
    original = cls.forward

    @functools.wraps(original)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_kernels_enabled() and hidden_states.is_cuda and hidden_states.dtype in SUPPORTED_DTYPES:
            eps, weight = _norm_epsilon(self), getattr(self, "weight", None)
            if weight is None:
                return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps)
            if weight.dtype in SUPPORTED_DTYPES:
                return centered_rms_norm(hidden_states, weight, eps)
        return original(self, hidden_states)

    return _install_patch(cls, forward)


def _patch_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_forward_prefix(cls, ("self", "hidden_states"), "RMSNorm", exact=True)
    original = cls.forward

    @functools.wraps(original)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_kernels_enabled() and hidden_states.is_cuda and hidden_states.dtype in SUPPORTED_DTYPES:
            eps, shape = _norm_epsilon(self), (hidden_states.shape[-1],)
            weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
            if weight is not None and weight.dtype != hidden_states.dtype:
                return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
            return F.rms_norm(hidden_states, shape, weight, eps)
        return original(self, hidden_states)

    return _install_patch(cls, forward)


def _patch_mlp() -> bool:
    cls = _resolve_mlp_class()
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_forward_prefix(cls, ("self", "x"), "MLP", exact=True)
    original = cls.forward

    @functools.wraps(original)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu_src, gu_fp8, gu_info = _pop_pending(self)
        if muse_glimmer_kernels_enabled() and x.is_cuda and x.dtype in SUPPORTED_DTYPES and _is_silu_mlp(self):
            gu_kw = {"x_source": gu_src, "prequant_fp8": gu_fp8, "packed_info": gu_info}
            gate_up = run_packed_projection(self, _PACKED_MLP_ATTR, (self.gate_proj, self.up_proj), x, **gu_kw)
            down_fp8 = down_src = down_info = None
            if gate_up is not None and fused_glu_enabled():
                width = gate_up.shape[-1] // 2
                down_info = _resolve_fp8_consumer(self, _PACKED_DOWN_ATTR, (self.down_proj,), gate_up[..., :width])
                emit_fp8 = down_info is not None
                save_gu = emit_fp8 and torch.is_grad_enabled() and supports_fp8_saved_gate_up(gate_up)
                glu_w = _resolve_glu_nvfp4_weight(self, width)
                mlp_hidden, down_fp8, gu_saved = packed_silu_mul_fused(
                    gate_up, emit_fp8=emit_fp8, save_fp8_gu=save_gu, nvfp4_weight=glu_w
                )
                down_src = (X_SRC_PACKED_SILU_MUL_FP8, *gu_saved) if gu_saved else (X_SRC_PACKED_SILU_MUL, gate_up)
                if gu_saved is not None:
                    del gate_up
            elif gate_up is not None:
                mlp_hidden = _SILU_GLU.packed(gate_up)
            else:
                mlp_hidden = _SILU_GLU(self.gate_proj(x), self.up_proj(x))
            d_kw = {"x_source": down_src, "prequant_fp8": down_fp8, "packed_info": down_info}
            down_out = run_packed_projection(self, _PACKED_DOWN_ATTR, (self.down_proj,), mlp_hidden, **d_kw)
            return down_out if down_out is not None else self.down_proj(mlp_hidden)
        return original(self, x)

    return _install_patch(cls, forward)


def _run_bshd_flash_attention(
    module: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask, call_kwargs: dict
):
    kw = dict(call_kwargs)
    is_causal, s_aux = kw.pop("is_causal", None), kw.pop("s_aux", None)
    fa = flash_attention_integration
    fa_kw = {
        "query_length": q.shape[1],
        "is_causal": module.is_causal if is_causal is None else is_causal,
        "dropout": 0.0 if not module.training else module.attention_dropout,
        "softmax_scale": module.scaling,
        "sliding_window": kw.pop("sliding_window", None),
        "softcap": kw.pop("softcap", None),
        "use_top_left_mask": fa._use_top_left_mask,
        "target_dtype": fa.get_target_dtype(q, module),
        "attn_implementation": module.config._attn_implementation,
        "layer_idx": getattr(module, "layer_idx", None),
        "s_aux": s_aux.to(q.dtype) if s_aux is not None else None,
        **kw,
    }
    return fa._flash_attention_forward(q, k, v, mask, **fa_kw)


def _patch_attention() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    original = cls.forward
    _verify_forward_prefix(cls, ("self", "hidden_states", "position_embeddings", "attention_mask"), "attention")
    fa_attrs = ("flash_attention_forward", "_flash_attention_forward", "get_target_dtype", "_use_top_left_mask")
    for mod, attrs in (
        (modeling_muse_glimmer, ("ALL_ATTENTION_FUNCTIONS", "eager_attention_forward")),
        (flash_attention_integration, fa_attrs),
    ):
        for attr in attrs:
            if not hasattr(mod, attr):
                raise RuntimeError(f"{mod.__name__} lacks {attr}; cannot install Muse Glimmer fused attention patch.")
    cache_name = resolve_cache_name(original)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        cache_position=None,
        **kwargs,
    ):
        qkvg_src, qkvg_fp8, qkvg_info = _pop_pending(self)
        if not _can_fuse_attention(self, hidden_states, position_embeddings, cache):
            fb = dict(kwargs)
            if cache is not None:
                fb[cache_name] = cache
            if cache_position is not None:
                fb["cache_position"] = cache_position
            return original(self, hidden_states, position_embeddings, attention_mask, **fb)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        attn_fn = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        call_kwargs = dict(kwargs)
        if cache_position is not None:
            call_kwargs["cache_position"] = cache_position
        call_kwargs.setdefault("sliding_window", getattr(self, "sliding_window", None))
        use_bshd = (
            attn_fn is flash_attention_integration.flash_attention_forward
            and len(input_shape) == 2
            and not call_kwargs.get("output_attentions", False)
            and not any(dim == 0 for dim in (*input_shape, self.head_dim))
        )

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        eps, qk_scale, d = _norm_epsilon(self.qk_norm), float(self.qk_scale_factor), self.head_dim
        projs = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        p_info = (
            qkvg_info
            if qkvg_info is not None
            else resolve_packable_projections(self, _PACKED_ATTN_ATTR, projs, hidden_states)
        )
        if p_info is not None:
            qkvg = forward_packed_projections(
                hidden_states, *p_info[:1], projs, *p_info[1:], x_source=qkvg_src, prequant_fp8=qkvg_fp8
            )
            q_dim, k_dim, v_dim, g_dim = p_info[1]
            aligned = q_dim % d == 0 and k_dim % d == 0 and v_dim % d == 0 and g_dim > 0
            if (
                use_bshd
                and aligned
                and can_fuse_qkvg_norm_rope_inplace(qkvg, cos, sin, head_dim=d, qk_scale_factor=qk_scale)
            ):
                emit_amax = _uses_nvfp4_bwd(p_info[0])
                q_st, k_st, v_st, gate = qkvg_split_norm_rope_inplace(
                    qkvg, cos, sin, eps, qk_scale, qkvg_dims=p_info[1], head_dim=d, emit_grad_amax=emit_amax
                )
            else:
                qf, kf, vf, gate = qkvg.split(p_info[1], dim=-1)
                q_st, k_st = qk_norm_rope(
                    qf.view(hidden_shape), kf.view(hidden_shape), cos, sin, eps, qk_scale, head_first=not use_bshd
                )
                vr = vf.view(hidden_shape)
                v_st = vr if use_bshd else vr.transpose(1, 2)
        else:
            q_st = self.q_proj(hidden_states).view(hidden_shape)
            k_st = self.k_proj(hidden_states).view(hidden_shape)
            vr, gate = self.v_proj(hidden_states).view(hidden_shape), self.gate_proj(hidden_states)
            v_st = vr if use_bshd else vr.transpose(1, 2)
            q_st, k_st = qk_norm_rope(q_st, k_st, cos, sin, eps, qk_scale, head_first=not use_bshd)

        if use_bshd:
            attn_output, attn_weights = (
                _run_bshd_flash_attention(self, q_st, k_st, v_st, attention_mask, call_kwargs),
                None,
            )
        else:
            drop = 0.0 if not self.training else self.attention_dropout
            attn_output, attn_weights = attn_fn(
                self, q_st, k_st, v_st, attention_mask, dropout=drop, scaling=self.scaling, **call_kwargs
            )

        attn_raw = attn_output.reshape(*input_shape, -1)
        out_info = _resolve_fp8_consumer(self, _PACKED_OUT_ATTR, (self.o_proj,), attn_raw)
        if out_info is not None:
            attn_gated, x_fp8, scale_x = sigmoid_mul_with_fp8(attn_raw, gate)
            out_fp8 = (x_fp8, scale_x)
        else:
            attn_gated, out_fp8 = sigmoid_mul(attn_raw, gate), None
        o_kw = {"x_source": (X_SRC_SIGMOID_MUL, attn_raw, gate), "prequant_fp8": out_fp8, "packed_info": out_info}
        out_proj = run_packed_projection(self, _PACKED_OUT_ATTR, (self.o_proj,), attn_gated, **o_kw)
        return (out_proj if out_proj is not None else self.o_proj(attn_gated)), attn_weights

    return _install_patch(cls, forward)


def _can_fuse_sandwich_norm(norm: torch.nn.Module | None, device: torch.device) -> bool:
    if not isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) or has_module_hooks(norm):
        return False
    w = getattr(norm, "weight", None)
    return isinstance(w, torch.Tensor) and is_plain_tensor(w) and w.device == device and w.dtype in SUPPORTED_DTYPES


def _call_with_x_source(module: nn.Module, x_source, *args, prequant_fp8=None, packed_info=None, **kwargs):
    if x_source is None and prequant_fp8 is None and packed_info is None:
        return module(*args, **kwargs)
    d = module.__dict__
    d[_PENDING_X_SOURCE_ATTR], d[_PENDING_FP8_ATTR], d[_PENDING_PACKED_INFO_ATTR] = x_source, prequant_fp8, packed_info
    try:
        return module(*args, **kwargs)
    finally:
        _pop_pending(module)


def run_sandwich_decoder_block(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    post_attn_norm_attr: str,
    pre_mlp_norm_attr: str,
    post_mlp_norm_attr: str,
    attn_kwargs: dict,
) -> torch.Tensor:
    residual, input_norm, qkvg_src, qkvg_fp8, fp8_info = hidden_states, layer.input_layernorm, None, None, None
    if _can_fuse_sandwich_norm(input_norm, residual.device) and not has_module_hooks(layer.self_attn):
        attn = layer.self_attn
        accept_src = _can_accept_x_source(attn)
        projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
        can_attn = accept_src and _can_fuse_attention(attn, residual, attn_kwargs.get("position_embeddings"), None)
        fp8_info = _resolve_fp8_consumer(attn, _PACKED_ATTN_ATTR, projs, residual) if can_attn else None
        eps_in = _norm_epsilon(input_norm)
        if fp8_info is not None:
            hidden_states, _, x_fp8, sc_x, qkvg_src = centered_rms_norm_with_fp8(
                residual, input_norm.weight, eps_in, return_x_source=accept_src
            )
            qkvg_fp8 = (x_fp8, sc_x)
        else:
            out = centered_rms_norm_with_rstd(residual, input_norm.weight, eps_in, return_x_source=accept_src)
            hidden_states, qkvg_src = out[0], (out[2] if accept_src else None)
    else:
        hidden_states = input_norm(hidden_states)

    a_kw = {"hidden_states": hidden_states, "prequant_fp8": qkvg_fp8, "packed_info": fp8_info, **attn_kwargs}
    attn_out, _ = _call_with_x_source(layer.self_attn, qkvg_src, **a_kw)
    o_nvfp4_w = _cached_nvfp4_weight(layer.self_attn, _PACKED_OUT_ATTR)
    post_attn, pre_mlp = getattr(layer, post_attn_norm_attr), getattr(layer, pre_mlp_norm_attr)
    post_mlp, mlp = getattr(layer, post_mlp_norm_attr), layer.mlp
    accept_mlp = _can_accept_x_source(mlp)
    can_mlp = accept_mlp and residual.is_cuda and muse_glimmer_kernels_enabled() and _is_silu_mlp(mlp)
    mlp_info = (
        _resolve_fp8_consumer(mlp, _PACKED_MLP_ATTR, (mlp.gate_proj, mlp.up_proj), residual) if can_mlp else None
    )
    mlp_fp8 = mlp_src = None
    n_args = (attn_out, residual, post_attn.weight, _norm_epsilon(post_attn), pre_mlp.weight, _norm_epsilon(pre_mlp))
    n_kw = {"emit_grad_amax": o_nvfp4_w is not None, "nvfp4_weight": o_nvfp4_w, "return_x_source": accept_mlp}
    if mlp_info is not None:
        h_mid, mlp_in, _, x_fp8, sc_x, *tail = fused_post_norm_add_pre_norm_with_fp8(*n_args, **n_kw)
        mlp_fp8, mlp_src = (x_fp8, sc_x), (tail[0] if tail else None)
    else:
        h_mid, mlp_in, _, *tail = fused_post_norm_add_pre_norm_with_rstd(*n_args, **n_kw)
        mlp_src = tail[0] if tail else None
    mlp_out = _call_with_x_source(mlp, mlp_src, mlp_in, prequant_fp8=mlp_fp8, packed_info=mlp_info)
    down_w = _cached_nvfp4_weight(mlp, _PACKED_DOWN_ATTR)
    return fused_post_norm_add(
        mlp_out,
        h_mid,
        post_mlp.weight,
        _norm_epsilon(post_mlp),
        emit_grad_amax=down_w is not None,
        nvfp4_weight=down_w,
    )


def _patch_decoder_layer() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    original = cls.forward
    _verify_forward_prefix(
        cls, ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids"), "decoder layer"
    )
    cache_name = resolve_cache_name(original)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        ok_x = muse_glimmer_kernels_enabled() and hidden_states.is_cuda and is_plain_tensor(hidden_states)
        ok_mode = (
            hidden_states.dtype in SUPPORTED_DTYPES and cache is None and not kwargs.get("output_attentions", False)
        )
        if not (
            ok_x
            and ok_mode
            and all(
                _can_fuse_sandwich_norm(getattr(self, a, None), hidden_states.device) for a in _SANDWICH_NORM_ATTRS
            )
        ):
            fb = {**kwargs, cache_name: cache} if cache is not None else kwargs
            return original(self, hidden_states, position_embeddings, attention_mask, position_ids, **fb)
        attn_kw = {
            "position_embeddings": position_embeddings,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            cache_name: None,
            **kwargs,
        }
        return run_sandwich_decoder_block(
            self,
            hidden_states,
            post_attn_norm_attr="post_attention_layernorm",
            pre_mlp_norm_attr="pre_feedforward_layernorm",
            post_mlp_norm_attr="post_feedforward_layernorm",
            attn_kwargs=attn_kw,
        )

    return _install_patch(cls, forward)


def _warm_muse_glimmer_family_kernels(model: nn.Module) -> None:
    cfg = getattr(model, "config", None)
    if model_type_matches(cfg, "muse_glimmer"):
        warm_muse_glimmer_kernels(model, text_cfg=text_config(cfg))


def apply_muse_glimmer_patches() -> None:
    patchers = (
        ("MuseGlimmerTextCenteredRMSNorm", _patch_centered_rms_norm),
        ("MuseGlimmerRMSNorm", _patch_rms_norm),
        (_resolve_mlp_class().__name__, _patch_mlp),
        ("MuseGlimmerTextAttention", _patch_attention),
        ("MuseGlimmerTextDecoderLayer", _patch_decoder_layer),
    )
    patched = [name for name, fn in patchers if fn()]
    for warmup in (
        _warm_muse_glimmer_family_kernels,
        warm_muse_glimmer_glu_nvfp4_kernels,
        warm_frozen_fp8_kernels,
        warm_frozen_nvfp4_kernels,
        warm_lora_dropout_kernels,
    ):
        register_kernel_warmup(warmup)
    if patched and is_global_main_process():
        logger.info(f"Patched Muse Glimmer forwards onto fused CUDA kernels: {', '.join(patched)}")
