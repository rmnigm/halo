"""Muse Glimmer's fused CUDA forwards for its 52 decoder layers: centered and unweighted RMSNorms, sandwich decoder
residual norms, zero-copy packed frozen-base MLP/attention projections with exact PEFT LoRA deltas, SiLU GLU, fused
QK-norm/RoPE (BSHD direct for FlashAttention) and sigmoid output gating. Trainable/hooked/distributed linears and CPU,
fp64, KV-cache, hooked norms or disabled env flags fall back cleanly."""

from __future__ import annotations

import functools
import inspect
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.integrations import flash_attention as flash_attention_integration
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import (
    muse_glimmer_fused_attn_enabled,
    muse_glimmer_fused_mlp_enabled,
    muse_glimmer_fused_norms_enabled,
)
from halo.kernels.frozen_lora_linear import warm_frozen_fp8_kernels
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_SIGMOID_MUL,
    warm_lora_dropout_kernels,
)
from halo.kernels.muse_glimmer import (
    _centered_rms_norm_with_rstd,
    _fused_post_norm_add_pre_norm_with_rstd,
    centered_rms_norm,
    fused_post_norm_add,
    qk_norm_rope,
    sigmoid_mul,
    warm_muse_glimmer_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.packed_lora import (
    forward_packed_projections,
    has_module_hooks,
    resolve_packable_projections,
    run_packed_projection,
)
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_SILU_PROBE_ATTR = "_halo_is_silu"
_PACKED_MLP_ATTR = "_halo_packed_gate_up_w"
_PACKED_DOWN_ATTR = "_halo_packed_down_w"
_PACKED_ATTN_ATTR = "_halo_packed_qkvg_w"
_PACKED_OUT_ATTR = "_halo_packed_o_w"
_PENDING_X_SOURCE_ATTR = "_halo_pending_x_source"
_MLP_CLASS_NAMES = ("MuseGlimmerTextMLP", "MuseGlimmerMLP")
_SANDWICH_NORM_ATTRS = (
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)
_SILU_GLU = GluCombine.silu()


def _norm_epsilon(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(
            f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`; "
            f"cannot resolve epsilon for Muse Glimmer fused norm."
        )
    return float(eps)


def _verify_unary_forward(cls: type, patch_name: str) -> None:
    params = tuple(inspect.signature(cls.forward).parameters)
    if len(params) != 2 or params[0] != "self":
        raise RuntimeError(
            f"{cls.__qualname__}.forward takes {params} in this transformers release, but {patch_name} "
            f"expects (self, <tensor>): re-derive it on this release's code."
        )


def _resolve_mlp_class() -> type:
    for name in _MLP_CLASS_NAMES:
        cls = getattr(modeling_muse_glimmer, name, None)
        if isinstance(cls, type):
            return cls
    raise AttributeError(
        f"transformers.models.muse_glimmer.modeling_muse_glimmer defines none of {_MLP_CLASS_NAMES}; "
        f"update _MLP_CLASS_NAMES for this transformers release."
    )


def _patch_centered_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_unary_forward(cls, "apply_muse_glimmer_patches (centered RMSNorm)")
    original = cls.forward

    @functools.wraps(original)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_fused_norms_enabled() and hidden_states.is_cuda and hidden_states.dtype in _SUPPORTED_DTYPES:
            eps = _norm_epsilon(self)
            weight = getattr(self, "weight", None)
            if weight is None:
                return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps)
            if weight.dtype in _SUPPORTED_DTYPES:
                return centered_rms_norm(hidden_states, weight, eps)
        return original(self, hidden_states)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _patch_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_unary_forward(cls, "apply_muse_glimmer_patches (RMSNorm)")
    original = cls.forward

    @functools.wraps(original)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_fused_norms_enabled() and hidden_states.is_cuda and hidden_states.dtype in _SUPPORTED_DTYPES:
            eps = _norm_epsilon(self)
            weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
            shape = (hidden_states.shape[-1],)
            if weight is None:
                return F.rms_norm(hidden_states, shape, None, eps)
            if weight.dtype != hidden_states.dtype:
                return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
            return F.rms_norm(hidden_states, shape, weight, eps)
        return original(self, hidden_states)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _patch_mlp() -> bool:
    cls = _resolve_mlp_class()
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_unary_forward(cls, "apply_muse_glimmer_patches (MLP)")
    original = cls.forward

    @functools.wraps(original)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up_x_source = self.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
        if muse_glimmer_fused_mlp_enabled() and x.is_cuda and x.dtype in _SUPPORTED_DTYPES:
            is_silu = getattr(self, _SILU_PROBE_ATTR, None)
            if is_silu is None:
                is_silu = is_silu_activation(getattr(self, "act_fn", None))
                setattr(self, _SILU_PROBE_ATTR, is_silu)
            if is_silu:
                gate_up = run_packed_projection(
                    self, _PACKED_MLP_ATTR, (self.gate_proj, self.up_proj), x, x_source=gate_up_x_source
                )
                if gate_up is not None:
                    mlp_hidden = _SILU_GLU.packed(gate_up)
                    down_x_source = (X_SRC_PACKED_SILU_MUL, gate_up) if fused_glu_enabled() else None
                else:
                    mlp_hidden = _SILU_GLU(self.gate_proj(x), self.up_proj(x))
                    down_x_source = None
                down_out = run_packed_projection(
                    self, _PACKED_DOWN_ATTR, (self.down_proj,), mlp_hidden, x_source=down_x_source
                )
                return down_out if down_out is not None else self.down_proj(mlp_hidden)
        return original(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _is_weightless_norm(norm: torch.nn.Module) -> bool:
    return getattr(norm, "weight", None) is None or not getattr(norm, "with_scale", True)


def _run_bshd_flash_attention(
    module: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    call_kwargs: dict,
) -> torch.Tensor:
    """Invoke transformers' flash-attention backend directly on ``[B, S, H, D]`` tensors, bypassing
    ``flash_attention_forward``'s ``[B, H, S, D] -> [B, S, H, D]`` transpose round-trip."""
    kwargs = dict(call_kwargs)
    is_causal = kwargs.pop("is_causal", None)
    if is_causal is None:
        is_causal = module.is_causal
    sliding_window = kwargs.pop("sliding_window", None)
    softcap = kwargs.pop("softcap", None)
    s_aux = kwargs.pop("s_aux", None)
    if s_aux is not None:
        s_aux = s_aux.to(query_states.dtype)
    return flash_attention_integration._flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length=query_states.shape[1],
        is_causal=is_causal,
        dropout=0.0 if not module.training else module.attention_dropout,
        softmax_scale=module.scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        use_top_left_mask=flash_attention_integration._use_top_left_mask,
        target_dtype=flash_attention_integration.get_target_dtype(query_states, module),
        attn_implementation=module.config._attn_implementation,
        layer_idx=getattr(module, "layer_idx", None),
        s_aux=s_aux,
        **kwargs,
    )


def _patch_attention() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    original = cls.forward
    params = tuple(inspect.signature(original).parameters)
    expected_prefix = ("self", "hidden_states", "position_embeddings", "attention_mask")
    if params[:4] != expected_prefix:
        raise RuntimeError(
            f"{cls.__qualname__}.forward takes {params} in this transformers release, but "
            f"apply_muse_glimmer_patches (attention) expects prefix {expected_prefix}: re-derive it on this release."
        )
    if not hasattr(modeling_muse_glimmer, "ALL_ATTENTION_FUNCTIONS") or not hasattr(
        modeling_muse_glimmer, "eager_attention_forward"
    ):
        raise RuntimeError(
            "modeling_muse_glimmer lacks ALL_ATTENTION_FUNCTIONS or eager_attention_forward; "
            "cannot install Muse Glimmer fused attention patch."
        )
    for attr in ("flash_attention_forward", "_flash_attention_forward", "get_target_dtype", "_use_top_left_mask"):
        if not hasattr(flash_attention_integration, attr):
            raise RuntimeError(
                f"transformers.integrations.flash_attention lacks {attr}; "
                "cannot install Muse Glimmer fused attention patch."
            )
    cache_name = resolve_cache_name(original)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        qkvg_x_source = self.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
        can_fuse = (
            muse_glimmer_fused_attn_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and cache is None
            and _is_weightless_norm(self.qk_norm)
            and not has_module_hooks(self.qk_norm)
            and (position_embeddings is None or position_embeddings[0].shape[-1] == self.head_dim)
        )
        if not can_fuse:
            fallback_kwargs = dict(kwargs)
            if cache is not None:
                fallback_kwargs[cache_name] = cache
            if cache_position is not None:
                fallback_kwargs["cache_position"] = cache_position
            return original(self, hidden_states, position_embeddings, attention_mask, **fallback_kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        call_kwargs = dict(kwargs)
        if cache_position is not None:
            call_kwargs["cache_position"] = cache_position
        call_kwargs.setdefault("sliding_window", getattr(self, "sliding_window", None))
        use_bshd_flash = (
            attention_interface is flash_attention_integration.flash_attention_forward
            and len(input_shape) == 2
            and not call_kwargs.get("output_attentions", False)
            and not any(dim == 0 for dim in (*input_shape, self.head_dim))
        )

        projs = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        packed_info = resolve_packable_projections(self, _PACKED_ATTN_ATTR, projs, hidden_states)
        if packed_info is not None:
            packed_base, out_dims, is_lora_flags = packed_info
            qkvg = forward_packed_projections(
                hidden_states, packed_base, projs, out_dims, is_lora_flags, x_source=qkvg_x_source
            )
            q_flat, k_flat, v_flat, gate = qkvg.split(out_dims, dim=-1)
            query_states = q_flat.view(hidden_shape)
            key_states = k_flat.view(hidden_shape)
            value_raw = v_flat.view(hidden_shape)
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape)
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            value_raw = self.v_proj(hidden_states).view(hidden_shape)
            gate = self.gate_proj(hidden_states)
        value_states = value_raw if use_bshd_flash else value_raw.transpose(1, 2)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        query_states, key_states = qk_norm_rope(
            query_states,
            key_states,
            cos,
            sin,
            _norm_epsilon(self.qk_norm),
            float(self.qk_scale_factor),
            head_first=not use_bshd_flash,
        )

        if use_bshd_flash:
            attn_output = _run_bshd_flash_attention(
                self, query_states, key_states, value_states, attention_mask, call_kwargs
            )
            attn_weights = None
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **call_kwargs,
            )

        attn_raw = attn_output.reshape(*input_shape, -1)
        attn_gated = sigmoid_mul(attn_raw, gate)
        o_x_source = (X_SRC_SIGMOID_MUL, attn_raw, gate)
        out_proj = run_packed_projection(self, _PACKED_OUT_ATTR, (self.o_proj,), attn_gated, x_source=o_x_source)
        attn_output = out_proj if out_proj is not None else self.o_proj(attn_gated)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _can_fuse_sandwich_norm(norm: torch.nn.Module | None, device: torch.device) -> bool:
    """True when ``norm`` is an unhooked centered RMSNorm whose weight is a plain tensor on ``device`` in a
    supported dtype."""
    if not isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) or has_module_hooks(norm):
        return False
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and type(weight.data) is torch.Tensor
        and weight.device == device
        and weight.dtype in _SUPPORTED_DTYPES
    )


def run_sandwich_decoder_block(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    post_attn_norm_attr: str,
    pre_mlp_norm_attr: str,
    post_mlp_norm_attr: str,
    attn_kwargs: dict,
) -> torch.Tensor:
    """Execute one Gemma-2-style sandwich decoder block using ``fused_post_norm_add_pre_norm`` and
    ``fused_post_norm_add``, forwarding saved norm inputs as ``x_source`` to eliminate duplicate GEMM activations."""
    residual = hidden_states
    input_norm = layer.input_layernorm
    qkvg_x_source = None
    if _can_fuse_sandwich_norm(input_norm, residual.device) and not has_module_hooks(layer.self_attn):
        hidden_states, input_rstd = _centered_rms_norm_with_rstd(
            residual, input_norm.weight, _norm_epsilon(input_norm)
        )
        if (
            input_rstd is not None
            and "forward" not in layer.self_attn.__dict__
            and getattr(type(layer.self_attn).forward, _PATCHED_ATTR, False)
        ):
            qkvg_x_source = (X_SRC_CENTERED_RMSNORM, residual, input_norm.weight, input_rstd)
    else:
        hidden_states = input_norm(hidden_states)

    if qkvg_x_source is not None:
        layer.self_attn.__dict__[_PENDING_X_SOURCE_ATTR] = qkvg_x_source
        try:
            attn_out, _ = layer.self_attn(hidden_states=hidden_states, **attn_kwargs)
        finally:
            layer.self_attn.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
    else:
        attn_out, _ = layer.self_attn(hidden_states=hidden_states, **attn_kwargs)

    post_attn = getattr(layer, post_attn_norm_attr)
    pre_mlp = getattr(layer, pre_mlp_norm_attr)
    post_mlp = getattr(layer, post_mlp_norm_attr)
    h_mid, mlp_in, rstd_pre = _fused_post_norm_add_pre_norm_with_rstd(
        attn_out, residual, post_attn.weight, _norm_epsilon(post_attn), pre_mlp.weight, _norm_epsilon(pre_mlp)
    )
    mlp_x_source = (
        (X_SRC_CENTERED_RMSNORM, h_mid, pre_mlp.weight, rstd_pre)
        if rstd_pre is not None
        and not has_module_hooks(layer.mlp)
        and "forward" not in layer.mlp.__dict__
        and getattr(type(layer.mlp).forward, _PATCHED_ATTR, False)
        else None
    )
    if mlp_x_source is not None:
        layer.mlp.__dict__[_PENDING_X_SOURCE_ATTR] = mlp_x_source
        try:
            mlp_out = layer.mlp(mlp_in)
        finally:
            layer.mlp.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
    else:
        mlp_out = layer.mlp(mlp_in)
    return fused_post_norm_add(mlp_out, h_mid, post_mlp.weight, _norm_epsilon(post_mlp))


def _patch_decoder_layer() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    original = cls.forward
    params = tuple(inspect.signature(original).parameters)
    expected_prefix = ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids")
    if params[:5] != expected_prefix:
        raise RuntimeError(
            f"{cls.__qualname__}.forward takes {params} in this transformers release, but "
            f"apply_muse_glimmer_patches (decoder layer) expects prefix {expected_prefix}: "
            f"re-derive it on this release."
        )
    cache_name = resolve_cache_name(original)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        can_fuse = (
            muse_glimmer_fused_norms_enabled()
            and hidden_states.is_cuda
            and type(hidden_states.data) is torch.Tensor
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and cache is None
            and not kwargs.get("output_attentions", False)
            and all(
                _can_fuse_sandwich_norm(getattr(self, attr, None), hidden_states.device)
                for attr in _SANDWICH_NORM_ATTRS
            )
        )
        if not can_fuse:
            fallback_kwargs = dict(kwargs)
            if cache is not None:
                fallback_kwargs[cache_name] = cache
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids,
                **fallback_kwargs,
            )

        attn_kwargs = {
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
            attn_kwargs=attn_kwargs,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Patch Muse Glimmer's norms, MLP, text attention and sandwich decoder layer onto Halo's fused CUDA
    kernels and register their load-time warm-up."""
    patched = []
    if _patch_centered_rms_norm():
        patched.append("MuseGlimmerTextCenteredRMSNorm")
    if _patch_rms_norm():
        patched.append("MuseGlimmerRMSNorm")
    if _patch_mlp():
        patched.append(_resolve_mlp_class().__name__)
    if _patch_attention():
        patched.append("MuseGlimmerTextAttention")
    if _patch_decoder_layer():
        patched.append("MuseGlimmerTextDecoderLayer")
    register_kernel_warmup(warm_muse_glimmer_kernels)
    register_kernel_warmup(warm_frozen_fp8_kernels)
    register_kernel_warmup(warm_lora_dropout_kernels)
    if patched and is_global_main_process():
        logger.info(f"Patched Muse Glimmer forwards onto fused CUDA kernels: {', '.join(patched)}")
