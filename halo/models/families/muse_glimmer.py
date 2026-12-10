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
    return (
        not has_module_hooks(module)
        and "forward" not in module.__dict__
        and getattr(type(module).forward, _PATCHED_ATTR, False)
    )


def _resolve_fp8_consumer(owner: nn.Module, cache_attr: str, projs: tuple[nn.Module, ...], x: torch.Tensor):
    if not x.is_cuda or not muse_glimmer_kernels_enabled() or not frozen_fp8_base_enabled() or has_module_hooks(owner):
        return None
    info = resolve_packable_projections(owner, cache_attr, projs, x)
    return (
        info
        if info is not None
        and isinstance(info[0], FrozenQuantizedPackedBase)
        and isinstance(info[0].weight, FrozenFP8Weight)
        else None
    )


def _uses_nvfp4_bwd(cache: object) -> bool:
    return (
        isinstance(cache, FrozenQuantizedPackedBase)
        and isinstance(cache.weight, FrozenFP8Weight)
        and fp8_weight_uses_nvfp4_bwd(cache.weight)
    )


def _resolve_glu_nvfp4_weight(owner: nn.Module, width: int) -> FrozenFP8Weight | None:
    if not muse_glimmer_kernels_enabled() or width <= 0 or width % GLU_NVFP4_BN != 0:
        return None
    cache = getattr(owner, _PACKED_MLP_ATTR, None)
    return cache.weight if _uses_nvfp4_bwd(cache) else None


def _is_weightless_norm(norm: torch.nn.Module) -> bool:
    return getattr(norm, "weight", None) is None or not getattr(norm, "with_scale", True)


def _can_fuse_attention(module: nn.Module, hidden_states: torch.Tensor, position_embeddings, cache) -> bool:
    return (
        muse_glimmer_kernels_enabled()
        and hidden_states.is_cuda
        and hidden_states.dtype in SUPPORTED_DTYPES
        and cache is None
        and _is_weightless_norm(module.qk_norm)
        and not has_module_hooks(module.qk_norm)
        and (position_embeddings is None or position_embeddings[0].shape[-1] == module.head_dim)
    )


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
        gate_up_x_source = self.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
        gate_up_fp8 = self.__dict__.pop(_PENDING_FP8_ATTR, None)
        gate_up_info = self.__dict__.pop(_PENDING_PACKED_INFO_ATTR, None)
        if muse_glimmer_kernels_enabled() and x.is_cuda and x.dtype in SUPPORTED_DTYPES and _is_silu_mlp(self):
            gate_up = run_packed_projection(
                self,
                _PACKED_MLP_ATTR,
                (self.gate_proj, self.up_proj),
                x,
                x_source=gate_up_x_source,
                prequant_fp8=gate_up_fp8,
                packed_info=gate_up_info,
            )
            down_fp8 = down_x_source = down_info = None
            if gate_up is not None and fused_glu_enabled():
                width = gate_up.shape[-1] // 2
                down_info = _resolve_fp8_consumer(self, _PACKED_DOWN_ATTR, (self.down_proj,), gate_up[..., :width])
                emit_fp8 = down_info is not None
                save_fp8_gu = emit_fp8 and supports_fp8_saved_gate_up(gate_up)
                mlp_hidden, down_fp8, gu_saved = packed_silu_mul_fused(
                    gate_up,
                    emit_fp8=emit_fp8,
                    save_fp8_gu=save_fp8_gu,
                    nvfp4_weight=_resolve_glu_nvfp4_weight(self, width),
                )
                down_x_source = (
                    (X_SRC_PACKED_SILU_MUL_FP8, *gu_saved)
                    if gu_saved is not None
                    else (X_SRC_PACKED_SILU_MUL, gate_up)
                )
                if gu_saved is not None:
                    del gate_up
            elif gate_up is not None:
                mlp_hidden = _SILU_GLU.packed(gate_up)
            else:
                mlp_hidden = _SILU_GLU(self.gate_proj(x), self.up_proj(x))
            down_out = run_packed_projection(
                self,
                _PACKED_DOWN_ATTR,
                (self.down_proj,),
                mlp_hidden,
                x_source=down_x_source,
                prequant_fp8=down_fp8,
                packed_info=down_info,
            )
            return down_out if down_out is not None else self.down_proj(mlp_hidden)
        return original(self, x)

    return _install_patch(cls, forward)


def _run_bshd_flash_attention(
    module: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    call_kwargs: dict,
) -> torch.Tensor:
    """Invoke transformers' flash-attention backend directly on ``[B, S, H, D]`` tensors."""
    kwargs = dict(call_kwargs)
    is_causal = kwargs.pop("is_causal", None)
    s_aux = kwargs.pop("s_aux", None)
    return flash_attention_integration._flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length=query_states.shape[1],
        is_causal=module.is_causal if is_causal is None else is_causal,
        dropout=0.0 if not module.training else module.attention_dropout,
        softmax_scale=module.scaling,
        sliding_window=kwargs.pop("sliding_window", None),
        softcap=kwargs.pop("softcap", None),
        use_top_left_mask=flash_attention_integration._use_top_left_mask,
        target_dtype=flash_attention_integration.get_target_dtype(query_states, module),
        attn_implementation=module.config._attn_implementation,
        layer_idx=getattr(module, "layer_idx", None),
        s_aux=s_aux.to(query_states.dtype) if s_aux is not None else None,
        **kwargs,
    )


def _patch_attention() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    original = cls.forward
    _verify_forward_prefix(cls, ("self", "hidden_states", "position_embeddings", "attention_mask"), "attention")
    for mod, attrs in (
        (modeling_muse_glimmer, ("ALL_ATTENTION_FUNCTIONS", "eager_attention_forward")),
        (
            flash_attention_integration,
            ("flash_attention_forward", "_flash_attention_forward", "get_target_dtype", "_use_top_left_mask"),
        ),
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
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        qkvg_x_source = self.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
        qkvg_fp8 = self.__dict__.pop(_PENDING_FP8_ATTR, None)
        qkvg_info = self.__dict__.pop(_PENDING_PACKED_INFO_ATTR, None)
        if not _can_fuse_attention(self, hidden_states, position_embeddings, cache):
            fb = dict(kwargs)
            if cache is not None:
                fb[cache_name] = cache
            if cache_position is not None:
                fb["cache_position"] = cache_position
            return original(self, hidden_states, position_embeddings, attention_mask, **fb)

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

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        eps, qk_scale = _norm_epsilon(self.qk_norm), float(self.qk_scale_factor)
        projs = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        packed_info = (
            qkvg_info
            if qkvg_info is not None
            else resolve_packable_projections(self, _PACKED_ATTN_ATTR, projs, hidden_states)
        )
        if packed_info is not None:
            qkvg = forward_packed_projections(
                hidden_states, *packed_info[:1], projs, *packed_info[1:], x_source=qkvg_x_source, prequant_fp8=qkvg_fp8
            )
            q_dim, k_dim, v_dim, g_dim = packed_info[1]
            if (
                use_bshd_flash
                and q_dim % self.head_dim == 0
                and k_dim % self.head_dim == 0
                and v_dim % self.head_dim == 0
                and g_dim > 0
                and can_fuse_qkvg_norm_rope_inplace(
                    qkvg, cos, sin, head_dim=self.head_dim, qk_scale_factor=qk_scale
                )
            ):
                query_states, key_states, value_states, gate = qkvg_split_norm_rope_inplace(
                    qkvg,
                    cos,
                    sin,
                    eps,
                    qk_scale,
                    qkvg_dims=packed_info[1],
                    head_dim=self.head_dim,
                    emit_grad_amax=_uses_nvfp4_bwd(packed_info[0]),
                )
            else:
                q_flat, k_flat, v_flat, gate = qkvg.split(packed_info[1], dim=-1)
                query_states, key_states = qk_norm_rope(
                    q_flat.view(hidden_shape),
                    k_flat.view(hidden_shape),
                    cos,
                    sin,
                    eps,
                    qk_scale,
                    head_first=not use_bshd_flash,
                )
                value_raw = v_flat.view(hidden_shape)
                value_states = value_raw if use_bshd_flash else value_raw.transpose(1, 2)
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape)
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            value_raw = self.v_proj(hidden_states).view(hidden_shape)
            gate = self.gate_proj(hidden_states)
            value_states = value_raw if use_bshd_flash else value_raw.transpose(1, 2)
            query_states, key_states = qk_norm_rope(
                query_states, key_states, cos, sin, eps, qk_scale, head_first=not use_bshd_flash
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
        out_info = _resolve_fp8_consumer(self, _PACKED_OUT_ATTR, (self.o_proj,), attn_raw)
        out_fp8 = None
        if out_info is not None:
            attn_gated, x_fp8, scale_x = sigmoid_mul_with_fp8(attn_raw, gate)
            out_fp8 = (x_fp8, scale_x)
        else:
            attn_gated = sigmoid_mul(attn_raw, gate)
        out_proj = run_packed_projection(
            self,
            _PACKED_OUT_ATTR,
            (self.o_proj,),
            attn_gated,
            x_source=(X_SRC_SIGMOID_MUL, attn_raw, gate),
            prequant_fp8=out_fp8,
            packed_info=out_info,
        )
        return (out_proj if out_proj is not None else self.o_proj(attn_gated)), attn_weights

    return _install_patch(cls, forward)


def _can_fuse_sandwich_norm(norm: torch.nn.Module | None, device: torch.device) -> bool:
    if not isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) or has_module_hooks(norm):
        return False
    w = getattr(norm, "weight", None)
    return isinstance(w, torch.Tensor) and is_plain_tensor(w) and w.device == device and w.dtype in SUPPORTED_DTYPES


def _call_with_x_source(
    module: nn.Module, x_source: tuple | None, *args, prequant_fp8=None, packed_info=None, **kwargs
):
    if x_source is None and prequant_fp8 is None and packed_info is None:
        return module(*args, **kwargs)
    module.__dict__[_PENDING_X_SOURCE_ATTR] = x_source
    module.__dict__[_PENDING_FP8_ATTR] = prequant_fp8
    module.__dict__[_PENDING_PACKED_INFO_ATTR] = packed_info
    try:
        return module(*args, **kwargs)
    finally:
        module.__dict__.pop(_PENDING_X_SOURCE_ATTR, None)
        module.__dict__.pop(_PENDING_FP8_ATTR, None)
        module.__dict__.pop(_PENDING_PACKED_INFO_ATTR, None)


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
    residual, input_norm, qkvg_x_source = hidden_states, layer.input_layernorm, None
    qkvg_fp8 = fp8_info = None
    if _can_fuse_sandwich_norm(input_norm, residual.device) and not has_module_hooks(layer.self_attn):
        attn = layer.self_attn
        accept_attn_src = _can_accept_x_source(attn)
        fp8_info = (
            _resolve_fp8_consumer(
                attn, _PACKED_ATTN_ATTR, (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj), residual
            )
            if accept_attn_src and _can_fuse_attention(attn, residual, attn_kwargs.get("position_embeddings"), None)
            else None
        )
        if fp8_info is not None:
            hidden_states, _, x_fp8, scale_x, qkvg_x_source = centered_rms_norm_with_fp8(
                residual, input_norm.weight, _norm_epsilon(input_norm), return_x_source=accept_attn_src
            )
            qkvg_fp8 = (x_fp8, scale_x)
        elif accept_attn_src:
            hidden_states, _, qkvg_x_source = centered_rms_norm_with_rstd(
                residual, input_norm.weight, _norm_epsilon(input_norm), return_x_source=True
            )
        else:
            hidden_states, _ = centered_rms_norm_with_rstd(residual, input_norm.weight, _norm_epsilon(input_norm))
    else:
        hidden_states = input_norm(hidden_states)

    attn_out, _ = _call_with_x_source(
        layer.self_attn,
        qkvg_x_source,
        hidden_states=hidden_states,
        prequant_fp8=qkvg_fp8,
        packed_info=fp8_info,
        **attn_kwargs,
    )
    o_cache = getattr(layer.self_attn, _PACKED_OUT_ATTR, None)
    o_nvfp4_w = o_cache.weight if _uses_nvfp4_bwd(o_cache) else None
    post_attn = getattr(layer, post_attn_norm_attr)
    pre_mlp = getattr(layer, pre_mlp_norm_attr)
    post_mlp = getattr(layer, post_mlp_norm_attr)
    mlp = layer.mlp
    accept_mlp_src = _can_accept_x_source(mlp)
    mlp_fp8_info = (
        _resolve_fp8_consumer(mlp, _PACKED_MLP_ATTR, (mlp.gate_proj, mlp.up_proj), residual)
        if accept_mlp_src and residual.is_cuda and muse_glimmer_kernels_enabled() and _is_silu_mlp(mlp)
        else None
    )
    mlp_fp8 = mlp_src = None
    norm_args = (
        attn_out,
        residual,
        post_attn.weight,
        _norm_epsilon(post_attn),
        pre_mlp.weight,
        _norm_epsilon(pre_mlp),
    )
    norm_kw = {"emit_grad_amax": o_nvfp4_w is not None, "nvfp4_weight": o_nvfp4_w}
    if mlp_fp8_info is not None:
        h_mid, mlp_in, _, x_fp8, scale_x, mlp_src = fused_post_norm_add_pre_norm_with_fp8(
            *norm_args, return_x_source=accept_mlp_src, **norm_kw
        )
        mlp_fp8 = (x_fp8, scale_x)
    elif accept_mlp_src:
        h_mid, mlp_in, _, mlp_src = fused_post_norm_add_pre_norm_with_rstd(
            *norm_args, return_x_source=True, **norm_kw
        )
    else:
        h_mid, mlp_in, _ = fused_post_norm_add_pre_norm_with_rstd(*norm_args, **norm_kw)
    mlp_out = _call_with_x_source(layer.mlp, mlp_src, mlp_in, prequant_fp8=mlp_fp8, packed_info=mlp_fp8_info)
    down_cache = getattr(mlp, _PACKED_DOWN_ATTR, None)
    down_nvfp4_w = down_cache.weight if _uses_nvfp4_bwd(down_cache) else None
    return fused_post_norm_add(
        mlp_out,
        h_mid,
        post_mlp.weight,
        _norm_epsilon(post_mlp),
        emit_grad_amax=down_nvfp4_w is not None,
        nvfp4_weight=down_nvfp4_w,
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
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        can_fuse = (
            muse_glimmer_kernels_enabled()
            and hidden_states.is_cuda
            and is_plain_tensor(hidden_states)
            and hidden_states.dtype in SUPPORTED_DTYPES
            and cache is None
            and not kwargs.get("output_attentions", False)
            and all(
                _can_fuse_sandwich_norm(getattr(self, a, None), hidden_states.device) for a in _SANDWICH_NORM_ATTRS
            )
        )
        if not can_fuse:
            fb = {**kwargs, cache_name: cache} if cache is not None else kwargs
            return original(self, hidden_states, position_embeddings, attention_mask, position_ids, **fb)

        return run_sandwich_decoder_block(
            self,
            hidden_states,
            post_attn_norm_attr="post_attention_layernorm",
            pre_mlp_norm_attr="pre_feedforward_layernorm",
            post_mlp_norm_attr="post_feedforward_layernorm",
            attn_kwargs={
                "position_embeddings": position_embeddings,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                cache_name: None,
                **kwargs,
            },
        )

    return _install_patch(cls, forward)


def _warm_muse_glimmer_family_kernels(model: nn.Module) -> None:
    cfg = getattr(model, "config", None)
    if model_type_matches(cfg, "muse_glimmer"):
        warm_muse_glimmer_kernels(model, text_cfg=text_config(cfg))


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Patch Muse Glimmer's norms, MLP, text attention and sandwich decoder layer onto Halo's fused CUDA
    kernels and register their load-time warm-up."""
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
