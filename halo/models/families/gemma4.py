"""Gemma 4 decoder-layer, attention, and router patches: fused Q/K/V RMSNorm + RoPE + head transpose, fused
post-attention residual + dual pre-FFN norms (with folded router pre-norm), fused dual post-FFN + merge + residual +
layer_scalar epilogue, and opt-in fused router top-k."""

from __future__ import annotations

import functools
import inspect
import logging
import weakref

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import (
    gemma4_fused_attn_enabled,
    gemma4_fused_router_enabled,
    gemma4_layer_opt_enabled,
    sliding_fa3_enabled,
)
from halo.hardware import is_hopper_gpu
from halo.kernels.gemma4_attn import (
    fused_gemma4_qkv_prep,
    fused_qk_norm_rope_transpose,
    warm_gemma4_attn_kernels,
)
from halo.kernels.gemma4_norms import (
    fused_ffn_dual_post_norm_res_scalar,
    fused_gemma4_rms_norm,
    fused_gemma4_router_renorm_scale,
    fused_gemma4_router_topk,
    fused_post_attn_res_dual_pre_ffn,
    fused_post_attn_res_dual_pre_ffn_router,
    warm_gemma4_norm_kernels,
)
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PATCHED_ATTR = "_halo_gemma4_layer_opt"
_ROUTER_ROOT_SCALE_CACHE_ATTR = "_halo_gemma4_root_scale_cache"
_DECODER_CLASS_NAME = "Gemma4TextDecoderLayer"
_ATTN_CLASS_NAME = "Gemma4TextAttention"
_ROUTER_CLASS_NAME = "Gemma4TextRouter"
_PRE_NORM_ATTRS = ("post_attention_layernorm", "pre_feedforward_layernorm", "pre_feedforward_layernorm_2")
_POST_NORM_ATTRS = ("post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "post_feedforward_layernorm")
_ALL_NORM_ATTRS = _PRE_NORM_ATTRS + _POST_NORM_ATTRS
_REQUIRED_SUBMODULE_ATTRS = ("input_layernorm", "self_attn", "router", "mlp", "experts")
_ROUTER_REQUIRED_ATTRS = ("norm", "proj", "scale", "per_expert_scale")
_DECODER_HANDLED_KWARGS = frozenset(
    {
        "hidden_states",
        "per_layer_input",
        "shared_kv_states",
        "position_embeddings",
        "attention_mask",
        "position_ids",
        "cache",
        "past_key_values",
        "output_attentions",
        "use_cache",
    }
)
_ATTN_HANDLED_KWARGS = frozenset(
    {
        "hidden_states",
        "position_embeddings",
        "attention_mask",
        "shared_kv_states",
        "cache",
        "past_key_values",
    }
)

_HF_DECODER_PARAMS = (
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
)
_HF_ATTN_PARAMS = (
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "shared_kv_states",
    "cache",
)

_attn_signature_cache: dict[type, tuple[frozenset[str], bool]] = {}


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
        or getattr(module, "_full_backward_hooks", None)
    )


def _norm_epsilon(module: nn.Module) -> float | None:
    eps = getattr(module, "eps", getattr(module, "variance_epsilon", None))
    return float(eps) if eps is not None else None


def _is_plain_tensor(
    tensor,
    *,
    device: torch.device | None = None,
    ndim: int | None = None,
) -> bool:
    if not isinstance(tensor, torch.Tensor) or type(tensor.data) is not torch.Tensor:
        return False
    if tensor.dtype not in _SUPPORTED_DTYPES:
        return False
    if device is not None and tensor.device != device:
        return False
    return ndim is None or tensor.ndim == ndim


def _is_fusable_norm(module: nn.Module | None, device: torch.device) -> bool:
    if module is None or not getattr(module, "with_scale", True) or _has_module_hooks(module):
        return False
    if _norm_epsilon(module) is None:
        return False
    return _is_plain_tensor(getattr(module, "weight", None), device=device, ndim=1)


def _can_fuse_decoder_layer(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    if (
        not gemma4_layer_opt_enabled()
        or not layer.training
        or not getattr(layer, "enable_moe_block", False)
        or getattr(layer, "hidden_size_per_layer_input", 0)
    ):
        return False
    if not _is_plain_tensor(hidden_states) or not hidden_states.is_contiguous():
        return False
    if any(getattr(layer, attr, None) is None for attr in _REQUIRED_SUBMODULE_ATTRS):
        return False
    device = hidden_states.device
    if not all(_is_fusable_norm(getattr(layer, attr, None), device) for attr in _ALL_NORM_ATTRS):
        return False
    if _norm_epsilon(layer.pre_feedforward_layernorm) != _norm_epsilon(layer.pre_feedforward_layernorm_2):
        return False
    eps_post = _norm_epsilon(layer.post_feedforward_layernorm_1)
    if (
        _norm_epsilon(layer.post_feedforward_layernorm_2) != eps_post
        or _norm_epsilon(layer.post_feedforward_layernorm) != eps_post
    ):
        return False
    layer_scalar = getattr(layer, "layer_scalar", None)
    return _is_plain_tensor(layer_scalar, device=device) and layer_scalar.numel() == 1


def _attn_signature_info(attn_cls: type) -> tuple[frozenset[str], bool]:
    info = _attn_signature_cache.get(attn_cls)
    if info is None:
        params = inspect.signature(attn_cls.forward).parameters
        names = frozenset(
            name
            for name, param in params.items()
            if name != "self" and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )
        has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
        info = (names, has_var_kw)
        _attn_signature_cache[attn_cls] = info
    return info


def _unpack_router_output(router_out) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(router_out, tuple) or len(router_out) not in (2, 3):
        raise TypeError(f"Gemma4TextRouter returned unsupported output type/arity: {type(router_out).__name__}")
    pair = router_out[-2:]
    first, second = pair
    if first.is_floating_point() and not second.is_floating_point():
        return first, second
    if second.is_floating_point() and not first.is_floating_point():
        return second, first
    raise TypeError(f"Gemma4TextRouter returned ambiguous (weights, index) dtypes: ({first.dtype}, {second.dtype})")


def _router_root_scale(router: nn.Module):
    root = getattr(router, "root_size", None)
    if root is not None:
        return root
    return getattr(router, "scalar_root_size", None)


def _cached_router_root_scale(router: nn.Module) -> float:
    root = _router_root_scale(router)
    if isinstance(root, torch.Tensor):
        cached = getattr(router, _ROUTER_ROOT_SCALE_CACHE_ATTR, None)
        if cached is not None and cached[0]() is root and cached[1] == root._version:
            return cached[2]
        val = float(root)
        setattr(router, _ROUTER_ROOT_SCALE_CACHE_ATTR, (weakref.ref(root), root._version, val))
        return val
    return float(root)


def _router_top_k(router: nn.Module) -> int | None:
    top_k = getattr(router, "top_k", None)
    if top_k is None:
        cfg = getattr(router, "config", None)
        if cfg is not None:
            top_k = getattr(cfg, "top_k_experts", None)
    if top_k is None:
        return None
    top_k_int = int(top_k)
    return top_k_int if top_k_int > 0 else None


def _can_fold_router_prenorm(layer: nn.Module, hidden_states: torch.Tensor, eps_pre: float) -> bool:
    router = getattr(layer, "router", None)
    if router is None or _has_module_hooks(router):
        return False
    router_norm = getattr(router, "norm", None)
    if (
        router_norm is None
        or _has_module_hooks(router_norm)
        or getattr(router_norm, "with_scale", True)
        or getattr(router_norm, "weight", None) is not None
        or _norm_epsilon(router_norm) != eps_pre
    ):
        return False
    proj = getattr(router, "proj", None)
    if proj is None:
        return False
    device = hidden_states.device
    proj_weight = getattr(proj, "weight", None)
    if (
        isinstance(proj_weight, torch.Tensor)
        and proj_weight.dtype != hidden_states.dtype
        and not torch.is_autocast_enabled(device.type)
    ):
        return False
    scale = getattr(router, "scale", None)
    if (
        not _is_plain_tensor(scale, device=device, ndim=1)
        or scale.shape != layer.pre_feedforward_layernorm.weight.shape
    ):
        return False
    root_scale = _router_root_scale(router)
    if root_scale is None or (
        isinstance(root_scale, torch.Tensor) and (root_scale.requires_grad or root_scale.numel() != 1)
    ):
        return False
    if _router_top_k(router) is None:
        return False
    return _is_plain_tensor(getattr(router, "per_expert_scale", None), device=device, ndim=1)


def _route_from_folded_input(router: nn.Module, router_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = router.proj(router_in.reshape(-1, router_in.shape[-1]))
    top_k = _router_top_k(router)
    assert top_k is not None
    if gemma4_fused_router_enabled():
        _, top_k_weights, top_k_index = fused_gemma4_router_topk(
            logits, router.per_expert_scale, top_k, out_dtype=torch.float32
        )
        return top_k_weights, top_k_index
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    top_k_probs, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = fused_gemma4_router_renorm_scale(
        top_k_probs, top_k_index, router.per_expert_scale, out_dtype=torch.float32
    )
    return top_k_weights, top_k_index


def _apply_input_layernorm(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    norm = layer.input_layernorm
    if _is_fusable_norm(norm, x.device):
        eps = _norm_epsilon(norm)
        assert eps is not None
        return fused_gemma4_rms_norm(x, norm.weight, eps)
    return norm(x)


def _call_self_attn(
    layer: nn.Module,
    normed: torch.Tensor,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    position_ids: torch.LongTensor | None,
    extra_kwargs: dict,
) -> torch.Tensor:
    accepted, has_var_kw = _attn_signature_info(type(layer.self_attn))
    candidates = {
        **extra_kwargs,
        "position_embeddings": position_embeddings,
        "attention_mask": attention_mask,
        "shared_kv_states": shared_kv_states,
        "position_ids": position_ids,
    }
    call_kwargs = candidates if has_var_kw else {k: v for k, v in candidates.items() if k in accepted}
    if "cache" in accepted:
        call_kwargs["cache"] = None
    out = layer.self_attn(hidden_states=normed, **call_kwargs)
    return out[0] if isinstance(out, tuple) else out


def _positional_param_names(func) -> tuple[str, ...]:
    params = inspect.signature(func).parameters
    return tuple(
        name
        for name, param in params.items()
        if name != "self" and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    )


def _decoder_layer_fused_impl(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    shared_kv_states,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    extra_kwargs: dict,
) -> torch.Tensor:
    eps_post_attn = _norm_epsilon(layer.post_attention_layernorm)
    eps_pre_ffn = _norm_epsilon(layer.pre_feedforward_layernorm)
    assert eps_post_attn is not None and eps_pre_ffn is not None
    can_fold_router = _can_fold_router_prenorm(layer, hidden_states, eps_pre_ffn)

    attn_out = _call_self_attn(
        layer,
        _apply_input_layernorm(layer, hidden_states),
        position_embeddings,
        attention_mask,
        shared_kv_states,
        position_ids,
        extra_kwargs,
    )
    if can_fold_router:
        residual_new, h1_in, h2_in, router_in = fused_post_attn_res_dual_pre_ffn_router(
            attn_out,
            hidden_states,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.pre_feedforward_layernorm_2.weight,
            layer.router.scale,
            _cached_router_root_scale(layer.router),
            eps_post_attn,
            eps_pre=eps_pre_ffn,
        )
        top_k_weights, top_k_index = _route_from_folded_input(layer.router, router_in)
    else:
        residual_new, h1_in, h2_in = fused_post_attn_res_dual_pre_ffn(
            attn_out,
            hidden_states,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.pre_feedforward_layernorm_2.weight,
            eps_post_attn,
            eps_pre=eps_pre_ffn,
        )
        res_flat = residual_new.reshape(-1, residual_new.shape[-1])
        top_k_weights, top_k_index = _unpack_router_output(layer.router(res_flat))

    h1 = layer.mlp(h1_in)
    h2 = layer.experts(h2_in.reshape(-1, h2_in.shape[-1]), top_k_index, top_k_weights).reshape(residual_new.shape)

    eps_post_ffn = _norm_epsilon(layer.post_feedforward_layernorm_1)
    assert eps_post_ffn is not None
    return fused_ffn_dual_post_norm_res_scalar(
        h1,
        h2,
        residual_new,
        layer.post_feedforward_layernorm_1.weight,
        layer.post_feedforward_layernorm_2.weight,
        layer.post_feedforward_layernorm.weight,
        layer.layer_scalar,
        eps_post_ffn,
    )


def _build_decoder_layer_forward(original):
    param_names = _positional_param_names(original)

    if param_names == _HF_DECODER_PARAMS:

        @functools.wraps(original)
        def _gemma4_decoder_layer_forward(
            self,
            hidden_states: torch.Tensor | None = None,
            per_layer_input: torch.Tensor | None = None,
            shared_kv_states=None,
            position_embeddings=None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache=None,
            *,
            past_key_values=None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **extra_kwargs,
        ):
            if (
                hidden_states is None
                or per_layer_input is not None
                or cache is not None
                or past_key_values is not None
                or output_attentions
                or use_cache
                or not _can_fuse_decoder_layer(self, hidden_states)
            ):
                if cache is not None:
                    extra_kwargs["cache"] = cache
                if past_key_values is not None:
                    extra_kwargs["past_key_values"] = past_key_values
                if output_attentions:
                    extra_kwargs["output_attentions"] = output_attentions
                if use_cache:
                    extra_kwargs["use_cache"] = use_cache
                return original(
                    self,
                    hidden_states,
                    per_layer_input,
                    shared_kv_states,
                    position_embeddings,
                    attention_mask,
                    position_ids,
                    **extra_kwargs,
                )
            return _decoder_layer_fused_impl(
                self,
                hidden_states,
                shared_kv_states,
                position_embeddings,
                attention_mask,
                position_ids,
                extra_kwargs,
            )

    else:

        @functools.wraps(original)
        def _gemma4_decoder_layer_forward(self, *args, **kwargs):
            bound = dict(zip(param_names, args, strict=False))
            bound.update(kwargs)
            hidden_states = bound.get("hidden_states")
            per_layer_input = bound.get("per_layer_input")
            shared_kv_states = bound.get("shared_kv_states")
            position_embeddings = bound.get("position_embeddings")
            attention_mask = bound.get("attention_mask")
            position_ids = bound.get("position_ids")
            past_kv = bound.get("cache")
            if past_kv is None:
                past_kv = bound.get("past_key_values")
            output_attentions = bool(bound.get("output_attentions", False))
            use_cache = bool(bound.get("use_cache", False))
            if (
                hidden_states is None
                or per_layer_input is not None
                or past_kv is not None
                or output_attentions
                or use_cache
                or not _can_fuse_decoder_layer(self, hidden_states)
            ):
                return original(self, *args, **kwargs)
            extra_kwargs = {k: v for k, v in bound.items() if k not in _DECODER_HANDLED_KWARGS}
            return _decoder_layer_fused_impl(
                self,
                hidden_states,
                shared_kv_states,
                position_embeddings,
                attention_mask,
                position_ids,
                extra_kwargs,
            )

    setattr(_gemma4_decoder_layer_forward, _PATCHED_ATTR, True)
    return _gemma4_decoder_layer_forward


def _can_fuse_attention(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings,
    shared_kv_states,
) -> bool:
    if not gemma4_fused_attn_enabled() or not attn.training:
        return False
    if not _is_plain_tensor(hidden_states, ndim=3) or hidden_states.device.type not in ("cuda", "cpu"):
        return False
    head_dim = getattr(attn, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0 or head_dim % 2 != 0:
        return False
    if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
        return False
    cos, sin = position_embeddings
    dev = hidden_states.device
    batch, seq_len, _ = hidden_states.shape
    if (
        not _is_plain_tensor(cos, device=dev, ndim=3)
        or not _is_plain_tensor(sin, device=dev, ndim=3)
        or cos.requires_grad
        or sin.requires_grad
        or cos.shape != sin.shape
        or cos.shape[0] not in (1, batch)
        or cos.shape[1] != seq_len
        or cos.shape[2] != head_dim
    ):
        return False
    if (
        getattr(attn, "q_proj", None) is None
        or getattr(attn, "o_proj", None) is None
        or getattr(attn, "config", None) is None
    ):
        return False
    q_norm = getattr(attn, "q_norm", None)
    if not _is_fusable_norm(q_norm, dev) or q_norm.weight.shape != (head_dim,):
        return False

    if getattr(attn, "is_kv_shared_layer", False):
        return shared_kv_states is not None
    has_kv_sharing = bool(getattr(attn.config, "num_kv_shared_layers", 0))
    if getattr(attn, "store_full_length_kv", False) and shared_kv_states is None and has_kv_sharing:
        return False
    if getattr(attn, "k_proj", None) is None:
        return False
    k_norm = getattr(attn, "k_norm", None)
    if not _is_fusable_norm(k_norm, dev) or k_norm.weight.shape != (head_dim,):
        return False
    v_norm = getattr(attn, "v_norm", None)
    if (
        v_norm is None
        or getattr(v_norm, "with_scale", True)
        or getattr(v_norm, "weight", None) is not None
        or _has_module_hooks(v_norm)
    ):
        return False
    eps_q = _norm_epsilon(q_norm)
    return eps_q is not None and _norm_epsilon(k_norm) == eps_q and _norm_epsilon(v_norm) == eps_q


def _attention_fused_impl(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    attn_kwargs: dict,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    cos, sin = position_embeddings
    eps_q = _norm_epsilon(attn.q_norm)
    assert eps_q is not None

    if getattr(attn, "is_kv_shared_layer", False):
        query_states = fused_qk_norm_rope_transpose(
            attn.q_proj(hidden_states).view(hidden_shape),
            attn.q_norm.weight,
            cos,
            sin,
            eps_q,
        )
        key_states, value_states = shared_kv_states[attn.layer_type]
    else:
        q = attn.q_proj(hidden_states).view(hidden_shape)
        k = attn.k_proj(hidden_states).view(hidden_shape)
        v = attn.v_proj(hidden_states).view(hidden_shape) if getattr(attn, "v_proj", None) is not None else None
        store_kv = bool(getattr(attn, "store_full_length_kv", False))
        use_bshd = (
            hidden_states.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and attention_mask is None
            and getattr(getattr(attn, "config", None), "_attn_implementation", None) == SDPA_FLEX_SLIDING
            and not attn_kwargs.get("return_shared_kv_states", False)
            and bool(getattr(attn, "is_sliding", False))
            and is_hopper_gpu()
            and sliding_fa3_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and (not store_kv or int(getattr(attn.config, "num_kv_shared_layers", 0) or 0) == 0)
        )
        out_layout = "bshd" if use_bshd else "bhsd"
        query_states, key_states, value_states = fused_gemma4_qkv_prep(
            q,
            k,
            v,
            attn.q_norm.weight,
            attn.k_norm.weight,
            cos,
            sin,
            eps_q,
            out_layout=out_layout,
        )

    if getattr(attn, "store_full_length_kv", False) and shared_kv_states is not None:
        shared_kv_states[attn.layer_type] = key_states, value_states

    attention_interface = modeling_gemma4.ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=attn.attention_dropout if attn.training else 0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        **attn_kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn.o_proj(attn_output)
    return attn_output, attn_weights


def _build_attention_forward(original):
    param_names = _positional_param_names(original)
    shared_kv_pos = param_names.index("shared_kv_states") if "shared_kv_states" in param_names else None

    if param_names == _HF_ATTN_PARAMS:

        @functools.wraps(original)
        def _gemma4_attention_forward(
            self,
            hidden_states: torch.Tensor | None = None,
            position_embeddings=None,
            attention_mask: torch.Tensor | None = None,
            shared_kv_states=None,
            cache=None,
            *,
            past_key_values=None,
            **attn_kwargs,
        ):
            if (
                hidden_states is None
                or cache is not None
                or past_key_values is not None
                or not _can_fuse_attention(self, hidden_states, position_embeddings, shared_kv_states)
            ):
                fallback_shared_kv = shared_kv_states
                if (
                    fallback_shared_kv is None
                    and getattr(self, "store_full_length_kv", False)
                    and not getattr(getattr(self, "config", None), "num_kv_shared_layers", 0)
                ):
                    fallback_shared_kv = {}
                if cache is not None:
                    attn_kwargs["cache"] = cache
                if past_key_values is not None:
                    attn_kwargs["past_key_values"] = past_key_values
                return original(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    fallback_shared_kv,
                    **attn_kwargs,
                )
            return _attention_fused_impl(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, attn_kwargs
            )

    else:

        @functools.wraps(original)
        def _gemma4_attention_forward(self, *args, **kwargs):
            bound = dict(zip(param_names, args, strict=False))
            bound.update(kwargs)
            hidden_states = bound.get("hidden_states")
            position_embeddings = bound.get("position_embeddings")
            attention_mask = bound.get("attention_mask")
            shared_kv_states = bound.get("shared_kv_states")
            past_kv = bound.get("cache")
            if past_kv is None:
                past_kv = bound.get("past_key_values")
            if (
                hidden_states is None
                or past_kv is not None
                or not _can_fuse_attention(self, hidden_states, position_embeddings, shared_kv_states)
            ):
                if (
                    shared_kv_states is None
                    and getattr(self, "store_full_length_kv", False)
                    and not getattr(getattr(self, "config", None), "num_kv_shared_layers", 0)
                ):
                    if shared_kv_pos is not None and len(args) > shared_kv_pos:
                        args_list = list(args)
                        args_list[shared_kv_pos] = {}
                        return original(self, *args_list, **kwargs)
                    if "shared_kv_states" in kwargs or shared_kv_pos is not None:
                        return original(self, *args, **{**kwargs, "shared_kv_states": {}})
                return original(self, *args, **kwargs)

            attn_kwargs = {k: v for k, v in bound.items() if k not in _ATTN_HANDLED_KWARGS}
            return _attention_fused_impl(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, attn_kwargs
            )

    setattr(_gemma4_attention_forward, _PATCHED_ATTR, True)
    return _gemma4_attention_forward


def _can_fuse_router(router: nn.Module, hidden_states: torch.Tensor) -> bool:
    if (
        not gemma4_fused_router_enabled()
        or not router.training
        or _has_module_hooks(router)
        or not _is_plain_tensor(hidden_states)
    ):
        return False
    if any(getattr(router, attr, None) is None for attr in _ROUTER_REQUIRED_ATTRS):
        return False
    if _router_root_scale(router) is None or _router_top_k(router) is None:
        return False
    return _is_plain_tensor(router.per_expert_scale, device=hidden_states.device, ndim=1)


def _build_router_forward(original):
    @functools.wraps(original)
    def _gemma4_router_forward(self, hidden_states: torch.Tensor):
        if not _can_fuse_router(self, hidden_states):
            return original(self, hidden_states)
        normed = self.norm(hidden_states)
        scaled = normed * self.scale * _router_root_scale(self)
        logits = self.proj(scaled)
        flat_logits = logits.reshape(-1, logits.shape[-1])
        top_k = _router_top_k(self)
        assert top_k is not None
        return fused_gemma4_router_topk(flat_logits, self.per_expert_scale, top_k, out_dtype=torch.float32)

    setattr(_gemma4_router_forward, _PATCHED_ATTR, True)
    return _gemma4_router_forward


def _infer_model_cuda_device_and_dtypes(
    model: nn.Module,
) -> tuple[torch.device | None, torch.dtype | None, torch.dtype | None, torch.dtype | None]:
    device = act_dtype = norm_dtype = scalar_dtype = None
    for name, param in model.named_parameters():
        if not param.is_cuda or param.dtype not in _SUPPORTED_DTYPES:
            continue
        if device is None:
            device, act_dtype = param.device, param.dtype
        if "norm" in name and norm_dtype is None:
            norm_dtype = param.dtype
        if "layer_scalar" in name and scalar_dtype is None:
            scalar_dtype = param.dtype
        if act_dtype is not None and norm_dtype is not None and scalar_dtype is not None:
            break
    if scalar_dtype is None:
        for name, buf in model.named_buffers():
            if "layer_scalar" in name and buf.is_cuda and buf.dtype in _SUPPORTED_DTYPES:
                scalar_dtype = buf.dtype
                break
    return device, act_dtype, norm_dtype or act_dtype, scalar_dtype or norm_dtype or act_dtype


def _collect_head_dims(tc) -> tuple[int, ...]:
    dims: list[int] = []
    per_layer = getattr(tc, "per_layer_config", None)
    if per_layer is not None:
        for layer_cfg in per_layer:
            d = getattr(layer_cfg, "head_dim", None)
            if isinstance(d, int) and d > 0 and d not in dims:
                dims.append(d)
    if not dims:
        for attr in ("head_dim", "global_head_dim"):
            try:
                d = getattr(tc, attr, None)
            except (AttributeError, KeyError, IndexError, TypeError):
                d = None
            if isinstance(d, int) and d > 0 and d not in dims:
                dims.append(d)
    return tuple(dims)


def warm_gemma4_kernels(
    model: nn.Module,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> None:
    """Pre-compile Gemma 4 Triton attention, norm, and router kernels for ``model``'s geometry and dtype at model load.
    Rank-local; no-op on non-Gemma-4 models or off CUDA."""
    cfg = getattr(model, "config", None)
    if cfg is None or not model_type_matches(cfg, "gemma4", "gemma4_text"):
        return
    inferred_dev, inferred_dtype, inferred_norm_dtype, inferred_scalar_dtype = _infer_model_cuda_device_and_dtypes(
        model
    )
    target_device = device if device is not None else inferred_dev
    target_dtype = dtype if dtype is not None else inferred_dtype
    if target_device is None or target_device.type != "cuda" or target_dtype is None:
        return
    tc = text_config(cfg)
    hidden_size = int(getattr(tc, "hidden_size", 0) or 0)
    num_experts = int(getattr(tc, "num_experts", 128) or 128)
    top_k = int(getattr(tc, "top_k_experts", getattr(tc, "num_experts_per_tok", 8)) or 8)
    if hidden_size <= 0:
        return
    norm_dtype = inferred_norm_dtype or target_dtype
    scalar_dtype = inferred_scalar_dtype or norm_dtype
    for n_dtype, s_dtype in dict.fromkeys(((norm_dtype, scalar_dtype), (target_dtype, target_dtype))):
        warm_gemma4_norm_kernels(
            hidden_size,
            target_dtype,
            target_device,
            num_experts=num_experts,
            top_k=top_k,
            norm_dtype=n_dtype,
            scalar_dtype=s_dtype,
            warm_router=gemma4_fused_router_enabled(),
            warm_router_pre=True,
        )
    if gemma4_fused_attn_enabled():
        head_dims = _collect_head_dims(tc)
        if head_dims:
            warm_standalone_qk = bool(getattr(tc, "num_kv_shared_layers", 0))
            warm_bshd = is_hopper_gpu() and sliding_fa3_enabled()
            for n_dtype in dict.fromkeys((norm_dtype, target_dtype)):
                warm_gemma4_attn_kernels(
                    head_dims,
                    target_dtype,
                    target_device,
                    norm_dtype=n_dtype,
                    rope_dtype=target_dtype,
                    warm_standalone_qk=warm_standalone_qk,
                    warm_bshd=warm_bshd,
                )


def apply_gemma4_patches(model: nn.Module | None = None) -> bool:
    """Idempotent. Patch ``Gemma4TextDecoderLayer``, ``Gemma4TextAttention``, and ``Gemma4TextRouter`` classes via
    :func:`patch_layer_forward` and register their load-time Triton warm-up. When ``model`` is ``None``,
    patches the upstream transformers Gemma 4 classes ahead of ``from_pretrained``."""
    decoder_layers: list[nn.Module] = []
    decoder_classes: list[type] = []
    attn_classes: list[type] = []
    router_classes: list[type] = []

    if model is None:
        for attr, bucket in (
            (_DECODER_CLASS_NAME, decoder_classes),
            (_ATTN_CLASS_NAME, attn_classes),
            (_ROUTER_CLASS_NAME, router_classes),
        ):
            cls = getattr(modeling_gemma4, attr, None)
            if cls is not None:
                bucket.append(cls)
        if not decoder_classes:
            return False
    else:
        cfg = getattr(model, "config", None)
        if cfg is None or not model_type_matches(cfg, "gemma4", "gemma4_text"):
            return False
        for module in model.modules():
            cls = type(module)
            if cls.__name__ == _DECODER_CLASS_NAME:
                decoder_layers.append(module)
                if cls not in decoder_classes:
                    decoder_classes.append(cls)
            elif cls.__name__ == _ATTN_CLASS_NAME and cls not in attn_classes:
                attn_classes.append(cls)
            elif cls.__name__ == _ROUTER_CLASS_NAME and cls not in router_classes:
                router_classes.append(cls)
        if not decoder_layers:
            return False

    newly_patched: list[str] = []
    for classes, builder in (
        (decoder_classes, _build_decoder_layer_forward),
        (attn_classes, _build_attention_forward),
        (router_classes, _build_router_forward),
    ):
        for cls in classes:
            if not cls.__dict__.get(_PATCHED_ATTR, False) and not getattr(cls.forward, _PATCHED_ATTR, False):
                patch_layer_forward(cls, builder(cls.forward))
                setattr(cls, _PATCHED_ATTR, True)
                newly_patched.append(cls.__name__)

    register_kernel_warmup(warm_gemma4_kernels)
    if newly_patched and is_global_main_process():
        logger.info(f"Patched Gemma 4 forwards onto fused kernels: {', '.join(newly_patched)}")
    return True
