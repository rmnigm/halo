"""Muse Glimmer decoder patches for fused norms, packed projections and gated BSHD attention."""

from __future__ import annotations

import functools
import inspect
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.integrations import flash_attention as flash_attention_integration
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import frozen_fp8_base_enabled, muse_glimmer_kernels_enabled
from halo.kernels import lora_dropout_linear as lora
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    capture_lora_b_handoff,
    fp8_weight_uses_nvfp4_bwd,
    is_fp8_only_input,
    warm_frozen_fp8_kernels,
)
from halo.kernels.frozen_nvfp4_linear import warm_frozen_nvfp4_kernels
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.muse_glimmer import (
    _MAX_FP8_GLU_BLOCK,
    can_fuse_qkvg_norm_rope_inplace,
    centered_rms_norm,
    centered_rms_norm_with_fp8,
    centered_rms_norm_with_rstd,
    chunked_lora_b_packed_silu_mul_fp8_fwd,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm_with_fp8,
    fused_post_norm_add_pre_norm_with_rstd,
    packed_silu_mul_fused,
    qk_norm_rope,
    qkvg_split_norm_rope_inplace,
    sigmoid_mul,
    sigmoid_mul_with_fp8,
    supports_fp8_only_row,
    supports_fp8_saved_gate_up,
    warm_muse_glimmer_kernels,
)
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    supports_glu_nvfp4_width,
    warm_muse_glimmer_glu_nvfp4_kernels,
)
from halo.models.families.muse_glimmer_graph import can_graph_decoder, clear_decoder_graph, graphed_decoder
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.packed_lora import (
    FrozenQuantizedPackedBase,
    can_consume_fp8_only_input,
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
_PENDING_ATTR = "_halo_pending_projection"
_MLP_CLASS_NAMES = ("MuseGlimmerTextMLP", "MuseGlimmerMLP")
_SANDWICH_NORM_ATTRS = ("post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
_SILU_GLU = GluCombine.silu()


def _can_accept_x_source(module: nn.Module) -> bool:
    patched = getattr(type(module).forward, _PATCHED_ATTR, False)
    return patched and "forward" not in vars(module) and not has_module_hooks(module)


def _eligible_input(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in lora.SUPPORTED_DTYPES and muse_glimmer_kernels_enabled()


def _resolve_fp8_consumer(owner: nn.Module, cache_attr: str, projs: tuple[nn.Module, ...], x: torch.Tensor):
    if not _eligible_input(x) or not frozen_fp8_base_enabled() or has_module_hooks(owner):
        return None
    info = resolve_packable_projections(owner, cache_attr, projs, x)
    return info if info and isinstance(info[0], FrozenQuantizedPackedBase) else None


def _use_fp8_only(info, probe, *, eligible: bool) -> bool:
    if not isinstance(info, tuple):
        return False
    enabled = eligible and can_consume_fp8_only_input(info[0], probe)
    # A cold forward builds the dispatch plan. Replay must still use the same LoRA input precision.
    if (scope := active_recompute_scope()) is not None:
        return scope.slot(info[0], "fp8_only").setdefault("enabled", enabled)
    return enabled


def _nvfp4_weight(cache: object) -> FrozenFP8Weight | None:
    if isinstance(cache, FrozenQuantizedPackedBase) and fp8_weight_uses_nvfp4_bwd(cache.weight):
        return cache.weight
    return None


def _resolve_glu_nvfp4_weight(owner: nn.Module, width: int) -> FrozenFP8Weight | None:
    if not muse_glimmer_kernels_enabled() or not supports_glu_nvfp4_width(width):
        return None
    return _nvfp4_weight(getattr(owner, _PACKED_MLP_ATTR, None))


def _is_weightless_norm(norm: torch.nn.Module) -> bool:
    return getattr(norm, "weight", None) is None or not getattr(norm, "with_scale", True)


def _can_fuse_attention(module: nn.Module, hidden_states: torch.Tensor, position_embeddings, cache) -> bool:
    norm = getattr(module, "qk_norm", None)
    if cache is not None or not _eligible_input(hidden_states) or norm is None:
        return False
    full_rope = position_embeddings is None or position_embeddings[0].shape[-1] == module.head_dim
    return full_rope and _is_weightless_norm(norm) and not has_module_hooks(norm)


def _norm_epsilon(module: torch.nn.Module) -> float:
    return float(module.variance_epsilon if hasattr(module, "variance_epsilon") else module.eps)


def _verify_forward_prefix(cls: type, expected: tuple[str, ...], label: str, *, exact: bool = False) -> None:
    params = tuple(inspect.signature(cls.forward).parameters)
    if (params if exact else params[: len(expected)]) != expected:
        raise RuntimeError(f"{cls.__qualname__}.forward takes {params}, but {label} expects {expected}.")


def _install_patch(cls: type, forward) -> bool:
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _resolve_mlp_class() -> type:
    for name in _MLP_CLASS_NAMES:
        if isinstance(cls := getattr(modeling_muse_glimmer, name, None), type):
            return cls
    raise AttributeError(f"modeling_muse_glimmer defines none of {_MLP_CLASS_NAMES}.")


def _is_silu_mlp(module: nn.Module) -> bool:
    act = getattr(module, "act_fn", None)
    cached = vars(module).get(_SILU_PROBE_ATTR)
    if cached is None or cached[0] is not act:
        vars(module)[_SILU_PROBE_ATTR] = cached = (act, is_silu_activation(act))
    return cached[1]


def _patch_norm(cls: type, *, centered: bool) -> bool:
    original = cls.forward
    _verify_forward_prefix(cls, ("self", "x" if centered else "hidden_states"), "RMSNorm", exact=True)

    @functools.wraps(original)
    def centered_forward(self, x):
        weight = getattr(self, "weight", None)
        if not _eligible_input(x) or (weight is not None and weight.dtype not in lora.SUPPORTED_DTYPES):
            return original(self, x)
        if weight is None:
            return F.rms_norm(x, (x.size(-1),), None, _norm_epsilon(self))
        return centered_rms_norm(x, weight, _norm_epsilon(self))

    @functools.wraps(original)
    def forward(self, hidden_states):
        if not _eligible_input(hidden_states):
            return original(self, hidden_states)
        eps, shape = _norm_epsilon(self), (hidden_states.size(-1),)
        weight = None if _is_weightless_norm(self) else self.weight
        if weight is not None and weight.dtype != hidden_states.dtype:
            return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
        return F.rms_norm(hidden_states, shape, weight, eps)

    return _install_patch(cls, centered_forward if centered else forward)


def _patch_mlp() -> bool:
    cls = _resolve_mlp_class()
    _verify_forward_prefix(cls, ("self", "x"), "MLP", exact=True)
    original = cls.forward

    @functools.wraps(original)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pending = vars(self).pop(_PENDING_ATTR, {})
        if not _eligible_input(x) or not _is_silu_mlp(self):
            if is_fp8_only_input(x, pending.get("prequant_fp8")):
                raise RuntimeError("FP8-only MLP input requires the packed gate/up projection.")
            return original(self, x)
        lora_b_box = []
        precomputed_glu = []
        down_info = None
        fp8_only_resolved = None
        gw = getattr(self.gate_proj, "out_features", 0)
        if (
            fused_glu_enabled()
            and torch.is_grad_enabled()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim >= 2
            and gw
            and gw == getattr(self.up_proj, "out_features", 0)
            and gw <= _MAX_FP8_GLU_BLOCK
            and x.numel() // x.shape[-1] >= 2048
        ):
            probe = x.new_empty((1,)).expand((*x.shape[:-1], gw))
            down_info = _resolve_fp8_consumer(self, _PACKED_DOWN_ATTR, (self.down_proj,), probe)
            fp8_only_resolved = _use_fp8_only(
                down_info, probe, eligible=down_info is not None and _can_accept_x_source(self)
            )
            del probe
        fwd_consumer = (
            (lambda *a: precomputed_glu.append(chunked_lora_b_packed_silu_mul_fp8_fwd(*a)))
            if fp8_only_resolved
            else None
        )
        with capture_lora_b_handoff(lora_b_box, fwd_consumer=fwd_consumer):
            gu = run_packed_projection(self, _PACKED_MLP_ATTR, (self.gate_proj, self.up_proj), x, **pending)
        del pending
        opts = {}
        if gu is None:
            hidden = _SILU_GLU(self.gate_proj(x), self.up_proj(x))
        elif not fused_glu_enabled():
            hidden = _SILU_GLU.packed(gu)
        else:
            width = gu.size(-1) // 2
            if fp8_only_resolved is None:
                probe = gu[..., :width]
                info = _resolve_fp8_consumer(self, _PACKED_DOWN_ATTR, (self.down_proj,), probe)
                save = info is not None and torch.is_grad_enabled() and supports_fp8_saved_gate_up(gu)
                fp8_only = _use_fp8_only(info, probe, eligible=save and _can_accept_x_source(self))
                del probe
            else:
                info = down_info
                save = info is not None and torch.is_grad_enabled() and supports_fp8_saved_gate_up(gu)
                fp8_only = bool(fp8_only_resolved and save)
            weight = _resolve_glu_nvfp4_weight(self, width)
            hidden, fp8, saved = packed_silu_mul_fused(
                gu,
                emit_fp8=info is not None,
                emit_bf16=not fp8_only,
                save_fp8_gu=save,
                nvfp4_weight=weight,
                lora_b_handoff=lora_b_box[0] if lora_b_box else None,
                precomputed_fp8=precomputed_glu[0] if precomputed_glu else None,
            )
            source = (lora.X_SRC_PACKED_SILU_MUL_FP8, *saved) if saved else (lora.X_SRC_PACKED_SILU_MUL, gu)
            opts = {"x_source": source, "prequant_fp8": fp8, "packed_info": info}
        del gu
        out = run_packed_projection(self, _PACKED_DOWN_ATTR, (self.down_proj,), hidden, **opts)
        return out if out is not None else self.down_proj(hidden)

    return _install_patch(cls, forward)


def _run_bshd_flash_attention(
    module: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask, call_kwargs: dict
):
    fa = flash_attention_integration
    aux = call_kwargs.get("s_aux")
    kw = {
        "query_length": q.size(1),
        "dropout": module.attention_dropout if module.training else 0.0,
        "softmax_scale": module.scaling,
        "sliding_window": None,
        "softcap": None,
        "use_top_left_mask": fa._use_top_left_mask,
        "target_dtype": fa.get_target_dtype(q, module),
        "attn_implementation": module.config._attn_implementation,
        "layer_idx": getattr(module, "layer_idx", None),
        **call_kwargs,
        "s_aux": aux.to(q.dtype) if aux is not None else None,
    }
    if kw.get("is_causal") is None:
        kw["is_causal"] = module.is_causal
    return fa._flash_attention_forward(q, k, v, mask, **kw)


def _project_qkvg(attn, x, position_embeddings, bshd, pending):
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    eps, scale, d = _norm_epsilon(attn.qk_norm), float(attn.qk_scale_factor), attn.head_dim
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    info = pending.pop("packed_info", None) or resolve_packable_projections(attn, _PACKED_ATTN_ATTR, projs, x)
    if info is None:
        q, k, v, gate = (proj(x) for proj in projs)
    else:
        base, dims, flags = info
        packed = forward_packed_projections(x, base, projs, dims, flags, **pending)
        aligned = bshd and dims[3] > 0 and all(width % d == 0 for width in dims[:3])
        if aligned and can_fuse_qkvg_norm_rope_inplace(packed, cos, sin, head_dim=d, qk_scale_factor=scale):
            opts = {"qkvg_dims": dims, "head_dim": d, "emit_grad_amax": _nvfp4_weight(base) is not None}
            return qkvg_split_norm_rope_inplace(packed, cos, sin, eps, scale, _owned=True, **opts)
        q, k, v, gate = packed.split(dims, dim=-1)
    shape = (*x.shape[:-1], -1, d)
    q, k = qk_norm_rope(q.view(shape), k.view(shape), cos, sin, eps, scale, head_first=not bshd)
    v = v.view(shape)
    return q, k, v if bshd else v.transpose(1, 2), gate


def _patch_attention() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextAttention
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
        self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, cache_position=None, **kw
    ):
        pending = vars(self).pop(_PENDING_ATTR, {})
        if cache_position is not None:
            kw["cache_position"] = cache_position
        if not _can_fuse_attention(self, hidden_states, position_embeddings, cache):
            if is_fp8_only_input(hidden_states, pending.get("prequant_fp8")):
                raise RuntimeError("FP8-only attention input requires the packed QKVG projection.")
            if cache is not None:
                kw[cache_name] = cache
            return original(self, hidden_states, position_embeddings, attention_mask, **kw)
        shape = hidden_states.shape[:-1]
        attn = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        kw.setdefault("sliding_window", getattr(self, "sliding_window", None))
        flash = attn is flash_attention_integration.flash_attention_forward
        bshd = flash and len(shape) == 2 and not kw.get("output_attentions") and 0 not in (*shape, self.head_dim)
        q, k, v, gate = _project_qkvg(self, hidden_states, position_embeddings, bshd, pending)
        del pending
        if bshd:
            output, weights = _run_bshd_flash_attention(self, q, k, v, attention_mask, kw), None
        else:
            drop = self.attention_dropout if self.training else 0.0
            output, weights = attn(self, q, k, v, attention_mask, dropout=drop, scaling=self.scaling, **kw)
        raw = output.reshape(*shape, -1)
        info = _resolve_fp8_consumer(self, _PACKED_OUT_ATTR, (self.o_proj,), raw)
        if info is not None:
            eligible = (
                _can_accept_x_source(self)
                and supports_fp8_only_row(raw, gate)
                and lora.try_view_2d_row_major(raw) is not None
                and lora.try_view_2d_row_major(gate) is not None
            )
            gated, values, scales = sigmoid_mul_with_fp8(
                raw, gate, emit_bf16=not _use_fp8_only(info, raw, eligible=eligible)
            )
            fp8 = values, scales
        else:
            gated, fp8 = sigmoid_mul(raw, gate), None
        opts = {"x_source": (lora.X_SRC_SIGMOID_MUL, raw, gate), "prequant_fp8": fp8, "packed_info": info}
        out = run_packed_projection(self, _PACKED_OUT_ATTR, (self.o_proj,), gated, **opts)
        return (out if out is not None else self.o_proj(gated)), weights

    return _install_patch(cls, forward)


def _can_fuse_sandwich_norm(norm: torch.nn.Module | None, device: torch.device) -> bool:
    if not isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) or has_module_hooks(norm):
        return False
    w = getattr(norm, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and lora.is_plain_tensor(w)
        and w.device == device
        and w.dtype in lora.SUPPORTED_DTYPES
    )


def _call_with_x_source(module, info, payload, *args, **kwargs):
    if not payload:
        return module(*args, **kwargs)
    # Norms append optional FP8 values and scales, then the reconstruction source. Consume once, including on replay.
    fp8 = (payload[0], payload[1]) if info is not None else None
    vars(module)[_PENDING_ATTR] = {"x_source": payload[-1], "prequant_fp8": fp8, "packed_info": info}
    try:
        return module(*args, **kwargs)
    finally:
        vars(module).pop(_PENDING_ATTR, None)


def _attention_input_and_forward(layer, residual, kwargs, *, return_skip: bool = False):
    attn, norm = layer.self_attn, layer.input_layernorm
    if not _can_fuse_sandwich_norm(norm, residual.device) or has_module_hooks(attn):
        out = attn(hidden_states=norm(residual), **kwargs)[0]
        return (out, residual) if return_skip else out
    accept = _can_accept_x_source(attn)
    info = None
    cache = kwargs.get("cache", kwargs.get("past_key_values", kwargs.get("cache_params")))
    if accept and _can_fuse_attention(attn, residual, kwargs.get("position_embeddings"), cache):
        projs = tuple(getattr(attn, name, None) for name in ("q_proj", "k_proj", "v_proj", "gate_proj"))
        if all(proj is not None for proj in projs):
            info = _resolve_fp8_consumer(attn, _PACKED_ATTN_ATTR, projs, residual)
    fuse_skip = (
        return_skip
        and torch.is_grad_enabled()
        and residual.requires_grad
        and not norm.weight.requires_grad
        and residual.dtype == torch.bfloat16
    )
    args = residual, norm.weight, _norm_epsilon(norm)
    if info is not None:
        eligible = (
            supports_fp8_only_row(residual, norm.weight)
            and norm.weight.is_contiguous()
            and lora.try_view_2d_row_major(residual) is not None
        )
        out = centered_rms_norm_with_fp8(
            *args,
            return_x_source=True,
            emit_bf16=not _use_fp8_only(info, residual, eligible=eligible),
            return_skip=fuse_skip,
        )
    else:
        out = centered_rms_norm_with_rstd(*args, return_x_source=accept, return_skip=fuse_skip)
    if fuse_skip:
        x, residual, _, *payload = out
    else:
        x, _, *payload = out
    attn_out = _call_with_x_source(attn, info, payload, hidden_states=x, **kwargs)[0]
    return (attn_out, residual) if return_skip else attn_out


def _mlp_input_and_forward(layer, residual, attn_out, post, pre):
    mlp = layer.mlp
    accept = _can_accept_x_source(mlp)
    info = None
    if accept and _eligible_input(residual) and _is_silu_mlp(mlp):
        info = _resolve_fp8_consumer(mlp, _PACKED_MLP_ATTR, (mlp.gate_proj, mlp.up_proj), residual)
    weight = _nvfp4_weight(getattr(layer.self_attn, _PACKED_OUT_ATTR, None))
    args = attn_out, residual, post.weight, _norm_epsilon(post), pre.weight, _norm_epsilon(pre)
    normalize = fused_post_norm_add_pre_norm_with_fp8 if info else fused_post_norm_add_pre_norm_with_rstd
    eligible = info is not None and supports_fp8_only_row(residual, attn_out) and pre.weight.is_contiguous()
    mid, x, _, *payload = normalize(
        *args,
        emit_grad_amax=weight is not None,
        nvfp4_weight=weight,
        return_x_source=accept,
        emit_bf16=not _use_fp8_only(info, residual, eligible=eligible),
    )
    return mid, _call_with_x_source(mlp, info, payload, x)


def run_sandwich_decoder_block(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    attn_kwargs: dict,
    post_attn_norm_attr: str = _SANDWICH_NORM_ATTRS[0],
    pre_mlp_norm_attr: str = _SANDWICH_NORM_ATTRS[1],
    post_mlp_norm_attr: str = _SANDWICH_NORM_ATTRS[2],
) -> torch.Tensor:
    attn_out, residual = _attention_input_and_forward(layer, hidden_states, attn_kwargs, return_skip=True)
    mid, mlp_out = _mlp_input_and_forward(
        layer, residual, attn_out, getattr(layer, post_attn_norm_attr), getattr(layer, pre_mlp_norm_attr)
    )
    del attn_out, residual
    post = getattr(layer, post_mlp_norm_attr)
    weight = _nvfp4_weight(getattr(layer.mlp, _PACKED_DOWN_ATTR, None))
    return fused_post_norm_add(
        mlp_out, mid, post.weight, _norm_epsilon(post), emit_grad_amax=weight is not None, nvfp4_weight=weight
    )


def _scope_decoder_checkpoints() -> None:
    cls = modeling_muse_glimmer.MuseGlimmerPreTrainedModel
    original = cls._set_gradient_checkpointing
    if getattr(original, _PATCHED_ATTR, False):
        return

    @functools.wraps(original)
    def set_checkpointing(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        for layer in self.modules():
            if isinstance(layer, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) and layer.gradient_checkpointing:
                layer._gradient_checkpointing_func = scoped_checkpoint_func(layer._gradient_checkpointing_func)
        return result

    setattr(set_checkpointing, _PATCHED_ATTR, True)
    cls._set_gradient_checkpointing = set_checkpointing


def _patch_decoder_layer() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    original = cls.forward
    _verify_forward_prefix(
        cls, ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids"), "decoder layer"
    )
    cache_name = resolve_cache_name(original)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kw
    ):
        if cache is not None:
            kw[cache_name] = cache
        plain = _eligible_input(hidden_states) and lora.is_plain_tensor(hidden_states)
        norms = (getattr(self, name, None) for name in _SANDWICH_NORM_ATTRS)
        eligible = plain and cache is None and not kw.get("output_attentions")
        if not eligible or not all(_can_fuse_sandwich_norm(n, hidden_states.device) for n in norms):
            return original(self, hidden_states, position_embeddings, attention_mask, position_ids, **kw)
        kw.update(position_embeddings=position_embeddings, attention_mask=attention_mask, position_ids=position_ids)
        kw[cache_name] = None
        return run_sandwich_decoder_block(self, hidden_states, attn_kwargs=kw)

    return _install_patch(cls, forward)


_VARLEN_KEYS = frozenset(("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"))
_GRAPH_OPT_KEYS = frozenset(("output_attentions", "output_hidden_states", "return_dict"))


def _is_dense_unpadded_batch(
    h: torch.Tensor, attention_mask: torch.Tensor | None, position_ids: torch.Tensor | None, kw: dict
) -> tuple[bool, dict]:
    extra = kw.keys() - _GRAPH_OPT_KEYS
    if extra and extra != _VARLEN_KEYS:
        return False, kw
    bsz, seq = h.size(0), h.size(1)
    checks: list[torch.Tensor] = []
    if extra:
        cu_q, cu_k = kw["cu_seq_lens_q"], kw["cu_seq_lens_k"]
        if (
            kw["max_length_q"] != seq
            or kw["max_length_k"] != seq
            or not isinstance(cu_q, torch.Tensor)
            or not isinstance(cu_k, torch.Tensor)
            or cu_q.device != h.device
            or cu_k.device != h.device
            or cu_q.shape != (bsz + 1,)
            or cu_k.shape != (bsz + 1,)
        ):
            return False, kw
        expected_cu = torch.arange(0, (bsz + 1) * seq, seq, device=h.device, dtype=cu_q.dtype)
        checks.append(cu_q.eq(expected_cu).all())
        checks.append(cu_k.eq(expected_cu.to(cu_k.dtype)).all())
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.device != h.device
            or attention_mask.shape != (bsz, seq)
        ):
            return False, kw
        checks.append(attention_mask.eq(1).all())
    if position_ids is not None:
        if (
            not isinstance(position_ids, torch.Tensor)
            or position_ids.device != h.device
            or position_ids.ndim not in (1, 2)
            or position_ids.shape[-1] != seq
            or (position_ids.ndim == 2 and position_ids.size(0) not in (1, bsz))
        ):
            return False, kw
        positions = torch.arange(seq, device=h.device, dtype=position_ids.dtype)
        checks.append(position_ids.eq(positions).all())
    if checks and not functools.reduce(torch.logical_and, checks).item():
        return False, kw
    graph_kw = {k: v for k, v in kw.items() if k in _GRAPH_OPT_KEYS} if extra else kw
    return True, graph_kw


def _patch_text_model() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextModel
    original = cls.forward
    _verify_forward_prefix(
        cls,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache"),
        "text model",
    )

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kw,
    ):
        if (
            inputs_embeds is not None
            and input_ids is None
            and cache is None
            and not (self.config.use_cache if use_cache is None else use_cache)
            and self.config._attn_implementation == "flash_attention_2"
            and muse_glimmer_kernels_enabled()
            and not torch.compiler.is_compiling()
            and can_graph_decoder(self, inputs_embeds, kw)
        ):
            dense, graph_kw = _is_dense_unpadded_batch(inputs_embeds, attention_mask, position_ids, kw)
            if dense:
                hidden = graphed_decoder(self, inputs_embeds, graph_kw, dense=True)
                if hidden is not None:
                    return BaseModelOutputWithPast(last_hidden_state=hidden)
                return original(
                    self,
                    input_ids=None,
                    attention_mask=None,
                    position_ids=None,
                    cache=None,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **graph_kw,
                )
        clear_decoder_graph(self)
        return original(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kw,
        )

    return _install_patch(cls, forward)


def _warm_muse_glimmer_family_kernels(model: nn.Module) -> None:
    cfg = getattr(model, "config", None)
    if model_type_matches(cfg, "muse_glimmer"):
        warm_muse_glimmer_kernels(model, text_cfg=text_config(cfg))
        warm_muse_glimmer_glu_nvfp4_kernels(model)
        warm_frozen_fp8_kernels(model)
        warm_frozen_nvfp4_kernels(model)
        lora.warm_lora_dropout_kernels(model)


def apply_muse_glimmer_patches() -> None:
    centered, plain = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, modeling_muse_glimmer.MuseGlimmerRMSNorm
    patched = [cls.__name__ for cls in (centered, plain) if _patch_norm(cls, centered=cls is centered)]
    patches = (
        ("MLP", _patch_mlp),
        ("attention", _patch_attention),
        ("decoder", _patch_decoder_layer),
        ("text model", _patch_text_model),
    )
    patched.extend(name for name, patch in patches if patch())
    _scope_decoder_checkpoints()
    register_kernel_warmup(_warm_muse_glimmer_family_kernels)
    if patched and is_global_main_process():
        logger.info(f"Patched Muse Glimmer forwards onto fused CUDA kernels: {', '.join(patched)}")
