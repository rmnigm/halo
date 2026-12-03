"""Muse Glimmer's fused CUDA forwards for its 52 decoder layers: centered and unweighted RMSNorms, sandwich decoder
residual norms, zero-copy packed frozen-base MLP/attention projections with exact PEFT LoRA deltas, SiLU GLU, fused
QK-norm/RoPE (BSHD direct for FlashAttention) and sigmoid output gating. Trainable/hooked/distributed linears and CPU,
fp64, KV-cache, hooked norms or disabled env flags fall back cleanly."""

from __future__ import annotations

import functools
import inspect
import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from transformers.integrations import flash_attention as flash_attention_integration
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import (
    muse_glimmer_fused_attn_enabled,
    muse_glimmer_fused_mlp_enabled,
    muse_glimmer_fused_norms_enabled,
)
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    fused_post_norm_add,
    fused_post_norm_add_pre_norm,
    qk_norm_rope,
    sigmoid_mul,
    warm_muse_glimmer_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_SILU_PROBE_ATTR = "_halo_is_silu"
_PACKED_MLP_ATTR = "_halo_packed_gate_up_w"
_PACKED_ATTN_ATTR = "_halo_packed_qkvg_w"
_PACKED_ATTRS = (_PACKED_MLP_ATTR, _PACKED_ATTN_ATTR)
_STATE_DICT_HOOK_ATTR = "_halo_packed_state_dict_hooked"
_APPLY_HOOK_ATTR = "_halo_packed_apply_hooked"
_ORIG_APPLY_ATTR = "_halo_packed_orig_apply"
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
        if (
            muse_glimmer_fused_norms_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
        ):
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
        if (
            muse_glimmer_fused_norms_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
        ):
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


class _PackedLinearWithLoRA(torch.autograd.Function):
    """Fused frozen-base ``F.linear(x, packed_w)`` plus zero-allocation ``addmm`` LoRA updates written directly into
    column slices of the output."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        lora_specs: tuple[tuple[int, int, float], ...],
        *lora_pairs: torch.Tensor,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        out_2d = F.linear(x_2d, packed_w)

        saved_tensors: list[torch.Tensor] = [packed_w]
        save_meta: list[tuple[int, int, float, int | None, int | None]] = []
        a_shapes: list[torch.Size] = []

        for idx, (offset, length, scaling) in enumerate(lora_specs):
            a_i = lora_pairs[2 * idx]
            wb_i = lora_pairs[2 * idx + 1]
            a_shapes.append(a_i.shape)
            a_2d = a_i.reshape(-1, a_i.shape[-1])
            if out_2d.shape[0] > 0 and length > 0 and a_2d.shape[1] > 0:
                out_slice = out_2d.narrow(1, offset, length)
                torch.addmm(out_slice, a_2d, wb_i.t(), beta=1.0, alpha=scaling, out=out_slice)

            wb_idx = None
            if a_i.requires_grad:
                wb_idx = len(saved_tensors)
                saved_tensors.append(wb_i)
            a_idx = None
            if wb_i.requires_grad:
                a_idx = len(saved_tensors)
                saved_tensors.append(a_2d)
            save_meta.append((offset, length, scaling, wb_idx, a_idx))

        ctx.save_for_backward(*saved_tensors)
        ctx.x_shape = x_shape
        ctx.save_meta = save_meta
        ctx.a_shapes = tuple(a_shapes)
        return out_2d.view(*x_shape[:-1], packed_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        packed_w = saved[0]
        grad_2d = grad_out.reshape(-1, packed_w.shape[0])
        dx = torch.matmul(grad_2d, packed_w).view(ctx.x_shape) if ctx.needs_input_grad[0] else None

        lora_grads: list[torch.Tensor | None] = []
        for idx, (offset, length, scaling, wb_idx, a_idx) in enumerate(ctx.save_meta):
            need_da = ctx.needs_input_grad[3 + 2 * idx]
            need_dwb = ctx.needs_input_grad[3 + 2 * idx + 1]
            g_slice = grad_2d.narrow(1, offset, length) if (need_da or need_dwb) else None

            da = None
            if need_da:
                assert wb_idx is not None and g_slice is not None
                wb_i = saved[wb_idx]
                da_2d = torch.matmul(g_slice, wb_i)
                if scaling != 1.0:
                    da_2d = da_2d * scaling
                da = da_2d.view(ctx.a_shapes[idx])

            dwb = None
            if need_dwb:
                assert a_idx is not None and g_slice is not None
                a_2d = saved[a_idx]
                dwb = torch.matmul(g_slice.t(), a_2d)
                if scaling != 1.0:
                    dwb = dwb * scaling

            lora_grads.append(da)
            lora_grads.append(dwb)

        return dx, None, None, *lora_grads


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _is_fsdp_module(module: nn.Module) -> bool:
    """True when ``module`` is FSDP-managed or has PyTorch FSDP2's ``FSDPModule`` in its MRO (checked via MRO so
    ``halo/models/`` keeps zero ``torch.distributed`` imports)."""
    if getattr(module, "_is_fsdp_managed_module", False):
        return True
    return any(
        cls.__name__ == "FSDPModule" and cls.__module__.startswith("torch.distributed")
        for cls in type(module).__mro__
    )


def _packed_storage_ptrs(module: nn.Module) -> set[int]:
    return {
        packed.untyped_storage().data_ptr()
        for attr in _PACKED_ATTRS
        if type(packed := getattr(module, attr, None)) is torch.Tensor
    }


def _unshare_packed_state_dict(
    module: nn.Module,
    destination: dict[str, torch.Tensor],
    prefix: str,
    local_metadata: dict,
) -> None:
    """Clone packed-view tensors in ``state_dict()`` so ``safetensors`` sees disjoint storages."""
    packed_ptrs = _packed_storage_ptrs(module)
    if not packed_ptrs:
        return
    for key, value in destination.items():
        if (
            key.startswith(prefix)
            and type(value) is torch.Tensor
            and value.untyped_storage().data_ptr() in packed_ptrs
        ):
            destination[key] = value.clone()


def _apply_and_clear_packed(self: nn.Module, fn, *args, **kwargs):
    """Drop packed weight caches on ``.cpu()`` / ``.to(...)`` so old device storages are never pinned, and detach
    still-aliased slices if ``fn`` was a no-op."""
    packed_ptrs = _packed_storage_ptrs(self)
    orig_apply = getattr(self, _ORIG_APPLY_ATTR, None)
    if orig_apply is not None:
        result = orig_apply(self, fn, *args, **kwargs)
    else:
        result = type(self)._apply(self, fn, *args, **kwargs)
    if packed_ptrs:
        for param in self.parameters():
            if type(param.data) is torch.Tensor and param.data.untyped_storage().data_ptr() in packed_ptrs:
                param.data = param.data.clone()
        for attr in _PACKED_ATTRS:
            if hasattr(self, attr):
                delattr(self, attr)
    return result


def _register_packed_lifecycle_hooks(owner: nn.Module) -> None:
    if not getattr(owner, _STATE_DICT_HOOK_ATTR, False):
        owner.register_state_dict_post_hook(_unshare_packed_state_dict)
        setattr(owner, _STATE_DICT_HOOK_ATTR, True)
    if not getattr(owner, _APPLY_HOOK_ATTR, False):
        existing = owner.__dict__.get("_apply")
        if existing is not None:
            if isinstance(existing, types.MethodType) and existing.__self__ is owner:
                setattr(owner, _ORIG_APPLY_ATTR, existing.__func__)
            else:

                def _call_existing(_self, fn, *args, **kwargs):
                    return existing(fn, *args, **kwargs)

                setattr(owner, _ORIG_APPLY_ATTR, _call_existing)
        owner._apply = types.MethodType(_apply_and_clear_packed, owner)
        setattr(owner, _APPLY_HOOK_ATTR, True)


def _packed_weight_matches(
    packed: object,
    bases: list[nn.Linear],
    out_dims: tuple[int, ...],
    in_features: int,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    if (
        type(packed) is not torch.Tensor
        or packed.device != device
        or packed.dtype != dtype
        or not packed.is_contiguous()
        or packed.shape != (sum(out_dims), in_features)
    ):
        return False
    packed_storage_ptr = packed.untyped_storage().data_ptr()
    offset = 0
    for base, out_f in zip(bases, out_dims, strict=True):
        w = base.weight
        expected_slice = packed.narrow(0, offset, out_f)
        if (
            w.untyped_storage().data_ptr() != packed_storage_ptr
            or w.data_ptr() != expected_slice.data_ptr()
            or not w.is_contiguous()
        ):
            return False
        offset += out_f
    return True


def _resolve_packable_projections(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    require_cuda: bool = True,
) -> tuple[torch.Tensor, tuple[int, ...], list[bool]] | None:
    """Validate frozen unhooked base weights and lazily pack them once in-place with zero extra steady-state VRAM."""
    if _is_fsdp_module(owner):
        return None
    bases: list[nn.Linear] = []
    is_lora_flags: list[bool] = []
    for proj in projs:
        if type(proj) is nn.Linear:
            base = proj
            is_lora = False
        elif type(proj) is LoraLinear:
            if (
                _has_module_hooks(proj)
                or getattr(proj, "merged", False)
                or getattr(proj, "disable_adapters", False)
                or getattr(proj, "fan_in_fan_out", False)
                or _is_fsdp_module(proj)
                or any(adapter in proj.lora_variant for adapter in proj.active_adapters)
            ):
                return None
            base = proj.base_layer
            is_lora = True
        else:
            return None

        if (
            type(base) is not nn.Linear
            or base.bias is not None
            or _has_module_hooks(base)
            or _is_fsdp_module(base)
        ):
            return None
        w = base.weight
        if (
            type(w) is not nn.Parameter
            or type(w.data) is not torch.Tensor
            or w.requires_grad
            or w.ndim != 2
            or w.shape != (base.out_features, base.in_features)
            or not w.is_contiguous()
        ):
            return None
        bases.append(base)
        is_lora_flags.append(is_lora)

    first_w = bases[0].weight
    device = first_w.device
    dtype = first_w.dtype
    in_features = bases[0].in_features
    if require_cuda and device.type != "cuda":
        return None
    if x.device != device or x.dtype != dtype or dtype not in _SUPPORTED_DTYPES:
        return None
    if torch.is_autocast_enabled(device.type) and torch.get_autocast_dtype(device.type) != dtype:
        return None
    if x.ndim < 1 or x.shape[-1] != in_features:
        return None
    for base in bases[1:]:
        w = base.weight
        if base.in_features != in_features or w.device != device or w.dtype != dtype:
            return None

    out_dims = tuple(base.out_features for base in bases)
    total_out = sum(out_dims)
    packed = getattr(owner, cache_attr, None)
    if not _packed_weight_matches(packed, bases, out_dims, in_features, device, dtype):
        if hasattr(owner, cache_attr):
            delattr(owner, cache_attr)
        # Refuse pre-aliased or oversized storages (e.g. tied weights or FSDP all-gather buffers).
        seen_storages: set[int] = set()
        for base in bases:
            w = base.weight
            storage = w.untyped_storage()
            if w.storage_offset() != 0 or storage.nbytes() != w.numel() * w.element_size():
                return None
            storage_ptr = storage.data_ptr()
            if storage_ptr in seen_storages:
                return None
            seen_storages.add(storage_ptr)

        with torch.no_grad():
            packed = torch.empty((total_out, in_features), device=device, dtype=dtype)
            offset = 0
            for base, out_f in zip(bases, out_dims, strict=True):
                target = packed.narrow(0, offset, out_f)
                target.copy_(base.weight.data)
                base.weight.data = target
                offset += out_f
        setattr(owner, cache_attr, packed)
        _register_packed_lifecycle_hooks(owner)

    return packed, out_dims, is_lora_flags


def _forward_packed_projections(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    projs: tuple[nn.Module, ...],
    out_dims: tuple[int, ...],
    is_lora_flags: list[bool],
) -> torch.Tensor:
    """Compute one packed base GEMM plus per-projection PEFT LoRA deltas with exact dropout/dtype parity."""
    lora_specs: list[tuple[int, int, float]] = []
    lora_pairs: list[torch.Tensor] = []
    extra_deltas: dict[int, torch.Tensor] = {}
    device = packed_w.device
    dtype = packed_w.dtype

    offset = 0
    for proj, out_f, is_lora in zip(projs, out_dims, is_lora_flags, strict=True):
        if is_lora:
            lora_a_keys = proj.lora_A.keys()
            for active_adapter in proj.active_adapters:
                if active_adapter not in lora_a_keys:
                    continue
                lora_a = proj.lora_A[active_adapter]
                lora_b = proj.lora_B[active_adapter]
                dropout = proj.lora_dropout[active_adapter]
                scaling = float(proj.scaling[active_adapter])
                x_in = proj._cast_input_dtype(x, lora_a.weight.dtype)
                h_a = lora_a(dropout(x_in))
                can_addmm = (
                    type(lora_b) is nn.Linear
                    and lora_b.bias is None
                    and not _has_module_hooks(lora_b)
                    and not _is_fsdp_module(lora_b)
                    and type(lora_b.weight) is nn.Parameter
                    and type(lora_b.weight.data) is torch.Tensor
                    and h_a.dtype == dtype
                    and lora_b.weight.dtype == dtype
                    and h_a.device == device
                    and lora_b.weight.device == device
                )
                if can_addmm:
                    lora_specs.append((offset, out_f, scaling))
                    lora_pairs.append(h_a)
                    lora_pairs.append(lora_b.weight)
                else:
                    delta = (lora_b(h_a) * scaling).to(dtype)
                    extra_deltas[offset] = extra_deltas[offset] + delta if offset in extra_deltas else delta
        offset += out_f

    if lora_specs:
        out = _PackedLinearWithLoRA.apply(x, packed_w, tuple(lora_specs), *lora_pairs)
    else:
        out = F.linear(x, packed_w)

    if extra_deltas:
        parts = []
        offset = 0
        for out_f in out_dims:
            parts.append(extra_deltas[offset] if offset in extra_deltas else out.new_zeros(*x.shape[:-1], out_f))
            offset += out_f
        out = out + torch.cat(parts, dim=-1)
    return out


def _patch_mlp() -> bool:
    cls = _resolve_mlp_class()
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return False
    _verify_unary_forward(cls, "apply_muse_glimmer_patches (MLP)")
    original = cls.forward

    @functools.wraps(original)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_fused_mlp_enabled() and x.is_cuda and x.dtype in _SUPPORTED_DTYPES:
            is_silu = getattr(self, _SILU_PROBE_ATTR, None)
            if is_silu is None:
                is_silu = is_silu_activation(getattr(self, "act_fn", None))
                setattr(self, _SILU_PROBE_ATTR, is_silu)
            if is_silu:
                projs = (self.gate_proj, self.up_proj)
                packed_info = _resolve_packable_projections(self, _PACKED_MLP_ATTR, projs, x)
                if packed_info is not None:
                    packed_w, out_dims, is_lora_flags = packed_info
                    gate_up = _forward_packed_projections(x, packed_w, projs, out_dims, is_lora_flags)
                    return self.down_proj(_SILU_GLU.packed(gate_up))
                return self.down_proj(_SILU_GLU(self.gate_proj(x), self.up_proj(x)))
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
        can_fuse = (
            muse_glimmer_fused_attn_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and cache is None
            and _is_weightless_norm(self.qk_norm)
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
        packed_info = _resolve_packable_projections(self, _PACKED_ATTN_ATTR, projs, hidden_states)
        if packed_info is not None:
            packed_w, out_dims, is_lora_flags = packed_info
            qkvg = _forward_packed_projections(hidden_states, packed_w, projs, out_dims, is_lora_flags)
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

        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = sigmoid_mul(attn_output, gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _can_fuse_sandwich_norm(norm: torch.nn.Module | None, device: torch.device) -> bool:
    """True when ``norm`` is an unhooked centered RMSNorm whose weight is a plain tensor on ``device`` in a
    supported dtype."""
    if (
        not isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        or norm._forward_hooks
        or norm._forward_pre_hooks
        or norm._backward_hooks
        or norm._backward_pre_hooks
    ):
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
    ``fused_post_norm_add``."""
    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    attn_out, _ = layer.self_attn(hidden_states=normed, **attn_kwargs)
    post_attn = getattr(layer, post_attn_norm_attr)
    pre_mlp = getattr(layer, pre_mlp_norm_attr)
    post_mlp = getattr(layer, post_mlp_norm_attr)
    h_mid, mlp_in = fused_post_norm_add_pre_norm(
        attn_out, residual, post_attn.weight, _norm_epsilon(post_attn), pre_mlp.weight, _norm_epsilon(pre_mlp)
    )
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
    if patched and is_global_main_process():
        logger.info(f"Patched Muse Glimmer forwards onto fused CUDA kernels: {', '.join(patched)}")
