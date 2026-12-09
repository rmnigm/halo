"""Model-agnostic frozen-base projection packing and row-wise FP8 quantization for plain and PEFT LoRA linears,
including FSDP/DTensor/hook/alignment guards and ``state_dict``/``load_state_dict``/``_apply``/``merge`` restoration
hooks."""

from __future__ import annotations

import functools
import types
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.env import frozen_fp8_base_enabled, is_accelerate_fsdp_launch
from halo.kernels.frozen_lora_linear import (
    FP8_DIM_ALIGNMENT,
    FP8_SUPPORTED_DTYPES,
    FrozenFP8Weight,
    FrozenLinearWithFusedLoRA,
    FrozenLinearWithLoRA,
    supports_frozen_fp8_device,
)
from halo.kernels.lora_dropout_linear import (
    SUPPORTED_DTYPES,
    as_2d_row_major,
    fused_dropout_lora_a_group,
    supports_fused_lora_dropout_linear,
    try_view_2d_row_major,
)

FSDP_WRAPPED_ATTR = "_halo_fsdp_wrapped"
_MAX_FUSED_LORA_BRANCHES = 3
_CACHE_ATTRS_FIELD = "_halo_packed_cache_attrs"
_QUANTIZED_BINDING_ATTR = "_halo_quantized_binding"
_STATE_DICT_HOOK_ATTR = "_halo_packed_state_dict_hooked"
_APPLY_HOOK_ATTR = "_halo_packed_apply_hooked"
_ORIG_APPLY_ATTR = "_halo_packed_orig_apply"


@dataclass
class FrozenQuantizedPackedBase:
    """Frozen FP8 weights and restoration hooks for a packed projection group."""

    owner: nn.Module
    cache_attr: str
    weight: FrozenFP8Weight
    projs: tuple[nn.Module, ...]
    bases: tuple[nn.Linear, ...]
    out_dims: tuple[int, ...]
    in_features: int
    is_lora_flags: tuple[bool, ...] = ()
    base_weights: tuple[nn.Parameter, ...] = ()
    orig_base_forwards: list[tuple[bool, object]] = field(default_factory=list)
    orig_base_applies: list[tuple[bool, object]] = field(default_factory=list)
    orig_proj_merges: list[tuple[bool, object]] = field(default_factory=list)
    hook_handles: list[object] = field(default_factory=list)
    dispatch_plan: tuple | None = field(default=None, repr=False, compare=False)
    restored: bool = False


def has_module_hooks(module: nn.Module) -> bool:
    """True when ``module`` carries any PyTorch forward or backward hooks."""
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


@functools.lru_cache(maxsize=256)
def _is_fsdp_type(cls: type) -> bool:
    return any(c.__name__ == "FSDPModule" and c.__module__.startswith("torch.distributed") for c in cls.__mro__)


def is_fsdp_module(module: nn.Module) -> bool:
    """True when ``module`` is FSDP-managed, sits inside a ``fully_shard``-wrapped ancestor, or has PyTorch FSDP2's
    ``FSDPModule`` in its MRO (checked without importing ``torch.distributed``)."""
    return (
        getattr(module, "_is_fsdp_managed_module", False)
        or getattr(module, FSDP_WRAPPED_ATTR, False)
        or is_accelerate_fsdp_launch()
        or _is_fsdp_type(type(module))
    )


def _cache_attrs(owner: nn.Module) -> tuple[str, ...]:
    return tuple(attrs) if (attrs := getattr(owner, _CACHE_ATTRS_FIELD, None)) else ()


def packed_storage_ptrs(module: nn.Module) -> set[int]:
    """Untyped storage pointers of every dense packed weight tensor cached on ``module``."""
    return {
        packed.untyped_storage().data_ptr()
        for attr in _cache_attrs(module)
        if type(packed := getattr(module, attr, None)) is torch.Tensor
    }


def _install_method_override(module: nn.Module, name: str, fn) -> tuple[bool, object]:
    had_attr, orig = name in module.__dict__, module.__dict__.get(name)
    setattr(module, name, types.MethodType(fn, module))
    return had_attr, orig


def _restore_method(module: nn.Module, name: str, saved: tuple[bool, object]) -> None:
    if saved[0]:
        module.__dict__[name] = saved[1]
    else:
        module.__dict__.pop(name, None)


def _detach_quantized_base(quantized_base: FrozenQuantizedPackedBase, *, overwrite_weights: bool) -> None:
    if quantized_base.restored:
        return
    quantized_base.restored = True
    quantized_base.dispatch_plan = None
    quantized_base.weight.clear_col_major_cache()
    for handle in quantized_base.hook_handles:
        handle.remove()
    quantized_base.hook_handles.clear()

    for base, fwd_s, app_s in zip(
        quantized_base.bases, quantized_base.orig_base_forwards, quantized_base.orig_base_applies, strict=True
    ):
        _restore_method(base, "forward", fwd_s)
        _restore_method(base, "_apply", app_s)
        base.__dict__.pop(_QUANTIZED_BINDING_ATTR, None)
    for proj, merge_s in zip(quantized_base.projs, quantized_base.orig_proj_merges, strict=True):
        if type(proj) is LoraLinear:
            _restore_method(proj, "merge", merge_s)
            proj.__dict__.pop(_QUANTIZED_BINDING_ATTR, None)
    if overwrite_weights:
        with torch.inference_mode(False), torch.no_grad():
            offset = 0
            for base, out_f in zip(quantized_base.bases, quantized_base.out_dims, strict=True):
                if base.weight.numel() == 0:
                    base.weight.data = quantized_base.weight.dequantize(
                        offset, out_f, out_dtype=quantized_base.weight.orig_dtype
                    )
                offset += out_f
    if getattr(quantized_base.owner, quantized_base.cache_attr, None) is quantized_base:
        delattr(quantized_base.owner, quantized_base.cache_attr)


def _restore_owner_quantized_bases(owner: nn.Module, attrs: tuple[str, ...]) -> int:
    restored = 0
    for attr in attrs:
        cached = getattr(owner, attr, None)
        if isinstance(cached, FrozenQuantizedPackedBase) and not cached.restored:
            _detach_quantized_base(cached, overwrite_weights=True)
            restored += 1
    return restored


def restore_packed_base_weights(owner: nn.Module, cache_attr: str | None = None) -> None:
    """Dequantize packed base weights into their original dtype and remove quantization caches and hooks."""
    _restore_owner_quantized_bases(owner, (cache_attr,) if cache_attr is not None else _cache_attrs(owner))


def restore_all_packed_base_weights(model: nn.Module) -> int:
    """Dequantize all packed base weights and remove their caches and hooks; return the bundle count."""
    return sum(_restore_owner_quantized_bases(module, _cache_attrs(module)) for module in model.modules())


def _clone_aliasing_params(owner: nn.Module, ptrs: set[int]) -> None:
    with torch.inference_mode(False), torch.no_grad():
        for param in owner.parameters():
            if type(param.data) is torch.Tensor and param.data.untyped_storage().data_ptr() in ptrs:
                param.data = param.data.clone()


def iter_frozen_fp8_weights(model: nn.Module) -> Iterator[tuple[str, FrozenFP8Weight]]:
    """Yield ``(owner_key, fp8_weight)`` for every active FP8-backed packed projection on ``model`` in deterministic
    module/attribute order."""
    seen: set[int] = set()
    for module_name, module in model.named_modules():
        for attr in sorted(_cache_attrs(module)):
            cached = getattr(module, attr, None)
            if (
                isinstance(cached, FrozenQuantizedPackedBase)
                and not cached.restored
                and (wid := id(cached.weight)) not in seen
            ):
                seen.add(wid)
                yield (f"{module_name}.{attr}" if module_name else attr), cached.weight


def _unshare_packed_state_dict(
    module: nn.Module, destination: dict[str, torch.Tensor], prefix: str, local_metadata: dict
) -> None:
    if not (ptrs := packed_storage_ptrs(module)):
        return
    for key, value in destination.items():
        if key.startswith(prefix) and type(value) is torch.Tensor and value.untyped_storage().data_ptr() in ptrs:
            destination[key] = value.clone()


def _apply_and_clear_packed(self: nn.Module, fn, *args, **kwargs):
    restore_packed_base_weights(self)
    ptrs = packed_storage_ptrs(self)
    orig = getattr(self, _ORIG_APPLY_ATTR, None)
    result = orig(self, fn, *args, **kwargs) if orig is not None else type(self)._apply(self, fn, *args, **kwargs)
    if ptrs:
        _clone_aliasing_params(self, ptrs)
        for attr in _cache_attrs(self):
            if type(getattr(self, attr, None)) is torch.Tensor:
                delattr(self, attr)
    return result


def register_packed_lifecycle_hooks(owner: nn.Module) -> None:
    """Idempotent. Register ``state_dict`` unsharing and ``_apply`` cleanup hooks on ``owner``."""
    if not getattr(owner, _STATE_DICT_HOOK_ATTR, False):
        owner.register_state_dict_post_hook(_unshare_packed_state_dict)
        setattr(owner, _STATE_DICT_HOOK_ATTR, True)
    if not getattr(owner, _APPLY_HOOK_ATTR, False):
        existing = owner.__dict__.get("_apply")
        if existing is not None:
            if isinstance(existing, types.MethodType) and existing.__self__ is owner:
                setattr(owner, _ORIG_APPLY_ATTR, existing.__func__)
            else:
                setattr(owner, _ORIG_APPLY_ATTR, lambda _self, fn, *args, **kwargs: existing(fn, *args, **kwargs))
        owner._apply = types.MethodType(_apply_and_clear_packed, owner)
        setattr(owner, _APPLY_HOOK_ATTR, True)


def _detach_bound_quantized(module: nn.Module, *_args) -> None:
    binding = module.__dict__.get(_QUANTIZED_BINDING_ATTR)
    quantized_base = binding[0] if isinstance(binding, tuple) else binding
    if isinstance(quantized_base, FrozenQuantizedPackedBase) and not quantized_base.restored:
        _detach_quantized_base(quantized_base, overwrite_weights=True)


def _quantized_base_state_dict_hook(
    module: nn.Module, destination: dict[str, torch.Tensor], prefix: str, _meta: dict
) -> None:
    binding = module.__dict__.get(_QUANTIZED_BINDING_ATTR)
    if binding is not None:
        quantized_base, offset, length = binding
        key = f"{prefix}weight"
        if not quantized_base.restored and key in destination and module.weight.numel() == 0:
            destination[key] = quantized_base.weight.dequantize(
                offset, length, out_dtype=quantized_base.weight.orig_dtype
            )


def _quantized_base_fallback_forward(self_base: nn.Linear, x_in: torch.Tensor) -> torch.Tensor:
    binding = self_base.__dict__.get(_QUANTIZED_BINDING_ATTR)
    if binding is not None:
        quantized_base, offset, length = binding
        if not quantized_base.restored and self_base.weight.numel() == 0:
            w_deq = quantized_base.weight.dequantize(offset, length, out_dtype=quantized_base.weight.orig_dtype)
            return F.linear(x_in, w_deq, self_base.bias)
    return F.linear(x_in, self_base.weight, self_base.bias)


def _quantized_base_apply(self_base: nn.Linear, fn, *args, **kwargs):
    _detach_bound_quantized(self_base)
    return self_base._apply(fn, *args, **kwargs)


def _quantized_proj_merge(self_proj: LoraLinear, *args, **kwargs):
    _detach_bound_quantized(self_proj)
    return self_proj.merge(*args, **kwargs)


def _install_quantized_lifecycle_hooks(quantized_base: FrozenQuantizedPackedBase) -> None:
    offset = 0
    for proj, linear, out_f in zip(quantized_base.projs, quantized_base.bases, quantized_base.out_dims, strict=True):
        linear.__dict__[_QUANTIZED_BINDING_ATTR] = (quantized_base, offset, out_f)
        offset += out_f
        quantized_base.hook_handles.extend(
            (
                linear.register_state_dict_post_hook(_quantized_base_state_dict_hook),
                linear.register_load_state_dict_pre_hook(_detach_bound_quantized),
            )
        )
        quantized_base.orig_base_forwards.append(
            _install_method_override(linear, "forward", _quantized_base_fallback_forward)
        )
        quantized_base.orig_base_applies.append(_install_method_override(linear, "_apply", _quantized_base_apply))
        if type(proj) is LoraLinear:
            proj.__dict__[_QUANTIZED_BINDING_ATTR] = quantized_base
            quantized_base.orig_proj_merges.append(_install_method_override(proj, "merge", _quantized_proj_merge))
        else:
            quantized_base.orig_proj_merges.append((False, None))


def _packed_weight_matches(
    packed: object,
    bases: list[nn.Linear],
    out_dims: tuple[int, ...],
    in_f: int,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    if (
        type(packed) is not torch.Tensor
        or packed.device != device
        or packed.dtype != dtype
        or not packed.is_contiguous()
        or packed.shape != (sum(out_dims), in_f)
    ):
        return False
    ptr, offset = packed.untyped_storage().data_ptr(), 0
    for base, out_f in zip(bases, out_dims, strict=True):
        w = base.weight
        if (
            w.untyped_storage().data_ptr() != ptr
            or w.data_ptr() != packed.narrow(0, offset, out_f).data_ptr()
            or not w.is_contiguous()
        ):
            return False
        offset += out_f
    return True


def _x_matches_base(
    x: torch.Tensor, device: torch.device, dtype: torch.dtype, in_f: int, *, require_cuda: bool
) -> bool:
    return (
        not (require_cuda and device.type != "cuda")
        and x.device == device
        and x.dtype == dtype
        and x.ndim >= 1
        and x.shape[-1] == in_f
        and not (torch.is_autocast_enabled(device.type) and torch.get_autocast_dtype(device.type) != dtype)
    )


def _validate_projection_modules(projs: tuple[nn.Module, ...]) -> tuple[list[nn.Linear], list[bool]] | None:
    bases, is_lora_flags = [], []
    for proj in projs:
        if type(proj) is nn.Linear:
            base, is_lora = proj, False
        elif type(proj) is LoraLinear:
            if (
                has_module_hooks(proj)
                or is_fsdp_module(proj)
                or any(getattr(proj, f, False) for f in ("merged", "disable_adapters", "fan_in_fan_out"))
                or any(adapter in proj.lora_variant for adapter in proj.active_adapters)
            ):
                return None
            base, is_lora = proj.base_layer, True
        else:
            return None
        if type(base) is not nn.Linear or base.bias is not None or has_module_hooks(base) or is_fsdp_module(base):
            return None
        bases.append(base)
        is_lora_flags.append(is_lora)
    return bases, is_lora_flags


def _can_use_fp8(
    enabled: bool, device: torch.device, dtype: torch.dtype, total_out: int, in_f: int, *, require_cuda: bool
) -> bool:
    if (
        not enabled
        or dtype not in FP8_SUPPORTED_DTYPES
        or total_out <= 0
        or in_f <= 0
        or total_out % FP8_DIM_ALIGNMENT
        or in_f % FP8_DIM_ALIGNMENT
    ):
        return False
    return supports_frozen_fp8_device(device) if device.type == "cuda" else not require_cuda


def _clear_prior_packed_and_check_storages(owner: nn.Module, cache_attr: str, bases: list[nn.Linear]) -> bool:
    if type(prior := getattr(owner, cache_attr, None)) is torch.Tensor:
        _clone_aliasing_params(owner, {prior.untyped_storage().data_ptr()})
    if hasattr(owner, cache_attr):
        delattr(owner, cache_attr)
    seen: set[int] = set()
    for base in bases:
        w = base.weight
        st = w.untyped_storage()
        ptr = st.data_ptr()
        if w.storage_offset() != 0 or st.nbytes() != w.numel() * w.element_size() or ptr in seen:
            return False
        seen.add(ptr)
    return True


def _store_packed_cache(owner: nn.Module, cache_attr: str, value: object) -> None:
    setattr(owner, cache_attr, value)
    owner.__dict__.setdefault(_CACHE_ATTRS_FIELD, set()).add(cache_attr)
    register_packed_lifecycle_hooks(owner)


def _base_weight_ok(
    w: object, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, *, contig: bool = False
) -> bool:
    return (
        type(w) is nn.Parameter
        and type(w.data) is torch.Tensor
        and not w.is_inference()
        and not w.requires_grad
        and w.shape == shape
        and w.device == device
        and w.dtype == dtype
        and (not contig or w.is_contiguous())
    )


def _is_unhooked_non_fsdp(module: nn.Module) -> bool:
    return not (
        has_module_hooks(module)
        or getattr(module, FSDP_WRAPPED_ATTR, False)
        or getattr(module, "_is_fsdp_managed_module", False)
    )


def _linear_weight_matches(
    module: nn.Module, w: nn.Parameter, dev: torch.device, dt: torch.dtype, shape: tuple[int, ...], stride: tuple[int, ...]
) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and module.weight is w
        and type(w.data) is torch.Tensor
        and w.device == dev
        and w.dtype == dt
        and w.shape == shape
        and w.stride() == stride
        and _is_unhooked_non_fsdp(module)
    )


def _fast_validate_quantized_base(
    cached: FrozenQuantizedPackedBase, projs: tuple[nn.Module, ...], device: torch.device, dtype: torch.dtype
) -> bool:
    """O(1) steady-state check for a cached ``FrozenQuantizedPackedBase`` without re-calling ``is_fsdp_module``."""
    for proj, base, bw, is_lora in zip(projs, cached.bases, cached.base_weights, cached.is_lora_flags, strict=True):
        if (
            not _linear_weight_matches(base, bw, device, dtype, (0,), (1,))
            or bw.is_inference()
            or bw.requires_grad
        ):
            return False
        if is_lora:
            if (
                type(proj) is not LoraLinear
                or proj.base_layer is not base
                or not _is_unhooked_non_fsdp(proj)
                or getattr(proj, "merged", False)
                or getattr(proj, "disable_adapters", False)
                or getattr(proj, "fan_in_fan_out", False)
                or (proj.lora_variant and any(a in proj.lora_variant for a in proj.active_adapters))
            ):
                return False
        elif type(proj) is not nn.Linear or proj is not base:
            return False
    return True


def resolve_packable_projections(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    require_cuda: bool = True,
    use_fp8: bool | None = None,
) -> tuple[torch.Tensor | FrozenQuantizedPackedBase, tuple[int, ...], list[bool]] | None:
    """Validate frozen base weights and pack or FP8-quantize them, releasing their source storages."""
    if not projs or is_fsdp_module(owner):
        return None
    fp8_enabled = frozen_fp8_base_enabled() if use_fp8 is None else use_fp8

    cached = getattr(owner, cache_attr, None)
    if isinstance(cached, FrozenQuantizedPackedBase):
        if cached.restored or cached.projs != projs:
            if not cached.restored:
                _detach_quantized_base(cached, overwrite_weights=True)
            elif getattr(owner, cache_attr, None) is cached:
                delattr(owner, cache_attr)
        else:
            weight = cached.weight
            dev, dt = weight.device, weight.orig_dtype
            if (
                fp8_enabled
                and _fast_validate_quantized_base(cached, projs, dev, dt)
                and _x_matches_base(x, dev, dt, cached.in_features, require_cuda=require_cuda)
                and (not require_cuda or dev.type == "cuda")
            ):
                return cached, cached.out_dims, list(cached.is_lora_flags)
            if any(b.weight.requires_grad for b in cached.bases):
                _detach_quantized_base(cached, overwrite_weights=True)
                return None
            if not _can_use_fp8(
                fp8_enabled, dev, dt, sum(cached.out_dims), cached.in_features, require_cuda=require_cuda
            ) or not all(_base_weight_ok(b.weight, (0,), dev, dt) for b in cached.bases):
                _detach_quantized_base(cached, overwrite_weights=True)
            elif (validated := _validate_projection_modules(projs)) is None:
                return None
            elif tuple(validated[0]) != cached.bases:
                _detach_quantized_base(cached, overwrite_weights=True)
                return None
            elif not _x_matches_base(x, dev, dt, cached.in_features, require_cuda=require_cuda):
                return None
            else:
                return cached, cached.out_dims, validated[1]

    if (validated := _validate_projection_modules(projs)) is None:
        return None
    bases, is_lora_flags = validated
    first_w = bases[0].weight
    device, dtype, in_features = first_w.device, first_w.dtype, bases[0].in_features
    if (
        dtype not in SUPPORTED_DTYPES
        or not _x_matches_base(x, device, dtype, in_features, require_cuda=require_cuda)
        or not all(_base_weight_ok(b.weight, (b.out_features, in_features), device, dtype, contig=True) for b in bases)
    ):
        return None

    out_dims = tuple(base.out_features for base in bases)
    total_out = sum(out_dims)

    if _can_use_fp8(fp8_enabled, device, dtype, total_out, in_features, require_cuda=require_cuda):
        prior = getattr(owner, cache_attr, None)
        already_packed = _packed_weight_matches(prior, bases, out_dims, in_features, device, dtype)
        if not already_packed and not _clear_prior_packed_and_check_storages(owner, cache_attr, bases):
            return None
        with torch.inference_mode(False), torch.no_grad():
            if already_packed and isinstance(prior, torch.Tensor):
                weight = FrozenFP8Weight.from_tensor(prior)
                delattr(owner, cache_attr)
            else:
                weight = FrozenFP8Weight.from_slices([base.weight.data for base in bases])
            for base in bases:
                base.weight.data = torch.empty((0,), device=device, dtype=dtype)
        quantized_base = FrozenQuantizedPackedBase(
            owner,
            cache_attr,
            weight,
            projs,
            tuple(bases),
            out_dims,
            in_features,
            is_lora_flags=tuple(is_lora_flags),
            base_weights=tuple(base.weight for base in bases),
        )
        _store_packed_cache(owner, cache_attr, quantized_base)
        _install_quantized_lifecycle_hooks(quantized_base)
        return quantized_base, out_dims, is_lora_flags

    if len(bases) == 1:
        return bases[0].weight.data, out_dims, is_lora_flags

    packed = getattr(owner, cache_attr, None)
    if not _packed_weight_matches(packed, bases, out_dims, in_features, device, dtype):
        if not _clear_prior_packed_and_check_storages(owner, cache_attr, bases):
            return None
        with torch.inference_mode(False), torch.no_grad():
            packed = torch.empty((total_out, in_features), device=device, dtype=dtype)
            offset = 0
            for base, out_f in zip(bases, out_dims, strict=True):
                target = packed.narrow(0, offset, out_f)
                target.copy_(base.weight.data)
                base.weight.data = target
                offset += out_f
        _store_packed_cache(owner, cache_attr, packed)

    assert isinstance(packed, torch.Tensor)
    return packed, out_dims, is_lora_flags


def _resolve_fused_dropout_p(dropout: nn.Module) -> float | None:
    if has_module_hooks(dropout):
        return None
    if type(dropout) is nn.Identity:
        return 0.0
    if type(dropout) is nn.Dropout and not dropout.inplace:
        p = 0.0 if (not dropout.training or dropout.p == 0.0) else float(dropout.p)
        return p if 0.0 <= p < 1.0 else None
    return None


def _is_plain_lora_linear(
    module: nn.Module, device: torch.device, dtype: torch.dtype, *, allow_fp32_autocast: bool = False
) -> bool:
    if (
        type(module) is not nn.Linear
        or module.bias is not None
        or has_module_hooks(module)
        or is_fsdp_module(module)
        or type(module.weight) is not nn.Parameter
        or type(module.weight.data) is not torch.Tensor
        or module.weight.device != device
        or module.weight.ndim != 2
        or module.weight.stride(1) != 1
    ):
        return False
    return module.weight.dtype == dtype or (allow_fp32_autocast and module.weight.dtype == torch.float32)


def _cached_dispatch_matches(
    plan: tuple, autocast_active: bool, x: torch.Tensor, device: torch.device, dtype: torch.dtype, in_features: int
) -> bool:
    p_autocast, _, _, _, _, proj_guards, branch_guards = plan
    if (
        p_autocast != autocast_active
        or type(x.data) is not torch.Tensor
        or x.device != device
        or x.dtype != dtype
        or x.ndim < 1
        or x.shape[-1] != in_features
    ):
        return False
    if any(proj.active_adapters != exp_adapters for proj, exp_adapters in proj_guards):
        return False
    for proj, adapter, exp_s, la_meta, lb_meta, drop, exp_tr, exp_dp in branch_guards:
        if (
            adapter not in proj.lora_A
            or adapter not in proj.lora_B
            or adapter not in proj.lora_dropout
            or proj.lora_A[adapter] is not la_meta[0]
            or proj.lora_B[adapter] is not lb_meta[0]
            or proj.lora_dropout[adapter] is not drop
            or float(proj.scaling[adapter]) != exp_s
            or has_module_hooks(drop)
            or not _linear_weight_matches(la_meta[0], *la_meta[1:])
            or not _linear_weight_matches(lb_meta[0], *lb_meta[1:])
        ):
            return False
        if type(drop) is nn.Dropout:
            if drop.inplace or drop.training != exp_tr or float(drop.p) != exp_dp:
                return False
        elif type(drop) is not nn.Identity:
            return False
    return True


def _run_fused_plan(
    x: torch.Tensor,
    base_w: torch.Tensor | FrozenFP8Weight,
    dtype: torch.dtype,
    out_dims: tuple[int, ...],
    fused_p: float,
    fused_specs: tuple[tuple[int, int, float], ...],
    fused_weights: tuple[torch.Tensor, ...],
    extra_chunks: tuple[tuple[tuple[int, int, float, nn.Linear, nn.Linear], ...], ...],
    x_source: tuple | None,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    extra_deltas: dict[int, torch.Tensor] = {}
    if extra_chunks:
        x_2d = as_2d_row_major(x)
        for chunk in extra_chunks:
            w_a_ins = tuple(la.weight if la.weight.dtype == dtype else la.weight.to(dtype) for _, _, _, la, _ in chunk)
            h_a_list = (
                tuple(F.linear(x_2d, w_a) for w_a in w_a_ins)
                if fused_p == 0.0
                else fused_dropout_lora_a_group(x_2d, w_a_ins, p=fused_p, training=True)
            )
            for (off, out_f, s, _, lora_b), h_a in zip(chunk, h_a_list, strict=True):
                w_b_in = lora_b.weight if lora_b.weight.dtype == dtype else lora_b.weight.to(dtype)
                delta = F.linear(h_a, w_b_in).view(*x.shape[:-1], out_f)
                delta = delta * s if s != 1.0 else delta
                extra_deltas[off] = extra_deltas[off] + delta if off in extra_deltas else delta
    tail = (
        (*fused_weights, x_source, prequant_fp8)
        if prequant_fp8 is not None
        else (*fused_weights, *((x_source,) if x_source is not None else ()))
    )
    out = FrozenLinearWithFusedLoRA.apply(x, base_w, fused_specs, fused_p, *tail)
    if extra_deltas:
        parts, offset = [], 0
        for out_f in out_dims:
            parts.append(extra_deltas[offset] if offset in extra_deltas else out.new_zeros(*x.shape[:-1], out_f))
            offset += out_f
        out = out + torch.cat(parts, dim=-1)
    return out


def forward_packed_projections(
    x: torch.Tensor,
    packed_base: torch.Tensor | FrozenQuantizedPackedBase,
    projs: tuple[nn.Module, ...],
    out_dims: tuple[int, ...],
    is_lora_flags: list[bool],
    *,
    x_source: tuple | None = None,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute one packed (or standalone) frozen base GEMM plus per-projection PEFT LoRA deltas with exact parity."""
    extra_deltas: dict[int, torch.Tensor] = {}
    is_quantized = isinstance(packed_base, FrozenQuantizedPackedBase)
    if prequant_fp8 is not None and not is_quantized:
        raise ValueError("prequant_fp8 requires a FrozenFP8Weight consumer.")
    base_w: torch.Tensor | FrozenFP8Weight = packed_base.weight if is_quantized else packed_base
    device, dtype = (
        (base_w.device, base_w.orig_dtype) if isinstance(base_w, FrozenFP8Weight) else (base_w.device, base_w.dtype)
    )
    autocast_active = (
        dtype in FP8_SUPPORTED_DTYPES
        and torch.is_autocast_enabled(device.type)
        and torch.get_autocast_dtype(device.type) == dtype
    )

    if is_quantized and (plan := packed_base.dispatch_plan) is not None:
        if _cached_dispatch_matches(plan, autocast_active, x, device, dtype, packed_base.in_features):
            return _run_fused_plan(
                x, base_w, dtype, out_dims, plan[1], plan[2], plan[3], plan[4], x_source, prequant_fp8
            )
        packed_base.dispatch_plan = None

    entries, fused_candidates, fallback_candidates, fused_p_set, offset = [], [], [], set(), 0
    for proj, out_f, is_lora in zip(projs, out_dims, is_lora_flags, strict=True):
        if is_lora:
            assert isinstance(proj, LoraLinear)
            for adapter in proj.active_adapters:
                if adapter not in proj.lora_A:
                    continue
                lora_a, lora_b, dropout = proj.lora_A[adapter], proj.lora_B[adapter], proj.lora_dropout[adapter]
                entry = (offset, out_f, float(proj.scaling[adapter]), proj, lora_a, lora_b, dropout, adapter)
                entries.append(entry)
                eff_p = _resolve_fused_dropout_p(dropout)
                if (
                    eff_p is not None
                    and _is_plain_lora_linear(lora_a, device, dtype, allow_fp32_autocast=autocast_active)
                    and _is_plain_lora_linear(lora_b, device, dtype, allow_fp32_autocast=autocast_active)
                    and lora_b.weight.shape == (out_f, lora_a.weight.shape[0])
                ):
                    fused_candidates.append(entry)
                    fused_p_set.add(eff_p)
                else:
                    fallback_candidates.append(entry)
        offset += out_f

    def _accum(off: int, delta: torch.Tensor) -> None:
        extra_deltas[off] = extra_deltas[off] + delta if off in extra_deltas else delta

    use_fused, fused_p, fused_chunks = False, 0.0, []
    if (
        fused_candidates
        and len(fused_p_set) == 1
        and type(x.data) is torch.Tensor
        and x.device == device
        and x.dtype == dtype
    ):
        fused_p, x_det = next(iter(fused_p_set)), x.detach()
        x_probe = try_view_2d_row_major(x_det)
        if x_probe is None:
            x_probe = x_det.new_empty((0, x_det.shape[-1]))
        fused_chunks = [
            fused_candidates[i : i + _MAX_FUSED_LORA_BRANCHES]
            for i in range(0, len(fused_candidates), _MAX_FUSED_LORA_BRANCHES)
        ]
        use_fused = all(
            supports_fused_lora_dropout_linear(
                x_probe, tuple(c[4].weight for c in ch), fused_p, allow_fp32_weights=autocast_active
            )
            for ch in fused_chunks
        )

    if use_fused:
        primary = fused_chunks[0]
        fused_specs = tuple((off, out_f, s) for off, out_f, s, *_ in primary)
        fused_weights = tuple(w for _, _, _, _, la, lb, _, _ in primary for w in (la.weight, lb.weight))
        extra_chunks = tuple(
            tuple((off, out_f, s, la, lb) for off, out_f, s, _, la, lb, _, _ in ch) for ch in fused_chunks[1:]
        )
        if is_quantized and not fallback_candidates:
            proj_guards = tuple((p, list(p.active_adapters)) for p, is_l in zip(projs, is_lora_flags, strict=True) if is_l)
            branch_guards = tuple(
                (
                    proj,
                    adapter,
                    s,
                    (la, la.weight, device, la.weight.dtype, la.weight.shape, la.weight.stride()),
                    (lb, lb.weight, device, lb.weight.dtype, lb.weight.shape, lb.weight.stride()),
                    drop,
                    drop.training if type(drop) is nn.Dropout else False,
                    float(drop.p) if type(drop) is nn.Dropout else 0.0,
                )
                for _, _, s, proj, la, lb, drop, adapter in fused_candidates
            )
            packed_base.dispatch_plan = (
                autocast_active,
                fused_p,
                fused_specs,
                fused_weights,
                extra_chunks,
                proj_guards,
                branch_guards,
            )
        if not fallback_candidates:
            return _run_fused_plan(
                x, base_w, dtype, out_dims, fused_p, fused_specs, fused_weights, extra_chunks, x_source, prequant_fp8
            )
        out = _run_fused_plan(
            x, base_w, dtype, out_dims, fused_p, fused_specs, fused_weights, extra_chunks, x_source, prequant_fp8
        )
        for off, _, s, proj, lora_a, lora_b, dropout, _ in fallback_candidates:
            _accum(off, (lora_b(lora_a(dropout(proj._cast_input_dtype(x, lora_a.weight.dtype)))) * s).to(dtype))
    else:
        lora_specs, lora_pairs = [], []
        for off, out_f, s, proj, lora_a, lora_b, dropout, _ in entries:
            h_a = lora_a(dropout(proj._cast_input_dtype(x, lora_a.weight.dtype)))
            if _is_plain_lora_linear(lora_b, device, dtype) and h_a.dtype == dtype and h_a.device == device:
                lora_specs.append((off, out_f, s))
                lora_pairs.extend((h_a, lora_b.weight))
            else:
                _accum(off, (lora_b(h_a) * s).to(dtype))
        if not is_quantized and not lora_specs:
            out = F.linear(x, base_w)
        else:
            out = FrozenLinearWithLoRA.apply(
                x, base_w, tuple(lora_specs), *lora_pairs, *((prequant_fp8,) if prequant_fp8 is not None else ())
            )

    if extra_deltas:
        parts, offset = [], 0
        for out_f in out_dims:
            parts.append(extra_deltas[offset] if offset in extra_deltas else out.new_zeros(*x.shape[:-1], out_f))
            offset += out_f
        out = out + torch.cat(parts, dim=-1)
    return out


def run_packed_projection(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    require_cuda: bool = True,
    use_fp8: bool | None = None,
    x_source: tuple | None = None,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    packed_info: tuple[torch.Tensor | FrozenQuantizedPackedBase, tuple[int, ...], list[bool]] | None = None,
) -> torch.Tensor | None:
    """Resolve and execute a packed or standalone frozen-base projection group, or return ``None`` if ineligible."""
    info = (
        packed_info
        if packed_info is not None
        else resolve_packable_projections(owner, cache_attr, projs, x, require_cuda=require_cuda, use_fp8=use_fp8)
    )
    if prequant_fp8 is not None and info is None:
        raise ValueError("prequant_fp8 requires an eligible frozen FP8 projection group.")
    return (
        None
        if info is None
        else forward_packed_projections(
            x, info[0], projs, info[1], info[2], x_source=x_source, prequant_fp8=prequant_fp8
        )
    )
