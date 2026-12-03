"""Model-agnostic frozen-base projection packing and optional row-wise FP8 E4M3 quantization for plain and PEFT LoRA
linears, including FSDP/DTensor/hook/alignment guards and ``state_dict``/``load_state_dict``/``_apply``/``merge``
restoration hooks."""

from __future__ import annotations

import functools
import types
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.env import FrozenFP8BaseMode, frozen_fp8_base_mode, is_accelerate_fsdp_launch
from halo.kernels.frozen_lora_linear import (
    FP8_DIM_ALIGNMENT,
    FP8_SUPPORTED_DTYPES,
    FrozenFP8LinearWithFusedLoRA,
    FrozenFP8LinearWithLoRA,
    FrozenFP8Weight,
    PackedLinearWithFusedLoRA,
    PackedLinearWithLoRA,
    supports_frozen_fp8_device,
)
from halo.kernels.lora_dropout_linear import fused_dropout_lora_a_group, supports_fused_lora_dropout_linear

FSDP_WRAPPED_ATTR = "_halo_fsdp_wrapped"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_FUSED_LORA_BRANCHES = 3
_CACHE_ATTRS_FIELD = "_halo_packed_cache_attrs"
_FP8_BINDING_ATTR = "_halo_fp8_binding"
_STATE_DICT_HOOK_ATTR = "_halo_packed_state_dict_hooked"
_APPLY_HOOK_ATTR = "_halo_packed_apply_hooked"
_ORIG_APPLY_ATTR = "_halo_packed_orig_apply"


@dataclass
class FrozenFP8PackedBase:
    """Cached row-wise FP8 base weight bundle replacing BF16/FP16 ``base_layer.weight`` storages on an owner module."""

    owner: nn.Module
    cache_attr: str
    fp8_weight: FrozenFP8Weight
    mode: FrozenFP8BaseMode
    projs: tuple[nn.Module, ...]
    bases: tuple[nn.Linear, ...]
    out_dims: tuple[int, ...]
    in_features: int
    orig_base_forwards: list[tuple[bool, object]] = field(default_factory=list)
    orig_base_applies: list[tuple[bool, object]] = field(default_factory=list)
    orig_proj_merges: list[tuple[bool, object]] = field(default_factory=list)
    hook_handles: list[object] = field(default_factory=list)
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
    if (
        getattr(module, "_is_fsdp_managed_module", False)
        or getattr(module, FSDP_WRAPPED_ATTR, False)
        or is_accelerate_fsdp_launch()
    ):
        return True
    return _is_fsdp_type(type(module))


def _registered_cache_attrs(owner: nn.Module) -> tuple[str, ...]:
    attrs = getattr(owner, _CACHE_ATTRS_FIELD, None)
    return tuple(attrs) if attrs else ()


def _record_cache_attr(owner: nn.Module, cache_attr: str) -> None:
    attrs = getattr(owner, _CACHE_ATTRS_FIELD, None)
    if attrs is None:
        attrs = set()
        setattr(owner, _CACHE_ATTRS_FIELD, attrs)
    attrs.add(cache_attr)


def packed_storage_ptrs(module: nn.Module) -> set[int]:
    """Untyped storage pointers of every dense (non-FP8) packed weight tensor cached on ``module``."""
    return {
        packed.untyped_storage().data_ptr()
        for attr in _registered_cache_attrs(module)
        if type(packed := getattr(module, attr, None)) is torch.Tensor
    }


def _restore_instance_attr(module: nn.Module, name: str, had_attr: bool, orig_value: object) -> None:
    if had_attr:
        module.__dict__[name] = orig_value
    else:
        module.__dict__.pop(name, None)


def _detach_fp8_base(fp8_base: FrozenFP8PackedBase, *, overwrite_weights: bool) -> None:
    """Uninstall FP8 fallback hooks/overrides and optionally dequantize weights back into each ``base.weight``."""
    if fp8_base.restored:
        return
    fp8_base.restored = True
    fp8_base.fp8_weight.clear_col_major_cache()

    for handle in fp8_base.hook_handles:
        handle.remove()
    fp8_base.hook_handles.clear()

    for base, (had_fwd, orig_fwd), (had_apply, orig_apply) in zip(
        fp8_base.bases, fp8_base.orig_base_forwards, fp8_base.orig_base_applies, strict=True
    ):
        _restore_instance_attr(base, "forward", had_fwd, orig_fwd)
        _restore_instance_attr(base, "_apply", had_apply, orig_apply)
        base.__dict__.pop(_FP8_BINDING_ATTR, None)

    for proj, (had_merge, orig_merge) in zip(fp8_base.projs, fp8_base.orig_proj_merges, strict=True):
        if type(proj) is LoraLinear:
            _restore_instance_attr(proj, "merge", had_merge, orig_merge)
            proj.__dict__.pop(_FP8_BINDING_ATTR, None)

    if overwrite_weights:
        with torch.inference_mode(False), torch.no_grad():
            offset = 0
            for base, out_f in zip(fp8_base.bases, fp8_base.out_dims, strict=True):
                if base.weight.numel() == 0:
                    base.weight.data = fp8_base.fp8_weight.dequantize(
                        offset, out_f, out_dtype=fp8_base.fp8_weight.orig_dtype
                    )
                offset += out_f

    if getattr(fp8_base.owner, fp8_base.cache_attr, None) is fp8_base:
        delattr(fp8_base.owner, fp8_base.cache_attr)


def restore_packed_base_weights(owner: nn.Module, cache_attr: str | None = None) -> None:
    """Materialize any FP8-backed packed base weights on ``owner`` back into their original BF16/FP16 ``base.weight``
    parameters and remove the FP8 cache and hooks."""
    attrs = (cache_attr,) if cache_attr is not None else _registered_cache_attrs(owner)
    for attr in attrs:
        cached = getattr(owner, attr, None)
        if isinstance(cached, FrozenFP8PackedBase):
            _detach_fp8_base(cached, overwrite_weights=True)


def restore_all_packed_base_weights(model: nn.Module) -> int:
    """Recursively materialize every FP8-backed packed base weight under ``model`` back into its ``base.weight``
    parameters and remove the FP8 caches and hooks. Returns the number of restored bundles."""
    restored = 0
    for module in model.modules():
        for attr in _registered_cache_attrs(module):
            cached = getattr(module, attr, None)
            if isinstance(cached, FrozenFP8PackedBase) and not cached.restored:
                _detach_fp8_base(cached, overwrite_weights=True)
                restored += 1
    return restored


def _unshare_dense_packed_tensor(owner: nn.Module, packed: torch.Tensor) -> None:
    """Clone any parameter under ``owner`` still aliasing ``packed``'s storage before dropping the cache."""
    stale_ptr = packed.untyped_storage().data_ptr()
    with torch.inference_mode(False), torch.no_grad():
        for param in owner.parameters():
            if type(param.data) is torch.Tensor and param.data.untyped_storage().data_ptr() == stale_ptr:
                param.data = param.data.clone()


def iter_frozen_fp8_weights(
    model: nn.Module,
    *,
    mode: FrozenFP8BaseMode | None = None,
) -> Iterator[tuple[str, FrozenFP8Weight]]:
    """Yield ``(owner_key, fp8_weight)`` for every active FP8-backed packed projection on ``model`` in deterministic
    module/attribute order."""
    seen: set[int] = set()
    for module_name, module in model.named_modules():
        for attr in sorted(_registered_cache_attrs(module)):
            cached = getattr(module, attr, None)
            if not isinstance(cached, FrozenFP8PackedBase) or cached.restored:
                continue
            if mode is not None and cached.mode != mode:
                continue
            weight_id = id(cached.fp8_weight)
            if weight_id in seen:
                continue
            seen.add(weight_id)
            owner_key = f"{module_name}.{attr}" if module_name else attr
            yield owner_key, cached.fp8_weight


def _unshare_packed_state_dict(
    module: nn.Module,
    destination: dict[str, torch.Tensor],
    prefix: str,
    local_metadata: dict,
) -> None:
    """Clone packed-view tensors in ``state_dict()`` so ``safetensors`` sees disjoint storages."""
    ptrs = packed_storage_ptrs(module)
    if not ptrs:
        return
    for key, value in destination.items():
        if key.startswith(prefix) and type(value) is torch.Tensor and value.untyped_storage().data_ptr() in ptrs:
            destination[key] = value.clone()


def _apply_and_clear_packed(self: nn.Module, fn, *args, **kwargs):
    """Restore FP8 bases before ``_apply`` and drop dense packed caches afterwards so device/dtype moves stay clean."""
    restore_packed_base_weights(self)
    ptrs = packed_storage_ptrs(self)
    orig_apply = getattr(self, _ORIG_APPLY_ATTR, None)
    if orig_apply is not None:
        result = orig_apply(self, fn, *args, **kwargs)
    else:
        result = type(self)._apply(self, fn, *args, **kwargs)
    if ptrs:
        with torch.inference_mode(False), torch.no_grad():
            for param in self.parameters():
                if type(param.data) is torch.Tensor and param.data.untyped_storage().data_ptr() in ptrs:
                    param.data = param.data.clone()
        for attr in _registered_cache_attrs(self):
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

                def _call_existing(_self, fn, *args, **kwargs):
                    return existing(fn, *args, **kwargs)

                setattr(owner, _ORIG_APPLY_ATTR, _call_existing)
        owner._apply = types.MethodType(_apply_and_clear_packed, owner)
        setattr(owner, _APPLY_HOOK_ATTR, True)


def _fp8_base_state_dict_hook(
    module: nn.Module,
    destination: dict[str, torch.Tensor],
    prefix: str,
    _meta: dict,
) -> None:
    binding = module.__dict__.get(_FP8_BINDING_ATTR)
    if binding is None:
        return
    fp8_base, offset, length = binding
    key = f"{prefix}weight"
    if not fp8_base.restored and key in destination and module.weight.numel() == 0:
        destination[key] = fp8_base.fp8_weight.dequantize(offset, length, out_dtype=fp8_base.fp8_weight.orig_dtype)


def _fp8_base_load_pre_hook(module: nn.Module, *_args) -> None:
    binding = module.__dict__.get(_FP8_BINDING_ATTR)
    if binding is not None:
        fp8_base = binding[0]
        if not fp8_base.restored:
            _detach_fp8_base(fp8_base, overwrite_weights=True)


def _fp8_base_fallback_forward(self_base: nn.Linear, x_in: torch.Tensor) -> torch.Tensor:
    binding = self_base.__dict__.get(_FP8_BINDING_ATTR)
    if binding is not None:
        fp8_base, offset, length = binding
        if not fp8_base.restored and self_base.weight.numel() == 0:
            w_deq = fp8_base.fp8_weight.dequantize(offset, length, out_dtype=fp8_base.fp8_weight.orig_dtype)
            return F.linear(x_in, w_deq, self_base.bias)
    return F.linear(x_in, self_base.weight, self_base.bias)


def _fp8_base_apply(self_base: nn.Linear, fn, *args, **kwargs):
    binding = self_base.__dict__.get(_FP8_BINDING_ATTR)
    if binding is not None:
        fp8_base = binding[0]
        if not fp8_base.restored:
            _detach_fp8_base(fp8_base, overwrite_weights=True)
    return self_base._apply(fn, *args, **kwargs)


def _fp8_proj_merge(self_proj: LoraLinear, *args, **kwargs):
    fp8_base = self_proj.__dict__.get(_FP8_BINDING_ATTR)
    if isinstance(fp8_base, FrozenFP8PackedBase) and not fp8_base.restored:
        _detach_fp8_base(fp8_base, overwrite_weights=True)
    return self_proj.merge(*args, **kwargs)


def _install_fp8_lifecycle_hooks(fp8_base: FrozenFP8PackedBase) -> None:
    """Attach closure-free (deepcopy-safe) ``state_dict``, ``load_state_dict``, ``_apply``, ``forward`` and
    ``proj.merge`` safety hooks on each FP8-backed projection."""
    offset = 0
    for proj, linear, out_f in zip(fp8_base.projs, fp8_base.bases, fp8_base.out_dims, strict=True):
        linear.__dict__[_FP8_BINDING_ATTR] = (fp8_base, offset, out_f)
        offset += out_f

        fp8_base.hook_handles.append(linear.register_state_dict_post_hook(_fp8_base_state_dict_hook))
        fp8_base.hook_handles.append(linear.register_load_state_dict_pre_hook(_fp8_base_load_pre_hook))

        had_fwd = "forward" in linear.__dict__
        fp8_base.orig_base_forwards.append((had_fwd, linear.__dict__.get("forward")))
        linear.forward = types.MethodType(_fp8_base_fallback_forward, linear)

        had_apply = "_apply" in linear.__dict__
        fp8_base.orig_base_applies.append((had_apply, linear.__dict__.get("_apply")))
        linear._apply = types.MethodType(_fp8_base_apply, linear)

        if type(proj) is LoraLinear:
            proj.__dict__[_FP8_BINDING_ATTR] = fp8_base
            had_merge = "merge" in proj.__dict__
            fp8_base.orig_proj_merges.append((had_merge, proj.__dict__.get("merge")))
            proj.merge = types.MethodType(_fp8_proj_merge, proj)
        else:
            fp8_base.orig_proj_merges.append((False, None))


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


def _validate_projection_modules(projs: tuple[nn.Module, ...]) -> tuple[list[nn.Linear], list[bool]] | None:
    """Validate that every projection is an unhooked, unmerged, non-FSDP ``nn.Linear`` or ``LoraLinear`` with a plain
    bias-free ``nn.Linear`` base."""
    bases: list[nn.Linear] = []
    is_lora_flags: list[bool] = []
    for proj in projs:
        if type(proj) is nn.Linear:
            base = proj
            is_lora = False
        elif type(proj) is LoraLinear:
            if (
                has_module_hooks(proj)
                or getattr(proj, "merged", False)
                or getattr(proj, "disable_adapters", False)
                or getattr(proj, "fan_in_fan_out", False)
                or is_fsdp_module(proj)
                or any(adapter in proj.lora_variant for adapter in proj.active_adapters)
            ):
                return None
            base = proj.base_layer
            is_lora = True
        else:
            return None

        if type(base) is not nn.Linear or base.bias is not None or has_module_hooks(base) or is_fsdp_module(base):
            return None
        bases.append(base)
        is_lora_flags.append(is_lora)
    return bases, is_lora_flags


def _can_use_fp8(
    mode: FrozenFP8BaseMode,
    device: torch.device,
    dtype: torch.dtype,
    total_out: int,
    in_features: int,
    *,
    require_cuda: bool,
) -> bool:
    if mode == "off" or dtype not in FP8_SUPPORTED_DTYPES:
        return False
    if total_out <= 0 or in_features <= 0:
        return False
    if total_out % FP8_DIM_ALIGNMENT != 0 or in_features % FP8_DIM_ALIGNMENT != 0:
        return False
    if device.type == "cuda":
        return supports_frozen_fp8_device(device)
    return not require_cuda


def resolve_packable_projections(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    require_cuda: bool = True,
    fp8_mode: FrozenFP8BaseMode | None = None,
) -> tuple[torch.Tensor | FrozenFP8PackedBase, tuple[int, ...], list[bool]] | None:
    """Validate frozen unhooked base weights and lazily pack (or row-wise FP8-quantize) them once in-place."""
    if not projs or is_fsdp_module(owner):
        return None
    mode = frozen_fp8_base_mode() if fp8_mode is None else fp8_mode

    cached = getattr(owner, cache_attr, None)
    if isinstance(cached, FrozenFP8PackedBase):
        if cached.restored or cached.projs != projs:
            if not cached.restored:
                _detach_fp8_base(cached, overwrite_weights=True)
            elif getattr(owner, cache_attr, None) is cached:
                delattr(owner, cache_attr)
        else:
            # If the user flipped a base weight trainable or replaced its tensor, restore/detach before checking guards.
            fp8_w = cached.fp8_weight
            device = fp8_w.device
            dtype = fp8_w.orig_dtype
            needs_detach = False
            flipped_trainable = False
            for base in cached.bases:
                w = base.weight
                if w.requires_grad:
                    flipped_trainable = True
                    break
                if (
                    mode == "off"
                    or type(w) is not nn.Parameter
                    or type(w.data) is not torch.Tensor
                    or w.is_inference()
                    or w.shape != (0,)
                    or w.device != device
                    or w.dtype != dtype
                ):
                    needs_detach = True
                    break
            if flipped_trainable:
                _detach_fp8_base(cached, overwrite_weights=True)
                return None
            if needs_detach:
                _detach_fp8_base(cached, overwrite_weights=True)
            else:
                validated = _validate_projection_modules(projs)
                if validated is None:
                    return None
                bases, is_lora_flags = validated
                if len(bases) != len(cached.bases) or any(
                    b is not cb for b, cb in zip(bases, cached.bases, strict=True)
                ):
                    _detach_fp8_base(cached, overwrite_weights=True)
                    return None
                if require_cuda and device.type != "cuda":
                    return None
                if x.device != device or x.dtype != dtype:
                    return None
                if torch.is_autocast_enabled(device.type) and torch.get_autocast_dtype(device.type) != dtype:
                    return None
                if x.ndim < 1 or x.shape[-1] != cached.in_features:
                    return None
                cached.mode = mode
                if mode != "fp8_bwd":
                    fp8_w.clear_col_major_cache()
                return cached, cached.out_dims, is_lora_flags

    validated = _validate_projection_modules(projs)
    if validated is None:
        return None
    bases, is_lora_flags = validated

    for base in bases:
        w = base.weight
        if (
            type(w) is not nn.Parameter
            or type(w.data) is not torch.Tensor
            or w.is_inference()
            or w.requires_grad
            or w.ndim != 2
            or w.shape != (base.out_features, base.in_features)
            or not w.is_contiguous()
        ):
            return None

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

    # FP8 row-wise frozen base path: quantize slice-by-slice and release BF16/FP16 weight storages.
    if _can_use_fp8(mode, device, dtype, total_out, in_features, require_cuda=require_cuda):
        prior_packed = getattr(owner, cache_attr, None)
        already_packed_dense = _packed_weight_matches(prior_packed, bases, out_dims, in_features, device, dtype)
        if not already_packed_dense:
            if type(prior_packed) is torch.Tensor:
                _unshare_dense_packed_tensor(owner, prior_packed)
                delattr(owner, cache_attr)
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

        with torch.inference_mode(False), torch.no_grad():
            if already_packed_dense and isinstance(prior_packed, torch.Tensor):
                fp8_weight = FrozenFP8Weight.from_tensor(prior_packed)
                delattr(owner, cache_attr)
            else:
                fp8_weight = FrozenFP8Weight.from_slices([base.weight.data for base in bases])
            for base in bases:
                base.weight.data = torch.empty((0,), device=device, dtype=dtype)

        fp8_base = FrozenFP8PackedBase(
            owner=owner,
            cache_attr=cache_attr,
            fp8_weight=fp8_weight,
            mode=mode,
            projs=projs,
            bases=tuple(bases),
            out_dims=out_dims,
            in_features=in_features,
        )
        setattr(owner, cache_attr, fp8_base)
        _record_cache_attr(owner, cache_attr)
        register_packed_lifecycle_hooks(owner)
        _install_fp8_lifecycle_hooks(fp8_base)
        return fp8_base, out_dims, is_lora_flags

    # Single-projection dense path needs no packing copy or aliasing hooks.
    if len(bases) == 1:
        return bases[0].weight.data, out_dims, is_lora_flags

    packed = getattr(owner, cache_attr, None)
    if not _packed_weight_matches(packed, bases, out_dims, in_features, device, dtype):
        if type(packed) is torch.Tensor:
            _unshare_dense_packed_tensor(owner, packed)
        if hasattr(owner, cache_attr):
            delattr(owner, cache_attr)
        seen_storages = set()
        for base in bases:
            w = base.weight
            storage = w.untyped_storage()
            if w.storage_offset() != 0 or storage.nbytes() != w.numel() * w.element_size():
                return None
            storage_ptr = storage.data_ptr()
            if storage_ptr in seen_storages:
                return None
            seen_storages.add(storage_ptr)

        with torch.inference_mode(False), torch.no_grad():
            packed = torch.empty((total_out, in_features), device=device, dtype=dtype)
            offset = 0
            for base, out_f in zip(bases, out_dims, strict=True):
                target = packed.narrow(0, offset, out_f)
                target.copy_(base.weight.data)
                base.weight.data = target
                offset += out_f
        setattr(owner, cache_attr, packed)
        _record_cache_attr(owner, cache_attr)
        register_packed_lifecycle_hooks(owner)

    assert isinstance(packed, torch.Tensor)
    return packed, out_dims, is_lora_flags


def _resolve_fused_dropout_p(dropout: nn.Module) -> float | None:
    """Effective dropout probability when ``dropout`` is an unhooked ``Identity`` or out-of-place ``Dropout``,
    else ``None``."""
    if has_module_hooks(dropout):
        return None
    if type(dropout) is nn.Identity:
        return 0.0
    if type(dropout) is nn.Dropout and not dropout.inplace:
        if not dropout.training or dropout.p == 0.0:
            return 0.0
        p = float(dropout.p)
        return p if 0.0 <= p < 1.0 else None
    return None


def _is_plain_lora_linear(
    module: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    *,
    allow_fp32_autocast: bool = False,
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
    w_dtype = module.weight.dtype
    return w_dtype == dtype or (allow_fp32_autocast and w_dtype == torch.float32)


def forward_packed_projections(
    x: torch.Tensor,
    packed_base: torch.Tensor | FrozenFP8PackedBase,
    projs: tuple[nn.Module, ...],
    out_dims: tuple[int, ...],
    is_lora_flags: list[bool],
    *,
    x_source: tuple | None = None,
) -> torch.Tensor:
    """Compute one packed (or standalone) frozen base GEMM plus per-projection PEFT LoRA deltas with exact parity."""
    extra_deltas: dict[int, torch.Tensor] | None = None
    if isinstance(packed_base, FrozenFP8PackedBase):
        device = packed_base.fp8_weight.device
        dtype = packed_base.fp8_weight.orig_dtype
    else:
        device = packed_base.device
        dtype = packed_base.dtype

    autocast_active = (
        dtype in (torch.bfloat16, torch.float16)
        and torch.is_autocast_enabled(device.type)
        and torch.get_autocast_dtype(device.type) == dtype
    )

    entries: list[tuple[int, int, float, LoraLinear, nn.Module, nn.Module, nn.Module]] = []
    fused_candidates: list[tuple[int, int, float, LoraLinear, nn.Linear, nn.Linear, nn.Module]] = []
    fallback_candidates: list[tuple[int, int, float, LoraLinear, nn.Module, nn.Module, nn.Module]] = []
    fused_p_set: set[float] = set()

    offset = 0
    for proj, out_f, is_lora in zip(projs, out_dims, is_lora_flags, strict=True):
        if is_lora:
            assert isinstance(proj, LoraLinear)
            lora_a_keys = proj.lora_A.keys()
            for active_adapter in proj.active_adapters:
                if active_adapter not in lora_a_keys:
                    continue
                lora_a = proj.lora_A[active_adapter]
                lora_b = proj.lora_B[active_adapter]
                dropout = proj.lora_dropout[active_adapter]
                scaling = float(proj.scaling[active_adapter])
                entry = (offset, out_f, scaling, proj, lora_a, lora_b, dropout)
                entries.append(entry)
                eff_p = _resolve_fused_dropout_p(dropout)
                if (
                    eff_p is not None
                    and _is_plain_lora_linear(lora_a, device, dtype, allow_fp32_autocast=autocast_active)
                    and _is_plain_lora_linear(lora_b, device, dtype, allow_fp32_autocast=autocast_active)
                    and lora_b.weight.shape == (out_f, lora_a.weight.shape[0])
                ):
                    fused_candidates.append((offset, out_f, scaling, proj, lora_a, lora_b, dropout))
                    fused_p_set.add(eff_p)
                else:
                    fallback_candidates.append(entry)
        offset += out_f

    use_fused = False
    fused_p = 0.0
    fused_chunks: list[list[tuple[int, int, float, LoraLinear, nn.Linear, nn.Linear, nn.Module]]] = []
    if (
        len(fused_candidates) >= 1
        and len(fused_p_set) == 1
        and type(x.data) is torch.Tensor
        and x.device == device
        and x.dtype == dtype
    ):
        fused_p = next(iter(fused_p_set))
        x_det = x.detach()
        if x_det.ndim == 2 and x_det.stride(1) == 1:
            x_probe = x_det
        elif x_det.stride(-1) == 1:
            try:
                x_probe = x_det.view(-1, x_det.shape[-1])
            except RuntimeError:
                x_probe = x_det.new_empty((0, x_det.shape[-1]))
        else:
            x_probe = x_det.new_empty((0, x_det.shape[-1]))
        fused_chunks = [
            fused_candidates[i : i + _MAX_FUSED_LORA_BRANCHES]
            for i in range(0, len(fused_candidates), _MAX_FUSED_LORA_BRANCHES)
        ]
        use_fused = all(
            supports_fused_lora_dropout_linear(
                x_probe,
                tuple(cand[4].weight for cand in chunk),
                fused_p,
                allow_fp32_weights=autocast_active,
            )
            for chunk in fused_chunks
        )

    if use_fused:
        primary_chunk = fused_chunks[0]
        fused_specs = tuple((off, out_f, scaling) for off, out_f, scaling, *_ in primary_chunk)
        fused_weights: list[torch.Tensor] = []
        for _, _, _, _, lora_a, lora_b, _ in primary_chunk:
            fused_weights.append(lora_a.weight)
            fused_weights.append(lora_b.weight)

        if len(fused_chunks) > 1:
            extra_deltas = {}
            x_2d = x.reshape(-1, x.shape[-1]) if x.stride(-1) == 1 else x.contiguous().reshape(-1, x.shape[-1])
            for chunk in fused_chunks[1:]:
                w_a_ins = tuple(c[4].weight if c[4].weight.dtype == dtype else c[4].weight.to(dtype) for c in chunk)
                if fused_p == 0.0:
                    h_a_list = tuple(F.linear(x_2d, w_a) for w_a in w_a_ins)
                else:
                    h_a_list = fused_dropout_lora_a_group(x_2d, w_a_ins, p=fused_p, training=True)
                for (off, out_f, scaling, _proj, _lora_a, lora_b, _dropout), h_a in zip(chunk, h_a_list, strict=True):
                    w_b_in = lora_b.weight if lora_b.weight.dtype == dtype else lora_b.weight.to(dtype)
                    delta = F.linear(h_a, w_b_in).view(*x.shape[:-1], out_f)
                    if scaling != 1.0:
                        delta = delta * scaling
                    extra_deltas[off] = extra_deltas[off] + delta if off in extra_deltas else delta

        for off, _, scaling, proj, lora_a, lora_b, dropout in fallback_candidates:
            if extra_deltas is None:
                extra_deltas = {}
            x_in = proj._cast_input_dtype(x, lora_a.weight.dtype)
            delta = (lora_b(lora_a(dropout(x_in))) * scaling).to(dtype)
            extra_deltas[off] = extra_deltas[off] + delta if off in extra_deltas else delta

        if isinstance(packed_base, FrozenFP8PackedBase):
            if x_source is not None:
                out = FrozenFP8LinearWithFusedLoRA.apply(
                    x, packed_base.fp8_weight, packed_base.mode, fused_specs, fused_p, *fused_weights, x_source
                )
            else:
                out = FrozenFP8LinearWithFusedLoRA.apply(
                    x, packed_base.fp8_weight, packed_base.mode, fused_specs, fused_p, *fused_weights
                )
        elif x_source is not None:
            out = PackedLinearWithFusedLoRA.apply(x, packed_base, fused_specs, fused_p, *fused_weights, x_source)
        else:
            out = PackedLinearWithFusedLoRA.apply(x, packed_base, fused_specs, fused_p, *fused_weights)
    else:
        lora_specs: list[tuple[int, int, float]] = []
        lora_pairs: list[torch.Tensor] = []
        for off, out_f, scaling, proj, lora_a, lora_b, dropout in entries:
            x_in = proj._cast_input_dtype(x, lora_a.weight.dtype)
            h_a = lora_a(dropout(x_in))
            can_addmm = _is_plain_lora_linear(lora_b, device, dtype) and h_a.dtype == dtype and h_a.device == device
            if can_addmm:
                lora_specs.append((off, out_f, scaling))
                lora_pairs.append(h_a)
                lora_pairs.append(lora_b.weight)
            else:
                if extra_deltas is None:
                    extra_deltas = {}
                delta = (lora_b(h_a) * scaling).to(dtype)
                extra_deltas[off] = extra_deltas[off] + delta if off in extra_deltas else delta

        if isinstance(packed_base, FrozenFP8PackedBase):
            out = FrozenFP8LinearWithLoRA.apply(
                x, packed_base.fp8_weight, packed_base.mode, tuple(lora_specs), *lora_pairs
            )
        elif lora_specs:
            out = PackedLinearWithLoRA.apply(x, packed_base, tuple(lora_specs), *lora_pairs)
        else:
            out = F.linear(x, packed_base)

    if extra_deltas:
        parts = []
        offset = 0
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
    fp8_mode: FrozenFP8BaseMode | None = None,
    x_source: tuple | None = None,
) -> torch.Tensor | None:
    """Resolve and execute a packed or standalone frozen-base projection group, or return ``None`` if ineligible."""
    packed_info = resolve_packable_projections(
        owner, cache_attr, projs, x, require_cuda=require_cuda, fp8_mode=fp8_mode
    )
    if packed_info is None:
        return None
    packed_base, out_dims, is_lora_flags = packed_info
    return forward_packed_projections(x, packed_base, projs, out_dims, is_lora_flags, x_source=x_source)
