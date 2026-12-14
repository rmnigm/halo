"""Packing, FP8 quantization and restoration of frozen plain and PEFT LoRA projections."""

from __future__ import annotations

import functools
import types
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import batched
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import Tensor

from halo.env import frozen_fp8_base_enabled, is_accelerate_fsdp_launch
from halo.kernels.frozen_lora_linear import (
    FP8_DIM_ALIGNMENT,
    FP8_SUPPORTED_DTYPES,
    FrozenFP8Weight,
    FrozenLinearWithFusedLoRA,
    FrozenLinearWithLoRA,
    capture_lora_b_handoff,
    is_fp8_only_input,
    supports_frozen_fp8_device,
)
from halo.kernels.lora_dropout_linear import (
    MAX_FUSED_LORA_BRANCHES,
    SUPPORTED_DTYPES,
    as_2d_row_major,
    fused_dropout_lora_a_group,
    supports_fused_lora_dropout_linear,
    try_view_2d_row_major,
)

FSDP_WRAPPED_ATTR = "_halo_fsdp_wrapped"
_CACHE_ATTRS_FIELD = "_halo_packed_cache_attrs"
_QUANTIZED_BINDING_ATTR = "_halo_quantized_binding"
_ORIG_APPLY_ATTR = "_halo_packed_orig_apply"


class _Branch(NamedTuple):
    spec: tuple[int, int, float]
    proj: LoraLinear
    name: str
    a: nn.Linear
    b: nn.Linear
    drop: nn.Module


@dataclass(slots=True)
class _DispatchPlan:
    autocast: bool
    p: float
    specs: tuple
    weights: tuple
    overflow: tuple
    adapters: tuple
    guards: tuple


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
    base_weights: tuple[nn.Parameter, ...] = ()
    orig_methods: list[tuple[nn.Module, str, object, object]] = field(default_factory=list)
    hook_handles: list[object] = field(default_factory=list)
    dispatch_plan: _DispatchPlan | None = field(default=None, repr=False, compare=False)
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
    """True when ``module`` is FSDP-managed or carries PyTorch FSDP2's ``FSDPModule`` in its MRO."""
    return (
        getattr(module, "_is_fsdp_managed_module", False)
        or getattr(module, FSDP_WRAPPED_ATTR, False)
        or is_accelerate_fsdp_launch()
        or _is_fsdp_type(type(module))
    )


def _cache_attrs(owner: nn.Module) -> tuple[str, ...]:
    return tuple(owner.__dict__.get(_CACHE_ATTRS_FIELD, ()))


def _packed_storage_ptrs(module: nn.Module) -> set[int]:
    return {
        packed.untyped_storage().data_ptr()
        for attr in _cache_attrs(module)
        if type(packed := getattr(module, attr, None)) is Tensor
    }


def _detach_quantized_base(qb: FrozenQuantizedPackedBase) -> None:
    if qb.restored:
        return
    qb.weight.clear_col_major_cache()
    with torch.inference_mode(False), torch.no_grad():
        offset = 0
        for base, width in zip(qb.bases, qb.out_dims, strict=True):
            if not base.weight.numel():
                base.weight.data = qb.weight.dequantize(offset, width)
            offset += width
    qb.restored, qb.dispatch_plan = True, None
    for handle in qb.hook_handles:
        handle.remove()
    qb.hook_handles.clear()
    for mod, name, original, installed in qb.orig_methods:
        if getattr(mod.__dict__.get(name), "__func__", None) is installed:
            if original is None:
                mod.__dict__.pop(name)
            else:
                mod.__dict__[name] = original
        mod.__dict__.pop(_QUANTIZED_BINDING_ATTR, None)
    qb.orig_methods.clear()
    if getattr(qb.owner, qb.cache_attr, None) is qb:
        delattr(qb.owner, qb.cache_attr)


def _active_bases(owner: nn.Module, attrs):
    for attr in attrs:
        base = getattr(owner, attr, None)
        if isinstance(base, FrozenQuantizedPackedBase) and not base.restored:
            yield attr, base


def restore_packed_base_weights(owner: nn.Module, cache_attr: str | None = None) -> int:
    """Dequantize packed base weights into their original dtype and remove quantization caches and hooks."""
    restored = 0
    for _, base in _active_bases(owner, (cache_attr,) if cache_attr is not None else _cache_attrs(owner)):
        _detach_quantized_base(base)
        restored += 1
    return restored


def restore_all_packed_base_weights(model: nn.Module) -> int:
    """Dequantize all packed base weights and remove their caches and hooks; return the bundle count."""
    return sum(restore_packed_base_weights(module) for module in model.modules())


def _clone_aliasing_params(owner: nn.Module, ptrs: set[int]) -> None:
    with torch.inference_mode(False), torch.no_grad():
        for p in owner.parameters():
            if type(p.data) is Tensor and p.untyped_storage().data_ptr() in ptrs:
                p.data = p.data.clone()


def iter_frozen_fp8_weights(model: nn.Module) -> Iterator[tuple[str, FrozenFP8Weight]]:
    """Yield ``(owner_key, fp8_weight)`` for every active FP8-backed packed projection in deterministic order."""
    seen: set[int] = set()
    for name, module in model.named_modules():
        for attr, cached in _active_bases(module, sorted(_cache_attrs(module))):
            if (wid := id(cached.weight)) not in seen:
                seen.add(wid)
                yield (f"{name}.{attr}" if name else attr), cached.weight


def _unshare_packed_state_dict(module: nn.Module, dest: dict[str, Tensor], prefix: str, _meta: dict) -> None:
    if not (ptrs := _packed_storage_ptrs(module)):
        return
    for key, val in dest.items():
        if key.startswith(prefix) and type(val) is Tensor and val.untyped_storage().data_ptr() in ptrs:
            dest[key] = val.clone()


def _apply_and_clear_packed(self: nn.Module, fn, *args, **kwargs):
    restore_packed_base_weights(self)
    ptrs = _packed_storage_ptrs(self)
    result = getattr(self, _ORIG_APPLY_ATTR)(fn, *args, **kwargs)
    if ptrs:
        _clone_aliasing_params(self, ptrs)
        for attr in _cache_attrs(self):
            if type(getattr(self, attr, None)) is Tensor:
                delattr(self, attr)
    return result


def _store_cache(owner: nn.Module, cache_attr: str, value: object) -> None:
    if _CACHE_ATTRS_FIELD not in owner.__dict__:
        owner.register_state_dict_post_hook(_unshare_packed_state_dict)
        setattr(owner, _ORIG_APPLY_ATTR, owner._apply)
        owner._apply = types.MethodType(_apply_and_clear_packed, owner)
    owner.__dict__.setdefault(_CACHE_ATTRS_FIELD, set()).add(cache_attr)
    setattr(owner, cache_attr, value)


def _detach_bound(module: nn.Module, *_args) -> None:
    if binding := module.__dict__.get(_QUANTIZED_BINDING_ATTR):
        _detach_quantized_base(binding[0])


def _bound_weight(base: nn.Linear):
    if not base.weight.numel() and (binding := base.__dict__.get(_QUANTIZED_BINDING_ATTR)):
        qb, offset, length = binding
        return qb.weight.dequantize(offset, length)
    return base.weight


def _quantized_state_dict_hook(module: nn.Module, dest: dict[str, Tensor], prefix: str, _meta: dict) -> None:
    if (key := f"{prefix}weight") in dest and not module.weight.numel():
        dest[key] = _bound_weight(module)


def _quantized_fallback_forward(self_base: nn.Linear, input: Tensor) -> Tensor:
    return F.linear(input, _bound_weight(self_base), self_base.bias)


def has_custom_forward(module: nn.Module) -> bool:
    """Recognize instance overrides except the fallback installed for a live packed weight."""
    attrs = module.__dict__
    if "forward" not in attrs:
        return False
    fn = attrs["forward"]
    if _QUANTIZED_BINDING_ATTR not in attrs or not isinstance(fn, types.MethodType):
        return True
    return fn.__self__ is not module or fn.__func__ is not _quantized_fallback_forward


def _quantized_apply(self_base: nn.Linear, fn, *args, **kwargs):
    _detach_bound(self_base)
    return self_base._apply(fn, *args, **kwargs)


def _quantized_merge(self_proj: LoraLinear, *args, **kwargs):
    _detach_bound(self_proj)
    return self_proj.merge(*args, **kwargs)


def _install_quantized_hooks(qb: FrozenQuantizedPackedBase) -> None:
    def _override(mod: nn.Module, name: str, fn) -> None:
        qb.orig_methods.append((mod, name, mod.__dict__.get(name), fn))
        setattr(mod, name, types.MethodType(fn, mod))

    offset = 0
    for proj, linear, out_f in zip(qb.projs, qb.bases, qb.out_dims, strict=True):
        linear.__dict__[_QUANTIZED_BINDING_ATTR] = (qb, offset, out_f)
        offset += out_f
        qb.hook_handles.append(linear.register_state_dict_post_hook(_quantized_state_dict_hook))
        qb.hook_handles.append(linear.register_load_state_dict_pre_hook(_detach_bound))
        _override(linear, "forward", _quantized_fallback_forward)
        _override(linear, "_apply", _quantized_apply)
        if type(proj) is LoraLinear:
            proj.__dict__[_QUANTIZED_BINDING_ATTR] = linear.__dict__[_QUANTIZED_BINDING_ATTR]
            _override(proj, "merge", _quantized_merge)


def _packed_weight_matches(packed, bases, dims, in_f, dev, dt) -> bool:
    if type(packed) is not Tensor or packed.device != dev or packed.dtype != dt or not packed.is_contiguous():
        return False
    return packed.shape == (sum(dims), in_f) and all(
        base.weight.data_ptr() == view.data_ptr() and base.weight.untyped_storage().data_ptr() == packed.data_ptr()
        for base, view in zip(bases, packed.split(dims), strict=True)
    )


def _x_matches_base(x: Tensor, dev: torch.device, dt: torch.dtype, in_f: int, *, require_cuda: bool) -> bool:
    return (
        not (require_cuda and dev.type != "cuda")
        and (x.device, x.dtype, x.shape[-1:]) == (dev, dt, (in_f,))
        and not (torch.is_autocast_enabled(dev.type) and torch.get_autocast_dtype(dev.type) != dt)
    )


def _is_eligible_module(module: nn.Module) -> bool:
    # Exact class checks reject FSDP mixins. The launch-wide guard runs once on the owner.
    return not (
        has_module_hooks(module)
        or has_custom_forward(module)
        or getattr(module, FSDP_WRAPPED_ATTR, False)
        or getattr(module, "_is_fsdp_managed_module", False)
    )


def is_plain_projection(module: nn.Module | None) -> bool:
    """Only a bias-free linear with its original semantics can be replaced by a frozen matmul."""
    return type(module) is nn.Linear and module.bias is None and _is_eligible_module(module)


def _resolve_proj_bases(projs):
    bases, flags = [], []
    for proj in projs:
        is_lora = type(proj) is LoraLinear
        if is_lora and (
            not _is_eligible_module(proj)
            or proj.merged
            or proj.disable_adapters
            or proj.fan_in_fan_out
            or (proj.lora_variant and any(a in proj.lora_variant for a in proj.active_adapters))
        ):
            return None
        base = proj.base_layer if is_lora else proj
        if not is_plain_projection(base):
            return None
        bases.append(base)
        flags.append(is_lora)
    return tuple(bases), flags


def _can_use_fp8(dev, dt, total_out, in_f):
    if dt not in FP8_SUPPORTED_DTYPES or min(total_out, in_f) <= 0:
        return False
    aligned = total_out % FP8_DIM_ALIGNMENT == in_f % FP8_DIM_ALIGNMENT == 0
    return aligned and (dev.type != "cuda" or supports_frozen_fp8_device(dev))


def _clear_prior_and_check_storages(owner: nn.Module, cache_attr: str, bases: tuple[nn.Linear, ...]) -> bool:
    if type(prior := owner.__dict__.pop(cache_attr, None)) is Tensor:
        _clone_aliasing_params(owner, {prior.untyped_storage().data_ptr()})
    seen: set[int] = set()
    for base in bases:
        w, st = base.weight, base.weight.untyped_storage()
        if w.storage_offset() != 0 or st.nbytes() != w.nbytes or (ptr := st.data_ptr()) in seen:
            return False
        seen.add(ptr)
    # Rebinding a Parameter would also empty any tied projection registered under this owner.
    weights = {id(b.weight) for b in bases}
    return sum(id(w) in weights for _, w in owner.named_parameters(remove_duplicate=False)) <= len(weights)


def _is_frozen_weight(w, shape, dev, dt):
    return (
        type(w) is nn.Parameter
        and type(w.data) is Tensor
        and not w.is_inference()
        and not w.requires_grad
        and (w.shape, w.device, w.dtype) == (shape, dev, dt)
        and w.is_contiguous()
    )


def _materialize_packed_base(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    bases: tuple[nn.Linear, ...],
    dims: tuple[int, ...],
    in_f: int,
    cached,
    *,
    packed: bool,
    quantize: bool,
) -> Tensor | FrozenQuantizedPackedBase | None:
    if not packed and not _clear_prior_and_check_storages(owner, cache_attr, bases):
        return None
    with torch.inference_mode(False), torch.no_grad():
        weights = tuple(b.weight for b in bases)
        if quantize:
            weight = FrozenFP8Weight.from_tensor(cached) if packed else FrozenFP8Weight.from_slices(weights)
            for w in weights:
                w.data = w.new_empty((0,))
            cached = FrozenQuantizedPackedBase(owner, cache_attr, weight, projs, bases, dims, in_f, weights)
            _install_quantized_hooks(cached)
        elif not packed:
            cached = torch.cat(weights)
            for w, view in zip(weights, cached.split(dims), strict=True):
                w.data = view
        else:
            return cached
    _store_cache(owner, cache_attr, cached)
    return cached


def resolve_packable_projections(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: Tensor,
    *,
    require_cuda: bool = True,
    use_fp8: bool | None = None,
) -> tuple[Tensor | FrozenQuantizedPackedBase, tuple[int, ...], list[bool]] | None:
    """Validate frozen base weights and pack or FP8-quantize them, releasing their source storages."""
    if not projs or is_fsdp_module(owner):
        return None
    enabled = frozen_fp8_base_enabled() if use_fp8 is None else use_fp8
    cached = getattr(owner, cache_attr, None)
    validated = _resolve_proj_bases(projs)
    if isinstance(cached, FrozenQuantizedPackedBase):
        w = cached.weight
        dev, dt = w.device, w.orig_dtype
        same = enabled and not cached.restored and cached.projs == projs
        if (
            same
            and (validated is None or validated[0] == cached.bases)
            and all(
                b.weight is bw and _is_frozen_weight(bw, (0,), dev, dt)
                for b, bw in zip(cached.bases, cached.base_weights, strict=True)
            )
        ):
            if validated is None:
                if any(has_custom_forward(b) for b in (*projs, *cached.bases)):
                    _detach_quantized_base(cached)
                return None
            if _x_matches_base(x, dev, dt, cached.in_features, require_cuda=require_cuda):
                return cached, cached.out_dims, validated[1]
            return None
        _detach_quantized_base(cached)
        cached = None
    if validated is None:
        return None
    bases, flags = validated
    first, in_f = bases[0].weight, bases[0].in_features
    dev, dt = first.device, first.dtype
    if (
        dt not in SUPPORTED_DTYPES
        or not _x_matches_base(x, dev, dt, in_f, require_cuda=require_cuda)
        or not all(_is_frozen_weight(b.weight, (b.out_features, in_f), dev, dt) for b in bases)
    ):
        return None
    dims = tuple(b.out_features for b in bases)
    quantize = enabled and _can_use_fp8(dev, dt, sum(dims), in_f)
    if len(bases) == 1 and not quantize:
        return first.data, dims, flags
    packed = _packed_weight_matches(cached, bases, dims, in_f, dev, dt)
    materialized = _materialize_packed_base(
        owner, cache_attr, projs, bases, dims, in_f, cached, packed=packed, quantize=quantize
    )
    return None if materialized is None else (materialized, dims, flags)


def _resolve_fused_dropout_p(dropout: nn.Module) -> float | None:
    if has_module_hooks(dropout) or has_custom_forward(dropout):
        return None
    if type(dropout) is nn.Identity:
        return 0.0
    if type(dropout) is nn.Dropout and not dropout.inplace:
        p = float(dropout.p) if dropout.training else 0.0
        return p if 0.0 <= p < 1.0 else None
    return None


def _is_plain_lora_linear(mod, dev, dt, *, allow_fp32_autocast=False, guard=None) -> bool:
    if not is_plain_projection(mod):
        return False
    w = mod.weight
    if type(w) is not nn.Parameter or type(w.data) is not Tensor or w.device != dev:
        return False
    if guard is not None:
        weight, dtype, shape, stride = guard
        return w is weight and w.dtype == dtype and w.shape == shape and w.stride() == stride
    return w.ndim == 2 and w.stride(1) == 1 and (w.dtype == dt or (allow_fp32_autocast and w.dtype == torch.float32))


def _weight_guard(layer):
    w = layer.weight
    return w, w.dtype, w.shape, w.stride()


def _cached_dispatch_matches(plan: _DispatchPlan, autocast_active, x, dev, dt, in_f) -> bool:
    if plan.autocast != autocast_active or type(x.data) is not Tensor or (x.device, x.dtype) != (dev, dt):
        return False
    if x.shape[-1:] != (in_f,) or any(p.active_adapters != names for p, names in plan.adapters):
        return False
    for branch, a_guard, b_guard, training, prob in plan.guards:
        spec, proj, name, a, b, drop = branch
        if (
            proj.lora_A._modules.get(name) is not a
            or proj.lora_B._modules.get(name) is not b
            or proj.lora_dropout._modules.get(name) is not drop
            or float(proj.scaling[name]) != spec[2]
            or drop.training != training
            or getattr(drop, "p", None) != prob
            or _resolve_fused_dropout_p(drop) != plan.p
            or not _is_plain_lora_linear(a, dev, dt, guard=a_guard)
            or not _is_plain_lora_linear(b, dev, dt, guard=b_guard)
        ):
            return False
    return True


def can_consume_fp8_only_input(packed_base, x_probe: Tensor) -> bool:
    """Only a live, fully fused plan can consume the activation without its dense values."""
    if not isinstance(packed_base, FrozenQuantizedPackedBase) or packed_base.restored:
        return False
    plan = packed_base.dispatch_plan
    if plan is None or plan.overflow or not x_probe.is_cuda or x_probe.ndim < 2 or not x_probe.numel():
        return False
    dev, dt = packed_base.weight.device, packed_base.weight.orig_dtype
    autocast = torch.is_autocast_enabled(dev.type)
    if autocast and torch.get_autocast_dtype(dev.type) != dt:
        return False
    return _cached_dispatch_matches(plan, autocast, x_probe, dev, dt, packed_base.in_features)


def _add_extra_deltas(out, deltas, dims):
    if not deltas:
        return out
    parts = []
    offset = 0
    for width in dims:
        parts.append(deltas[offset] if offset in deltas else out.new_zeros((*out.shape[:-1], width)))
        offset += width
    return out + torch.cat(parts, dim=-1)


def _accumulate(deltas, offset, value):
    deltas[offset] = deltas[offset] + value if offset in deltas else value


def _run_fused_plan(x, base, dims, plan, source, prequant):
    deltas = {}
    if plan.overflow:
        x2 = as_2d_row_major(x)
        for group in plan.overflow:
            weights = tuple(br.a.weight.to(x.dtype) for br in group)
            activations = (
                fused_dropout_lora_a_group(x2, weights, p=plan.p, training=True)
                if plan.p
                else tuple(F.linear(x2, w) for w in weights)
            )
            for br, ha in zip(group, activations, strict=True):
                offset, width, scale = br.spec
                delta = F.linear(ha, br.b.weight.to(x.dtype)).view(*x.shape[:-1], width)
                _accumulate(deltas, offset, delta if scale == 1.0 else delta * scale)
    with capture_lora_b_handoff(None) if deltas else nullcontext():
        out = FrozenLinearWithFusedLoRA.apply_validated(x, base, plan.specs, plan.p, *plan.weights, source, prequant)
    return _add_extra_deltas(out, deltas, dims)


def _build_dispatch_plan(branches, x, dev, dt, autocast, adapters):
    if type(x.data) is not Tensor or x.device != dev or x.dtype != dt:
        return None, branches
    candidates, fallback, probs = [], [], set()
    for br in branches:
        if (
            (p := _resolve_fused_dropout_p(br.drop)) is not None
            and _is_plain_lora_linear(br.a, dev, dt, allow_fp32_autocast=autocast)
            and _is_plain_lora_linear(br.b, dev, dt, allow_fp32_autocast=autocast)
            and br.b.weight.shape == (br.spec[1], br.a.weight.shape[0])
        ):
            candidates.append(br)
            probs.add(p)
        else:
            fallback.append(br)
    if len(probs) != 1:
        return None, branches
    p = probs.pop()
    probe = try_view_2d_row_major(x.detach())
    if probe is None:
        probe = x.new_empty((0, x.shape[-1]))
    groups = tuple(batched(candidates, MAX_FUSED_LORA_BRANCHES))
    if not all(
        supports_fused_lora_dropout_linear(probe, tuple(br.a.weight for br in group), p, allow_fp32_weights=autocast)
        for group in groups
    ):
        return None, branches
    specs = tuple(br.spec for br in groups[0])
    weights = tuple(w for br in groups[0] for w in (br.a.weight, br.b.weight))
    guards = tuple(
        (br, _weight_guard(br.a), _weight_guard(br.b), br.drop.training, getattr(br.drop, "p", None))
        for br in candidates
    )
    return _DispatchPlan(autocast, p, specs, weights, groups[1:], adapters, guards), fallback


def _forward_uncached_projections(
    x: Tensor,
    packed_base: Tensor | FrozenQuantizedPackedBase,
    base: Tensor | FrozenFP8Weight,
    quantized: bool,
    projs: tuple[nn.Module, ...],
    out_dims: tuple[int, ...],
    is_lora_flags: Sequence[bool],
    dev: torch.device,
    dt: torch.dtype,
    autocast: bool,
    x_source: tuple | None,
    prequant_fp8: tuple[Tensor, Tensor] | None,
) -> Tensor:
    branches, adapters, offset = [], [], 0
    for proj, width, is_lora in zip(projs, out_dims, is_lora_flags, strict=True):
        if is_lora:
            adapters.append((proj, list(proj.active_adapters)))
            for name in proj.active_adapters:
                if name in proj.lora_A:
                    spec = (offset, width, float(proj.scaling[name]))
                    branches.append(
                        _Branch(spec, proj, name, proj.lora_A[name], proj.lora_B[name], proj.lora_dropout[name])
                    )
        offset += width
    plan, fallback = _build_dispatch_plan(branches, x, dev, dt, autocast, tuple(adapters))
    if plan is not None:
        if quantized and not fallback and sum(len(names) for _, names in adapters) == len(branches):
            packed_base.dispatch_plan = plan
        # Extra adapter deltas also consume dGU and need the materialized gradient.
        with capture_lora_b_handoff(None) if fallback else nullcontext():
            out = _run_fused_plan(x, base, out_dims, plan, x_source, prequant_fp8)
    specs, pairs, deltas = [], [], {}
    for spec, proj, _, a, b, drop in fallback:
        ha = a(drop(proj._cast_input_dtype(x, a.weight.dtype)))
        if plan is None and _is_plain_lora_linear(b, dev, dt) and ha.dtype == dt and ha.device == dev:
            specs.append(spec)
            pairs.extend((ha, b.weight))
        else:
            _accumulate(deltas, spec[0], (b(ha) * spec[2]).to(dt))
    if plan is None:
        out = (
            FrozenLinearWithLoRA.apply(x, base, tuple(specs), *pairs, prequant_fp8)
            if quantized or specs
            else F.linear(x, base)
        )
    return _add_extra_deltas(out, deltas, out_dims)


def forward_packed_projections(
    x: Tensor,
    packed_base: Tensor | FrozenQuantizedPackedBase,
    projs: tuple[nn.Module, ...],
    out_dims: tuple[int, ...],
    is_lora_flags: Sequence[bool],
    *,
    x_source: tuple | None = None,
    prequant_fp8: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Run the resolved frozen GEMM with its active PEFT deltas and optional saved activation source."""
    quantized = isinstance(packed_base, FrozenQuantizedPackedBase)
    if quantized and (packed_base.restored or projs != packed_base.projs or out_dims != packed_base.out_dims):
        raise ValueError("Stale packed projection group. Resolve it again after modifying the projections.")
    if any(has_custom_forward(p) or (type(p) is LoraLinear and has_custom_forward(p.base_layer)) for p in projs):
        raise ValueError("A custom projection forward was installed after packing. Resolve the projections again.")
    if prequant_fp8 is not None and not quantized:
        raise ValueError("prequant_fp8 requires a FrozenFP8Weight consumer.")
    base = packed_base.weight if quantized else packed_base
    if is_fp8_only_input(x, prequant_fp8):
        if x_source is None or not can_consume_fp8_only_input(packed_base, x):
            raise ValueError("FP8-only input requires an x_source and a matching fused LoRA plan without overflow.")
        return _run_fused_plan(x, base, out_dims, packed_base.dispatch_plan, x_source, prequant_fp8)
    dev, dt = base.device, base.orig_dtype if quantized else base.dtype
    autocast = (
        dt in FP8_SUPPORTED_DTYPES and torch.is_autocast_enabled(dev.type) and torch.get_autocast_dtype(dev.type) == dt
    )
    if quantized and (plan := packed_base.dispatch_plan) is not None:
        if _cached_dispatch_matches(plan, autocast, x, dev, dt, packed_base.in_features):
            return _run_fused_plan(x, base, out_dims, plan, x_source, prequant_fp8)
        packed_base.dispatch_plan = None
    return _forward_uncached_projections(
        x, packed_base, base, quantized, projs, out_dims, is_lora_flags, dev, dt, autocast, x_source, prequant_fp8
    )


def run_packed_projection(
    owner: nn.Module,
    cache_attr: str,
    projs: tuple[nn.Module, ...],
    x: Tensor,
    *,
    require_cuda: bool = True,
    use_fp8: bool | None = None,
    x_source: tuple | None = None,
    prequant_fp8: tuple[Tensor, Tensor] | None = None,
    packed_info: tuple[Tensor | FrozenQuantizedPackedBase, tuple[int, ...], Sequence[bool]] | None = None,
) -> Tensor | None:
    """Resolve and execute a packed or standalone frozen-base projection group, or return ``None`` if ineligible."""
    info = packed_info or resolve_packable_projections(
        owner, cache_attr, projs, x, require_cuda=require_cuda, use_fp8=use_fp8
    )
    if info is None:
        if prequant_fp8 is not None:
            raise ValueError("prequant_fp8 requires an eligible frozen FP8 projection group.")
        return None
    base, dims, flags = info
    return forward_packed_projections(x, base, projs, dims, flags, x_source=x_source, prequant_fp8=prequant_fp8)
