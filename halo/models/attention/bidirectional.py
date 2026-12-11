"""Generic bidirectional attention hooks for LoRA and full fine-tuning across dense and hybrid decoders, without
mutating ``config.use_bidirectional_attention``."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    and_masks,
    create_bidirectional_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
    find_packed_sequence_indices,
    packed_sequence_mask_function,
)

from halo.models.attention.layout import LAYER_TYPE_KINDS, LINEAR_ATTENTION_LAYER_TYPE, AttentionKind
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    PackedDocumentMask,
    build_packed_document_bounds,
    build_packed_document_mask,
)
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.module_tree import backbone_with_layers, input_embedding_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

BidirectionalAttentionMode = Literal["bidirectional", "noncausal_full_attention"]
BIDIRECTIONAL_ATTENTION_MODES: tuple[str, ...] = get_args(BidirectionalAttentionMode)

_HOOK_ATTR = "_halo_bidirectional_attention_hook"
_HOOK_MODE_ATTR = "_halo_bidirectional_attention_mode"
_SDPA_LIKE_ATTN_IMPLS = frozenset({"sdpa", "sdpa_flex_sliding"})
_WINDOW_LAYER_TYPES = frozenset(lt for lt, kind in LAYER_TYPE_KINDS.items() if kind is AttentionKind.WINDOW)


class _BidirectionalWindowOverlay:
    """Symmetric ``|q - k| < window`` mask predicate for bidirectional sliding-window layers."""

    __slots__ = ("_window",)

    def __init__(self, sliding_window: int) -> None:
        self._window = sliding_window

    def __call__(
        self, batch_idx: torch.Tensor, head_idx: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return (q_idx - kv_idx).abs() < self._window


class _HookHandleGroup:
    """Composite removable handle for synchronized pre-hooks on composite + text backbones."""

    def __init__(self, pairs: tuple[tuple[nn.Module, Any], ...]) -> None:
        self._pairs = pairs

    def remove(self) -> None:
        for module, handle in self._pairs:
            handle.remove()
            _clear_hook_attrs(module)


def _clear_hook_attrs(module: nn.Module) -> None:
    for attr in (_HOOK_ATTR, _HOOK_MODE_ATTR):
        if hasattr(module, attr):
            delattr(module, attr)


def _remove_existing_hooks(targets: tuple[nn.Module, ...]) -> None:
    seen: set[int] = set()
    for target in targets:
        prior = getattr(target, _HOOK_ATTR, None)
        if prior is not None and id(prior) not in seen:
            seen.add(id(prior))
            prior.remove()
        _clear_hook_attrs(target)


def _resolve_hook_targets(model: nn.Module) -> tuple[nn.Module, ...]:
    """Return the unwrapped module(s) that build attention masks before decoder layers run."""
    decoder = backbone_with_layers(model)
    embed_owner = input_embedding_backbone(model)
    if decoder is None:
        return (base_transformers_model(model),)
    if embed_owner is not None and embed_owner is not decoder:
        return (embed_owner, decoder)
    return (decoder,)


def _is_sliding_attention_module(module: nn.Module) -> bool:
    return (
        getattr(module, "layer_type", None) in _WINDOW_LAYER_TYPES
        or getattr(module, "sliding_window", None) is not None
    )


def _set_decoder_attention_causality(model: nn.Module, *, full_attention_only: bool) -> int:
    """Flip decoder attention ``is_causal`` flags without touching vision towers."""
    decoder = backbone_with_layers(model) or base_transformers_model(model)
    flipped = 0
    for sub in decoder.modules():
        is_causal = getattr(sub, "is_causal", None)
        if not isinstance(is_causal, bool):
            continue
        if full_attention_only and _is_sliding_attention_module(sub):
            sub.is_causal = True
            continue
        if is_causal:
            sub.is_causal = False
            flipped += 1
    return flipped


def _reference_embeddings(
    module: nn.Module, padding: torch.Tensor, inputs_embeds: torch.Tensor | None
) -> torch.Tensor:
    if inputs_embeds is not None:
        return inputs_embeds
    first_param = next(module.parameters(), None)
    dtype = first_param.dtype if first_param is not None and first_param.is_floating_point() else torch.float32
    return torch.empty((*padding.shape, 1), device=padding.device, dtype=dtype)


def _mask_config_for_impl(cfg: Any, impl: str | None) -> Any:
    """Return a config whose ``_attn_implementation`` resolves in ``ALL_MASK_ATTENTION_FUNCTIONS``."""
    base_cfg = text_config(cfg) if cfg is not None else None
    mask_impl = "sdpa" if impl == "sdpa_flex_sliding" and impl not in ALL_MASK_ATTENTION_FUNCTIONS else impl
    if base_cfg is not None and getattr(base_cfg, "_attn_implementation", None) == mask_impl:
        return base_cfg
    raw_window = getattr(base_cfg, "sliding_window", None) if base_cfg is not None else None
    return SimpleNamespace(
        _attn_implementation=mask_impl,
        sliding_window=raw_window if isinstance(raw_window, int) else None,
        is_causal=getattr(base_cfg, "is_causal", True) if base_cfg is not None else True,
    )


def _always_true_mask(
    batch_idx: torch.Tensor, head_idx: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
) -> torch.Tensor:
    del batch_idx, head_idx, kv_idx
    return torch.ones_like(q_idx, dtype=torch.bool)


def _packed_full_mask(documents: torch.Tensor) -> torch.Tensor:
    """Each token of a padding-free row sees every token of its own document: ``[B, 1, S, S]`` from ``[B, S]`` ids."""
    return (documents[:, :, None] == documents[:, None, :])[:, None]


def _full_bidirectional_mask(
    *,
    mask_cfg: Any,
    impl: str | None,
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    padding: torch.Tensor,
    documents: torch.Tensor | None,
) -> Any:
    """Return a non-``None`` bidirectional mask so Transformers never falls back to ``create_causal_mask``."""
    if documents is not None:
        return _packed_full_mask(documents)
    if impl in _SDPA_LIKE_ATTN_IMPLS:
        return padding[:, None, None, :].bool()
    mask = create_bidirectional_mask(config=mask_cfg, inputs_embeds=embeddings, attention_mask=attention_mask)
    if mask is None:
        if impl == "flex_attention":
            return create_bidirectional_mask(
                config=mask_cfg,
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                and_mask_function=_always_true_mask,
            )
        return torch.zeros(
            (padding.size(0), 1, 1, padding.size(1)),
            dtype=embeddings.dtype,
            device=embeddings.device,
        )
    return mask


def _build_layer_type_mask(
    layer_type: str,
    *,
    mask_cfg: Any,
    text_cfg: Any,
    impl: str | None,
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    padding: torch.Tensor,
    position_ids: torch.Tensor | None,
    documents: torch.Tensor | None,
    full_attention_only: bool,
) -> Any:
    """``documents`` holds a padding-free row's per-token document ids (SDPA-like impls only); each layer type then
    keeps its attention inside the token's document."""
    kind = LAYER_TYPE_KINDS.get(layer_type)
    if kind is None:
        raise ValueError(
            f"Unsupported layer_type={layer_type!r} for bidirectional attention mask construction; "
            f"known types: {sorted(LAYER_TYPE_KINDS)}."
        )
    if kind is AttentionKind.NONE:
        if layer_type == LINEAR_ATTENTION_LAYER_TYPE:
            return create_recurrent_attention_mask(config=text_cfg, inputs_embeds=embeddings, attention_mask=padding)
        return padding
    if kind is AttentionKind.FULL:
        return _full_bidirectional_mask(
            mask_cfg=mask_cfg,
            impl=impl,
            embeddings=embeddings,
            attention_mask=attention_mask,
            padding=padding,
            documents=documents,
        )
    if kind is AttentionKind.WINDOW:
        if full_attention_only:
            # Transformers isolates a padding-free row's documents itself, off its restarting position_ids.
            return create_sliding_window_causal_mask(
                config=mask_cfg,
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                cache=None,
                position_ids=position_ids,
            )
        raw_window = getattr(text_cfg, "sliding_window", None) if text_cfg is not None else None
        and_fn: Callable[..., torch.Tensor] | None = (
            _BidirectionalWindowOverlay(raw_window) if isinstance(raw_window, int) and raw_window > 0 else None
        )
        if documents is not None:
            in_document = packed_sequence_mask_function(documents)
            and_fn = in_document if and_fn is None else and_masks(and_fn, in_document)
        return create_bidirectional_mask(
            config=mask_cfg,
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            and_mask_function=and_fn,
        )
    raise ValueError(
        f"Bidirectional attention mask construction does not support layer_type={layer_type!r} (kind={kind.value!r})."
    )


def _build_packed_layer_type_mask(
    layer_type: str,
    *,
    text_cfg: Any,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    max_len: int | None,
    embeddings: torch.Tensor,
    padding: torch.Tensor,
    full_attention_only: bool,
) -> Any:
    """Compact ``O(B * S)`` per-document mask per layer type for ``sdpa_flex_sliding``, with zero ``[S, S]``
    allocation and zero host syncs."""
    kind = LAYER_TYPE_KINDS.get(layer_type)
    if kind is None:
        raise ValueError(
            f"Unsupported layer_type={layer_type!r} for bidirectional attention mask construction; "
            f"known types: {sorted(LAYER_TYPE_KINDS)}."
        )
    if kind is AttentionKind.NONE:
        if layer_type == LINEAR_ATTENTION_LAYER_TYPE:
            return create_recurrent_attention_mask(config=text_cfg, inputs_embeds=embeddings, attention_mask=padding)
        return padding
    if kind is AttentionKind.FULL:
        return build_packed_document_mask(
            doc_start, doc_end, causal=False, sliding_window=None, cu_seqlens=cu_seqlens, max_len=max_len
        )
    if kind is AttentionKind.WINDOW:
        raw_window = getattr(text_cfg, "sliding_window", None) if text_cfg is not None else None
        window = raw_window if isinstance(raw_window, int) and raw_window > 0 else None
        if full_attention_only and window is None:
            raise ValueError("Could not find a positive sliding_window in config for sliding-window attention mask.")
        return build_packed_document_mask(
            doc_start,
            doc_end,
            causal=full_attention_only,
            sliding_window=window,
            cu_seqlens=cu_seqlens,
            max_len=max_len,
        )
    raise ValueError(
        f"Bidirectional attention mask construction does not support layer_type={layer_type!r} (kind={kind.value!r})."
    )


class _BidirectionalMaskHook:
    """Forward pre-hook constructing non-causal masks for dense and hybrid ``layer_types`` decoders."""

    def __init__(
        self,
        *,
        mask_param_idx: int,
        pos_param_idx: int | None,
        fallback_impl: str | None,
        full_attention_only: bool,
        uses_mask_dict: bool,
    ) -> None:
        self._mask_param_idx = mask_param_idx
        self._pos_param_idx = pos_param_idx
        self._fallback_impl = fallback_impl
        self._full_attention_only = full_attention_only
        self._uses_mask_dict = uses_mask_dict

    def _replace_mask(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], *, positional: bool, mask_value: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if positional:
            idx = self._mask_param_idx
            return (*args[:idx], mask_value, *args[idx + 1 :]), kwargs
        return args, {**kwargs, "attention_mask": mask_value}

    def __call__(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        positional = len(args) > self._mask_param_idx and "attention_mask" not in kwargs
        attention_mask = args[self._mask_param_idx] if positional else kwargs.get("attention_mask")
        if isinstance(attention_mask, (dict, PackedDocumentMask)):
            return None
        if attention_mask is not None and attention_mask.ndim == 4:
            return None

        cfg = getattr(module, "config", None)
        text_cfg = text_config(cfg) if cfg is not None else None
        impl = effective_attn_implementation(cfg) or self._fallback_impl
        raw_layer_types = get_config_field(cfg, "layer_types") if cfg is not None else None
        layer_types = tuple(dict.fromkeys(str(lt) for lt in raw_layer_types)) if raw_layer_types else ()
        uses_dict = self._uses_mask_dict and bool(layer_types)

        position_ids = (
            args[self._pos_param_idx]
            if self._pos_param_idx is not None and len(args) > self._pos_param_idx and "position_ids" not in kwargs
            else kwargs.get("position_ids")
        )
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        max_length_q = kwargs.get("max_length_q")
        if cu_seq_lens_q is not None:
            if attention_mask is not None:
                raise ValueError(
                    "Bidirectional varlen forward received both cu_seq_lens_q and a dense attention_mask; omit "
                    "attention_mask under padding_free so the kernels isolate documents."
                )
            if is_flash_attn_implementation(impl):
                if uses_dict:
                    return self._replace_mask(
                        args, kwargs, positional=positional, mask_value=dict.fromkeys(layer_types)
                    )
                return None
            if impl not in _SDPA_LIKE_ATTN_IMPLS or position_ids is None:
                raise ValueError(
                    f"Bidirectional mask hook cannot isolate packed cu_seq_lens_q on backend {impl!r} "
                    f"(position_ids given: {position_ids is not None}). Use flash_attention_2/3/4, or "
                    f"{sorted(_SDPA_LIKE_ATTN_IMPLS)} with the row's restarting position_ids, or disable padding_free."
                )

        # On sdpa_flex_sliding without a dense 2-D padding mask, build O(B * S) document bounds directly with zero
        # [S, S] allocation and zero host syncs (skipping transformers' find_packed_sequence_indices .all() sync).
        if (
            attention_mask is None
            and impl == SDPA_FLEX_SLIDING
            and not getattr(text_cfg, "num_kv_shared_layers", 0)
            and (cu_seq_lens_q is not None or (position_ids is not None and position_ids.ndim == 2))
        ):
            ref = args[0] if args else kwargs.get("input_ids")
            if ref is None:
                ref = kwargs.get("inputs_embeds")
            if ref is None or ref.ndim < 2:
                raise ValueError(
                    "Bidirectional mask hook requires input_ids or inputs_embeds when attention_mask is None."
                )
            batch_size, seq_len = ref.shape[0], ref.shape[1]
            doc_start, doc_end = build_packed_document_bounds(
                position_ids,
                batch_size=batch_size,
                seq_len=seq_len,
                device=ref.device,
                cu_seqlens=cu_seq_lens_q,
            )
            if not uses_dict:
                mask = build_packed_document_mask(
                    doc_start,
                    doc_end,
                    causal=False,
                    sliding_window=None,
                    cu_seqlens=cu_seq_lens_q,
                    max_len=max_length_q,
                )
                return self._replace_mask(args, kwargs, positional=positional, mask_value=mask)
            needs_padding = any(LAYER_TYPE_KINDS.get(lt) is AttentionKind.NONE for lt in layer_types)
            padding = torch.ones((batch_size, seq_len), dtype=torch.long, device=ref.device) if needs_padding else None
            embeddings = (
                _reference_embeddings(module, padding, kwargs.get("inputs_embeds")) if padding is not None else None
            )
            mask_dict = {
                lt: _build_packed_layer_type_mask(
                    lt,
                    text_cfg=text_cfg,
                    doc_start=doc_start,
                    doc_end=doc_end,
                    cu_seqlens=cu_seq_lens_q,
                    max_len=max_length_q,
                    embeddings=embeddings,
                    padding=padding,
                    full_attention_only=self._full_attention_only,
                )
                for lt in layer_types
            }
            return self._replace_mask(args, kwargs, positional=positional, mask_value=mask_dict)

        # A row whose position_ids restart holds several documents; the dense masks keep each token inside its own, as
        # transformers' causal masks do off the same position_ids.
        documents = (
            find_packed_sequence_indices(position_ids)
            if attention_mask is None
            and impl in _SDPA_LIKE_ATTN_IMPLS
            and position_ids is not None
            and position_ids.ndim == 2
            else None
        )

        if attention_mask is None:
            if is_flash_attn_implementation(impl):
                if uses_dict:
                    return self._replace_mask(
                        args, kwargs, positional=positional, mask_value=dict.fromkeys(layer_types)
                    )
                return None
            ref = args[0] if args else kwargs.get("input_ids")
            if ref is None:
                ref = kwargs.get("inputs_embeds")
            if ref is None or ref.ndim < 2:
                raise ValueError(
                    "Bidirectional mask hook requires input_ids or inputs_embeds when attention_mask is None."
                )
            padding = torch.ones(ref.shape[:2], dtype=torch.long, device=ref.device)
        else:
            if attention_mask.ndim != 2:
                raise ValueError(
                    f"Bidirectional mask hook expects a 2-D padding mask or prebuilt 4-D/dict mask, "
                    f"got ndim={attention_mask.ndim}."
                )
            padding = attention_mask

        inputs_embeds = kwargs.get("inputs_embeds")
        embeddings = _reference_embeddings(module, padding, inputs_embeds)

        if is_flash_attn_implementation(impl):
            if not uses_dict:
                return None
            mask_dict = {
                lt: (
                    create_recurrent_attention_mask(config=text_cfg, inputs_embeds=embeddings, attention_mask=padding)
                    if lt == LINEAR_ATTENTION_LAYER_TYPE
                    else padding
                )
                for lt in layer_types
            }
            return self._replace_mask(args, kwargs, positional=positional, mask_value=mask_dict)

        mask_cfg = _mask_config_for_impl(text_cfg, impl)
        if not uses_dict:
            mask = _full_bidirectional_mask(
                mask_cfg=mask_cfg,
                impl=impl,
                embeddings=embeddings,
                attention_mask=attention_mask,
                padding=padding,
                documents=documents,
            )
            return self._replace_mask(args, kwargs, positional=positional, mask_value=mask)

        mask_dict = {
            lt: _build_layer_type_mask(
                lt,
                mask_cfg=mask_cfg,
                text_cfg=text_cfg,
                impl=impl,
                embeddings=embeddings,
                attention_mask=attention_mask,
                padding=padding,
                position_ids=position_ids,
                documents=documents,
                full_attention_only=self._full_attention_only,
            )
            for lt in layer_types
        }
        return self._replace_mask(args, kwargs, positional=positional, mask_value=mask_dict)


def _install_mask_hook(
    target: nn.Module,
    *,
    fallback_impl: str | None,
    full_attention_only: bool,
    uses_mask_dict: bool,
) -> Any:
    forward_params = list(inspect.signature(target.forward).parameters)
    mask_param_idx = forward_params.index("attention_mask") if "attention_mask" in forward_params else 1
    pos_param_idx = forward_params.index("position_ids") if "position_ids" in forward_params else None
    hook = _BidirectionalMaskHook(
        mask_param_idx=mask_param_idx,
        pos_param_idx=pos_param_idx,
        fallback_impl=fallback_impl,
        full_attention_only=full_attention_only,
        uses_mask_dict=uses_mask_dict,
    )
    return target.register_forward_pre_hook(hook, with_kwargs=True)


def config_declares_full_bidirectional(config: Any) -> bool:
    """Return ``True`` only for full-sequence bidirectional configs (``True`` or ``'all'``), never ``'vision'``."""
    if config is None:
        return False
    val = get_config_field(config, "use_bidirectional_attention", False)
    return val is True or val == "all"


def apply_bidirectional_attention(
    model: nn.Module,
    *,
    attn_implementation: str | None = None,
    attention_mode: BidirectionalAttentionMode | None = None,
) -> Any:
    """Apply bidirectional attention on ``model`` without mutating ``config.use_bidirectional_attention``. Works for
    both LoRA and full fine-tuning across dense and hybrid ``layer_types`` models; returns a removable hook handle when
    a mask pre-hook is installed."""
    mode: BidirectionalAttentionMode = attention_mode or "bidirectional"
    if mode not in BIDIRECTIONAL_ATTENTION_MODES:
        raise ValueError(
            f"Unsupported attention_mode={attention_mode!r}; expected one of {BIDIRECTIONAL_ATTENTION_MODES} or None."
        )

    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    impl = attn_implementation or (effective_attn_implementation(cfg) if cfg is not None else None)
    full_attention_only = mode == "noncausal_full_attention"
    has_layer_types = cfg is not None and bool(get_config_field(cfg, "layer_types"))

    flipped = _set_decoder_attention_causality(model, full_attention_only=full_attention_only)

    # Pure FlashAttention on a plain non-layer_types model only needs is_causal=False on decoder attention modules.
    needs_hook = has_layer_types or not is_flash_attn_implementation(impl)
    targets = _resolve_hook_targets(model)
    if not needs_hook:
        _remove_existing_hooks(targets)
        if is_global_main_process():
            logger.info(
                f"Enabled bidirectional FlashAttention on {type(base).__name__} (mode={mode}, {flipped} modules flipped)."
            )
        return None

    desired_state = (full_attention_only, has_layer_types, impl)
    existing = getattr(targets[0], _HOOK_ATTR, None)
    if (
        existing is not None
        and getattr(targets[0], _HOOK_MODE_ATTR, None) == desired_state
        and all(getattr(target, _HOOK_ATTR, None) is not None for target in targets)
    ):
        return existing

    _remove_existing_hooks(targets)
    installed: list[tuple[nn.Module, Any]] = []
    for target in targets:
        handle = _install_mask_hook(
            target,
            fallback_impl=impl,
            full_attention_only=full_attention_only,
            uses_mask_dict=has_layer_types,
        )
        setattr(target, _HOOK_ATTR, handle)
        setattr(target, _HOOK_MODE_ATTR, desired_state)
        installed.append((target, handle))

    if is_global_main_process():
        logger.info(
            f"Installed bidirectional attention hook on {type(base).__name__} "
            f"(mode={mode}, impl={impl!r}, {flipped} modules flipped)."
        )

    if len(installed) == 1:
        return installed[0][1]
    group = _HookHandleGroup(tuple(installed))
    setattr(targets[0], _HOOK_ATTR, group)
    setattr(targets[0], _HOOK_MODE_ATTR, desired_state)
    return group
