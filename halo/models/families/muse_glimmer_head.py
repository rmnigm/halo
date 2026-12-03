"""Fused chunked softcapped head-loss forward patch for ``MuseGlimmerForConditionalGeneration``."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
from typing import Any

import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import muse_glimmer_fused_head_enabled, muse_glimmer_sparse_head_enabled
from halo.kernels.muse_glimmer_head import fused_muse_head_loss
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import MuseHeadTransform
from halo.models.packed_lora import (
    FrozenFP8PackedBase,
    resolve_packable_projections,
    restore_packed_base_weights,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_fused_head"
_PACKED_LM_HEAD_ATTR = "_halo_packed_lm_head"
_FUSED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_HEAD_ONLY_ARGS = frozenset(
    {
        "labels",
        "shift_labels",
        "logits_to_keep",
        "num_items_in_batch",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
        "ignore_index",
        "label_smoothing",
    }
)


def _can_fuse_lm_head(lm_head: nn.Module | None) -> bool:
    """Plain unsharded CUDA ``nn.Linear`` with no bias and no hooks (skips TP DTensors, PEFT and quantized heads)."""
    return (
        type(lm_head) is nn.Linear
        and lm_head.bias is None
        and type(lm_head.weight) is nn.Parameter
        and type(lm_head.weight.data) is torch.Tensor
        and not lm_head._forward_hooks
        and not lm_head._forward_pre_hooks
        and not lm_head._backward_hooks
        and not lm_head._backward_pre_hooks
        and lm_head.weight.is_cuda
        and lm_head.weight.dtype in _FUSED_DTYPES
    )


def _shares_input_embeddings(model: nn.Module, lm_head: nn.Linear) -> bool:
    """True when ``lm_head.weight`` is tied to or aliases any parameter of the input embeddings (including PEFT
    ``ModulesToSaveWrapper``'s ``original_module`` / ``modules_to_save`` copies)."""
    get_emb = getattr(model, "get_input_embeddings", None)
    if not callable(get_emb):
        return False
    emb = get_emb()
    if emb is None:
        return False
    head_w = lm_head.weight
    head_ptr = (
        head_w.untyped_storage().data_ptr() if type(head_w.data) is torch.Tensor and head_w.numel() > 0 else None
    )
    emb_params = emb.parameters() if isinstance(emb, nn.Module) else (getattr(emb, "weight", None),)
    for emb_w in emb_params:
        if emb_w is None:
            continue
        if emb_w is head_w:
            return True
        if (
            head_ptr is not None
            and type(emb_w.data) is torch.Tensor
            and emb_w.numel() > 0
            and emb_w.untyped_storage().data_ptr() == head_ptr
        ):
            return True
    return False


def _resolve_fp8_lm_head(
    model: nn.Module,
    lm_head: nn.Linear,
    hidden_states: torch.Tensor,
) -> FrozenFP8PackedBase | None:
    """Lazily quantize an untied frozen BF16/FP16 ``lm_head`` to row-wise FP8 via ``packed_lora`` lifecycle hooks."""
    if _shares_input_embeddings(model, lm_head):
        return None
    packed_info = resolve_packable_projections(model, _PACKED_LM_HEAD_ATTR, (lm_head,), hidden_states)
    if packed_info is not None and isinstance(packed_info[0], FrozenFP8PackedBase):
        return packed_info[0]
    if lm_head.weight.numel() == 0:
        restore_packed_base_weights(model, _PACKED_LM_HEAD_ATTR)
    return None


def _is_zero_logits_to_keep(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 0


def _build_output(
    output_cls: type,
    output_fields: frozenset[str],
    outputs: object,
    *,
    loss: torch.Tensor,
    logits: torch.Tensor | None,
    token_accuracy: torch.Tensor | None,
):
    kwargs: dict[str, Any] = {"loss": loss, "logits": logits}
    for name in output_fields:
        if name not in kwargs and hasattr(outputs, name):
            kwargs[name] = getattr(outputs, name)
    result = output_cls(**kwargs)
    if token_accuracy is not None:
        result.token_accuracy = token_accuracy
    return result


def apply_muse_glimmer_head_patch() -> None:
    """Patch ``MuseGlimmerForConditionalGeneration.forward`` to score training batches through chunked softcapped
    fused linear cross-entropy without materializing ``[B, S, V]`` logits. Idempotent."""
    model_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return

    original_forward = model_cls.forward
    orig_sig = inspect.signature(original_forward)
    required = ("self", "labels")
    missing = tuple(name for name in required if name not in orig_sig.parameters)
    if missing:
        raise RuntimeError(
            f"{original_forward.__qualname__} is missing expected parameters {missing} "
            f"(has {tuple(orig_sig.parameters)}): re-derive apply_muse_glimmer_head_patch on this release."
        )
    var_kw_name = next(
        (name for name, param in orig_sig.parameters.items() if param.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )

    backbone_sig = inspect.signature(modeling_muse_glimmer.MuseGlimmerModel.forward)
    backbone_params = backbone_sig.parameters
    backbone_has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in backbone_params.values())

    output_cls = getattr(modeling_muse_glimmer, "MuseGlimmerCausalLMOutputWithPast", CausalLMOutputWithPast)
    output_fields = frozenset(f.name for f in dataclasses.fields(output_cls))

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        lm_head = getattr(self, "lm_head", None)
        if (
            not muse_glimmer_fused_head_enabled()
            or not self.training
            or not torch.is_grad_enabled()
            or not _can_fuse_lm_head(lm_head)
        ):
            return original_forward(self, *args, **kwargs)

        bound = orig_sig.bind(self, *args, **kwargs)
        extra_kwargs = dict(bound.arguments.get(var_kw_name, ())) if var_kw_name else {}
        labels = bound.arguments.get("labels", extra_kwargs.get("labels"))
        shift_labels = bound.arguments.get("shift_labels", extra_kwargs.get("shift_labels"))
        if labels is None and shift_labels is None:
            return original_forward(self, *args, **kwargs)

        skip_logits = bound.arguments.get("skip_logits", extra_kwargs.get("skip_logits"))
        logits_to_keep = bound.arguments.get("logits_to_keep", extra_kwargs.get("logits_to_keep", 0))
        return_dict = bound.arguments.get("return_dict", extra_kwargs.get("return_dict"))
        use_token_scaling = bound.arguments.get("use_token_scaling", extra_kwargs.get("use_token_scaling", False))
        ignore_index = bound.arguments.get("ignore_index", extra_kwargs.get("ignore_index", -100))
        label_smoothing = bound.arguments.get("label_smoothing", extra_kwargs.get("label_smoothing", 0.0))
        if (
            skip_logits is False
            or not _is_zero_logits_to_keep(logits_to_keep)
            or return_dict is False
            or (return_dict is None and not getattr(self.config, "use_return_dict", True))
            or use_token_scaling
            or ignore_index != -100
            or label_smoothing != 0
        ):
            return original_forward(self, *args, **kwargs)

        backbone_kwargs: dict[str, Any] = {
            name: value
            for name, value in bound.arguments.items()
            if name != "self" and name != var_kw_name and name not in _HEAD_ONLY_ARGS
        }
        for name, value in extra_kwargs.items():
            if name not in _HEAD_ONLY_ARGS:
                backbone_kwargs[name] = value
        if not backbone_has_var_kw and any(name not in backbone_params for name in backbone_kwargs):
            return original_forward(self, *args, **kwargs)

        outputs = self.model(**backbone_kwargs)
        last_hidden_state = outputs.last_hidden_state
        transform = MuseHeadTransform.transform(self.config)
        num_items_in_batch = bound.arguments.get("num_items_in_batch", extra_kwargs.get("num_items_in_batch"))

        if last_hidden_state.is_cuda and last_hidden_state.dtype in _FUSED_DTYPES:
            fp8_base = _resolve_fp8_lm_head(self, lm_head, last_hidden_state)
            loss, token_accuracy = fused_muse_head_loss(
                last_hidden_state,
                lm_head.weight,
                labels,
                shift_labels=shift_labels,
                output_multiplier=transform.logit_scale,
                softcap=transform.softcap,
                num_items_in_batch=num_items_in_batch,
                sparse_compaction=muse_glimmer_sparse_head_enabled(),
                fp8_weight=fp8_base.fp8_weight if fp8_base is not None else None,
                fp8_bwd_mode=fp8_base.mode if fp8_base is not None else None,
            )
            return _build_output(
                output_cls,
                output_fields,
                outputs,
                loss=loss,
                logits=None,
                token_accuracy=token_accuracy,
            )

        logits = transform.project(lm_head, last_hidden_state)
        loss = self.loss_function(
            logits=logits,
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=self.config.get_text_config().vocab_size,
            num_items_in_batch=num_items_in_batch,
        )
        return _build_output(
            output_cls,
            output_fields,
            outputs,
            loss=loss,
            logits=logits,
            token_accuracy=None,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)
    if is_global_main_process():
        logger.info("Patched MuseGlimmerForConditionalGeneration with fused softcapped linear cross-entropy")
