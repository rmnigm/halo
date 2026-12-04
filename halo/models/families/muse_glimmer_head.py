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
    FrozenQuantizedPackedBase,
    has_module_hooks,
    resolve_packable_projections,
    restore_packed_base_weights,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_fused_head"
_PACKED_LM_HEAD_ATTR = "_halo_packed_lm_head"
_FUSED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_HEAD_ONLY_ARGS = frozenset(
    (
        "labels",
        "shift_labels",
        "logits_to_keep",
        "num_items_in_batch",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
        "ignore_index",
        "label_smoothing",
    )
)


def _can_fuse_lm_head(lm_head: nn.Module | None) -> bool:
    """Plain unsharded CUDA ``nn.Linear`` with no bias and no hooks (skips TP DTensors, PEFT and quantized heads)."""
    return (
        type(lm_head) is nn.Linear
        and lm_head.bias is None
        and type(lm_head.weight) is nn.Parameter
        and type(lm_head.weight.data) is torch.Tensor
        and not has_module_hooks(lm_head)
        and lm_head.weight.is_cuda
        and lm_head.weight.dtype in _FUSED_DTYPES
    )


def _shares_input_embeddings(model: nn.Module, lm_head: nn.Linear) -> bool:
    """True when ``lm_head.weight`` is tied to or aliases any parameter of the input embeddings (including PEFT
    ``ModulesToSaveWrapper``'s ``original_module`` / ``modules_to_save`` copies)."""
    get_emb = getattr(model, "get_input_embeddings", None)
    if (emb := get_emb() if callable(get_emb) else None) is None:
        return False
    hw = lm_head.weight
    hptr = hw.untyped_storage().data_ptr() if (type(hw.data) is torch.Tensor and hw.numel() > 0) else None
    params = emb.parameters() if isinstance(emb, nn.Module) else (getattr(emb, "weight", None),)
    return any(
        w is hw
        or (
            hptr is not None
            and type(w.data) is torch.Tensor
            and w.numel() > 0
            and w.untyped_storage().data_ptr() == hptr
        )
        for w in params
        if w is not None
    )


def _resolve_quantized_lm_head(
    model: nn.Module, lm_head: nn.Linear, hidden_states: torch.Tensor
) -> FrozenQuantizedPackedBase | None:
    """Quantize an untied frozen head through the packed projection lifecycle."""
    if _shares_input_embeddings(model, lm_head):
        return None
    if (
        info := resolve_packable_projections(model, _PACKED_LM_HEAD_ATTR, (lm_head,), hidden_states)
    ) is not None and isinstance(info[0], FrozenQuantizedPackedBase):
        return info[0]
    if lm_head.weight.numel() == 0:
        restore_packed_base_weights(model, _PACKED_LM_HEAD_ATTR)
    return None


def _build_output(output_cls: type, output_fields: frozenset[str], outputs: object, *, loss, logits, token_accuracy):
    kwargs = {
        "loss": loss,
        "logits": logits,
        **{n: getattr(outputs, n) for n in output_fields if n not in ("loss", "logits") and hasattr(outputs, n)},
    }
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
    missing = tuple(name for name in ("self", "labels") if name not in orig_sig.parameters)
    if missing:
        raise RuntimeError(
            f"{original_forward.__qualname__} is missing expected parameters {missing} "
            f"(has {tuple(orig_sig.parameters)}): re-derive apply_muse_glimmer_head_patch on this release."
        )
    var_kw_name = next((n for n, p in orig_sig.parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    backbone_params = inspect.signature(modeling_muse_glimmer.MuseGlimmerModel.forward).parameters
    backbone_has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in backbone_params.values())
    output_cls = getattr(modeling_muse_glimmer, "MuseGlimmerCausalLMOutputWithPast", CausalLMOutputWithPast)
    output_fields = frozenset(f.name for f in dataclasses.fields(output_cls))

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        lm_head = getattr(self, "lm_head", None)
        if not (
            muse_glimmer_fused_head_enabled()
            and self.training
            and torch.is_grad_enabled()
            and _can_fuse_lm_head(lm_head)
        ):
            return original_forward(self, *args, **kwargs)

        bound = orig_sig.bind(self, *args, **kwargs)
        extra_kwargs = dict(bound.arguments.get(var_kw_name, ())) if var_kw_name else {}

        def _arg(name: str, default=None):
            return bound.arguments.get(name, extra_kwargs.get(name, default))

        labels, shift_labels = _arg("labels"), _arg("shift_labels")
        logits_to_keep, return_dict = _arg("logits_to_keep", 0), _arg("return_dict")
        if (
            (labels is None and shift_labels is None)
            or _arg("skip_logits") is False
            or not (isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool) and logits_to_keep == 0)
            or return_dict is False
            or (return_dict is None and not getattr(self.config, "use_return_dict", True))
            or _arg("use_token_scaling", False)
            or _arg("ignore_index", -100) != -100
            or _arg("label_smoothing", 0.0) != 0
        ):
            return original_forward(self, *args, **kwargs)

        backbone_kwargs: dict[str, Any] = {
            **{
                n: v for n, v in bound.arguments.items() if n not in ("self", var_kw_name) and n not in _HEAD_ONLY_ARGS
            },
            **{n: v for n, v in extra_kwargs.items() if n not in _HEAD_ONLY_ARGS},
        }
        if not backbone_has_var_kw and any(n not in backbone_params for n in backbone_kwargs):
            return original_forward(self, *args, **kwargs)

        outputs = self.model(**backbone_kwargs)
        last_hidden_state = outputs.last_hidden_state
        transform = MuseHeadTransform.transform(self.config)
        num_items_in_batch = _arg("num_items_in_batch")

        if last_hidden_state.is_cuda and last_hidden_state.dtype in _FUSED_DTYPES:
            quantized_base = _resolve_quantized_lm_head(self, lm_head, last_hidden_state)
            loss, token_accuracy = fused_muse_head_loss(
                last_hidden_state,
                lm_head.weight,
                labels,
                shift_labels=shift_labels,
                output_multiplier=transform.logit_scale,
                softcap=transform.softcap,
                num_items_in_batch=num_items_in_batch,
                sparse_compaction=muse_glimmer_sparse_head_enabled(),
                quantized_weight=quantized_base.weight if quantized_base is not None else None,
                fp8_bwd_mode=quantized_base.mode if quantized_base is not None else None,
            )
            return _build_output(
                output_cls, output_fields, outputs, loss=loss, logits=None, token_accuracy=token_accuracy
            )

        logits = transform.project(lm_head, last_hidden_state)
        loss = self.loss_function(
            logits=logits,
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=self.config.get_text_config().vocab_size,
            num_items_in_batch=num_items_in_batch,
        )
        return _build_output(output_cls, output_fields, outputs, loss=loss, logits=logits, token_accuracy=None)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)
    if is_global_main_process():
        logger.info("Patched MuseGlimmerForConditionalGeneration with fused softcapped linear cross-entropy")
