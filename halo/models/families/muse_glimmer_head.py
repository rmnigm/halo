"""Fused chunked softcapped head-loss forward patch for ``MuseGlimmerForConditionalGeneration``."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging

import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import frozen_fp8_base_enabled, muse_glimmer_fused_head_enabled
from halo.kernels.frozen_lora_linear import FP8_SUPPORTED_DTYPES
from halo.kernels.lora_dropout_linear import SUPPORTED_DTYPES, is_plain_tensor
from halo.kernels.muse_glimmer_head import fused_muse_head_loss, warm_muse_head_ce
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import MuseHeadTransform
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.packed_lora import (
    FrozenQuantizedPackedBase,
    has_custom_forward,
    is_plain_projection,
    resolve_packable_projections,
    restore_packed_base_weights,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_PATCHED_ATTR = "_halo_muse_glimmer_fused_head"
_PACKED_LM_HEAD_ATTR = "_halo_packed_lm_head"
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
    if not is_plain_projection(lm_head):
        return False
    w = lm_head.weight
    return type(w) is nn.Parameter and is_plain_tensor(w) and w.is_cuda and w.dtype in SUPPORTED_DTYPES


def _warm_muse_head(model: nn.Module) -> None:
    if not (torch.cuda.is_available() and muse_glimmer_fused_head_enabled() and frozen_fp8_base_enabled()):
        return
    head = getattr(model, "lm_head", None)
    if not model_type_matches(getattr(model, "config", None), "muse_glimmer") or not _can_fuse_lm_head(head):
        return
    if head.weight.ndim == 2 and head.weight.dtype in FP8_SUPPORTED_DTYPES:
        warm_muse_head_ce(head.weight, MuseHeadTransform.transform(model.config).softcap)


def _shares_input_embeddings(model: nn.Module, lm_head: nn.Linear) -> bool:
    get_emb = getattr(model, "get_input_embeddings", None)
    emb = get_emb() if callable(get_emb) else None
    params = emb.parameters() if isinstance(emb, nn.Module) else (getattr(emb, "weight", None),)
    hw = lm_head.weight
    ptr = hw.untyped_storage().data_ptr() if hw.numel() else None
    return any(
        w is hw or (ptr and is_plain_tensor(w) and w.untyped_storage().data_ptr() == ptr)
        for w in params
        if w is not None
    )


def _resolve_quantized_lm_head(
    model: nn.Module, lm_head: nn.Linear, hidden_states: torch.Tensor
) -> FrozenQuantizedPackedBase | None:
    if not _shares_input_embeddings(model, lm_head):
        info = resolve_packable_projections(model, _PACKED_LM_HEAD_ATTR, (lm_head,), hidden_states)
        if info is not None and isinstance(info[0], FrozenQuantizedPackedBase):
            return info[0]
    if not lm_head.weight.numel():
        restore_packed_base_weights(model, _PACKED_LM_HEAD_ATTR)
    return None


def apply_muse_glimmer_head_patch() -> None:
    """Idempotent. Patch ``MuseGlimmerForConditionalGeneration.forward`` onto chunked softcapped linear CE."""
    register_kernel_warmup(_warm_muse_head)
    model_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return
    orig_fwd = model_cls.forward
    orig_sig = inspect.signature(orig_fwd)
    if missing := tuple(n for n in ("self", "labels") if n not in orig_sig.parameters):
        raise RuntimeError(f"{orig_fwd.__qualname__} missing expected parameters {missing}.")
    var_kw = next((n for n, p in orig_sig.parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    bb_params = inspect.signature(modeling_muse_glimmer.MuseGlimmerModel.forward).parameters
    bb_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in bb_params.values())
    out_cls = getattr(modeling_muse_glimmer, "MuseGlimmerCausalLMOutputWithPast", CausalLMOutputWithPast)
    out_fields = tuple(f.name for f in dataclasses.fields(out_cls) if f.name not in ("loss", "logits"))

    @functools.wraps(orig_fwd)
    def forward(self, *args, **kwargs):
        lm_head = getattr(self, "lm_head", None)
        training = self.training and torch.is_grad_enabled()
        if not training or not muse_glimmer_fused_head_enabled() or not _can_fuse_lm_head(lm_head):
            if type(lm_head) is nn.Linear and has_custom_forward(lm_head) and not lm_head.weight.numel():
                restore_packed_base_weights(self, _PACKED_LM_HEAD_ATTR)
            return orig_fwd(self, *args, **kwargs)
        bound = orig_sig.bind(self, *args, **kwargs).arguments
        bound.pop("self")
        if var_kw:
            bound.update(bound.pop(var_kw, {}))
        labels, shift_labels = bound.get("labels"), bound.get("shift_labels")
        keep, ret_dict = bound.get("logits_to_keep", 0), bound.get("return_dict")
        if (
            (labels is None and shift_labels is None)
            or bound.get("skip_logits") is False
            or type(keep) is not int
            or keep != 0
            or ret_dict is False
            or (ret_dict is None and not getattr(self.config, "use_return_dict", True))
            or bound.get("use_token_scaling", False)
            or bound.get("ignore_index", -100) != -100
            or bound.get("label_smoothing", 0.0) != 0
        ):
            return orig_fwd(self, *args, **kwargs)

        bb_kw = {n: v for n, v in bound.items() if n not in _HEAD_ONLY_ARGS}
        if not bb_var_kw and any(n not in bb_params for n in bb_kw):
            return orig_fwd(self, *args, **kwargs)

        outputs = self.model(**bb_kw)
        hidden = outputs.last_hidden_state
        transform, n_items = MuseHeadTransform.transform(self.config), bound.get("num_items_in_batch")
        head_args = {"labels": labels, "shift_labels": shift_labels, "num_items_in_batch": n_items}
        fields = {n: getattr(outputs, n) for n in out_fields if hasattr(outputs, n)}
        if hidden.is_cuda and hidden.dtype in SUPPORTED_DTYPES:
            qb = _resolve_quantized_lm_head(self, lm_head, hidden)
            head_args.update(output_multiplier=transform.logit_scale, softcap=transform.softcap)
            loss, acc = fused_muse_head_loss(
                hidden, lm_head.weight, quantized_weight=qb.weight if qb else None, **head_args
            )
            result = out_cls(loss=loss, logits=None, **fields)
            result.token_accuracy = acc
            return result

        logits = transform.project(lm_head, hidden)
        loss = self.loss_function(logits=logits, vocab_size=self.config.get_text_config().vocab_size, **head_args)
        return out_cls(loss=loss, logits=logits, **fields)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)
    if is_global_main_process():
        logger.info("Patched MuseGlimmerForConditionalGeneration with fused softcapped linear cross-entropy")
