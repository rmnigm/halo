"""Fused chunked softcapped linear cross-entropy for Muse Glimmer's language-modeling head."""

from __future__ import annotations

import math

import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Liger FLCE already syncs on target_mask.sum().item(), so compacting masked rows pays off down to short sequences.
_SPARSE_COMPACTION_MIN_TOKENS = 128
# Transient logits cap (~789 MiB for chunk_size=2048 bf16 or 1024 fp32 at V=202,048), avoiding Liger's default
# chunk_mem_const=1 16x lm_head.weight reread thrashing while keeping peak memory bounded at 16k-32k.
_TARGET_LOGITS_BYTES = 800 * 1024 * 1024


def _resolve_chunk_mem_const(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    element_size: int,
    *,
    target_logits_bytes: int = _TARGET_LOGITS_BYTES,
) -> int:
    """Largest positive ``chunk_mem_const`` whose Liger FLCE ``chunk_size`` stays within ``target_logits_bytes``."""
    if num_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0 or element_size <= 0:
        return 1
    max_tokens = target_logits_bytes // (vocab_size * element_size)
    target_tokens = 1 << (max_tokens.bit_length() - 1) if max_tokens >= 1 else 1
    min_inc_factor = math.ceil(num_tokens / target_tokens)
    if min_inc_factor <= 1:
        return max(1, math.ceil(vocab_size / hidden_size))
    return max(1, (vocab_size - 1) // (hidden_size * (min_inc_factor - 1)))


def fused_muse_head_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    output_multiplier: float | None,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None = None,
    sparse_compaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy loss and next-token accuracy for a bias-free softcapped head with
    ``output_multiplier`` folded onto ``hidden_states``. Matches ``ForCausalLMLoss`` normalization with or without
    ``num_items_in_batch``."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("fused_muse_head_loss requires either labels or shift_labels.")
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[:, 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero_loss = (shift_hidden.sum() * 0.0).float()
        if weight.requires_grad:
            zero_loss = zero_loss + (weight.sum() * 0.0).float()
        return zero_loss, shift_hidden.new_zeros((), dtype=torch.float32)

    active_hidden = shift_hidden
    active_targets = shift_targets
    if sparse_compaction and not weight.requires_grad and shift_targets.numel() >= _SPARSE_COMPACTION_MIN_TOKENS:
        valid_idx = (shift_targets != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return (shift_hidden.sum() * 0.0).float(), shift_hidden.new_zeros((), dtype=torch.float32)
        if valid_idx.numel() < shift_targets.numel():
            active_hidden = shift_hidden.index_select(0, valid_idx)
            active_targets = shift_targets.index_select(0, valid_idx)

    scaled_hidden = (
        active_hidden * output_multiplier
        if output_multiplier is not None and output_multiplier != 1.0
        else active_hidden
    )
    if scaled_hidden.dtype != weight.dtype:
        scaled_hidden = scaled_hidden.to(weight.dtype)

    targets = active_targets.to(dtype=torch.long).contiguous()
    chunk_mem_const = _resolve_chunk_mem_const(
        scaled_hidden.shape[0],
        scaled_hidden.shape[1],
        weight.shape[0],
        scaled_hidden.element_size(),
    )
    result = liger_fused_linear_cross_entropy(
        scaled_hidden.contiguous(),
        weight,
        targets,
        bias=None,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=softcap,
        accum_dtype=torch.float32,
        return_token_accuracy=True,
        chunk_mem_const=chunk_mem_const,
    )

    loss_sum = result.loss
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else loss_sum.new_tensor(num_items_in_batch, dtype=loss_sum.dtype)
        )
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        loss = loss_sum / denom
    else:
        valid_count = (targets != LABEL_IGNORE_INDEX).sum().clamp(min=1).to(dtype=loss_sum.dtype)
        loss = loss_sum / valid_count

    # Liger divides by total_n_non_ignore without clamping, yielding NaN on an all-masked batch.
    token_accuracy = torch.nan_to_num(result.token_accuracy.detach(), nan=0.0).to(torch.float32)
    return loss, token_accuracy
