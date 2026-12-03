"""Fused chunked softcapped linear cross-entropy for Muse Glimmer's language-modeling head."""

from __future__ import annotations

import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Below this shifted token count, a nonzero() compaction sync costs more than the masked head rows save.
_SPARSE_COMPACTION_MIN_TOKENS = 2048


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
    result = liger_fused_linear_cross_entropy(
        scaled_hidden.contiguous(),
        weight,
        targets,
        bias=None,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )

    loss_sum = result.loss
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else loss_sum.new_tensor(num_items_in_batch, dtype=loss_sum.dtype)
        )
        loss = loss_sum / denom
    else:
        valid_count = (targets != LABEL_IGNORE_INDEX).sum().clamp(min=1).to(dtype=loss_sum.dtype)
        loss = loss_sum / valid_count

    with torch.no_grad():
        valid_mask = targets != LABEL_IGNORE_INDEX
        valid_tokens = valid_mask.sum()
        correct = ((result.predicted_tokens == targets) & valid_mask).sum()
        token_accuracy = correct.to(torch.float32) / valid_tokens.clamp(min=1).to(torch.float32)

    return loss, token_accuracy
