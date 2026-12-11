"""Decision readout forward dispatch for option-token ``lm_head`` slicing and :class:`DecisionModel` readouts."""

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn as nn

from halo.data.collators.decision import DECISION_BATCH_KEYS
from halo.models.decision.readout import DecisionModel, resolve_readout_backbone
from halo.runtime.dtensor import materialize_dtensor
from halo.trainers.head_projection import aligned_row_linear, ceil8
from halo.trainers.hidden_state_forward import ProjectedModel


@dataclass(frozen=True)
class _SlotIndexPlan:
    """Flattened slot/option indices for zero-sync readout gather and scatter."""

    flat_positions: torch.Tensor
    active_slot_indices: torch.Tensor | None
    slot_opt_mask: torch.Tensor | None
    valid_logit_indices: torch.Tensor | None
    inverse: torch.Tensor
    unique_option_ids: torch.Tensor


def _backbone_inputs(inputs: dict[str, torch.Tensor | Any]) -> dict[str, torch.Tensor | Any]:
    return {key: value for key, value in inputs.items() if key not in DECISION_BATCH_KEYS}


def _flat_slot_positions(inputs: dict[str, torch.Tensor | Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(flat_positions, valid_rows, valid_cols)`` for active slots in row-major order."""
    slot_positions = inputs["slot_positions"]
    slot_mask = inputs["slot_mask"].bool()
    input_ids = inputs["input_ids"]
    valid_rows, valid_cols = slot_mask.nonzero(as_tuple=True)
    slot_cols = slot_positions[valid_rows, valid_cols].long()
    # Padding-free [1, T] flattened batch (or B=1): slot_positions are already global [0, T) offsets.
    flat_positions = slot_cols if input_ids.size(0) == 1 else valid_rows * input_ids.size(1) + slot_cols
    return flat_positions, valid_rows, valid_cols


def _resolve_slot_indices(inputs: dict[str, torch.Tensor | Any]) -> _SlotIndexPlan:
    """Resolve slot/option gather and scatter indices, preferring the collator's CPU-precomputed tensors to avoid
    host-device syncs."""
    if (
        "flat_slot_positions" in inputs
        and "active_slot_indices" in inputs
        and "unique_option_ids" in inputs
        and "option_inverse" in inputs
    ):
        valid_logit_indices = inputs["valid_logit_indices"].long() if "valid_logit_indices" in inputs else None
        return _SlotIndexPlan(
            flat_positions=inputs["flat_slot_positions"].long(),
            active_slot_indices=inputs["active_slot_indices"].long(),
            slot_opt_mask=None,
            valid_logit_indices=valid_logit_indices,
            inverse=inputs["option_inverse"].long(),
            unique_option_ids=inputs["unique_option_ids"].long(),
        )

    option_ids = inputs["option_ids"].long()
    option_mask = inputs["option_mask"].bool()
    flat_positions, valid_rows, valid_cols = _flat_slot_positions(inputs)
    slot_opt_mask = option_mask[valid_rows, valid_cols]
    active_opt_ids = option_ids[valid_rows, valid_cols][slot_opt_mask]
    if active_opt_ids.numel() > 0:
        unique_option_ids, inverse = active_opt_ids.unique(return_inverse=True)
    else:
        unique_option_ids = option_ids.new_empty((0,), dtype=torch.long)
        inverse = option_ids.new_empty((0,), dtype=torch.long)
    return _SlotIndexPlan(
        flat_positions=flat_positions,
        active_slot_indices=None,
        slot_opt_mask=slot_opt_mask,
        valid_logit_indices=None,
        inverse=inverse,
        unique_option_ids=unique_option_ids,
    )


def _scatter_slot_option_logits(
    projected_slots: torch.Tensor,
    slot_mask: torch.Tensor,
    option_mask: torch.Tensor,
    slot_opt_mask: torch.Tensor | None,
    column_indices: torch.Tensor,
    *,
    active_slot_indices: torch.Tensor | None = None,
    valid_logit_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``projected_slots`` onto ``[B, Q_max, K_max]`` with invalid options masked to ``-inf`` using integer
    ``scatter`` (zero ``aten::nonzero`` sync in forward or backward when ``valid_logit_indices`` is precomputed)."""
    batch_size, max_slots = slot_mask.shape
    max_options = option_mask.size(-1)
    if column_indices.numel() == 0:
        # Keep the empty-slot forward wired into autograd without multiplying -inf by 0.
        return projected_slots.new_zeros((batch_size, max_slots, max_options)) + (projected_slots.sum() * 0.0)

    if active_slot_indices is not None:
        slot_idx = active_slot_indices
    else:
        assert slot_opt_mask is not None
        num_slots = slot_opt_mask.size(0)
        slot_idx = (
            torch.arange(num_slots, device=projected_slots.device)
            .unsqueeze(-1)
            .expand_as(slot_opt_mask)[slot_opt_mask]
        )
    gathered = projected_slots[slot_idx, column_indices]
    if valid_logit_indices is None:
        valid_logit_indices = (slot_mask.unsqueeze(-1) & option_mask).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    out_flat = projected_slots.new_full((batch_size * max_slots * max_options,), float("-inf"))
    return out_flat.scatter(0, valid_logit_indices, gathered).view(batch_size, max_slots, max_options)


def _unwrap_model(trainer: Any, model: nn.Module) -> nn.Module:
    """Cache ``accelerator.unwrap_model(model)`` by wrapper identity so per-step forwards avoid scanning all submodules."""
    inner = getattr(model, "module", None)
    orig = getattr(model, "_orig_mod", None)
    cached = getattr(trainer, "_cached_decision_unwrapped", None)
    if (
        cached is not None
        and cached[0] is model
        and cached[1] is type(model)
        and cached[2] is inner
        and cached[3] is orig
    ):
        return cached[4]
    unwrapped = trainer.accelerator.unwrap_model(model)
    trainer._cached_decision_unwrapped = (model, type(model), inner, orig, unwrapped)
    return unwrapped


def _readout_backbone(trainer: Any, unwrapped: DecisionModel) -> nn.Module:
    """Cache :func:`resolve_readout_backbone` by backbone identity so PEFT/FSDP wrapping invalidates cleanly."""
    backbone = unwrapped.backbone
    base_model = getattr(backbone, "base_model", None)
    cached = getattr(trainer, "_cached_decision_readout_backbone", None)
    if (
        cached is not None
        and cached[0] is unwrapped
        and cached[1] is backbone
        and cached[2] is type(backbone)
        and cached[3] is base_model
    ):
        return cached[4]
    resolved = resolve_readout_backbone(backbone)
    trainer._cached_decision_readout_backbone = (unwrapped, backbone, type(backbone), base_model, resolved)
    return resolved


def _projected_model(trainer: Any, unwrapped: nn.Module) -> ProjectedModel:
    """Cache :meth:`_resolve_projected_model` by model identity and class/wrapper state."""
    base_model = getattr(unwrapped, "base_model", None)
    cached = getattr(trainer, "_cached_decision_projected", None)
    if cached is not None and cached[0] is unwrapped and cached[1] is type(unwrapped) and cached[2] is base_model:
        return cached[3]
    projected = trainer._resolve_projected_model(unwrapped)
    trainer._cached_decision_projected = (unwrapped, type(unwrapped), base_model, projected)
    return projected


def _run_option_token_rows(
    trainer: Any,
    projected: ProjectedModel,
    *,
    flat_positions: torch.Tensor,
    unique_option_ids: torch.Tensor,
    **model_inputs: Any,
) -> torch.Tensor:
    hidden = trainer._backbone_last_hidden_state(projected.backbone, **model_inputs)
    head = projected.head.projector()
    head_rows = head.head_inputs_at(hidden, flat_positions)
    return head.project_rows(*head_rows, row_indices=unique_option_ids)


def _run_linear_readout_rows(
    trainer: Any,
    backbone: nn.Module,
    readout: nn.Linear,
    *,
    slice_rows: bool,
    flat_positions: torch.Tensor,
    unique_option_ids: torch.Tensor,
    **model_inputs: Any,
) -> torch.Tensor:
    hidden = trainer._backbone_last_hidden_state(backbone, **model_inputs)
    slot_hidden = hidden.flatten(0, 1).index_select(0, flat_positions)
    weight = materialize_dtensor(readout.weight)
    bias = None if readout.bias is None else materialize_dtensor(readout.bias)
    if slot_hidden.dtype != weight.dtype and not torch.is_autocast_enabled(slot_hidden.device.type):
        slot_hidden = slot_hidden.to(weight.dtype)
    return aligned_row_linear(slot_hidden, weight, bias, row_indices=unique_option_ids if slice_rows else None)


def _forward_option_token(
    trainer: Any,
    model: nn.Module,
    unwrapped: nn.Module,
    inputs: dict[str, torch.Tensor | Any],
) -> torch.Tensor:
    """Compute ``[B, Q_max, K_max]`` option logits without materializing ``[B, T, V]`` or ``[N_slots, V]``."""
    projected = _projected_model(trainer, unwrapped)
    slot_mask = inputs["slot_mask"].bool()
    option_mask = inputs["option_mask"].bool()
    plan = _resolve_slot_indices(inputs)
    projected_slots = trainer._chunked_forward_redirection(
        model,
        unwrapped,
        partial(_run_option_token_rows, trainer, projected),
        flat_positions=plan.flat_positions,
        unique_option_ids=plan.unique_option_ids,
        **_backbone_inputs(inputs),
    )
    return _scatter_slot_option_logits(
        projected_slots,
        slot_mask,
        option_mask,
        plan.slot_opt_mask,
        plan.inverse,
        active_slot_indices=plan.active_slot_indices,
        valid_logit_indices=plan.valid_logit_indices,
    )


def _forward_readout_head(
    trainer: Any,
    model: nn.Module,
    unwrapped: DecisionModel,
    inputs: dict[str, torch.Tensor | Any],
) -> torch.Tensor:
    """Compute ``[B, Q_max, K_max]`` option logits through :class:`DecisionModel` while firing FSDP2 hooks."""
    slot_mask = inputs["slot_mask"].bool()
    option_mask = inputs["option_mask"].bool()
    backbone = _readout_backbone(trainer, unwrapped)
    readout = unwrapped.readout
    plan = _resolve_slot_indices(inputs)
    num_options = readout.weight.size(0)
    slice_rows = ceil8(plan.unique_option_ids.numel()) < num_options
    column_indices = (
        plan.inverse
        if slice_rows
        else (
            inputs["active_option_ids"].long()
            if "active_option_ids" in inputs
            else plan.unique_option_ids[plan.inverse]
        )
    )
    readout_logits = trainer._chunked_forward_redirection(
        model,
        unwrapped,
        partial(_run_linear_readout_rows, trainer, backbone, readout, slice_rows=slice_rows),
        flat_positions=plan.flat_positions,
        unique_option_ids=plan.unique_option_ids,
        **_backbone_inputs(inputs),
    )
    return _scatter_slot_option_logits(
        readout_logits,
        slot_mask,
        option_mask,
        plan.slot_opt_mask,
        column_indices,
        active_slot_indices=plan.active_slot_indices,
        valid_logit_indices=plan.valid_logit_indices,
    )


def forward_decision_option_logits(
    trainer: Any,
    model: nn.Module,
    inputs: dict[str, torch.Tensor | Any],
) -> torch.Tensor:
    """Return ``[B, Q_max, K_max]`` option logits with invalid options masked to ``-inf``."""
    unwrapped = _unwrap_model(trainer, model)
    if isinstance(unwrapped, DecisionModel):
        return _forward_readout_head(trainer, model, unwrapped, inputs)
    return _forward_option_token(trainer, model, unwrapped, inputs)
