"""Full-attention-prioritized selective gradient checkpointing, measured at step 2 and applied from step 3 on, with
Blackwell NVFP4 backward weight caching and leftover-headroom FP8 col-major caching."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import (
    CUDA_MEMORY,
    MEASURE_STEP,
    MemoryReader,
    StepMemoryProbe,
    step_memory_across_ranks,
)
from halo.env import selective_gc_budget_fraction
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_checkpointed_layer_indices,
    plan_budget_bytes_for_fraction,
    plan_layers,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.packed_lora import iter_frozen_fp8_weights
from halo.runtime.consensus import rank_max, rank_min, reject_divergent_settings
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Headroom floor kept free before caching column-major FP8 transposes so allocator bursts never OOM.
FP8_COL_CACHE_SAFETY_RESERVE_BYTES = 2 * 2**30
# Minimum per-layer recompute footprint at which trading sliding-layer activation caches for NVFP4-bwd pays off.
NVFP4_BWD_TRADE_MIN_LAYER_BYTES = 2 * 2**30


def _predict_selective_peak(step: StepMemory, num_layers: int, checkpointed: set[int]) -> int:
    """Peak allocated bytes when ``checkpointed`` layer indices remain checkpointed (last uncheckpointed layer frees
    before earlier recompute)."""
    checkpointed_count = len(checkpointed)
    if checkpointed_count == num_layers:
        return max(step.head_phase_peak, step.backward_peak, step.peak)
    per_layer_extra = max(0, step.layer_recompute_bytes - step.layer_input_bytes)
    uncheckpointed = num_layers - checkpointed_count
    head_phase = step.head_phase_peak + uncheckpointed * per_layer_extra
    if checkpointed_count == 0:
        backward = step.backward_peak + uncheckpointed * per_layer_extra - step.layer_recompute_bytes
    else:
        coexisting = max(0, uncheckpointed - 1) if (num_layers - 1) not in checkpointed else uncheckpointed
        backward = step.backward_peak + coexisting * per_layer_extra
    return max(head_phase, backward, step.peak)


def _resolve_selective_checkpointed_layers(
    step: StepMemory, num_layers: int, budget_bytes: int, layer_types: Sequence[str] | None
) -> tuple[set[int], int]:
    """Smallest checkpointed layer subset (prioritizing ``full_attention`` uncheckpointed) whose predicted peak fits
    ``budget_bytes``, with that prediction; falls back to full checkpointing when none fits."""
    for count in range(num_layers):
        checkpointed = select_checkpointed_layer_indices(num_layers, count, layer_types)
        predicted = _predict_selective_peak(step, num_layers, checkpointed)
        if predicted <= budget_bytes:
            return checkpointed, predicted
    full = set(range(num_layers))
    return full, _predict_selective_peak(step, num_layers, full)


class _TokenAwareStepMemoryProbe(StepMemoryProbe):
    """``StepMemoryProbe`` that also records the largest micro-batch token count and pre-step baseline bytes."""

    def __init__(self, model, reader: MemoryReader):
        self.max_measured_tokens = 0
        self.baseline_bytes = reader.allocated()
        super().__init__(model, reader)

    def _measure(self, function, *args, **kwargs):
        if not in_backward_pass():
            hidden = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
            if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                self.max_measured_tokens = max(self.max_measured_tokens, hidden.numel() // max(hidden.shape[-1], 1))
        prev_input = self._layer_input
        out = super()._measure(function, *args, **kwargs)
        self._layer_input = max(prev_input, self._layer_input)
        return out


class SelectiveCheckpointingCallback(TrainerCallback):
    """Measure step :data:`MEASURE_STEP` fully checkpointed, scale activation readings up to ``max_tokens`` when
    measured tokens are fewer, relax per-layer checkpointing from step 3 on while keeping ``full_attention`` layers
    uncheckpointed first, and cache column-major frozen FP8 weight transposes in leftover headroom."""

    def __init__(
        self,
        *,
        max_tokens: int = 0,
        budget_fraction: float | None = None,
        total_device_bytes: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ) -> None:
        self.max_tokens, self.budget_fraction, self.total_device_bytes, self.reader = (
            max_tokens,
            budget_fraction,
            total_device_bytes,
            reader,
        )
        self.checkpointed_indices: set[int] | None = None
        self.cached_fp8_col_count, self._steps_begun, self._decided = 0, 0, False
        self._probe: _TokenAwareStepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if not self._decided and self._steps_begun == MEASURE_STEP and model is not None:
            # Release stale reserved blocks from load/offload/step-1 lazy packing so reserved_peak reflects steady state.
            if self.reader is CUDA_MEMORY and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._probe = _TokenAwareStepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe, self._decided = self._probe, None, True
        reading = probe.close()
        if rank_max([1 if reading is None else 0])[0]:
            if is_global_main_process():
                logger.info(
                    "Selective gradient checkpointing skipped: no checkpointed layer recomputed at measured step."
                )
            return
        if not (num_layers := len(plan_layers(model))):
            return
        local = (
            scale_step_memory_for_max_tokens(
                reading,
                probe.max_measured_tokens,
                self.max_tokens,
                num_layers=num_layers,
                baseline_bytes=probe.baseline_bytes,
            )
            if self.max_tokens and probe.max_measured_tokens and self.max_tokens > probe.max_measured_tokens
            else reading
        )
        world = step_memory_across_ranks(local)
        total_bytes = (
            self.total_device_bytes
            if self.total_device_bytes is not None
            else rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
        )
        budget = plan_budget_bytes_for_fraction(
            world,
            total_bytes,
            selective_gc_budget_fraction() if self.budget_fraction is None else self.budget_fraction,
        )
        cfg = getattr(base_transformers_model(model), "config", None)
        layer_types = getattr(text_config(cfg), "layer_types", None) if cfg is not None else None
        checkpointed, predicted = _resolve_selective_checkpointed_layers(world, num_layers, budget, layer_types)

        fp8_candidates = list(iter_frozen_fp8_weights(model, mode="fp8_bwd"))
        nvfp4_candidates = sorted(
            ((k, fw) for k, fw in fp8_candidates if fw.uses_nvfp4_bwd_cache),
            key=lambda item: (-item[1].w_fp8.numel(), item[0]),
        )
        fp8_only_candidates = [(k, fw) for k, fw in fp8_candidates if not fw.uses_nvfp4_bwd_cache]

        cached_fp8_targets: list[tuple[str, FrozenFP8Weight]] = []
        cum_bytes = 0
        if not checkpointed:
            if predicted + FP8_COL_CACHE_SAFETY_RESERVE_BYTES < budget:
                for owner_key, fw in (*nvfp4_candidates, *fp8_only_candidates):
                    extra = fw.col_cache_bytes
                    if extra > 0 and predicted + cum_bytes + extra + FP8_COL_CACHE_SAFETY_RESERVE_BYTES <= budget:
                        cached_fp8_targets.append((owner_key, fw))
                        cum_bytes += extra
        elif nvfp4_candidates:
            has_full_attn = (
                layer_types is not None
                and len(layer_types) == num_layers
                and any(k == "full_attention" for k in layer_types)
            )
            if has_full_attn and world.layer_recompute_bytes >= NVFP4_BWD_TRADE_MIN_LAYER_BYTES:
                assert layer_types is not None
                base_full_unckpt = sum(
                    k == "full_attention" and i not in checkpointed for i, k in enumerate(layer_types)
                )
                trade_count = max(len(checkpointed), num_layers - base_full_unckpt)
                trade_ckpt = select_checkpointed_layer_indices(num_layers, trade_count, layer_types)
                floor_peak = _predict_selective_peak(world, num_layers, trade_ckpt)
            else:
                floor_peak = predicted
            if floor_peak + FP8_COL_CACHE_SAFETY_RESERVE_BYTES < budget:
                for owner_key, fw in nvfp4_candidates:
                    extra = fw.col_cache_bytes
                    if extra > 0 and floor_peak + cum_bytes + extra + FP8_COL_CACHE_SAFETY_RESERVE_BYTES <= budget:
                        cached_fp8_targets.append((owner_key, fw))
                        cum_bytes += extra
            if cum_bytes and floor_peak < predicted:
                layer_budget = budget - cum_bytes - FP8_COL_CACHE_SAFETY_RESERVE_BYTES
                checkpointed, predicted = _resolve_selective_checkpointed_layers(
                    world, num_layers, layer_budget, layer_types
                )

        reject_divergent_settings(
            {"checkpointed_layers": sorted(checkpointed), "cached_fp8_col_layers": [k for k, _ in cached_fp8_targets]},
            "The selective gradient-checkpointing plan",
            "Set HALO_SELECTIVE_GC=0 to keep full checkpointing.",
        )
        applied = apply_checkpointed_layer_indices(model, checkpointed)
        cached_bytes = sum(fw.cache_col_major() for _, fw in cached_fp8_targets)
        self.checkpointed_indices, self.cached_fp8_col_count = checkpointed, len(cached_fp8_targets)

        if is_global_main_process():
            gib, full_detail = 2**30, ""
            if layer_types is not None and len(layer_types) == num_layers:
                full_total = sum(k == "full_attention" for k in layer_types)
                full_unckpt = sum(k == "full_attention" and i not in checkpointed for i, k in enumerate(layer_types))
                full_detail = f", full_attention uncheckpointed={full_unckpt}/{full_total}"
            step_num = getattr(state, "global_step", self._steps_begun)
            logger.info(
                f"Selective gradient checkpointing at step {step_num}: checkpointed {applied}/{num_layers} layers"
                f"{full_detail}, predicted peak {(predicted + cum_bytes) / gib:.2f} GiB against {budget / gib:.2f} GiB budget "
                f"(measured {probe.max_measured_tokens} tokens, max {self.max_tokens or probe.max_measured_tokens}, "
                f"layer activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )
            if cached_fp8_targets:
                nvfp4_cached = sum(fw.w_nvfp4_bwd_cache is not None for _, fw in cached_fp8_targets)
                label = (
                    f"NVFP4 backward weights ({nvfp4_cached} NVFP4, {len(cached_fp8_targets) - nvfp4_cached} FP8)"
                    if nvfp4_cached
                    else "col-major FP8 transpose"
                )
                logger.info(
                    f"Cached {label} for {len(cached_fp8_targets)}/{len(fp8_candidates)} projections "
                    f"(+{cached_bytes / gib:.2f} GiB)."
                )
