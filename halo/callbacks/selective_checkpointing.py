"""Select checkpointed layers from step-two memory, then cache backward weights in the remaining budget."""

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
    plan_budget_bytes_fixed_slack,
    plan_layers,
    predict_peak_for_count,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.packed_lora import iter_frozen_fp8_weights
from halo.runtime.consensus import rank_max, rank_min, reject_divergent_settings
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
FP8_COL_CACHE_SAFETY_RESERVE_BYTES = 1 * 2**30


def _predict_selective_peak(step: StepMemory, num_layers: int, checkpointed: set[int]) -> int:
    return predict_peak_for_count(
        step, num_layers, len(checkpointed), last_layer_checkpointed=num_layers - 1 in checkpointed
    )


def _resolve_selective_checkpointed_layers(
    step: StepMemory, num_layers: int, budget_bytes: int, layer_types: Sequence[str] | None
) -> tuple[set[int], int]:
    for count in range(num_layers + 1):
        ckpt = select_checkpointed_layer_indices(num_layers, count, layer_types)
        pred = _predict_selective_peak(step, num_layers, ckpt)
        if pred <= budget_bytes or count == num_layers:
            return ckpt, pred
    raise ValueError("num_layers cannot be negative.")


class _TokenAwareStepMemoryProbe(StepMemoryProbe):
    def __init__(self, model, reader: MemoryReader):
        self.max_measured_tokens, self.baseline_bytes = 0, reader.allocated()
        super().__init__(model, reader)

    def _measure(self, function, *args, **kwargs):
        hidden = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
        if not in_backward_pass():
            if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                self.max_measured_tokens = max(self.max_measured_tokens, hidden.numel() // max(hidden.shape[-1], 1))
            prev_in = self._layer_input
            out = super()._measure(function, *args, **kwargs)
            self._layer_input = max(prev_in, self._layer_input)
            return out
        plain = isinstance(hidden, torch.Tensor) and type(hidden.data) is torch.Tensor and hidden.numel() > 0
        storage = hidden.untyped_storage() if plain else None
        in_ptr = storage.data_ptr() if storage is not None else 0
        retained = False
        prev = torch._C._autograd._top_saved_tensors_default_hooks(True)
        prev_pack, prev_unpack = prev if prev is not None else (lambda t: t, lambda t: t)

        def _pack(t: torch.Tensor):
            nonlocal retained
            if in_ptr and type(t.data) is torch.Tensor and t.untyped_storage().data_ptr() == in_ptr:
                retained = True
            return prev_pack(t)

        with torch.autograd.graph.saved_tensors_hooks(_pack, prev_unpack):
            out = super()._measure(function, *args, **kwargs)
        # Checkpointed recompute holds args[0] externally, so an unretained input inflates delta by in_bytes.
        if storage is not None and not retained and self._recompute:
            self._recompute[-1] = max(0, self._recompute[-1] - storage.nbytes())
        return out


class SelectiveCheckpointingCallback(TrainerCallback):
    def __init__(
        self,
        *,
        max_tokens: int = 0,
        budget_fraction: float | None = None,
        total_device_bytes: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ) -> None:
        self.max_tokens, self.budget_fraction = max_tokens, budget_fraction
        self.total_device_bytes, self.reader = total_device_bytes, reader
        self.checkpointed_indices: set[int] | None = None
        self.cached_fp8_col_count = self._steps_begun = 0
        self._probe: _TokenAwareStepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._steps_begun == MEASURE_STEP and model is not None:
            if self.reader is CUDA_MEMORY and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._probe = _TokenAwareStepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        reading = probe.close()
        if rank_max([1 if reading is None else 0])[0]:
            if is_global_main_process():
                logger.info("Selective GC skipped: no checkpointed layer recomputed at measured step.")
            return
        if not (num_layers := len(plan_layers(model))):
            return
        tokens = probe.max_measured_tokens
        local = scale_step_memory_for_max_tokens(
            reading, tokens, self.max_tokens, num_layers=num_layers, baseline_bytes=probe.baseline_bytes
        )
        world = step_memory_across_ranks(local)
        total_bytes = self.total_device_bytes
        if total_bytes is None:
            total_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
        frac = selective_gc_budget_fraction() if self.budget_fraction is None else self.budget_fraction
        budget = plan_budget_bytes_fixed_slack(world, total_bytes, frac)
        cfg = getattr(base_transformers_model(model), "config", None)
        layer_types = getattr(text_config(cfg), "layer_types", None)
        checkpointed, predicted = _resolve_selective_checkpointed_layers(world, num_layers, budget, layer_types)

        nvfp4, fp8 = [], []
        for key, weight in iter_frozen_fp8_weights(model):
            (nvfp4 if weight.uses_nvfp4_bwd_cache else fp8).append((key, weight))
        # Avoid streaming the head at peak memory, then fit as many decoder projections as possible.
        nvfp4.sort(key=lambda item: (0 if "lm_head" in item[0] else 1, item[1].w_fp8.numel(), item[0]))
        targets: dict[str, FrozenFP8Weight] = {}
        room = budget - predicted - FP8_COL_CACHE_SAFETY_RESERVE_BYTES
        for key, weight in nvfp4 if checkpointed else nvfp4 + fp8:
            if 0 < (cost := weight.col_cache_bytes) <= room:
                targets[key] = weight
                room -= cost

        reject_divergent_settings(
            {"checkpointed_layers": sorted(checkpointed), "cached_fp8_col_layers": list(targets)},
            "The selective gradient-checkpointing plan",
            "Set HALO_SELECTIVE_GC=0 to keep full checkpointing.",
        )
        applied = apply_checkpointed_layer_indices(model, checkpointed)
        if self.reader is CUDA_MEMORY and torch.cuda.is_available():
            torch.cuda.empty_cache()
        cached_bytes = sum(fw.cache_col_major() for fw in targets.values())
        self.checkpointed_indices, self.cached_fp8_col_count = checkpointed, len(targets)

        if is_global_main_process():
            gib, step = 2**30, getattr(state, "global_step", self._steps_begun)
            n4 = sum(w.w_nvfp4_bwd_cache is not None for w in targets.values())
            logger.info(
                f"Selective GC step {step} checkpointed {applied}/{num_layers} layers for {self.max_tokens or tokens} "
                f"tokens (measured {tokens}). Cached {n4} NVFP4 and {len(targets) - n4} FP8 projections "
                f"({cached_bytes / gib:.2f} GiB). Peak {(predicted + cached_bytes) / gib:.2f}/{budget / gib:.2f} GiB."
            )
