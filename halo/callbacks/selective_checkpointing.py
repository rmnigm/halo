"""Full-attention-prioritized selective gradient checkpointing, measured at step 2 and applied from step 3 on."""

from __future__ import annotations

import logging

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
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    apply_checkpointed_layer_indices,
    plan_budget_bytes_for_fraction,
    plan_layers,
    resolve_checkpointed_layer_count,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import rank_max, rank_min, reject_divergent_settings
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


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
                tokens = hidden.numel() // max(hidden.shape[-1], 1)
                self.max_measured_tokens = max(self.max_measured_tokens, tokens)
        prev_input = self._layer_input
        out = super()._measure(function, *args, **kwargs)
        self._layer_input = max(prev_input, self._layer_input)
        return out


class SelectiveCheckpointingCallback(TrainerCallback):
    """Measure step :data:`MEASURE_STEP` fully checkpointed, scale unpacked activation readings to ``max_tokens``,
    and relax per-layer checkpointing from step 3 on while keeping ``full_attention`` layers uncheckpointed first."""

    def __init__(
        self,
        *,
        max_tokens: int = 0,
        packed_rows: bool = False,
        budget_fraction: float | None = None,
        total_device_bytes: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ) -> None:
        self.max_tokens = max_tokens
        self.packed_rows = packed_rows
        self.budget_fraction = budget_fraction
        self.total_device_bytes = total_device_bytes
        self.reader = reader
        self.checkpointed_indices: set[int] | None = None
        self._steps_begun = 0
        self._probe: _TokenAwareStepMemoryProbe | None = None
        self._decided = False

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if not self._decided and self._steps_begun == MEASURE_STEP and model is not None:
            self._probe = _TokenAwareStepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        reading = probe.close()
        self._decided = True
        if rank_max([1 if reading is None else 0])[0]:
            if is_global_main_process():
                logger.info(
                    "Selective gradient checkpointing skipped: no checkpointed layer recomputed at the measured step."
                )
            return

        layers = plan_layers(model)
        num_layers = len(layers)
        if num_layers == 0:
            return

        local = (
            scale_step_memory_for_max_tokens(
                reading,
                probe.max_measured_tokens,
                self.max_tokens,
                num_layers=num_layers,
                baseline_bytes=probe.baseline_bytes,
            )
            if not self.packed_rows and self.max_tokens > 0
            else reading
        )
        world = step_memory_across_ranks(local)
        total_device_bytes = self.total_device_bytes
        if total_device_bytes is None:
            total_device_bytes = rank_min(
                [torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory]
            )[0]
        fraction = selective_gc_budget_fraction() if self.budget_fraction is None else self.budget_fraction
        budget = plan_budget_bytes_for_fraction(world, total_device_bytes, fraction)
        checkpointed_count, predicted = resolve_checkpointed_layer_count(world, num_layers, budget)

        base = base_transformers_model(model)
        cfg = getattr(base, "config", None)
        layer_types = getattr(text_config(cfg), "layer_types", None) if cfg is not None else None
        checkpointed = select_checkpointed_layer_indices(num_layers, checkpointed_count, layer_types)
        reject_divergent_settings(
            {"checkpointed_layers": sorted(checkpointed)},
            "The selective gradient-checkpointing plan",
            "Set HALO_SELECTIVE_GC=0 to keep full checkpointing.",
        )

        applied = apply_checkpointed_layer_indices(model, checkpointed)
        self.checkpointed_indices = checkpointed
        if is_global_main_process():
            gib = 2**30
            full_detail = ""
            if layer_types is not None and len(layer_types) == num_layers:
                full_total = sum(kind == "full_attention" for kind in layer_types)
                full_unckpt = sum(
                    kind == "full_attention" and idx not in checkpointed for idx, kind in enumerate(layer_types)
                )
                full_detail = f", full_attention uncheckpointed={full_unckpt}/{full_total}"
            step_num = getattr(state, "global_step", self._steps_begun)
            logger.info(
                f"Selective gradient checkpointing at step {step_num}: checkpointed {applied}/{num_layers} layers"
                f"{full_detail}, predicted peak {predicted / gib:.2f} GiB against {budget / gib:.2f} GiB budget "
                f"(measured {probe.max_measured_tokens} tokens, max {self.max_tokens or probe.max_measured_tokens}, "
                f"layer activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )
