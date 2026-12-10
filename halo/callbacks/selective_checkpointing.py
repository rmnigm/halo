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
    plan_budget_bytes_fixed_slack,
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
FP8_COL_CACHE_SAFETY_RESERVE_BYTES = 1 * 2**30


def _predict_selective_peak(step: StepMemory, num_layers: int, checkpointed: set[int]) -> int:
    count = len(checkpointed)
    if count == num_layers:
        return max(step.head_phase_peak, step.backward_peak, step.peak)
    extra = max(0, step.layer_recompute_bytes - step.layer_input_bytes)
    unckpt = num_layers - count
    head = step.head_phase_peak + unckpt * extra
    if count == 0:
        bwd = step.backward_peak + unckpt * extra - step.layer_recompute_bytes
    else:
        coexisting = max(0, unckpt - 1) if (num_layers - 1) not in checkpointed else unckpt
        bwd = step.backward_peak + coexisting * extra
    return max(head, bwd, step.peak)


def _resolve_selective_checkpointed_layers(
    step: StepMemory, num_layers: int, budget_bytes: int, layer_types: Sequence[str] | None
) -> tuple[set[int], int]:
    for count in range(num_layers):
        ckpt = select_checkpointed_layer_indices(num_layers, count, layer_types)
        if (pred := _predict_selective_peak(step, num_layers, ckpt)) <= budget_bytes:
            return ckpt, pred
    full = set(range(num_layers))
    return full, _predict_selective_peak(step, num_layers, full)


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
        in_ptr = hidden.untyped_storage().data_ptr() if plain else 0
        in_bytes = hidden.untyped_storage().nbytes() if plain else 0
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
        if in_bytes and not retained and self._recompute:
            self._recompute[-1] = max(0, self._recompute[-1] - in_bytes)
        return out


class SelectiveCheckpointingCallback(TrainerCallback):
    """Measure step :data:`MEASURE_STEP`, relax checkpointing from step 3 on (keeping ``full_attention`` uncheckpointed
    first), and cache Blackwell NVFP4 or col-major FP8 backward weights in leftover headroom."""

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
        self.cached_fp8_col_count, self._steps_begun, self._decided = 0, 0, False
        self._probe: _TokenAwareStepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if not self._decided and self._steps_begun == MEASURE_STEP and model is not None:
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
                logger.info("Selective GC skipped: no checkpointed layer recomputed at measured step.")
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
        frac = selective_gc_budget_fraction() if self.budget_fraction is None else self.budget_fraction
        budget = plan_budget_bytes_fixed_slack(world, total_bytes, frac)
        cfg = getattr(base_transformers_model(model), "config", None)
        layer_types = getattr(text_config(cfg), "layer_types", None) if cfg is not None else None
        checkpointed, predicted = _resolve_selective_checkpointed_layers(world, num_layers, budget, layer_types)

        fp8_all = list(iter_frozen_fp8_weights(model))
        nvfp4_pool = sorted(
            ((k, fw) for k, fw in fp8_all if fw.uses_nvfp4_bwd_cache), key=lambda it: (-it[1].w_fp8.numel(), it[0])
        )
        fp8_only = [(k, fw) for k, fw in fp8_all if not fw.uses_nvfp4_bwd_cache]
        pool = (*nvfp4_pool, *fp8_only) if not checkpointed else nvfp4_pool
        targets: list[tuple[str, FrozenFP8Weight]] = []
        cum = 0
        if predicted + FP8_COL_CACHE_SAFETY_RESERVE_BYTES < budget:
            for key, fw in pool:
                extra = fw.col_cache_bytes
                if extra > 0 and predicted + cum + extra + FP8_COL_CACHE_SAFETY_RESERVE_BYTES <= budget:
                    targets.append((key, fw))
                    cum += extra

        reject_divergent_settings(
            {"checkpointed_layers": sorted(checkpointed), "cached_fp8_col_layers": [k for k, _ in targets]},
            "The selective gradient-checkpointing plan",
            "Set HALO_SELECTIVE_GC=0 to keep full checkpointing.",
        )
        applied = apply_checkpointed_layer_indices(model, checkpointed)
        if self.reader is CUDA_MEMORY and torch.cuda.is_available():
            torch.cuda.empty_cache()
        cached_bytes = sum(fw.cache_col_major() for _, fw in targets)
        self.checkpointed_indices, self.cached_fp8_col_count = checkpointed, len(targets)

        if is_global_main_process():
            gib = 2**30
            full_detail = ""
            if layer_types is not None and len(layer_types) == num_layers:
                f_tot = sum(k == "full_attention" for k in layer_types)
                f_un = sum(k == "full_attention" and i not in checkpointed for i, k in enumerate(layer_types))
                full_detail = f", full_attention uncheckpointed={f_un}/{f_tot}"
            step_num = getattr(state, "global_step", self._steps_begun)
            logger.info(
                f"Selective GC step {step_num}: checkpointed {applied}/{num_layers} layers{full_detail}, "
                f"predicted {(predicted + cum) / gib:.2f}/{budget / gib:.2f} GiB "
                f"(measured {probe.max_measured_tokens} tok, max {self.max_tokens or probe.max_measured_tokens}, "
                f"layer {world.layer_recompute_bytes / gib:.3f} GiB)."
            )
            if targets:
                n_nv = sum(fw.w_nvfp4_bwd_cache is not None for _, fw in targets)
                lbl = f"NVFP4 bwd ({n_nv} NVFP4, {len(targets) - n_nv} FP8)" if n_nv else "col-major FP8"
                logger.info(
                    f"Cached {lbl} for {len(targets)}/{len(fp8_all)} projections (+{cached_bytes / gib:.2f} GiB)."
                )
