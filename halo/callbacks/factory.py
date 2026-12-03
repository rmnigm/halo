"""The run's callback roster, and the reorder that lets metric callbacks reach the report-to integrations."""

from __future__ import annotations

import logging

import torch
from transformers import TrainerCallback

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.efficiency import EfficiencyCallback
from halo.callbacks.media_offload import UnusedMediaOffloadCallback
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.callbacks.parameter_stats import ParameterStatsCallback
from halo.callbacks.selective_checkpointing import SelectiveCheckpointingCallback
from halo.callbacks.torch_profiler import TorchProfilerCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import offload_unused_vision_enabled, selective_gc_enabled
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import is_looped
from halo.models.introspection.module_tree import media_module_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import BIAS_UPDATE_MODES, BalancingMode
from halo.models.moe.config_fields import resolve_moe_routing

logger = logging.getLogger(__name__)


def _metric_log_period(training_config) -> int:
    """Only ``on_log`` consumes MoE load metrics. A ``logging_steps`` below 1 is a ratio of total steps and carries no
    period, so every step derives."""
    logging_steps = getattr(training_config, "logging_steps", 1) or 1
    return int(logging_steps) if logging_steps >= 1 else 1


def _resolve_max_batch_tokens(training_config, max_seq_len: int | None, trainer_cls: type | None = None) -> int:
    declared = (
        trainer_cls.declared_row_length(training_config)
        if trainer_cls is not None and hasattr(trainer_cls, "declared_row_length")
        else getattr(training_config, "max_length", None)
    )
    seq_len = max_seq_len or declared or 0
    batch_size = getattr(training_config, "per_device_train_batch_size", 1) or 1
    rows_per_example = getattr(trainer_cls, "FORWARD_ROWS_PER_EXAMPLE", 1) if trainer_cls is not None else 1
    return int(batch_size) * int(rows_per_example) * int(seq_len) if seq_len > 0 else 0


def _is_selective_gc_eligible(
    args,
    training_config,
    base_model,
    parallelism_config: ParallelismConfig,
    *,
    packed_rows: bool,
    max_tokens: int,
    multimodal_rows: bool | None,
    trainer_cls: type | None,
) -> bool:
    if not selective_gc_enabled():
        return False
    if getattr(args, "gradient_checkpointing_plan", "off") != "off":
        return False
    if not getattr(training_config, "gradient_checkpointing", False):
        return False
    if not packed_rows and max_tokens <= 0:
        return False
    gc_kwargs = getattr(training_config, "gradient_checkpointing_kwargs", None) or {}
    if "every_n_layers" in gc_kwargs or gc_kwargs.get("offload", False):
        return False
    if parallelism_config.pp_size != 1 or getattr(parallelism_config, "ep_group_size", 1) != 1:
        return False
    if getattr(training_config, "torch_compile", False) or getattr(training_config, "auto_find_batch_size", False):
        return False
    if multimodal_rows or getattr(trainer_cls, "SYNCS_TO_EXTERNAL_GENERATOR", False):
        return False
    if not torch.cuda.is_available() or not isinstance(base_model, torch.nn.Module):
        return False
    cfg = getattr(base_model, "config", None)
    if cfg is not None and is_looped(cfg):
        return False
    return len(plan_layers(base_model)) > 0


def build_run_callbacks(
    args,
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    *,
    balancing_mode: BalancingMode,
    generate_callback: TrainerCallback | None = None,
    max_seq_len: int | None = None,
    packed_rows: bool = False,
    multimodal_rows: bool | None = None,
    trainer_cls: type | None = None,
) -> list[TrainerCallback | type[TrainerCallback]]:
    """The callbacks ``args`` enable, in roster order. Runs no collective. Enabling the efficiency callback sets
    ``include_num_input_tokens_seen="all"``; ``max_seq_len`` is its length bound where the declared length fields do
    not sum to one (a multi-turn RL trajectory)."""
    if balancing_mode == "auto":
        raise ValueError("build_run_callbacks needs the balancing mode configure_moe_balancing resolved, got 'auto'.")
    routing = resolve_moe_routing(model)
    callbacks: list[TrainerCallback | type[TrainerCallback]] = [ParameterStatsCallback]
    if generate_callback is not None:
        callbacks.append(generate_callback)

    if args.enable_efficiency_metrics:
        # After TrainingArguments.__post_init__, so the bool is never coerced into the tri-state.
        training_config.include_num_input_tokens_seen = "all"
        callbacks.append(
            EfficiencyCallback(
                parallelism_config=parallelism_config,
                num_full_model_params=args.num_full_model_params,
                report_mfu_diagnostics=args.report_mfu_diagnostics,
                max_seq_len=max_seq_len,
                script_args=args,
            )
        )

    # MoEMetricsCallback needs outputs.router_logits, which neither the bias modes' EP layers nor a
    # PP stage's bare-tensor forward populate; BalancingBiasCallback emits moe/* there instead.
    if args.enable_moe_metrics and routing.routes_between_experts and balancing_mode not in BIAS_UPDATE_MODES:
        if parallelism_config.pp_size > 1:
            logger.info(
                "MoEMetricsCallback disabled under pipeline parallelism (pp_size="
                f"{parallelism_config.pp_size}): stage forwards return bare tensors without "
                "router_logits. Under PP, moe/* load metrics come from moe_balancing=bias_update, on a family "
                "whose EP layers export the bias."
            )
        else:
            callbacks.append(
                MoEMetricsCallback(
                    topk=routing.top_k,
                    exclude_last_slot=routing.exclude_last_slot,
                    # Only aux_loss requires router logits; under `none` the toolkit adds nothing.
                    enable_router_logits=(balancing_mode == "aux_loss"),
                    log_every_n_steps=_metric_log_period(training_config),
                )
            )

    if balancing_mode in BIAS_UPDATE_MODES:
        callbacks.append(
            BalancingBiasCallback(
                update_rate=args.router_balancing_rate,
                exclude_last_slot=routing.exclude_last_slot,
                top_k=routing.top_k,
                log_every_n_steps=_metric_log_period(training_config),
            )
        )

    if args.enable_torch_profiler:
        callbacks.append(
            TorchProfilerCallback(
                output_dir=args.profiler_output_dir,
                wait=args.profiler_wait,
                warmup=args.profiler_warmup,
                active=args.profiler_active,
                ranks=args.profiler_ranks,
                memory_snapshot=args.profiler_record_memory_snapshot,
            )
        )

    base_model = base_transformers_model(model)
    if (
        offload_unused_vision_enabled()
        and multimodal_rows is False
        and not getattr(trainer_cls, "SYNCS_TO_EXTERNAL_GENERATOR", False)
        and generate_callback is None
        and isinstance(base_model, torch.nn.Module)
        and media_module_names(base_model)
    ):
        callbacks.append(UnusedMediaOffloadCallback())

    max_tokens = _resolve_max_batch_tokens(training_config, max_seq_len, trainer_cls)
    if _is_selective_gc_eligible(
        args,
        training_config,
        base_model,
        parallelism_config,
        packed_rows=packed_rows,
        max_tokens=max_tokens,
        multimodal_rows=multimodal_rows,
        trainer_cls=trainer_cls,
    ):
        callbacks.append(
            SelectiveCheckpointingCallback(
                max_tokens=max_tokens,
            )
        )
    return callbacks


def reorder_integration_callbacks_last(trainer) -> None:
    """Move HF report-to callbacks to the tail: HF wires them first, so their ``on_log`` would relay the logs dict
    before user callbacks add keys."""
    handler = trainer.callback_handler
    integrations, others = [], []
    for cb in handler.callbacks:
        if type(cb).__module__.startswith("transformers.integrations"):
            integrations.append(cb)
        else:
            others.append(cb)
    handler.callbacks = others + integrations
