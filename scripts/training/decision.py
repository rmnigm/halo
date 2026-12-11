#!/usr/bin/env python3
"""Train a Decision Model with option-token ``lm_head`` slicing or a dedicated ``DecisionReadoutHead``."""

from __future__ import annotations

import dataclasses
import logging
import os
from collections.abc import Sequence
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
from datasets import DatasetDict
from transformers import AutoModel

from halo.checkpoint.format import DECISION_READOUT_FILE
from halo.checkpoint.weights_source import weights_read_at, weights_read_from
from halo.configs.decision import DecisionConfig, DecisionScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.decision_protocol import encode_decision_batch, resolve_option_tokens
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import (
    apply_max_length,
    default_padded_attn_implementation,
    load_model_and_tokenizer,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.decision import attach_decision_head, download_decision_sidecars, read_lm_head_rows
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.model_source import fetch_checkpoint_config
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.model_loading.parallel.whole_model import warm_attention_kernels
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import effective_attn_implementation
from halo.models.decision.readout import DecisionReadoutSpec, read_decision_config, resolve_decision_readout_spec
from halo.runtime.collectives import barrier, broadcast_from_rank0, collective_device
from halo.runtime.consensus import rank_consensus, reject_across_ranks
from halo.runtime.ranks import is_global_main_process, is_local_main_process
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.decision.loss import SOFT_DECISION_LOSS_TYPES
from halo.trainers.decision.rules import reject_decision_script_conflicts
from halo.trainers.decision.trainer import DecisionTrainer

logger = logging.getLogger(__name__)

_PRETOKENIZED_REQUIRED_COLS = ("input_ids", "slot_positions", "option_ids", "question_types", "labels")


def _resolve_sidecar_dir_across_ranks(model_source: str, revision: str | None) -> str:
    """COLLECTIVE. Download decision sidecars once per node (local rank 0) so multi-node non-shared HF caches work."""
    if os.path.isdir(model_source):
        return model_source
    local_dir = download_decision_sidecars(model_source, revision) if is_local_main_process() else ""
    barrier()
    # Local cache is now populated on this node; non-local-main ranks resolve their node's cached directory directly.
    return local_dir if is_local_main_process() else download_decision_sidecars(model_source, revision)


def _read_lm_head_rows_across_ranks(
    checkpoint_source: str,
    revision: str | None,
    token_ids: Sequence[int],
    *,
    expected_hidden: int,
) -> tuple[torch.Tensor, str]:
    """COLLECTIVE. Stream ``lm_head.weight[token_ids]`` on rank 0 and broadcast the small slice."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return read_lm_head_rows(checkpoint_source, revision, token_ids, expected_hidden=expected_hidden)
    rows: torch.Tensor | None = None
    lm_head_key = ""
    error_msg: str | None = None
    if is_global_main_process():
        try:
            rows, lm_head_key = read_lm_head_rows(
                checkpoint_source, revision, token_ids, expected_hidden=expected_hidden
            )
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
    remote_error, lm_head_key, dtype_name = broadcast_from_rank0(
        (error_msg, lm_head_key, str(rows.dtype).removeprefix("torch.") if rows is not None else None)
    )
    if remote_error is not None:
        raise ValueError(remote_error)
    comm_device = collective_device()
    row_dtype = getattr(torch, dtype_name)
    buf = (
        rows.to(device=comm_device, dtype=row_dtype).contiguous()
        if rows is not None
        else torch.empty((len(token_ids), expected_hidden), device=comm_device, dtype=row_dtype)
    )
    del rows
    dist.broadcast(buf, src=0)
    return buf, lm_head_key


def _is_pretokenized_split(split_ds: Any) -> bool:
    cols = set(split_ds.column_names)
    return all(col in cols for col in _PRETOKENIZED_REQUIRED_COLS)


def _plan_decision_attention(
    args: DecisionScriptArguments,
    decision_config: DecisionConfig,
    model_config: ModelArguments,
    checkpoint_config: Any,
    *,
    init_from_scratch: bool,
) -> str | None:
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    if decision_config.padding_free:
        return plan_row_attention(
            model_config,
            decision_config,
            sinks_policy=sinks_policy,
            padding_free=True,
            checkpoint_config=checkpoint_config,
            init_from_scratch=init_from_scratch,
        ).attn_default
    if sinks_policy.live:
        return model_config.attn_implementation
    return default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks)


def _reject_empty_split(split_ds: Any, split_name: str, max_length: int | None) -> None:
    """COLLECTIVE. Raise on every rank if any rank holds zero rows after preprocessing."""
    if not rank_consensus(len(split_ds) > 0).all_ok:
        raise ValueError(
            f"Decision {split_name!r} split is empty after preprocessing (max_length={max_length}). "
            "Check that examples fit within max_length and carry valid questions."
        )


def _prepare_datasets(
    ds: DatasetDict,
    used_splits: tuple[str, ...],
    *,
    args: DecisionScriptArguments,
    decision_config: DecisionConfig,
    tokenizer: Any,
    spec: DecisionReadoutSpec,
    codes: tuple[str, ...],
    option_token_ids: tuple[int, ...],
) -> DatasetDict:
    active_ds = DatasetDict({split: ds[split] for split in used_splits})
    pretok_flags = {split: _is_pretokenized_split(active_ds[split]) for split in used_splits}
    if any(pretok_flags.values()) and not all(pretok_flags.values()):
        raise ValueError(
            f"Decision splits mix pre-tokenized and raw formats ({pretok_flags}). "
            "Provide all splits in the same format."
        )

    if all(pretok_flags.values()):
        if (
            decision_config.loss_type in SOFT_DECISION_LOSS_TYPES
            and "soft_labels" not in active_ds["train"].column_names
        ):
            raise ValueError(
                f"loss_type={decision_config.loss_type!r} requires a 'soft_labels' column on pre-tokenized data."
            )
        if args.shuffle_options and is_global_main_process():
            logger.warning(
                "shuffle_options=True has no effect on pre-tokenized decision datasets: option order is already "
                "baked into input_ids."
            )
        return active_ds

    if decision_config.loss_type in SOFT_DECISION_LOSS_TYPES and not args.soft_targets_field:
        raise ValueError(
            f"loss_type={decision_config.loss_type!r} requires soft_targets_field to name the teacher-probability "
            "column in the dataset."
        )
    if decision_config.loss_type == "hybrid_ce" and not args.soft_targets_field:
        soft_err = None
        for split in used_splits:
            if "soft_labels" in set(active_ds[split].column_names):
                soft_err = (
                    f"loss_type='hybrid_ce' with soft_targets_field=None would silently drop the 'soft_labels' "
                    f"column in decision split {split!r}. Set soft_targets_field='soft_labels' to train on "
                    "teacher soft targets, or use loss_type='cross_entropy' for hard-label-only training."
                )
                break
        reject_across_ranks(soft_err, "Decision soft_labels validation", ValueError)

    required_cols = [args.state_field, args.questions_field, args.targets_field]
    if args.soft_targets_field:
        required_cols.append(args.soft_targets_field)
    missing_err = None
    for split in used_splits:
        missing = [col for col in required_cols if col not in set(active_ds[split].column_names)]
        if missing:
            missing_err = (
                f"Decision split {split!r} is missing required columns {missing} "
                f"(available={active_ds[split].column_names})."
            )
            break
    reject_across_ranks(missing_err, "Decision raw column validation", ValueError)

    num_proc = resolve_map_num_proc(decision_config.dataset_num_proc)
    encode_ids = option_token_ids if spec.mode == "lm_head" else None
    mapped: dict[str, Any] = {}
    for split in used_splits:
        split_ds = active_ds[split]
        worker = partial(
            encode_decision_batch,
            tokenizer=tokenizer,
            codes=codes,
            max_length=int(decision_config.max_length or 0),
            state_field=args.state_field,
            questions_field=args.questions_field,
            targets_field=args.targets_field,
            soft_targets_field=args.soft_targets_field,
            option_token_ids=encode_ids,
            shuffle_options=args.shuffle_options and split == "train",
            shuffle_options_seed=args.shuffle_options_seed,
        )
        mapped[split] = coordinated_map(
            split_ds,
            worker,
            num_proc=num_proc,
            batched=True,
            with_indices=True,
            remove_columns=split_ds.column_names,
            desc=f"Encoding decision {split} split",
            cache_key_extras={
                "codes": list(codes),
                "mode": spec.mode,
                "max_length": int(decision_config.max_length or 0),
                "shuffle_options": args.shuffle_options and split == "train",
                "shuffle_options_seed": args.shuffle_options_seed,
            },
        )
    return DatasetDict(mapped)


def main() -> None:
    args, decision_config, model_config, dist_args = parse_script_args(
        DecisionScriptArguments, DecisionConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args,
        decision_config,
        model_config,
        dist_args,
        script_prefix="decision",
        trainer_cls=DecisionTrainer,
    )
    parallelism_config: ParallelismConfig = context.parallelism_config

    checkpoint_config = fetch_checkpoint_config(model_config, tag="decision_config_probe")
    sidecar_dir = _resolve_sidecar_dir_across_ranks(context.model_source, model_config.model_revision)
    decision_metadata = read_decision_config(sidecar_dir)
    spec = resolve_decision_readout_spec(
        sidecar_dir,
        checkpoint_config,
        readout_mode=args.readout_mode,
        bidirectional_attention=args.bidirectional_attention,
    )
    reject_decision_script_conflicts(args, decision_config, model_config, spec, checkpoint_config)
    if args.attention_mode is not None:
        spec = dataclasses.replace(spec, attention_mode=args.attention_mode)

    attn_default = _plan_decision_attention(
        args,
        decision_config,
        model_config,
        checkpoint_config,
        init_from_scratch=dist_args.init_from_scratch,
    )

    ds, dataset_presharded = load_script_datasets(args, parallelism_config, conversation_field=None)
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Decision")

    # DecisionTrainer computes option-restricted loss outside the backbone forward, so keep Liger FLCE off while
    # keeping RMSNorm / SwiGLU fusions active.
    if decision_config.use_liger_kernel:
        decision_config.liger_kernel_config = {
            **(decision_config.liger_kernel_config or {}),
            "fused_linear_cross_entropy": False,
        }

    model_class = AutoModel if spec.mode == "linear_readout" else None
    backbone, tokenizer = load_model_and_tokenizer(
        context,
        decision_config,
        model_config,
        args,
        model_class=model_class,
        attn_default=attn_default,
    )
    tokenizer = apply_max_length(decision_config, args, backbone, tokenizer)

    has_readout_sidecar = bool(sidecar_dir and os.path.isfile(os.path.join(sidecar_dir, DECISION_READOUT_FILE)))
    will_init_from_lm_head = (
        spec.mode == "linear_readout"
        and args.init_readout_from_lm_head
        and not has_readout_sidecar
        and not dist_args.init_from_scratch
    )
    codes, resolved_token_ids = resolve_option_tokens(
        spec,
        tokenizer,
        require_token_ids=will_init_from_lm_head,
    )
    spec = dataclasses.replace(
        spec,
        codes=codes,
        token_ids=resolved_token_ids,
        num_options=len(resolved_token_ids) if spec.mode == "lm_head" and resolved_token_ids else spec.num_options,
    )

    if spec.bidirectional_attention:
        apply_bidirectional_attention(
            backbone,
            attn_implementation=effective_attn_implementation(getattr(backbone, "config", None)),
            attention_mode=spec.attention_mode,
        )
        warm_attention_kernels(backbone, dtype=resolve_training_dtype(decision_config))

    if args.train_readout_only:
        for param in backbone.parameters():
            param.requires_grad = False
        peft_config = None
    else:
        expected_task_type = "FEATURE_EXTRACTION" if spec.mode == "linear_readout" else "CAUSAL_LM"
        peft_config = configure_adapter_training(args, backbone, model_config, expected_task_type)

    model = attach_decision_head(
        backbone,
        spec,
        sidecar_dir=sidecar_dir,
        init_from_lm_head=will_init_from_lm_head,
        init_token_ids=resolved_token_ids,
        checkpoint_source=weights_read_from(backbone) or context.model_source,
        revision=weights_read_at(backbone) or model_config.model_revision,
        read_rows_fn=_read_lm_head_rows_across_ranks,
    )
    log_model_info(model, tokenizer)

    needs_eval_split = uses_evaluation(decision_config) or decision_config.fit_calibration_temperature
    used_splits: tuple[str, ...] = ("train", "test") if needs_eval_split and "test" in ds else ("train",)
    mapped_ds = _prepare_datasets(
        ds,
        used_splits,
        args=args,
        decision_config=decision_config,
        tokenizer=tokenizer,
        spec=spec,
        codes=codes,
        option_token_ids=resolved_token_ids,
    )
    _reject_empty_split(mapped_ds["train"], "train", decision_config.max_length)
    barrier()

    callbacks = configure_balancing_and_build_callbacks(
        args,
        decision_config,
        backbone,
        context,
        max_seq_len=decision_config.max_length,
        packed_rows=decision_config.padding_free,
    )
    merged_metadata = dict(decision_metadata) if decision_metadata is not None else {}
    merged_metadata.pop("calibration_temperatures", None)
    merged_metadata.update(
        {
            "mode": spec.mode,
            "num_options": spec.num_options,
            "hidden_size": spec.hidden_size,
            "bias": spec.bias,
            "bidirectional_attention": spec.bidirectional_attention,
            "codes": list(spec.codes),
            "token_ids": list(spec.token_ids),
            "calibration_temperature": 1.0,
        }
    )
    if spec.attention_mode is not None:
        merged_metadata["attention_mode"] = spec.attention_mode

    trainer = DecisionTrainer(
        model=model,
        args=decision_config,
        train_dataset=mapped_ds["train"],
        eval_dataset=mapped_ds.get("test"),
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
        readout_spec=spec,
        decision_metadata=merged_metadata,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="Decision")


if __name__ == "__main__":
    with_distributed_teardown(main)()
