"""Distributed Decision Model SFT trainer supporting option-token ``lm_head`` slicing and linear readout heads."""

import dataclasses
import logging
import math
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from datasets import Dataset
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from transformers import DataCollator, PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import EvalPrediction
from trl.trainer.utils import disable_dropout_in_model

from halo.checkpoint.atomic import apply_umask_mode, save_safetensors_file
from halo.checkpoint.config_export import finalize_exported_config
from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE, SAFETENSORS_METADATA
from halo.checkpoint.hub_layout import save_pretrained_layout
from halo.checkpoint.parallel.context import CheckpointContext, CheckpointLoadContext
from halo.checkpoint.parallel.reading import consensus_read
from halo.checkpoint.parallel.save import save_checkpoint
from halo.checkpoint.parallel.writing import save_pretrained_on_save_rank
from halo.checkpoint.weights_source import config_schema_source, weights_read_at
from halo.configs.decision import DecisionConfig
from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.data.collators.decision import DecisionDataCollator
from halo.data.decision_protocol import QUESTION_TYPE_IDS
from halo.data.rank_balanced_sampler import RankBalancedSampler, extract_sequence_lengths
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.models.attention.gpt_oss_sinks import gpt_oss_sinks_restored
from halo.models.attention.selection import effective_attn_implementation
from halo.models.decision.readout import (
    DecisionModel,
    DecisionReadoutSpec,
    head_state_mismatch,
    read_decision_config,
    write_decision_config,
)
from halo.models.introspection.config_access import config_export_ready
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_framework_wrappers
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.runtime.consensus import barrier_on_exit, reject_across_ranks
from halo.runtime.dtensor import copy_full_tensor, gather_full_tensors
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import is_global_main_process
from halo.trainers.decision.adapters import forward_decision_option_logits
from halo.trainers.decision.loss import build_decision_loss
from halo.trainers.decision.metrics import (
    compute_decision_metrics,
    fit_calibration_temperature,
    fit_per_type_calibration_temperatures,
    pack_decision_eval_outputs,
    unpack_decision_eval_outputs,
)
from halo.trainers.decision.rules import reject_unsupported_decision_args
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from halo.trainers.loop.dataloaders import resolve_data_seed

logger = logging.getLogger(__name__)

_OMITTABLE_METRICS = frozenset({"choice_accuracy", "noul_auroc", "score_mae"})


def _read_decision_config_file(path: str) -> dict[str, Any] | None:
    return read_decision_config(os.path.dirname(path))


def _ranks_checkpoints_on_metric(args: Any, metric_name: str) -> bool:
    return (getattr(args, "metric_for_best_model", None) or "").removeprefix("eval_") == metric_name


def _split_optimizer_readout_lr(optimizer: torch.optim.Optimizer, readout_ids: set[int], readout_lr: float) -> None:
    """Split each optimizer param group containing readout params into backbone and readout groups, preserving every
    existing group hyperparameter and parallel per-parameter metadata (such as ``param_names``)."""
    new_groups: list[dict[str, Any]] = []
    for group in optimizer.param_groups:
        params = group["params"]
        backbone_idx = [i for i, p in enumerate(params) if id(p) not in readout_ids]
        readout_idx = [i for i, p in enumerate(params) if id(p) in readout_ids]
        if backbone_idx and readout_idx:
            names = group.get("param_names")
            backbone_group = {**group, "params": [params[i] for i in backbone_idx]}
            readout_group = {**group, "params": [params[i] for i in readout_idx], "lr": readout_lr}
            if isinstance(names, list) and len(names) == len(params):
                backbone_group["param_names"] = [names[i] for i in backbone_idx]
                readout_group["param_names"] = [names[i] for i in readout_idx]
            if "initial_lr" in readout_group:
                readout_group["initial_lr"] = readout_lr
            new_groups.append(backbone_group)
            new_groups.append(readout_group)
        elif readout_idx:
            readout_group = {**group, "lr": readout_lr}
            if "initial_lr" in readout_group:
                readout_group["initial_lr"] = readout_lr
            new_groups.append(readout_group)
        else:
            new_groups.append(group)
    optimizer.param_groups[:] = new_groups
    readout_lrs = [
        group.get("lr") for group in optimizer.param_groups if any(id(p) in readout_ids for p in group["params"])
    ]
    if readout_ids and (not readout_lrs or any(lr != readout_lr for lr in readout_lrs)):
        raise ValueError(
            f"readout_lr={readout_lr} could not be applied to optimizer {type(optimizer).__name__} "
            "(composite/property-backed optimizers such as Muon do not support in-place param_groups splitting)."
        )


class DecisionTrainer(HiddenStateForwardMixin, DistributedTrainerMixin, Trainer):
    """Decision Model SFT trainer for option-token ``lm_head`` models and :class:`DecisionModel` readout heads."""

    _tag_names = ["trl", "decision"]
    SUPPORTS_CP = False
    PP_REFUSAL = (
        "decision readout computes slot-selected option projections over the backbone last hidden state "
        "and persists decision sidecar artifacts that pipeline stage splits do not partition"
    )
    LOSS_IS_OWN_MEAN = True
    FORWARD_ROWS_PER_EXAMPLE = 1

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | None = None,
        args: DecisionConfig | None = None,
        data_collator: DataCollator | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: dict | None = None,
        readout_spec: DecisionReadoutSpec | None = None,
        decision_metadata: dict[str, Any] | None = None,
        parallelism_config: ParallelismConfig | None = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        **kwargs,
    ):
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
            model=model,
            peft_config=peft_config,
        )
        model = dist_kwargs.pop("model")
        peft_config = dist_kwargs.pop("peft_config")
        if isinstance(model, DecisionModel) and self._accelerate_manages_fsdp:
            raise ValueError(
                "DecisionModel (linear_readout) does not support accelerate-managed FSDP. Launch with torchrun "
                "(Halo's FSDP2 default) instead."
            )
        if isinstance(model, DecisionModel):
            if peft_config is not None:
                model.backbone, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
                    model.backbone, peft_config, args, disable_dropout=False, merge_existing=False
                )
            else:
                self._peft_has_been_casted_to_bf16 = False
            if args.disable_dropout:
                disable_dropout_in_model(model)
        else:
            model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
                model, peft_config, args, disable_dropout=args.disable_dropout, merge_existing=False
            )

        reject_unsupported_decision_args(args)
        if compute_metrics is None:
            compute_metrics = self._default_compute_metrics

        use_padding_free = bool(getattr(args, "padding_free", False))
        collator_padding_free = bool(getattr(data_collator, "padding_free", False))
        model_config = getattr(base_transformers_model(model), "config", None) if model is not None else None
        if use_padding_free or collator_padding_free:
            reject_multi_document_rows(
                model_config,
                "padding_free",
                attn_impl=effective_attn_implementation(model_config),
                allow_cross_document_linear_attention=False,
                keeps_packed_rows=False,
                varlen_rows=True,
            )

        if data_collator is None:
            if processing_class is None:
                raise ValueError("A processing_class must be specified when using the default DecisionDataCollator.")
            markers = segment_markers_for(model_config) if use_padding_free else SegmentMarkers()
            data_collator = DecisionDataCollator(
                processing_class,
                pad_to_multiple_of=None if use_padding_free else 8,
                padding_free=use_padding_free,
                return_seq_idx=markers.seq_idx,
            )

        self._decision_loss = build_decision_loss(args)
        self._readout_spec = readout_spec
        self._decision_metadata = dict(decision_metadata) if decision_metadata is not None else None
        self._fit_calibration_temperature = bool(getattr(args, "fit_calibration_temperature", False))
        self._fitted_temperature: float | None = None
        self._fitted_temperatures: dict[str, float] | None = None
        self._calibration_step: int | None = None
        self._calibrating_primary_eval = True
        self._cached_top_level_model: tuple[Any, ...] | None = None

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            **dist_kwargs,
        )

        if hasattr(self.model, "add_model_tags"):
            self.model.add_model_tags(self._tag_names)

        self._configure_distributed_modes()
        self._cached_top_level_model = None

    def train(self, *args: Any, **kwargs: Any):
        """COLLECTIVE. Ensure post-hoc calibration temperature reflects final weights before export."""
        self._fitted_temperature = None
        self._fitted_temperatures = None
        self._calibration_step = None
        result = super().train(*args, **kwargs)
        needs_calibration = (
            self._fit_calibration_temperature
            and self.eval_dataset is not None
            and (self._fitted_temperature is None or self._calibration_step != self.state.global_step)
        )
        if needs_calibration:
            self.evaluate()
            metadata = self._build_decision_metadata()
            if metadata is not None:
                final_ckpt = os.path.join(self.args.output_dir, f"checkpoint-{self.state.global_step}")
                with barrier_on_exit("Persisting post-training calibration temperature"):
                    if is_fs_save_rank():
                        write_decision_config(self.args.output_dir, metadata)
                        if os.path.isdir(final_ckpt):
                            write_decision_config(final_ckpt, metadata)
        return result

    def evaluate(
        self,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        """Track primary eval split so secondary eval-dict splits do not overwrite fitted calibration."""
        prev = self._calibrating_primary_eval
        self._calibrating_primary_eval = metric_key_prefix == "eval" and not isinstance(eval_dataset, dict)
        try:
            return super().evaluate(
                eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
            )
        finally:
            self._calibrating_primary_eval = prev

    def compute_loss(
        self,
        model: PreTrainedModel | nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Option-restricted decision loss in fp32 without calling ``_warn_once_on_empty_labels``."""
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            option_logits = forward_decision_option_logits(self, model, inputs)
            loss = self._decision_loss.mean(
                option_logits,
                inputs["option_mask"],
                inputs["slot_mask"],
                labels=inputs.get("labels"),
                question_types=inputs.get("question_types"),
                soft_labels=inputs.get("soft_labels"),
                real_rows=self.eval_split_rows(option_logits.size(0)),
            )
        return (loss, {"logits": option_logits}) if return_outputs else loss

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        """Sort eval rows descending by ``input_ids`` length when ``sort_eval_by_length=True``."""
        if not getattr(self.args, "sort_eval_by_length", True):
            return super().get_eval_dataloader(eval_dataset=eval_dataset)

        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Evaluation requires an eval_dataset.")

        if isinstance(eval_dataset, str):
            raw_dataset = self.eval_dataset[eval_dataset]
        else:
            raw_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset

        lengths = extract_sequence_lengths(raw_dataset)
        if not lengths:
            return super().get_eval_dataloader(eval_dataset=eval_dataset)

        sorted_indices = sorted(range(len(lengths)), key=lambda idx: (-lengths[idx], idx))
        sorted_dataset = (
            raw_dataset.select(sorted_indices)
            if isinstance(raw_dataset, Dataset)
            else Subset(raw_dataset, sorted_indices)
        )
        return super().get_eval_dataloader(eval_dataset=sorted_dataset)

    def _get_train_sampler(self, train_dataset=None):
        """Use :class:`RankBalancedSampler` when ``balance_rank_loads=True`` to eliminate cross-rank load skew."""
        if not getattr(self.args, "balance_rank_loads", False):
            return super()._get_train_sampler(train_dataset)
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if dataset is None:
            return None
        lengths = extract_sequence_lengths(dataset)
        if lengths is None:
            raise ValueError(
                "balance_rank_loads=True requires a map-style training dataset with an 'input_ids' column so "
                "sequence lengths can be balanced across data-parallel ranks."
            )
        dp_size, _ = self.dp_shard_geometry()
        return RankBalancedSampler(
            lengths,
            batch_size=self._train_loader_batch_size(),
            dp_size=dp_size,
            seed=resolve_data_seed(self.args),
        )

    def prediction_step(
        self,
        model: PreTrainedModel | nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Return 2D packed ``(loss, preds_2d, meta_2d)`` so ragged ``(Q_max, K_max)`` batches gather safely."""
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
            if prediction_loss_only:
                return (loss.detach(), None, None)
            preds_2d, meta_2d = pack_decision_eval_outputs(
                outputs["logits"],
                inputs["option_mask"],
                inputs["slot_mask"],
                inputs.get("labels"),
                inputs.get("question_types"),
                max_flat_options=inputs.get("max_flat_options"),
            )
        return loss.detach(), preds_2d.detach(), meta_2d.detach()

    def create_optimizer(self, model: nn.Module | None = None):
        """Build Halo's optimizer first, then split readout params into their own LR group when ``readout_lr`` is set."""
        was_none = self.optimizer is None
        optimizer = super().create_optimizer(model)
        readout_lr = getattr(self.args, "readout_lr", None)
        top = self._top_level_model()
        if was_none and readout_lr is not None and isinstance(top, DecisionModel):
            readout_ids = {id(param) for param in top.readout.parameters() if param.requires_grad}
            if readout_ids:
                _split_optimizer_readout_lr(optimizer, readout_ids, readout_lr)
        return optimizer

    def _default_compute_metrics(self, eval_pred: EvalPrediction) -> dict[str, float]:
        option_logits, option_mask, labels, question_types = unpack_decision_eval_outputs(
            eval_pred.predictions, eval_pred.label_ids
        )
        metrics = compute_decision_metrics(
            option_logits,
            option_mask,
            labels,
            question_types,
            temperature=self.args.temperature,
            compute_calibration_metrics=getattr(self.args, "compute_calibration_metrics", True),
        )
        if self._fit_calibration_temperature and self._calibrating_primary_eval and option_logits.size > 0:
            min_temp = float(
                getattr(self.args, "min_calibration_temperature", DecisionConfig.min_calibration_temperature)
            )
            if getattr(self.args, "per_type_calibration_temperature", True):
                fitted_temps = fit_per_type_calibration_temperatures(
                    option_logits,
                    option_mask,
                    labels,
                    question_types,
                    min_temp=min_temp,
                    init_temperature=self.args.temperature,
                )
                self._fitted_temperatures = fitted_temps
                self._fitted_temperature = fitted_temps["global"]
                self._calibration_step = self.state.global_step
                metrics["calibration_temperature"] = fitted_temps["global"]
                for qtype_name in QUESTION_TYPE_IDS:
                    metrics[f"calibration_temperature_{qtype_name}"] = fitted_temps[qtype_name]
                if is_global_main_process():
                    summary = ", ".join(f"{name}={val:.4f}" for name, val in fitted_temps.items())
                    logger.info(f"Fitted post-hoc calibration temperatures (min_temp={min_temp}): {summary}")
            else:
                self._fitted_temperatures = None
                self._fitted_temperature = fit_calibration_temperature(
                    option_logits,
                    option_mask,
                    labels,
                    init_temperature=self.args.temperature,
                    min_temp=min_temp,
                )
                self._calibration_step = self.state.global_step
                metrics["calibration_temperature"] = self._fitted_temperature
                if is_global_main_process():
                    logger.info(
                        f"Fitted post-hoc calibration temperature (min_temp={min_temp}): "
                        f"{self._fitted_temperature:.4f}"
                    )
        for metric_name in _OMITTABLE_METRICS:
            if metric_name not in metrics and _ranks_checkpoints_on_metric(self.args, metric_name):
                raise ValueError(
                    f"{metric_name} is undefined for this evaluation slice and metric_for_best_model ranks "
                    "checkpoints by it. Provide eval examples covering that question type/classes, or rank on a "
                    "metric defined on every slice (accuracy / macro_f1 / nll / brier_score)."
                )
        return metrics

    def _cast_peft_params_to_compute_dtype(self) -> None:
        """Align PEFT adapters and, under multi-rank FSDP2 with a trainable backbone, readout head parameters so each
        FSDP2 shard group holds one dtype."""
        super()._cast_peft_params_to_compute_dtype()
        top = self._top_level_model()
        if not isinstance(top, DecisionModel):
            return
        target_dtype = (
            torch.float32 if self.parallelism_config.fp32_non_ep_params else resolve_training_dtype(self.args)
        )
        if target_dtype == torch.float32:
            return
        if self.parallelism_config.stage_world_size > 1 and any(p.requires_grad for p in top.backbone.parameters()):
            for param in top.readout.parameters():
                if param.requires_grad and param.is_floating_point() and param.dtype != target_dtype:
                    param.data = param.data.to(target_dtype)

    def _top_level_model(self) -> nn.Module:
        """Cache framework-unwrapped ``self.model`` by wrapper identity so per-step hooks avoid recursive submodule
        walks."""
        model = self.model
        inner = getattr(model, "module", None)
        orig = getattr(model, "_orig_mod", None)
        cached = getattr(self, "_cached_top_level_model", None)
        if (
            cached is not None
            and cached[0] is model
            and cached[1] is type(model)
            and cached[2] is inner
            and cached[3] is orig
        ):
            return cached[4]
        unwrapped = super()._top_level_model()
        self._cached_top_level_model = (model, type(model), inner, orig, unwrapped)
        return unwrapped

    def _backbone_model(self) -> nn.Module:
        model = self._top_level_model()
        if isinstance(model, DecisionModel):
            return model.backbone
        return super()._backbone_model()

    def _checkpoint_context(self) -> CheckpointContext:
        ctx = super()._checkpoint_context()
        if isinstance(self._top_level_model(), DecisionModel):
            return dataclasses.replace(ctx, model=self._backbone_model())
        return ctx

    def _weights_load_context(self) -> CheckpointLoadContext:
        ctx = super()._weights_load_context()
        if isinstance(self._top_level_model(), DecisionModel):
            return dataclasses.replace(ctx, model=self._backbone_model())
        return ctx

    def _load_weights_through_base(self, checkpoint: str, model: nn.Module | None) -> None:
        if model is None and isinstance(self._top_level_model(), DecisionModel):
            model = self._backbone_model()
        super()._load_weights_through_base(checkpoint, model)

    def _load_from_checkpoint(
        self, resume_from_checkpoint: str, model: nn.Module = None, *, for_best_model: bool = False
    ) -> None:
        top = self._top_level_model()
        if isinstance(top, DecisionModel):
            reshard_fsdp2_modules(top)
            if model is not None and isinstance(unwrap_framework_wrappers(model), DecisionModel):
                model = self._backbone_model()
        super()._load_from_checkpoint(resume_from_checkpoint, model, for_best_model=for_best_model)

    def _write_model_payload(self, ctx: CheckpointContext, output_dir: str, _internal_call: bool) -> None:
        """COLLECTIVE. Persist backbone weights (without ``backbone.`` prefixes for :class:`DecisionModel`), then write
        ``readout.safetensors`` and ``decision_config.json``."""
        top = self._top_level_model()
        if isinstance(top, DecisionModel):
            if not save_checkpoint(ctx, output_dir):
                base_model = base_transformers_model(ctx.model)
                with (
                    gpt_oss_sinks_restored(ctx.model),
                    config_export_ready(getattr(ctx.model, "config", None)),
                    save_pretrained_layout(base_model),
                    save_pretrained_on_save_rank(base_model),
                    barrier_on_exit(f"Writing decision backbone weights to {output_dir}"),
                ):
                    if ctx.is_save_rank:
                        ctx.model.save_pretrained(output_dir, safe_serialization=True)
                        if ctx.tokenizer is not None:
                            ctx.tokenizer.save_pretrained(output_dir)
                        if getattr(ctx.model, "config", None) is not None:
                            finalize_exported_config(
                                ctx.model.config,
                                output_dir,
                                source=config_schema_source(ctx.model),
                                revision=weights_read_at(ctx.model),
                            )
                        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
                        apply_umask_mode(output_dir)
        else:
            super()._write_model_payload(ctx, output_dir, _internal_call)

        self._write_decision_sidecars(top, output_dir)

    def _write_decision_sidecars(self, top: nn.Module, output_dir: str) -> None:
        """COLLECTIVE. Gather :class:`DecisionReadoutHead` tensors and write decision sidecars on save ranks."""
        is_save_rank = is_fs_save_rank()
        head_state: dict[str, torch.Tensor] | None = None
        if isinstance(top, DecisionModel):
            reshard_fsdp2_modules(top)
            gathered = gather_full_tensors(top.readout.state_dict().items(), retain=is_save_rank)
            if is_save_rank:
                head_state = {name: tensor.contiguous() for name, tensor in gathered.items()}

        metadata = self._build_decision_metadata()
        with barrier_on_exit(f"Writing decision sidecars to {output_dir}"):
            if is_save_rank:
                if head_state is not None:
                    head_path = os.path.join(output_dir, DECISION_READOUT_FILE)
                    save_safetensors_file(head_state, head_path, metadata=SAFETENSORS_METADATA)
                    apply_umask_mode(head_path)
                if metadata is not None:
                    write_decision_config(output_dir, metadata)

    def _build_decision_metadata(self) -> dict[str, Any] | None:
        metadata: dict[str, Any] | None = None
        if self._decision_metadata is not None:
            metadata = dict(self._decision_metadata)
        elif self._readout_spec is not None:
            metadata = dataclasses.asdict(self._readout_spec)
            for key, value in list(metadata.items()):
                if isinstance(value, tuple):
                    metadata[key] = list(value)
            if metadata.get("calibration_temperatures") is None:
                metadata.pop("calibration_temperatures", None)
        if self._fitted_temperature is not None:
            if metadata is None:
                metadata = {}
            metadata["calibration_temperature"] = self._fitted_temperature
            if "temperature" in metadata:
                metadata["temperature"] = self._fitted_temperature
            if self._fitted_temperatures is not None:
                metadata["calibration_temperatures"] = dict(self._fitted_temperatures)
            else:
                metadata.pop("calibration_temperatures", None)
        return metadata

    def _restore_state_beside_weights(self, checkpoint: str, *, for_best_model: bool) -> None:
        super()._restore_state_beside_weights(checkpoint, for_best_model=for_best_model)
        top = self._top_level_model()
        if isinstance(top, DecisionModel):
            self._restore_head_weights(top, checkpoint)
        if for_best_model:
            self._restore_calibration_temperature(checkpoint)

    def _restore_calibration_temperature(self, checkpoint: str) -> None:
        """COLLECTIVE. Restore ``_fitted_temperature`` from the best checkpoint's ``decision_config.json``, or clear
        it to ``None`` so :meth:`train` re-fits on the reloaded best checkpoint."""
        payload, _ = consensus_read(
            os.path.join(checkpoint, DECISION_CONFIG_FILE),
            _read_decision_config_file,
            what=DECISION_CONFIG_FILE,
            checkpoint=checkpoint,
        )
        raw_temp = None
        raw_temps = None
        if isinstance(payload, dict):
            raw_temp = payload.get("calibration_temperature")
            if raw_temp is None:
                raw_temp = payload.get("temperature")
            raw_temps = payload.get("calibration_temperatures")
        if raw_temp is not None:
            parsed = float(raw_temp)
            if math.isfinite(parsed) and parsed > 0.0:
                self._fitted_temperature = parsed
                self._calibration_step = self.state.global_step
                if isinstance(raw_temps, dict) and raw_temps:
                    parsed_temps = {str(k): float(v) for k, v in raw_temps.items()}
                    self._fitted_temperatures = (
                        parsed_temps if all(math.isfinite(v) and v > 0.0 for v in parsed_temps.values()) else None
                    )
                else:
                    self._fitted_temperatures = None
                return
        self._fitted_temperature = None
        self._fitted_temperatures = None
        self._calibration_step = None

    def _restore_head_weights(self, model: DecisionModel, checkpoint: str) -> None:
        """COLLECTIVE. Restore ``readout.safetensors`` into ``model.readout``, failing loud on missing file or drift."""
        reshard_fsdp2_modules(model)
        saved, path = consensus_read(
            os.path.join(checkpoint, DECISION_READOUT_FILE),
            load_file,
            what=DECISION_READOUT_FILE,
            checkpoint=checkpoint,
        )
        if path is None:
            raise RuntimeError(
                f"{DECISION_READOUT_FILE} is missing from {checkpoint}, so DecisionReadoutHead cannot be restored. "
                "Resume from a checkpoint written by DecisionTrainer in linear_readout mode."
            )
        live: dict[str, torch.Tensor] = {
            **dict(model.readout.named_parameters()),
            **dict(model.readout.named_buffers()),
        }
        reject_across_ranks(
            head_state_mismatch(
                saved,
                live,
                path,
                artifact_name=DECISION_READOUT_FILE,
                module_name="DecisionReadoutHead",
            ),
            f"Restoring {DECISION_READOUT_FILE} from {checkpoint}",
            ValueError,
        )
        with torch.no_grad():
            for key in sorted(live):
                copy_full_tensor(live[key], saved[key])
        if is_global_main_process():
            logger.info(f"✓ Restored {len(live)} DecisionReadoutHead tensor(s) from {path}")
