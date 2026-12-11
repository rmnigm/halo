"""Script arguments and trainer configuration for Decision Model SFT."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal, get_args

from transformers import TrainingArguments

from halo.config_validation import (
    ValidatedConfig,
    present,
    reject_non_default_args,
    require_bool,
    require_finite,
    require_int,
    require_text,
)
from halo.configs.script_arguments import CommonScriptArguments, DatasetNumProcArguments, ModelInitKwargsArguments
from halo.models.attention.bidirectional import BIDIRECTIONAL_ATTENTION_MODES, BidirectionalAttentionMode

DecisionReadoutMode = Literal["auto", "lm_head", "linear_readout"]
DecisionLossType = Literal["cross_entropy", "soft_cross_entropy", "kl", "focal", "label_smoothing_ce", "hybrid_ce"]
DECISION_LOSS_TYPES: tuple[str, ...] = get_args(DecisionLossType)
MAX_CALIBRATION_TEMP = 10.0


@dataclass
class DecisionScriptArguments(CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "decision"

    state_field: str = field(
        default="state",
        metadata={"help": "Dataset column holding the shared decision state (string or JSON-serializable object)."},
    )
    questions_field: str = field(
        default="questions",
        metadata={"help": "Dataset column holding the decision questions (mapping by id or list of question dicts)."},
    )
    targets_field: str = field(
        default="targets",
        metadata={"help": "Dataset column holding the gold answer targets aligned with questions."},
    )
    soft_targets_field: str | None = field(
        default=None,
        metadata={
            "help": "Optional dataset column holding teacher probability distributions per question for "
            "soft_cross_entropy, kl, or hybrid_ce training."
        },
    )
    readout_mode: DecisionReadoutMode = field(
        default="auto",
        metadata={
            "help": "Decision readout backend: 'auto' (infer from checkpoint sidecars), 'lm_head' (option-token "
            "projection), or 'linear_readout' (dedicated linear readout head saved as readout.safetensors)."
        },
    )
    bidirectional_attention: bool | None = field(
        default=None,
        metadata={
            "help": "Whether to run attention layers bidirectionally. Unset follows checkpoint metadata or config."
        },
    )
    attention_mode: BidirectionalAttentionMode | None = field(
        default=None,
        metadata={
            "help": "Bidirectional layer mask mode when bidirectional_attention is enabled: "
            "'noncausal_full_attention' (lift full-attention layers only, keeping sliding/recurrent layers causal) "
            "or 'bidirectional' (lift all attention layers). Unset follows checkpoint metadata or 'bidirectional'."
        },
    )
    train_readout_only: bool = field(
        default=False,
        metadata={"help": "Freeze the backbone and train only the linear_readout head parameters."},
    )
    init_readout_from_lm_head: bool = field(
        default=True,
        metadata={
            "help": "Initialize fresh linear_readout head rows from pretrained lm_head (or tied input embedding) "
            "rows of discovered single-token option codes when no readout.safetensors sidecar exists."
        },
    )
    shuffle_options: bool = field(
        default=False,
        metadata={
            "help": "Deterministically permute 'choice' option order per (example, slot) during training "
            "preprocessing; never shuffles ordinal 'score' levels, binary 'noul' slots, or eval splits."
        },
    )
    shuffle_options_seed: int = field(
        default=42,
        metadata={"help": "Base seed for deterministic option-order shuffling when shuffle_options=True."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_text(
            owner,
            state_field=self.state_field,
            questions_field=self.questions_field,
            targets_field=self.targets_field,
        )
        require_text(owner, **present(soft_targets_field=self.soft_targets_field))
        require_bool(
            owner,
            train_readout_only=self.train_readout_only,
            init_readout_from_lm_head=self.init_readout_from_lm_head,
            shuffle_options=self.shuffle_options,
            **present(bidirectional_attention=self.bidirectional_attention),
        )
        require_int(owner, shuffle_options_seed=self.shuffle_options_seed)
        if self.readout_mode not in get_args(DecisionReadoutMode):
            raise ValueError(
                f"{owner}: readout_mode must be one of {list(get_args(DecisionReadoutMode))}, "
                f"got {self.readout_mode!r}."
            )
        if self.attention_mode is not None and self.attention_mode not in BIDIRECTIONAL_ATTENTION_MODES:
            raise ValueError(
                f"{owner}: attention_mode must be one of {list(BIDIRECTIONAL_ATTENTION_MODES)}, "
                f"got {self.attention_mode!r}."
            )
        if self.attention_mode is not None and self.bidirectional_attention is False:
            raise ValueError(
                f"{owner}: attention_mode={self.attention_mode!r} cannot be set when bidirectional_attention=False."
            )


@dataclass
class DecisionConfig(DatasetNumProcArguments, ModelInitKwargsArguments, ValidatedConfig, TrainingArguments):
    max_length: int | None = field(
        default=2048,
        metadata={
            "help": "Maximum tokenized sequence length: rows longer than this are dropped during preprocessing. "
            "Unset or non-positive resolves to the model's context window."
        },
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    padding_free: bool = field(
        default=False,
        metadata={
            "help": "Flatten each mini-batch into a single [1, total_tokens] varlen sequence with cu_seq_lens and "
            "per-document position_ids (no padding); requires a FlashAttention backend or sdpa_flex_sliding."
        },
    )
    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Prune dataset columns the model's forward does not take, at the dataloader."},
    )
    loss_type: DecisionLossType = field(
        default="cross_entropy",
        metadata={
            "help": "Option-restricted loss objective: 'cross_entropy', 'soft_cross_entropy', 'kl', 'focal', "
            "'label_smoothing_ce', or 'hybrid_ce'."
        },
    )
    brier_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the additive Brier calibration loss term; 0 disables it."},
    )
    ordinal_emd_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the squared Earth Mover's Distance term on ordinal score questions; 0 disables."},
    )
    label_smoothing: float = field(
        default=0.0,
        metadata={
            "help": "Label-smoothing epsilon of label_smoothing_ce (or hard slots under hybrid_ce), typically "
            "0.03-0.1. Refused for other loss types."
        },
    )
    focal_gamma: float = field(
        default=2.0,
        metadata={"help": "Focusing parameter (gamma) of focal loss. Refused unless loss_type='focal'."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Logit temperature divisor applied inside the decision loss (must be > 0)."},
    )
    readout_lr: float | None = field(
        default=None,
        metadata={"help": "Optional separate learning rate for the linear_readout head parameter group."},
    )
    compute_calibration_metrics: bool = field(
        default=True,
        metadata={"help": "Compute calibration and per-primitive metrics (ECE-15, Brier, NLL, accuracy, macro-F1)."},
    )
    fit_calibration_temperature: bool = field(
        default=True,
        metadata={
            "help": "Fit post-hoc calibration temperature(s) on the eval split at end of training and write them "
            "to decision_config.json."
        },
    )
    min_calibration_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Lower clamp for post-hoc temperature scaling (default 1.0 prevents over-sharpening on OOD)."
        },
    )
    per_type_calibration_temperature: bool = field(
        default=True,
        metadata={
            "help": "Fit separate post-hoc calibration temperatures per question primitive (choice, noul, score) "
            "in addition to the global scalar temperature."
        },
    )
    sort_eval_by_length: bool = field(
        default=True,
        metadata={
            "help": "Sort evaluation examples descending by input_ids length so padding waste drops and peak memory "
            "lands on batch 0."
        },
    )
    balance_rank_loads: bool = field(
        default=False,
        metadata={
            "help": "Partition each global step's shuffled training samples across data-parallel ranks into equal-size "
            "microbatches balanced by sequence length and quadratic attention cost, eliminating cross-rank straggler "
            "stalls under padding_free."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, **present(max_length=self.max_length))
        require_bool(
            owner,
            disable_dropout=self.disable_dropout,
            padding_free=self.padding_free,
            compute_calibration_metrics=self.compute_calibration_metrics,
            fit_calibration_temperature=self.fit_calibration_temperature,
            per_type_calibration_temperature=self.per_type_calibration_temperature,
            sort_eval_by_length=self.sort_eval_by_length,
            balance_rank_loads=self.balance_rank_loads,
        )
        require_finite(
            owner,
            ge=0,
            brier_weight=self.brier_weight,
            ordinal_emd_weight=self.ordinal_emd_weight,
            focal_gamma=self.focal_gamma,
        )
        require_finite(owner, ge=0, lt=1, label_smoothing=self.label_smoothing)
        require_finite(owner, gt=0, temperature=self.temperature)
        require_finite(
            owner, gt=0, le=MAX_CALIBRATION_TEMP, min_calibration_temperature=self.min_calibration_temperature
        )
        require_finite(owner, gt=0, **present(readout_lr=self.readout_lr))
        if self.loss_type not in DECISION_LOSS_TYPES:
            raise ValueError(f"{owner}: loss_type must be one of {list(DECISION_LOSS_TYPES)}, got {self.loss_type!r}.")
        if self.balance_rank_loads and self.train_sampling_strategy != "random":
            raise ValueError(
                f"{owner}: balance_rank_loads=True conflicts with "
                f"train_sampling_strategy={self.train_sampling_strategy!r}. Use train_sampling_strategy='random' "
                "(the default) when balancing loads across data-parallel ranks."
            )
        self._reject_unread_loss_knobs()

    def _reject_unread_loss_knobs(self) -> None:
        context = f"Decision under loss_type={self.loss_type}"
        if self.loss_type != "focal":
            reject_non_default_args(context, self, "focal_gamma")
        if self.loss_type not in ("label_smoothing_ce", "hybrid_ce"):
            reject_non_default_args(context, self, "label_smoothing")
        elif self.loss_type == "label_smoothing_ce" and self.label_smoothing == 0:
            raise ValueError(
                "loss_type='label_smoothing_ce' at label_smoothing=0 is plain cross-entropy. Set label_smoothing "
                "(typically 0.05-0.1), or use loss_type: cross_entropy."
            )
