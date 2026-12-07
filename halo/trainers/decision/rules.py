"""Pure config and run-setup refusal rules for Decision Model SFT."""

from __future__ import annotations

from typing import Any

from halo.configs.decision import DecisionConfig, DecisionScriptArguments
from halo.model_loading.decision import has_text_only_causal_lm_sibling
from halo.models.decision.readout import DecisionReadoutSpec
from halo.models.introspection.modality import is_vlm_model


def reject_unsupported_decision_args(args: Any) -> None:
    """Refuse HF ``label_smoothing_factor`` (unused by :class:`DecisionLoss`)."""
    if getattr(args, "label_smoothing_factor", 0.0):
        raise ValueError(
            f"label_smoothing_factor={args.label_smoothing_factor} has no effect on DecisionTrainer: "
            "it computes its own option-restricted loss and never calls HF's label_smoother. "
            "Use loss_type: label_smoothing_ce with the label_smoothing knob instead."
        )


def reject_decision_mode_conflicts(
    readout_mode: str,
    *,
    train_readout_only: bool,
    readout_lr: float | None,
    use_peft: bool = False,
    moe_balancing: str | None = None,
) -> None:
    """Refuse contradictory readout-mode, PEFT, LR, and MoE balancing combinations loudly before loading weights."""
    if train_readout_only and use_peft:
        raise ValueError(
            "train_readout_only=True cannot be combined with use_peft=True: the backbone is frozen with no adapter "
            "layers to train. Set use_peft: false to train only the decision readout head."
        )
    if readout_mode == "lm_head":
        if train_readout_only:
            raise ValueError(
                "train_readout_only=True requires readout_mode='linear_readout'; lm_head mode has no separate "
                "readout head."
            )
        if readout_lr is not None:
            raise ValueError(
                f"readout_lr={readout_lr} requires readout_mode='linear_readout'; lm_head mode uses learning_rate."
            )
    if readout_mode == "linear_readout" and moe_balancing == "aux_loss":
        raise ValueError(
            "moe_balancing='aux_loss' is unsupported under readout_mode='linear_readout': DecisionTrainer computes "
            "its loss outside the backbone forward and never adds a router aux-loss term. Use moe_balancing: "
            "bias_update or moe_balancing: none."
        )


def reject_decision_script_conflicts(
    args: DecisionScriptArguments,
    decision_config: DecisionConfig,
    model_config: Any,
    spec: DecisionReadoutSpec,
    checkpoint_config: Any,
) -> None:
    """Validate script, trainer, and checkpoint compatibility before loading datasets or weights."""
    reject_unsupported_decision_args(decision_config)
    reject_decision_mode_conflicts(
        spec.mode,
        train_readout_only=args.train_readout_only,
        readout_lr=decision_config.readout_lr,
        use_peft=bool(getattr(model_config, "use_peft", False)),
        moe_balancing=getattr(args, "moe_balancing", None),
    )
    if args.attention_mode is not None and not spec.bidirectional_attention:
        raise ValueError(
            f"attention_mode={args.attention_mode!r} requires bidirectional_attention=True "
            "(set bidirectional_attention: true in the training config)."
        )
    if (
        spec.mode == "lm_head"
        and not args.text_only_model
        and is_vlm_model(model_config.model_name_or_path, config=checkpoint_config)
        and has_text_only_causal_lm_sibling(checkpoint_config)
    ):
        raise ValueError(
            f"'{model_config.model_name_or_path}' is a multimodal composite checkpoint "
            f"(model_type={getattr(checkpoint_config, 'model_type', None)!r}) and Decision SFT in lm_head mode "
            "runs text-only through the language backbone. Set text_only_model: true to load its CausalLM text "
            "backbone without the vision tower."
        )
