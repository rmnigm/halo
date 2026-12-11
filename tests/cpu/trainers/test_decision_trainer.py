"""CPU tests for ``DecisionLoss``, eval metrics/calibration, config rules, and ``DecisionTrainer`` E2E save/resume."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE
from halo.configs.decision import DecisionConfig, DecisionScriptArguments
from halo.data.decision_protocol import QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL, QUESTION_TYPE_SCORE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.decision.readout import DecisionModel, DecisionReadoutHead, DecisionReadoutSpec, read_decision_config
from halo.trainers.decision.adapters import _projected_model
from halo.trainers.decision.loss import DecisionLoss
from halo.trainers.decision.metrics import (
    compute_decision_metrics,
    fit_calibration_temperature,
    fit_per_type_calibration_temperatures,
    pack_decision_eval_outputs,
    unpack_decision_eval_outputs,
)
from halo.trainers.decision.rules import reject_decision_mode_conflicts, reject_unsupported_decision_args
from halo.trainers.decision.trainer import DecisionTrainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.repo import load_script_module


class _MinimalTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    model_input_names = ["input_ids", "attention_mask"]

    def save_pretrained(self, output_dir: str) -> None:
        pass


def _tiny_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_implementation="eager",
    )


def _toy_dataset(num_rows: int = 4, *, option_ids: list[int] | None = None) -> Dataset:
    opts = option_ids or [0, 1, 2]
    rows = []
    for idx in range(num_rows):
        rows.append(
            {
                "input_ids": [4 + idx, 5, 6, 7],
                "attention_mask": [1, 1, 1, 1],
                "slot_positions": [3],
                "option_ids": [opts],
                "question_types": [QUESTION_TYPE_CHOICE if len(opts) > 2 else QUESTION_TYPE_NOUL],
                "labels": [idx % len(opts)],
                "soft_labels": [[0.7, 0.2, 0.1] if len(opts) == 3 else [0.3, 0.7]],
            }
        )
    return Dataset.from_list(rows)


@pytest.mark.parametrize(
    "loss_type,extra",
    [
        ("cross_entropy", {}),
        ("label_smoothing_ce", {"label_smoothing": 0.1}),
        ("focal", {"focal_gamma": 2.0}),
        ("focal", {"focal_gamma": 0.0}),
        ("soft_cross_entropy", {}),
        ("kl", {}),
        ("hybrid_ce", {"label_smoothing": 0.05}),
    ],
)
def test_decision_loss_modes_backward_and_aux_terms(loss_type: str, extra: dict):
    logits = torch.tensor([[[2.0, -0.5, 0.3], [0.1, 0.2, 0.3]]], requires_grad=True)
    opt_mask = torch.tensor([[[True, True, True], [True, True, False]]])
    slot_mask = torch.tensor([[True, True]])
    labels = torch.tensor([[0, 1]])
    qtypes = torch.tensor([[QUESTION_TYPE_SCORE, QUESTION_TYPE_NOUL]])
    soft = torch.tensor([[[0.7, 0.2, 0.1], [0.3, 0.7, 0.0]]])

    loss_fn = DecisionLoss(loss_type=loss_type, brier_weight=0.5, ordinal_emd_weight=0.5, **extra)
    loss = loss_fn.mean(logits, opt_mask, slot_mask, labels=labels, question_types=qtypes, soft_labels=soft)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_decision_loss_focal_gamma_zero_matches_ce_at_pt_one_and_guards_oob_labels():
    logits = torch.tensor([[[100.0, -100.0]]], requires_grad=True)
    opt_mask = torch.tensor([[[True, True]]])
    slot_mask = torch.tensor([[True]])
    labels = torch.tensor([[0]])

    ce = DecisionLoss(loss_type="cross_entropy").mean(logits, opt_mask, slot_mask, labels=labels)
    focal0 = DecisionLoss(loss_type="focal", focal_gamma=0.0).mean(logits, opt_mask, slot_mask, labels=labels)
    assert torch.allclose(ce, focal0, atol=1e-7)

    # Out-of-range labels are masked out instead of crashing F.one_hot.
    oob = DecisionLoss(loss_type="cross_entropy").mean(logits, opt_mask, slot_mask, labels=torch.tensor([[99]]))
    assert oob.item() == 0.0
    oob.backward()
    assert logits.grad is not None and torch.all(logits.grad == 0)


def test_eval_pack_unpack_metrics_and_nan_noul_auroc_guard():
    logits = torch.tensor([[[1.5, -0.5, -1.0], [0.2, 1.2, 0.0]]])
    opt_mask = torch.tensor([[[True, True, True], [True, True, False]]])
    slot_mask = torch.tensor([[True, True]])
    labels = torch.tensor([[0, 1]])
    qtypes = torch.tensor([[QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL]])

    preds_2d, meta_2d = pack_decision_eval_outputs(logits, opt_mask, slot_mask, labels, qtypes, max_flat_options=5)
    u_logits, u_mask, u_labels, u_qtypes = unpack_decision_eval_outputs(preds_2d.numpy(), meta_2d.numpy())
    assert u_logits.shape == (2, 3)
    assert u_labels.tolist() == [0, 1]
    assert u_qtypes.tolist() == [QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL]

    metrics = compute_decision_metrics(u_logits, u_mask, u_labels, u_qtypes)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert "ece_15" in metrics and "brier_score" in metrics

    # Non-finite noul logits must not raise inside sklearn.roc_auc_score.
    nan_logits = np.array([[np.nan, 1.0], [0.2, 0.8]])
    nan_mask = np.array([[True, True], [True, True]])
    nan_labels = np.array([0, 1])
    nan_qtypes = np.array([QUESTION_TYPE_NOUL, QUESTION_TYPE_NOUL])
    nan_metrics = compute_decision_metrics(nan_logits, nan_mask, nan_labels, nan_qtypes)
    assert "noul_auroc" not in nan_metrics


def test_calibration_temperature_fitting_scalar_and_per_type():
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=4.0, size=(120, 3))
    opt_mask = np.ones((120, 3), dtype=bool)
    labels = (np.argmax(logits, axis=-1) + (rng.random(120) < 0.25).astype(int)) % 3
    qtypes = np.array([QUESTION_TYPE_CHOICE] * 60 + [QUESTION_TYPE_SCORE] * 60)

    t_global = fit_calibration_temperature(logits, opt_mask, labels, min_temp=1.0)
    assert 1.0 < t_global <= 10.0
    uncal_nll = compute_decision_metrics(logits, opt_mask, labels, temperature=1.0)["nll"]
    cal_nll = compute_decision_metrics(logits, opt_mask, labels, temperature=t_global)["nll"]
    assert cal_nll < uncal_nll

    per_type = fit_per_type_calibration_temperatures(logits, opt_mask, labels, qtypes, min_temp=1.0)
    assert set(per_type) == {"global", "choice", "noul", "score"}
    assert per_type["noul"] == pytest.approx(per_type["global"])


def test_decision_config_and_mode_conflict_rules():
    with pytest.raises(ValueError, match="attention_mode"):
        DecisionScriptArguments(dataset="d", bidirectional_attention=False, attention_mode="noncausal_full_attention")
    with pytest.raises(ValueError, match="focal_gamma"):
        DecisionConfig(output_dir="tmp", loss_type="cross_entropy", focal_gamma=1.5)
    with pytest.raises(ValueError, match="label_smoothing_factor"):
        reject_unsupported_decision_args(DecisionConfig(output_dir="tmp", label_smoothing_factor=0.1))
    with pytest.raises(ValueError, match="aux_loss"):
        reject_decision_mode_conflicts(
            "linear_readout", train_readout_only=False, readout_lr=None, moe_balancing="aux_loss"
        )
    with pytest.raises(ValueError, match="readout_lr"):
        reject_decision_mode_conflicts("lm_head", train_readout_only=False, readout_lr=1e-4)


def test_decision_trainer_create_optimizer_splits_readout_lr(tmp_path):
    backbone = LlamaModel(_tiny_config())
    model = DecisionModel(backbone, DecisionReadoutHead(32, 3))
    args = DecisionConfig(
        output_dir=str(tmp_path),
        max_steps=1,
        per_device_train_batch_size=2,
        learning_rate=1e-4,
        readout_lr=5e-4,
        bf16=False,
        report_to="none",
        use_cpu=True,
    )
    trainer = DecisionTrainer(
        model=model,
        args=args,
        train_dataset=_toy_dataset(),
        processing_class=_MinimalTokenizer(),
        parallelism_config=ParallelismConfig(),
    )
    opt = trainer.create_optimizer()
    readout_ids = {id(p) for p in model.readout.parameters()}
    lrs_by_role = {
        "readout" if any(id(p) in readout_ids for p in g["params"]) else "backbone": g["lr"] for g in opt.param_groups
    }
    assert lrs_by_role == {"backbone": pytest.approx(1e-4), "readout": pytest.approx(5e-4)}


@pytest.mark.parametrize("mode", ["lm_head", "linear_readout"])
def test_decision_trainer_e2e_train_calibrate_save_and_resume(tmp_path, mode: str):
    cfg = _tiny_config()
    if mode == "linear_readout":
        model = DecisionModel(LlamaModel(cfg), DecisionReadoutHead(32, 3))
        ds = _toy_dataset(4, option_ids=[0, 1, 2])
    else:
        model = LlamaForCausalLM(cfg)
        ds = _toy_dataset(4, option_ids=[10, 11, 12])

    spec = DecisionReadoutSpec(mode=mode, num_options=3, hidden_size=32)
    args = DecisionConfig(
        output_dir=str(tmp_path / "run"),
        max_steps=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=1e-3,
        bf16=False,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=2,
        fit_calibration_temperature=True,
        report_to="none",
        use_cpu=True,
    )
    trainer = DecisionTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        eval_dataset=ds,
        processing_class=_MinimalTokenizer(),
        readout_spec=spec,
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    # End-of-run calibration ran even with eval_strategy="no" and tracked global_step.
    assert trainer._fitted_temperature is not None
    assert trainer._calibration_step == trainer.state.global_step

    export_dir = tmp_path / "export"
    trainer.save_model(str(export_dir))
    saved_cfg = read_decision_config(str(export_dir))
    assert saved_cfg is not None and saved_cfg["mode"] == mode
    assert (export_dir / DECISION_CONFIG_FILE).is_file()
    if mode == "linear_readout":
        assert (export_dir / DECISION_READOUT_FILE).is_file()
        # Verify checkpoint reload restores readout weights into DecisionModel.
        with torch.no_grad():
            model.readout.weight.zero_()
        trainer._load_from_checkpoint(str(tmp_path / "run" / "checkpoint-2"))
        assert model.readout.weight.abs().sum().item() > 0.0


def test_decision_trainer_readout_lr_splits_parallel_param_names(tmp_path, monkeypatch):
    """Splitting optimizer groups for ``readout_lr`` must split parallel ``param_names`` (as used by AdamWBF16)."""
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    model = DecisionModel(LlamaModel(cfg), DecisionReadoutHead(16, 4))
    spec = DecisionReadoutSpec(mode="linear_readout", num_options=4, hidden_size=16)
    ds = Dataset.from_list(
        [{"input_ids": [1, 2, 3], "slot_positions": [2], "option_ids": [[0, 1]], "question_types": [0], "labels": [0]}]
    )
    args = DecisionConfig(
        output_dir=str(tmp_path / "run"),
        learning_rate=1e-4,
        readout_lr=1e-3,
        bf16=False,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        use_cpu=True,
    )
    trainer = DecisionTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        processing_class=_MinimalTokenizer(),
        readout_spec=spec,
        parallelism_config=ParallelismConfig(),
    )
    all_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

    def _fake_super_create_optimizer(self, opt_model=None):
        self.optimizer = torch.optim.SGD(
            [{"params": [p for _, p in all_named], "param_names": [n for n, _ in all_named], "lr": args.learning_rate}]
        )
        return self.optimizer

    monkeypatch.setattr(DistributedTrainerMixin, "create_optimizer", _fake_super_create_optimizer)
    opt = trainer.create_optimizer()
    assert len(opt.param_groups) == 2
    for grp in opt.param_groups:
        assert len(grp["params"]) == len(grp["param_names"])
    readout_group = next(g for g in opt.param_groups if g["lr"] == pytest.approx(1e-3))
    assert all("readout" in n for n in readout_group["param_names"])


@pytest.mark.parametrize(
    "loss_type", ["cross_entropy", "label_smoothing_ce", "focal", "soft_cross_entropy", "kl", "hybrid_ce"]
)
def test_decision_loss_k_max_zero_never_crashes_oob(loss_type: str):
    """``k_max == 0`` (empty option axis) must not OOB-gather in ``valid_slot_mask`` and must return graph-connected 0."""
    logits = torch.zeros((2, 3, 0), dtype=torch.float32, requires_grad=True)
    opt_mask = torch.zeros((2, 3, 0), dtype=torch.bool)
    slot_mask = torch.ones((2, 3), dtype=torch.bool)
    labels = torch.zeros((2, 3), dtype=torch.long)
    soft = torch.zeros((2, 3, 0), dtype=torch.float32)

    loss_fn = DecisionLoss(loss_type=loss_type, brier_weight=0.5, ordinal_emd_weight=0.5)
    valid = loss_fn.valid_slot_mask(slot_mask, opt_mask, labels=labels, soft_labels=soft)
    assert valid.shape == (2, 3) and not valid.any()

    loss = loss_fn.mean(logits, opt_mask, slot_mask, labels=labels, soft_labels=soft)
    assert loss.item() == 0.0 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and logits.grad.shape == (2, 3, 0)


def test_prepare_datasets_rejects_hybrid_ce_silent_soft_labels_drop(tmp_path):
    """``loss_type='hybrid_ce'`` with ``soft_targets_field=None`` must fail loud when raw data has ``soft_labels``."""
    decision_script = load_script_module("scripts/training/decision.py", "halo_test_decision_script_soft_guard")
    raw = Dataset.from_list(
        [
            {
                "state": "s",
                "questions": [{"instructions": "q", "options": ["a", "b"]}],
                "targets": [0],
                "soft_labels": [[0.7, 0.3]],
            }
        ]
    )
    ds = DatasetDict({"train": raw})
    args = DecisionScriptArguments(dataset="dummy", soft_targets_field=None)
    cfg = DecisionConfig(output_dir=str(tmp_path), loss_type="hybrid_ce", bf16=False, use_cpu=True)
    spec = DecisionReadoutSpec(mode="linear_readout", num_options=2, hidden_size=16)

    with pytest.raises(ValueError, match="soft_labels"):
        decision_script._prepare_datasets(
            ds,
            ("train",),
            args=args,
            decision_config=cfg,
            tokenizer=_MinimalTokenizer(),
            spec=spec,
            codes=("A", "B"),
            option_token_ids=(1, 2),
        )


def test_projected_model_cache_invalidates_on_class_or_base_model_mutation():
    """``_projected_model`` must re-resolve when ``unwrapped.__class__`` or ``unwrapped.base_model`` mutates in place."""

    class _BaseModel(torch.nn.Module):
        pass

    class _ShardedSubclass(_BaseModel):
        pass

    class _FakeTrainer:
        def __init__(self) -> None:
            self.calls = 0

        def _resolve_projected_model(self, unwrapped: torch.nn.Module) -> str:
            self.calls += 1
            return f"projected-{self.calls}-{type(unwrapped).__name__}"

    trainer = _FakeTrainer()
    model = _BaseModel()
    first = _projected_model(trainer, model)
    assert first == _projected_model(trainer, model)
    assert trainer.calls == 1

    # Simulate in-place FSDP2 fully_shard class mutation.
    model.__class__ = _ShardedSubclass
    second = _projected_model(trainer, model)
    assert second != first and trainer.calls == 2

    # Simulate PEFT/wrapper base_model rebinding.
    model.base_model = torch.nn.Linear(2, 2)
    third = _projected_model(trainer, model)
    assert third != second and trainer.calls == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
