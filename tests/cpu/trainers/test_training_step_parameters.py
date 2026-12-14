#!/usr/bin/env python
"""The trainer skips redundant module walks only while its model and optimizer agree."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from torch import nn
from transformers import Trainer

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism import grad_clipping


class _Loop:
    _get_grad_norm = Trainer._get_grad_norm

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        if inputs.get("eval"):
            model.eval()
        if inputs.get("error"):
            raise RuntimeError("failed step")
        return model.training

    def _run_epoch(self, model, epoch, train_dataloader):
        return train_dataloader(model)


class _Trainer(DistributedTrainerMixin, _Loop):
    _memory_margin_checked = _attention_work_bound = True
    _fsdp_wrapped = False
    _ep_config = _device_mesh = None

    def __init__(self, model):
        self.model = model
        self.optimizer = AdamWBF16([(name, p) for name, p in model.named_parameters() if p.requires_grad])
        self.accelerator = SimpleNamespace(sync_gradients=True, distributed_type="NO")
        self.args = SimpleNamespace(max_grad_norm=1.0)
        self._window_modules = []
        self._install_dense_clip()


class _Wrapped(nn.Module):
    _toolkit_inner_model_attr = "backbone"

    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(1, 1)
        self.walks = 0

    def children(self):
        self.walks += 1
        return super().children()


def test_train_walk_resumes_after_eval_replacement_and_failure():
    model = _Wrapped()
    trainer = _Trainer(model)
    assert trainer.training_step(model, {}) and trainer.training_step(model, {})
    assert model.walks == 1
    model.backbone.eval()
    assert trainer.training_step(model, {}) and model.backbone.training
    assert model.walks == 2
    assert not trainer.training_step(model, {"eval": True})
    assert not model.backbone.training
    assert trainer.training_step(model, {}) and model.walks == 4
    with pytest.raises(RuntimeError, match="failed step"):
        trainer.training_step(model, {"error": True})
    assert "train" not in vars(model)
    assert trainer.training_step(model, {}) and model.walks == 5
    other = _Wrapped()
    assert trainer.training_step(other, {}) and other.walks == 1


def test_train_keeps_custom_and_compiled_methods():
    model = _Wrapped()
    trainer = _Trainer(model)
    model.train = Mock(wraps=model.train)
    for _ in range(2):
        trainer.training_step(model, {})
    assert model.train.call_count == 2
    del model.train
    model._orig_mod = model.backbone
    for _ in range(2):
        trainer.training_step(model, {})
    assert model.walks == 4


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))
    model = nn.Linear(1, 1)
    model.bias.requires_grad_(False)
    return _Trainer(model)


def test_epoch_reuses_model_order_and_clears_both_ways(trainer):
    model = trainer.model
    model.parameters = Mock(wraps=model.parameters)
    opt = trainer.optimizer
    opt.zero_grad = create_autospec(opt.zero_grad, side_effect=opt.zero_grad)

    def epoch(model):
        for set_to_none in (False, True):
            model.weight.grad = torch.full_like(model.weight, 3)
            assert trainer._clip_grad_norm(model) == 3
            assert opt._grad_scale is not None
            opt.step()
            model.zero_grad(set_to_none=set_to_none)
            opt.zero_grad.assert_called_with(set_to_none=set_to_none)
            assert model.weight.grad is None if set_to_none else model.weight.grad.item() == 0
        assert model.parameters.call_count == 1
        raise RuntimeError("failed epoch")

    with pytest.raises(RuntimeError, match="failed epoch"):
        trainer._run_epoch(model, 0, epoch)
    assert "zero_grad" not in vars(model)
    model.bias.grad = torch.ones_like(model.bias)
    model.zero_grad()
    assert model.bias.grad is None and opt.zero_grad.call_count == 2


def test_norm_without_clipping_keeps_model_order_and_the_step_verdict(trainer):
    model = trainer.model
    model.bias.requires_grad_(True)
    trainer.optimizer = AdamWBF16([("bias", model.bias), ("weight", model.weight)])
    trainer.state = SimpleNamespace(global_step=4)
    trainer._tr_loss = torch.zeros(())
    model.parameters = Mock(wraps=model.parameters)
    trainer.accelerator.clip_grad_norm_ = Mock(wraps=trainer.accelerator.clip_grad_norm_)

    def epoch(model):
        for value in (3.0, float("inf")):
            model.weight.grad = torch.full_like(model.weight, value)
            assert trainer._get_grad_norm(model) == value
            params, limit = trainer.accelerator.clip_grad_norm_.call_args.args
            assert params[0] is model.weight and params[1] is model.bias and limit == float("inf")
            assert trainer._device_skip == (5, value == float("inf"))
            assert trainer.optimizer._grad_scale is None
            model.zero_grad()

    trainer._run_epoch(model, 0, epoch)
    assert model.parameters.call_count == 1


def test_zero_grad_falls_back_before_coverage_and_on_optimizer_replacement(trainer):
    model = trainer.model
    model.parameters = Mock(wraps=model.parameters)

    def epoch(model):
        model.weight.grad = torch.ones_like(model.weight)
        model.zero_grad()
        assert model.weight.grad is None and model.parameters.call_count == 1
        trainer._clip_grad_norm(model)
        trainer.optimizer = torch.optim.SGD([model.weight])
        trainer.optimizer.zero_grad = lambda: pytest.fail("cannot accept set_to_none")
        trainer._clip_grad_norm(model)
        model.weight.grad = torch.ones_like(model.weight)
        model.zero_grad(set_to_none=False)
        assert model.weight.grad.item() == 0

    trainer._run_epoch(model, 0, epoch)


def test_epoch_rediscovers_trainability_and_adapter_membership(trainer):
    def epoch(model):
        model.weight.grad = torch.full_like(model.weight, 3)
        assert trainer._clip_grad_norm(model) == 3
        model.bias.grad = torch.full_like(model.bias, 4)
        model.zero_grad()
        assert model.bias.grad is model.weight.grad is None
        model.bias.requires_grad_(True)
        model.bias.grad = torch.full_like(model.bias, 4)
        assert trainer._clip_grad_norm(model) == 4
        torch.testing.assert_close(model.bias.grad, torch.ones_like(model.bias))
        model.zero_grad()
        assert model.bias.grad is None
        trainer.optimizer = AdamWBF16(model.named_parameters())
        assert trainer._clip_grad_norm(model) == 0
        model.weight.requires_grad_(False)
        model.weight.grad = torch.full_like(model.weight, 5)
        assert trainer._clip_grad_norm(model) == 0
        model.zero_grad()
        assert model.weight.grad is None
        model.weight.requires_grad_(True)
        assert trainer._clip_grad_norm(model) == 0
        model.bias = nn.Parameter(torch.ones(1))
        model.bias.grad = torch.full_like(model.bias, 6)
        assert trainer._clip_grad_norm(model) == 6
        model.zero_grad()
        assert model.bias.grad is None
        model.adapter = nn.Linear(1, 1, bias=False)
        model.adapter.weight.grad = torch.full_like(model.adapter.weight, 7)
        assert trainer._clip_grad_norm(model) == 7
        model.zero_grad()
        assert model.adapter.weight.grad is None

    trainer._run_epoch(trainer.model, 0, epoch)


def test_epoch_leaves_custom_zero_grad_and_unrelated_optimizer_grads_alone(trainer):
    model = trainer.model
    model.zero_grad = Mock(wraps=model.zero_grad)
    trainer._run_epoch(model, 0, lambda m: m.zero_grad())
    model.zero_grad.assert_called_once_with()
    del model.zero_grad
    outside = nn.Parameter(torch.ones(1))

    def epoch(model):
        trainer._clip_grad_norm(model)
        trainer.optimizer.step()
        trainer.optimizer.add_param_group({"params": [("outside", outside)]})
        outside.grad = torch.ones_like(outside)
        model.weight.grad = torch.ones_like(model.weight)
        trainer._clip_grad_norm(model)
        assert trainer.optimizer._grad_scale is None
        model.zero_grad()
        assert model.weight.grad is None and outside.grad.item() == 1
        trainer.optimizer = AdamWBF16([("weight", model.weight)])
        trainer._clip_grad_norm(model)
        trainer.model = nn.Linear(1, 1)
        trainer.optimizer.zero_grad = Mock()
        model.weight.grad = torch.ones_like(model.weight)
        model.zero_grad()
        assert model.weight.grad is None
        trainer.optimizer.zero_grad.assert_not_called()

    trainer._run_epoch(model, 0, epoch)
    assert "zero_grad" not in vars(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
