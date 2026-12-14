"""Dense gradient clipping against Accelerate, live adapter membership and SFT nonfinite step skips."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.state import AcceleratorState
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism import grad_clipping
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

MAX_NORM, BF16, FP32 = 0.5, torch.bfloat16, torch.float32


@pytest.fixture
def cpu_accelerator(monkeypatch):
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))
    AcceleratorState._reset_state(True)
    yield Accelerator(cpu=True)
    AcceleratorState._reset_state(True)


class _DenseHost(DistributedTrainerMixin):
    _accelerate_manages_wrap = _fsdp_wrapped = False
    _ep_config = _device_mesh = _pp_chain_group = None

    def __init__(self, model, optimizer, scaler=None):
        self.model, self.optimizer = model, optimizer
        self.parallelism_config = make_parallelism_config(world_size=1, gpus_per_node=1)
        self.args = SimpleNamespace(bf16=True, fp16=False, max_grad_norm=MAX_NORM)
        self.accelerator = SimpleNamespace(scaler=scaler, unscale_gradients=Mock())
        self._wrap_for_parallel_mode()


_CASES = ((AdamWBF16, FP32, [3.0] * 3), (AdamWBF16, FP32, [0.05] * 3), (AdamWBF16, BF16, [0.02, 4.0]))
_IMMEDIATE = ((torch.optim.AdamW, FP32, [3.0]), (torch.optim.SGD, FP32, [3.0]))


@pytest.mark.parametrize("opt_cls,dtype,scales", _CASES + _IMMEDIATE)
def test_dense_clip_matches_immediate_update(cpu_accelerator, opt_cls, dtype, scales):
    torch.manual_seed(7 if dtype == BF16 else 11)
    model = nn.Sequential(nn.Linear(8, 12), nn.Linear(12, 4, bias=False)).to(dtype)
    ref = deepcopy(model)
    opt, expected = (opt_cls(m.named_parameters(), lr=1e-2) for m in (model, ref))
    host = _DenseHost(model, opt)
    assert "clip_grad_norm_" in host.accelerator.clip_grad_norm_.__qualname__
    pairs = list(zip(model.parameters(), ref.parameters(), strict=True))
    for i, scale in enumerate(scales):
        rng = torch.Generator().manual_seed((42, 99)[i] if dtype == BF16 else 100 + i)
        before = [(torch.randn(p.shape, generator=rng) * scale).to(dtype) for p, q in pairs]
        for (p, q), g in zip(pairs, before, strict=True):
            p.grad, q.grad = g.clone(), g.clone()
        norm = host._clip_grad_norm(model)
        stock = cpu_accelerator.clip_grad_norm_(ref.parameters(), MAX_NORM).float()
        torch.testing.assert_close(norm, stock, rtol=1e-2 if dtype == BF16 else 1e-6, atol=0)
        # BF16 stock norms round before division. Compute the coefficient independently in FP32.
        exact = torch.stack([g.float().norm() for g in before]).norm()
        coef = (MAX_NORM / (exact + 1e-6)).clamp(max=1)
        if dtype == BF16:
            assert norm == exact and opt._grad_scale == coef
            assert (norm <= MAX_NORM and coef == 1) if i == 0 else (coef.bfloat16().float() != coef)
        elif opt_cls is AdamWBF16:
            torch.testing.assert_close(opt._grad_scale, coef, rtol=1e-6, atol=0)
        for (p, q), g in zip(pairs, before, strict=True):
            if dtype == BF16 and i:
                q.grad = g * coef
            assert torch.equal(p.grad, g if opt_cls is AdamWBF16 else q.grad)
        opt.step()
        expected.step()
        assert getattr(opt, "_grad_scale", None) is None
        for p, q in pairs:
            torch.testing.assert_close((p, opt.state[p]), (q, expected.state[q]), rtol=0, atol=0)


def test_disabled_clip_unscales_and_tracks_trainability(cpu_accelerator):
    m = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    host = _DenseHost(m, AdamWBF16(m.named_parameters()), scaler=object())
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    clip = host.accelerator.clip_grad_norm_
    for disabled in (0.0, -1.0, float("inf")):
        assert clip(m.parameters(), disabled) > 0 and host.optimizer._grad_scale is None
        assert all((p.grad == 1).all() for p in m.parameters())
    assert host.accelerator.unscale_gradients.call_count == 3
    with pytest.raises(ValueError, match="norm_type=2 only"):
        clip(m.parameters(), MAX_NORM, norm_type=1)
    assert len(host._cached_clip_params(m)) == 4
    m[0].weight.requires_grad_(False)
    assert len(host._cached_clip_params(m)) == 3
    for wrapped in (False, True):
        host._fsdp_wrapped, m[0].weight = wrapped, nn.Parameter(torch.randn_like(m[0].weight))
        assert host._cached_clip_params(m)[0] is m[0].weight


@pytest.mark.parametrize("replace", [True, False])
def test_clip_sees_late_gradients_after_first_parameter(cpu_accelerator, replace):
    model = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1))
    host = _DenseHost(model, AdamWBF16(model.named_parameters()))
    assert host._clip_grad_norm(model) == 0
    host.optimizer.zero_grad()
    if replace:
        model[1].weight = nn.Parameter(torch.ones(1, 1))
    else:
        model.add_module("adapter", nn.Linear(1, 1, bias=False))
    first, late = model[0].weight, model[-1].weight
    first.grad, late.grad = torch.full_like(first, 3), torch.full_like(late, 4)
    assert host._clip_grad_norm(model) == 5 and host.optimizer._grad_scale is None
    torch.testing.assert_close(torch.cat([first.grad, late.grad]).flatten(), torch.tensor([0.3, 0.4]))
    late.grad.fill_(float("nan"))
    assert torch.isnan(host._clip_grad_norm(model))


def test_sft_trainer_1gpu_dense_defers_clip_and_skips_nonfinite_steps(tmp_path):
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    cfg = Qwen3Config(
        **{
            **TINY_QWEN3_CONFIG,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "head_dim": 8,
            "vocab_size": vocab,
            "pad_token_id": 0,
            "eos_token_id": 1,
        }
    )
    model = Qwen3ForCausalLM(cfg)
    rows = [[3 + (i + j) % (vocab - 3) for j in range(16)] for i in range(16)]
    run = {"output_dir": str(tmp_path), "use_cpu": True, "bf16": False, "max_steps": 4, "max_grad_norm": 0.25}
    run.update(logging_steps=1, logging_nan_inf_filter=False, save_strategy="no", report_to="none", disable_tqdm=True)
    run.update(max_length=16, per_device_train_batch_size=2, gradient_checkpointing=False, use_liger_kernel=False)
    cfg, par = SFTConfig(**run, dataloader_num_workers=0), make_parallelism_config(world_size=1, gpus_per_node=1)
    data = {"train_dataset": Dataset.from_dict({"input_ids": rows}), "processing_class": make_offline_tokenizer()}
    trainer = DistributedSFTTrainer(model=model, args=cfg, parallelism_config=par, bf16_optimizer=True, **data)
    assert trainer.accelerator.clip_grad_norm_.__qualname__.startswith("GradientClippingMixin")

    def poison_third_step(module, inputs, out):
        return out * float("nan") if trainer.state.global_step == 2 else None

    spy = patch.object(AdamWBF16, "defer_grad_scale", autospec=True, side_effect=AdamWBF16.defer_grad_scale)
    with model.model.norm.register_forward_hook(poison_third_step), spy as defer:
        trainer.train()
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    assert isinstance(opt, AdamWBF16) and defer.call_count == 4 and any(c.args[1] < 1 for c in defer.call_args_list)
    assert opt._grad_scale is None and trainer._nonfinite_steps_skipped == 1
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert {int(state["step"]) for state in opt.state.values()} == {3}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
