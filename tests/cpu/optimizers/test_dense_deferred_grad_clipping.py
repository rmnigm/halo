#!/usr/bin/env python
"""1-GPU dense deferred grad-scale clipping: wiring, exact parity with Accelerate, non-deferring fallback,
non-finite step skipping, and cached clip parameter guards."""

from types import SimpleNamespace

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
from halo.trainers.parallelism.grad_clipping import clip_coefficient, local_grad_norm_sq, scale_shards_to_max_norm_
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

MAX_NORM, BF16, FP32 = 0.5, torch.bfloat16, torch.float32
_close = torch.testing.assert_close


@pytest.fixture
def cpu_accelerator():
    AcceleratorState._reset_state(True)
    yield Accelerator(cpu=True)
    AcceleratorState._reset_state(True)


class _DenseHost(DistributedTrainerMixin):
    _accelerate_manages_wrap = False

    def __init__(self, model: nn.Module, optimizer, *, scaler=None):
        self.model, self.optimizer = model, optimizer
        self.parallelism_config = make_parallelism_config(world_size=1, gpus_per_node=1)
        self.args = SimpleNamespace(bf16=True, fp16=False)
        self._ep_config = self._device_mesh = self._pp_chain_group = None
        self._fsdp_wrapped, self._param_id_caches, self.unscale_calls = False, {}, 0
        self.accelerator = SimpleNamespace(
            clip_grad_norm_=None,
            scaler=scaler,
            unscale_gradients=lambda: setattr(self, "unscale_calls", self.unscale_calls + 1),
        )
        ModeSetupMixin._wrap_for_parallel_mode(self)

    def _top_level_model(self):
        return self.model


def _make_model(dtype: torch.dtype, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 12, bias=True), nn.Linear(12, 4, bias=False)).to(dtype=dtype)


def _assign_grads(model: nn.Module, scale: float, seed: int, dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(seed)
    for param in model.parameters():
        param.grad = (torch.randn(param.shape, generator=gen) * scale).to(dtype)


def _assert_opts_equal(opt_a: torch.optim.Optimizer, opt_b: torch.optim.Optimizer) -> None:
    for g_a, g_b in zip(opt_a.param_groups, opt_b.param_groups, strict=True):
        for p_a, p_b in zip(g_a["params"], g_b["params"], strict=True):
            assert torch.equal(p_a.detach(), p_b.detach())
            for key in ("exp_avg", "exp_avg_sq"):
                if key in opt_b.state[p_b]:
                    assert torch.equal(opt_a.state[p_a][key], opt_b.state[p_b][key])


@pytest.mark.parametrize("grad_scale", [3.0, 0.05], ids=["clipped", "unclipped"])
def test_dense_deferred_clip_fp32_parity(cpu_accelerator, grad_scale):
    m_h, m_a = _make_model(FP32, 11), _make_model(FP32, 11)
    opt_h, opt_a = AdamWBF16(m_h.named_parameters(), lr=1e-2), AdamWBF16(m_a.named_parameters(), lr=1e-2)
    host = _DenseHost(m_h, opt_h)
    assert "clip_grad_norm_" in getattr(host.accelerator.clip_grad_norm_, "__qualname__", "")
    for step in range(3):
        _assign_grads(m_h, grad_scale, 100 + step, FP32)
        _assign_grads(m_a, grad_scale, 100 + step, FP32)
        before = [p.grad.clone() for p in m_h.parameters()]
        nh = host.accelerator.clip_grad_norm_(m_h.parameters(), MAX_NORM)
        na = cpu_accelerator.clip_grad_norm_(m_a.parameters(), MAX_NORM)
        _close(nh, na, rtol=1e-6, atol=0)
        _close(opt_h._grad_scale, clip_coefficient(MAX_NORM, na).reshape(()), rtol=1e-6, atol=0)
        assert all(torch.equal(p.grad, b) for p, b in zip(m_h.parameters(), before, strict=True))
        opt_h.step()
        opt_a.step()
        assert opt_h._grad_scale is None
        _assert_opts_equal(opt_h, opt_a)


def test_dense_deferred_clip_bf16_fallback_and_guards(cpu_accelerator):
    m_h, m_a = _make_model(BF16, 7), _make_model(BF16, 7)
    opt_h, opt_a = AdamWBF16(m_h.named_parameters(), lr=1e-2), AdamWBF16(m_a.named_parameters(), lr=1e-2)
    host = _DenseHost(m_h, opt_h)
    _assign_grads(m_h, 0.02, 42, BF16)
    _assign_grads(m_a, 0.02, 42, BF16)
    nh = host.accelerator.clip_grad_norm_(m_h.parameters(), MAX_NORM)
    na = cpu_accelerator.clip_grad_norm_(m_a.parameters(), MAX_NORM)
    assert float(nh) <= MAX_NORM and torch.equal(opt_h._grad_scale, torch.tensor(1.0))
    _close(nh, na.float(), rtol=1e-2, atol=0)
    opt_h.step()
    opt_a.step()
    _assert_opts_equal(opt_h, opt_a)

    m_ref = _make_model(BF16, 7)
    opt_ref = AdamWBF16(m_ref.named_parameters(), lr=1e-2)
    for ph, pr in zip(m_h.parameters(), m_ref.parameters(), strict=True):
        pr.data.copy_(ph.data)
        for k in ("exp_avg", "exp_avg_sq", "step"):
            v = opt_h.state[ph][k]
            opt_ref.state[pr][k] = v.clone() if isinstance(v, torch.Tensor) else v
    for m in (m_h, m_ref, m_a):
        _assign_grads(m, 4.0, 99, BF16)
    nh = host.accelerator.clip_grad_norm_(m_h.parameters(), MAX_NORM)
    ref_g = [p.grad for p in m_ref.parameters()]
    n_ref = local_grad_norm_sq(ref_g, device=torch.device("cpu")).sqrt()
    assert torch.equal(nh, n_ref) and torch.equal(opt_h._grad_scale, clip_coefficient(MAX_NORM, n_ref).reshape(()))
    assert opt_h._grad_scale.bfloat16().float() != opt_h._grad_scale
    scale_shards_to_max_norm_(ref_g, MAX_NORM, n_ref)
    opt_h.step()
    opt_ref.step()
    _assert_opts_equal(opt_h, opt_ref)
    _close(nh, cpu_accelerator.clip_grad_norm_(m_a.parameters(), MAX_NORM).float(), rtol=1e-2, atol=0)

    # Disabled thresholds, fp16 scaler, non-L2 error, and cached clip params invalidation.
    ms = _make_model(FP32)
    os_ = AdamWBF16(ms.named_parameters(), lr=1e-2)
    hs = _DenseHost(ms, os_, scaler=object())
    _assign_grads(ms, 3.0, 13, FP32)
    before = [p.grad.clone() for p in ms.parameters()]
    for disabled in (0.0, -1.0, float("inf")):
        assert float(hs.accelerator.clip_grad_norm_(ms.parameters(), disabled)) > 0.0 and os_._grad_scale is None
        assert all(torch.equal(p.grad, b) for p, b in zip(ms.parameters(), before, strict=True))
    assert hs.unscale_calls == 3
    with pytest.raises(ValueError, match="norm_type=2 only"):
        hs.accelerator.clip_grad_norm_(ms.parameters(), MAX_NORM, norm_type=1)

    mc = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    hc = _DenseHost(mc, AdamWBF16(mc.named_parameters(), lr=1e-2))
    assert len(hc._cached_clip_params(mc)) == 4
    mc[0].weight.requires_grad_(False)
    assert len(hc._cached_clip_params(mc)) == 3
    mc[0].weight.requires_grad_(True)
    new_w = nn.Parameter(torch.randn_like(mc[0].weight))
    mc[0].weight = new_w
    assert hc._cached_clip_params(mc)[0] is new_w
    hc._fsdp_wrapped = True
    other_w = nn.Parameter(torch.randn_like(mc[0].weight))
    mc[0].weight = other_w
    assert hc._cached_clip_params(mc)[0] is other_w


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_dense_clip_falls_back_to_inplace_for_non_deferring_optimizers(cpu_accelerator, optimizer_cls):
    m_h, m_a = _make_model(FP32, 5), _make_model(FP32, 5)
    opt_h, opt_a = optimizer_cls(m_h.parameters(), lr=1e-2), optimizer_cls(m_a.parameters(), lr=1e-2)
    host = _DenseHost(m_h, opt_h)
    _assign_grads(m_h, 3.0, 55, FP32)
    _assign_grads(m_a, 3.0, 55, FP32)
    _close(
        host.accelerator.clip_grad_norm_(m_h.parameters(), MAX_NORM),
        cpu_accelerator.clip_grad_norm_(m_a.parameters(), MAX_NORM),
        rtol=1e-6,
        atol=0,
    )
    assert all(torch.equal(ph.grad, pa.grad) for ph, pa in zip(m_h.parameters(), m_a.parameters(), strict=True))
    opt_h.step()
    opt_a.step()
    _assert_opts_equal(opt_h, opt_a)


def test_sft_trainer_1gpu_dense_defers_clip_and_skips_nonfinite_steps(tmp_path):
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=vocab,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = Qwen3ForCausalLM(cfg)
    rows = [[3 + (i + j) % (vocab - 3) for j in range(16)] for i in range(16)]
    sft_args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=16,
        per_device_train_batch_size=2,
        max_steps=4,
        max_grad_norm=0.25,
        logging_steps=1,
        logging_nan_inf_filter=False,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        bf16_optimizer=True,
    )
    assert getattr(trainer.accelerator.clip_grad_norm_, "__func__", None) is not Accelerator.clip_grad_norm_
    assert getattr(trainer.accelerator.clip_grad_norm_, "__qualname__", "").startswith("GradientClippingMixin")

    armed, seen_deferred, poisoned = {"on": False}, [], []
    model.model.norm.register_forward_hook(lambda _m, _i, out: out * float("nan") if armed["on"] else None)
    orig_create, orig_step = trainer.create_optimizer, trainer.training_step

    def spy_create(m=None):
        opt = orig_create(m)
        inner = getattr(opt, "optimizer", opt)
        orig_defer = inner.defer_grad_scale
        inner.defer_grad_scale = lambda s: (seen_deferred.append(float(s)), orig_defer(s))[1]
        return opt

    def spy_step(m, inputs, num_items_in_batch=None):
        armed["on"] = trainer.state.global_step + 1 == 3
        if armed["on"]:
            poisoned.append(True)
        return orig_step(m, inputs, num_items_in_batch)

    trainer.create_optimizer, trainer.training_step = spy_create, spy_step
    trainer.train()

    inner_opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    assert isinstance(inner_opt, AdamWBF16) and len(seen_deferred) == 4 and any(s < 1.0 for s in seen_deferred)
    assert inner_opt._grad_scale is None and trainer._nonfinite_steps_skipped == 1 and poisoned
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
    assert [int(inner_opt.state[p]["step"]) for p in trainer.model.parameters() if p in inner_opt.state][0] == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
