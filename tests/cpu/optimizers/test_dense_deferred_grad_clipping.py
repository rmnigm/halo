#!/usr/bin/env python
"""1-GPU dense deferred grad-scale clipping: wiring, exact norm/scale/step parity with Accelerate, fallback for
non-deferring optimizers, non-finite step skipping, and O(1) training-mode skip guards."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.state import AcceleratorState
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin, _model_is_training_tree
from halo.trainers.parallelism.grad_clipping import clip_coefficient, local_grad_norm_sq, scale_shards_to_max_norm_
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

MAX_NORM = 0.5
BF16, FP32 = torch.bfloat16, torch.float32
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


def _assert_optimizers_equal(opt_a: torch.optim.Optimizer, opt_b: torch.optim.Optimizer) -> None:
    for g_a, g_b in zip(opt_a.param_groups, opt_b.param_groups, strict=True):
        for p_a, p_b in zip(g_a["params"], g_b["params"], strict=True):
            assert torch.equal(p_a.detach(), p_b.detach())
            for key in ("exp_avg", "exp_avg_sq"):
                if key in opt_b.state[p_b]:
                    assert torch.equal(opt_a.state[p_a][key], opt_b.state[p_b][key])


def _tiny_qwen(vocab: int = 64, **kw) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=vocab,
        **kw,
    )
    return Qwen3ForCausalLM(cfg)


def test_single_gpu_dense_mode_wires_deferred_clip_on_accelerator():
    model = _make_model(BF16)
    host = _DenseHost(model, AdamWBF16(model.named_parameters(), lr=1e-2))
    assert host.accelerator.clip_grad_norm_ is not None
    assert "clip_grad_norm_" in getattr(host.accelerator.clip_grad_norm_, "__qualname__", "")


@pytest.mark.parametrize("grad_scale", [3.0, 0.05], ids=["clipped", "unclipped"])
def test_dense_deferred_clip_matches_accelerate_bit_for_bit_on_fp32(cpu_accelerator, grad_scale):
    m_halo, m_acc = _make_model(FP32, seed=11), _make_model(FP32, seed=11)
    opt_halo, opt_acc = AdamWBF16(m_halo.named_parameters(), lr=1e-2), AdamWBF16(m_acc.named_parameters(), lr=1e-2)
    host = _DenseHost(m_halo, opt_halo)
    for step in range(3):
        _assign_grads(m_halo, grad_scale, seed=100 + step, dtype=FP32)
        _assign_grads(m_acc, grad_scale, seed=100 + step, dtype=FP32)
        before = [p.grad.clone() for p in m_halo.parameters()]
        norm_h = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
        norm_a = cpu_accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
        _close(norm_h, norm_a, rtol=1e-6, atol=0)
        _close(opt_halo._grad_scale, clip_coefficient(MAX_NORM, norm_a).reshape(()), rtol=1e-6, atol=0)
        assert all(torch.equal(p.grad, b) for p, b in zip(m_halo.parameters(), before, strict=True))
        opt_halo.step()
        opt_acc.step()
        assert opt_halo._grad_scale is None
        _assert_optimizers_equal(opt_halo, opt_acc)


def test_dense_deferred_clip_bf16_parity_unclipped_with_accelerate_and_clipped_with_fp32_norm(cpu_accelerator):
    m_halo, m_acc = _make_model(BF16, seed=7), _make_model(BF16, seed=7)
    opt_halo, opt_acc = AdamWBF16(m_halo.named_parameters(), lr=1e-2), AdamWBF16(m_acc.named_parameters(), lr=1e-2)
    host = _DenseHost(m_halo, opt_halo)

    # 1. Unclipped bf16 matches Accelerate bit-for-bit.
    _assign_grads(m_halo, 0.02, seed=42, dtype=BF16)
    _assign_grads(m_acc, 0.02, seed=42, dtype=BF16)
    norm_h = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
    norm_a = cpu_accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
    assert float(norm_h) <= MAX_NORM and torch.equal(opt_halo._grad_scale, torch.tensor(1.0))
    _close(norm_h, norm_a.float(), rtol=1e-2, atol=0)
    opt_halo.step()
    opt_acc.step()
    _assert_optimizers_equal(opt_halo, opt_acc)

    # 2. Clipped bf16 matches fp32-norm in-place clip + AdamWBF16.step() bit-for-bit.
    m_ref = _make_model(BF16, seed=7)
    opt_ref = AdamWBF16(m_ref.named_parameters(), lr=1e-2)
    for ph, pr in zip(m_halo.parameters(), m_ref.parameters(), strict=True):
        pr.data.copy_(ph.data)
        for k in ("exp_avg", "exp_avg_sq", "step"):
            v = opt_halo.state[ph][k]
            opt_ref.state[pr][k] = v.clone() if isinstance(v, torch.Tensor) else v
    for m in (m_halo, m_ref, m_acc):
        _assign_grads(m, 4.0, seed=99, dtype=BF16)
    norm_h = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
    ref_grads = [p.grad for p in m_ref.parameters()]
    norm_ref = local_grad_norm_sq(ref_grads, device=torch.device("cpu")).sqrt()
    assert torch.equal(norm_h, norm_ref)
    assert torch.equal(opt_halo._grad_scale, clip_coefficient(MAX_NORM, norm_ref).reshape(()))
    assert opt_halo._grad_scale.bfloat16().float() != opt_halo._grad_scale
    scale_shards_to_max_norm_(ref_grads, MAX_NORM, norm_ref)
    opt_halo.step()
    opt_ref.step()
    _assert_optimizers_equal(opt_halo, opt_ref)
    _close(norm_h, cpu_accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM).float(), rtol=1e-2, atol=0)


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_dense_clip_falls_back_to_inplace_for_non_deferring_optimizers(cpu_accelerator, optimizer_cls):
    m_halo, m_acc = _make_model(FP32, seed=5), _make_model(FP32, seed=5)
    opt_halo, opt_acc = optimizer_cls(m_halo.parameters(), lr=1e-2), optimizer_cls(m_acc.parameters(), lr=1e-2)
    host = _DenseHost(m_halo, opt_halo)
    _assign_grads(m_halo, 3.0, seed=55, dtype=FP32)
    _assign_grads(m_acc, 3.0, seed=55, dtype=FP32)
    nh = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
    na = cpu_accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
    _close(nh, na, rtol=1e-6, atol=0)
    assert all(torch.equal(ph.grad, pa.grad) for ph, pa in zip(m_halo.parameters(), m_acc.parameters(), strict=True))
    opt_halo.step()
    opt_acc.step()
    _assert_optimizers_equal(opt_halo, opt_acc)


def test_dense_clip_respects_disabled_threshold_non_l2_and_fp16_scaler():
    model = _make_model(FP32)
    opt = AdamWBF16(model.named_parameters(), lr=1e-2)
    host = _DenseHost(model, opt, scaler=object())
    _assign_grads(model, 3.0, seed=13, dtype=FP32)
    before = [p.grad.clone() for p in model.parameters()]
    for disabled in (0.0, -1.0, float("inf")):
        assert float(host.accelerator.clip_grad_norm_(model.parameters(), disabled)) > 0.0 and opt._grad_scale is None
        assert all(torch.equal(p.grad, b) for p, b in zip(model.parameters(), before, strict=True))
    assert host.unscale_calls == 3
    with pytest.raises(ValueError, match="norm_type=2 only"):
        host.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM, norm_type=1)


def test_sft_trainer_1gpu_dense_defers_clip_and_skips_nonfinite_steps(tmp_path):
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = _tiny_qwen(vocab=vocab, pad_token_id=0, eos_token_id=1)
    rows = [[3 + (i + j) % (vocab - 3) for j in range(16)] for i in range(16)]
    kw = {
        "output_dir": str(tmp_path),
        "use_cpu": True,
        "bf16": False,
        "max_length": 16,
        "per_device_train_batch_size": 2,
    }
    kw.update(
        max_steps=4, max_grad_norm=0.25, logging_steps=1, logging_nan_inf_filter=False, gradient_checkpointing=False
    )
    kw.update(
        use_liger_kernel=False, dataloader_num_workers=0, save_strategy="no", report_to="none", disable_tqdm=True
    )
    par = make_parallelism_config(world_size=1, gpus_per_node=1)
    ds = Dataset.from_dict({"input_ids": rows})
    trainer = DistributedSFTTrainer(
        model=model,
        args=SFTConfig(**kw),
        train_dataset=ds,
        processing_class=make_offline_tokenizer(),
        parallelism_config=par,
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
    assert "zero_grad" not in trainer.model.__dict__ and "train" not in trainer.model.__dict__


def _make_train_walk_host(model: nn.Module):
    class _Base:
        def training_step(self, m, _inp, _n=None):
            m.train()
            return torch.tensor(0.0)

        def prediction_step(self, m, _inp, *_a, **_kw):
            m.eval()
            return (None, None, None)

        def evaluate(self, *_a, **_kw):
            self.model.eval()
            return {}

    class _Host(DistributedTrainerMixin, _Base):
        def __init__(self, m):
            self.model, self.eval_dataset = m, []
            self._pp_runner = self._trained_model_id = self._clip_all_params_cache = None
            self._memory_margin_checked, self._window_modules, self._window_end_armed = True, [], True
            self.accelerator = SimpleNamespace(sync_gradients=False)

        def _needs_custom_accelerator(self):
            return False

        def _noop(self, *_a):
            pass

        _accumulate_unmasked_output_tokens = _accumulate_attention_flops = _finish_fsdp2_backward = _noop

        def _extract_output_token_count(self, *_a):
            return 0

    return _Host(model)


def test_training_step_skips_redundant_train_walk_and_respects_eval_evaluate_freeze_and_compiled():
    calls = [0]

    class _CountingLinear(nn.Linear):
        def train(self, mode: bool = True):
            calls[0] += 1
            return super().train(mode)

    model = nn.Sequential(_CountingLinear(4, 4), _CountingLinear(4, 4))
    host = _make_train_walk_host(model)
    host.training_step(model, {})
    assert calls[0] == 2 and model.training
    host.training_step(model, {})
    assert calls[0] == 2
    model.eval()
    assert calls[0] == 4
    host.training_step(model, {})
    assert model.training and calls[0] == 6
    host.training_step(model, {})
    assert calls[0] == 6
    host.prediction_step(model, {})
    host.training_step(model, {})
    assert model.training and calls[0] == 10

    # _cached_clip_params reflects live requires_grad flips.
    assert len(host._cached_clip_params(model)) == 4
    model[0].weight.requires_grad_(False)
    assert len(host._cached_clip_params(model)) == 3
    model[0].weight.requires_grad_(True)
    assert len(host._cached_clip_params(model)) == 4

    # Zero-batch evaluate() invalidates _trained_model_id even if root.training were flipped back externally.
    m1 = nn.Sequential(_CountingLinear(4, 4))
    h1 = _make_train_walk_host(m1)
    calls[0] = 0
    h1.training_step(m1, {})
    h1.training_step(m1, {})
    assert calls[0] == 1 and h1._trained_model_id == id(m1)
    h1.evaluate()
    assert h1._trained_model_id is None
    m1.training = True
    assert not m1[0].training
    h1.training_step(m1, {})
    assert m1[0].training and calls[0] == 3

    # OptimizedModule (_orig_mod) always runs model.train().
    inner = nn.Sequential(_CountingLinear(4, 4))
    compiled = nn.Module()
    compiled._orig_mod = inner
    h2 = _make_train_walk_host(compiled)
    before = calls[0]
    h2.training_step(compiled, {})
    assert h2._trained_model_id is None and calls[0] == before + 1
    inner.eval()
    h2.training_step(compiled, {})
    assert inner.training and calls[0] == before + 3


def test_model_is_training_tree_is_shallow_and_detects_eval_across_wrappers(monkeypatch):
    base = _tiny_qwen()
    peft_model = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj"]))

    def _wrap(inner):
        m = nn.Module()
        m.module = inner
        return m

    wrapped = _wrap(peft_model)
    for attr in ("modules", "named_modules"):
        monkeypatch.setattr(nn.Module, attr, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no walk")))

    assert _model_is_training_tree(wrapped) and _model_is_training_tree(peft_model) and _model_is_training_tree(base)
    for target in (wrapped, peft_model, peft_model.base_model, base, base.model):
        target.training = False
        assert not _model_is_training_tree(wrapped)
        target.training = True
        assert _model_is_training_tree(wrapped)

    deep: nn.Module = nn.Linear(4, 4).eval()
    for _ in range(16):
        deep = _wrap(deep)
        deep.training = True
    assert not _model_is_training_tree(deep)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
