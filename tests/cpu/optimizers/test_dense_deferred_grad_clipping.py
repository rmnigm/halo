#!/usr/bin/env python
"""1-GPU dense deferred grad-scale clipping: wiring, exact norm/scale/step parity with Accelerate, fallback for
non-deferring optimizers, and non-finite step skipping."""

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
from halo.trainers.parallelism.grad_clipping import (
    clip_coefficient,
    local_grad_norm_sq,
    scale_shards_to_max_norm_,
)
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

MAX_NORM = 0.5


class _DenseHost(DistributedTrainerMixin):
    """Minimal single-GPU dense trainer host exercising the real mode ladder and global norm path."""

    _accelerate_manages_wrap = False

    def __init__(self, model: nn.Module, optimizer, *, scaler=None):
        self.model = model
        self.optimizer = optimizer
        self.parallelism_config = make_parallelism_config(world_size=1, gpus_per_node=1)
        self.args = SimpleNamespace(bf16=True, fp16=False)
        self._ep_config = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._param_id_caches = {}
        self.unscale_calls = 0

        def _unscale():
            self.unscale_calls += 1

        self.accelerator = SimpleNamespace(
            clip_grad_norm_=None,
            scaler=scaler,
            unscale_gradients=_unscale,
        )
        ModeSetupMixin._wrap_for_parallel_mode(self)

    def _top_level_model(self):
        return self.model


def _make_model(dtype: torch.dtype, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 12, bias=True), nn.Linear(12, 4, bias=False)).to(dtype=dtype)
    return model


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


def test_single_gpu_dense_mode_wires_deferred_clip_on_accelerator():
    model = _make_model(torch.bfloat16)
    opt = AdamWBF16(model.named_parameters(), lr=1e-2)
    host = _DenseHost(model, opt)

    assert host.accelerator.clip_grad_norm_ is not None
    assert "clip_grad_norm_" in getattr(host.accelerator.clip_grad_norm_, "__qualname__", "")


@pytest.mark.parametrize("grad_scale", [3.0, 0.05], ids=["clipped", "unclipped"])
def test_dense_deferred_clip_matches_accelerate_bit_for_bit_on_fp32(grad_scale):
    """On fp32 parameters, dense deferred clip + AdamWBF16 matches Accelerate's clip_grad_norm_ + AdamWBF16 bit for
    bit across multiple steps (both clipped and unclipped regimes)."""
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(cpu=True)
    try:
        m_halo = _make_model(torch.float32, seed=11)
        m_acc = _make_model(torch.float32, seed=11)
        opt_halo = AdamWBF16(m_halo.named_parameters(), lr=1e-2)
        opt_acc = AdamWBF16(m_acc.named_parameters(), lr=1e-2)
        host = _DenseHost(m_halo, opt_halo)

        for step in range(3):
            _assign_grads(m_halo, grad_scale, seed=100 + step, dtype=torch.float32)
            _assign_grads(m_acc, grad_scale, seed=100 + step, dtype=torch.float32)
            grads_before = [p.grad.clone() for p in m_halo.parameters()]

            norm_halo = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
            norm_acc = accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)

            torch.testing.assert_close(norm_halo, norm_acc, rtol=1e-6, atol=0)
            expected_scale = clip_coefficient(MAX_NORM, norm_acc).reshape(())
            torch.testing.assert_close(opt_halo._grad_scale, expected_scale, rtol=1e-6, atol=0)
            for p, before in zip(m_halo.parameters(), grads_before, strict=True):
                assert torch.equal(p.grad, before), "deferred clip must not mutate gradients in place"

            opt_halo.step()
            opt_acc.step()
            assert opt_halo._grad_scale is None
            _assert_optimizers_equal(opt_halo, opt_acc)
    finally:
        AcceleratorState._reset_state(True)


def test_dense_deferred_clip_bf16_parity_unclipped_with_accelerate_and_clipped_with_fp32_norm():
    """For bf16: unclipped steps match Accelerate bit-for-bit; clipped steps match explicit fp32-norm clip-then-step
    bit-for-bit (preserving bf16 grad*scale rounding) and match Accelerate within bf16 norm truncation."""
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(cpu=True)
    try:
        # 1. Unclipped bf16 step matches Accelerate bit-for-bit.
        m_halo = _make_model(torch.bfloat16, seed=7)
        m_acc = _make_model(torch.bfloat16, seed=7)
        opt_halo = AdamWBF16(m_halo.named_parameters(), lr=1e-2)
        opt_acc = AdamWBF16(m_acc.named_parameters(), lr=1e-2)
        host = _DenseHost(m_halo, opt_halo)

        _assign_grads(m_halo, 0.02, seed=42, dtype=torch.bfloat16)
        _assign_grads(m_acc, 0.02, seed=42, dtype=torch.bfloat16)
        norm_halo = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
        norm_acc = accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
        assert float(norm_halo) <= MAX_NORM
        assert torch.equal(opt_halo._grad_scale, torch.tensor(1.0))
        torch.testing.assert_close(norm_halo, norm_acc.float(), rtol=1e-2, atol=0)
        opt_halo.step()
        opt_acc.step()
        _assert_optimizers_equal(opt_halo, opt_acc)

        # 2. Clipped bf16 step: bit-for-bit identical to fp32-norm in-place clip + AdamWBF16.step().
        m_ref = _make_model(torch.bfloat16, seed=7)
        opt_ref = AdamWBF16(m_ref.named_parameters(), lr=1e-2)
        for p_halo, p_ref in zip(m_halo.parameters(), m_ref.parameters(), strict=True):
            p_ref.data.copy_(p_halo.data)
            for key in ("exp_avg", "exp_avg_sq", "step"):
                opt_ref.state[p_ref][key] = (
                    opt_halo.state[p_halo][key].clone()
                    if isinstance(opt_halo.state[p_halo][key], torch.Tensor)
                    else opt_halo.state[p_halo][key]
                )

        _assign_grads(m_halo, 4.0, seed=99, dtype=torch.bfloat16)
        _assign_grads(m_ref, 4.0, seed=99, dtype=torch.bfloat16)
        _assign_grads(m_acc, 4.0, seed=99, dtype=torch.bfloat16)

        norm_halo = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
        ref_grads = [p.grad for p in m_ref.parameters()]
        norm_ref = local_grad_norm_sq(ref_grads, device=torch.device("cpu")).sqrt()
        assert torch.equal(norm_halo, norm_ref)
        assert torch.equal(opt_halo._grad_scale, clip_coefficient(MAX_NORM, norm_ref).reshape(()))
        assert opt_halo._grad_scale.bfloat16().float() != opt_halo._grad_scale

        scale_shards_to_max_norm_(ref_grads, MAX_NORM, norm_ref)
        opt_halo.step()
        opt_ref.step()
        _assert_optimizers_equal(opt_halo, opt_ref)

        # Accelerate (which omits dtype=float32 in _foreach_norm) agrees closely as well.
        norm_acc = accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
        torch.testing.assert_close(norm_halo, norm_acc.float(), rtol=1e-2, atol=0)
    finally:
        AcceleratorState._reset_state(True)


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_dense_clip_falls_back_to_inplace_for_non_deferring_optimizers(optimizer_cls):
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(cpu=True)
    try:
        m_halo = _make_model(torch.float32, seed=5)
        m_acc = _make_model(torch.float32, seed=5)
        opt_halo = optimizer_cls(m_halo.parameters(), lr=1e-2)
        opt_acc = optimizer_cls(m_acc.parameters(), lr=1e-2)
        host = _DenseHost(m_halo, opt_halo)

        _assign_grads(m_halo, 3.0, seed=55, dtype=torch.float32)
        _assign_grads(m_acc, 3.0, seed=55, dtype=torch.float32)

        norm_halo = host.accelerator.clip_grad_norm_(m_halo.parameters(), MAX_NORM)
        norm_acc = accelerator.clip_grad_norm_(m_acc.parameters(), MAX_NORM)
        torch.testing.assert_close(norm_halo, norm_acc, rtol=1e-6, atol=0)
        for p_h, p_a in zip(m_halo.parameters(), m_acc.parameters(), strict=True):
            assert torch.equal(p_h.grad, p_a.grad)

        opt_halo.step()
        opt_acc.step()
        _assert_optimizers_equal(opt_halo, opt_acc)
    finally:
        AcceleratorState._reset_state(True)


def test_dense_clip_respects_disabled_threshold_non_l2_and_fp16_scaler():
    model = _make_model(torch.float32)
    opt = AdamWBF16(model.named_parameters(), lr=1e-2)
    host = _DenseHost(model, opt, scaler=object())
    _assign_grads(model, 3.0, seed=13, dtype=torch.float32)
    grads_before = [p.grad.clone() for p in model.parameters()]

    for disabled in (0.0, -1.0, float("inf")):
        norm = host.accelerator.clip_grad_norm_(model.parameters(), disabled)
        assert float(norm) > 0.0
        assert opt._grad_scale is None
        for p, before in zip(model.parameters(), grads_before, strict=True):
            assert torch.equal(p.grad, before)
    assert host.unscale_calls == 3

    with pytest.raises(ValueError, match="norm_type=2 only"):
        host.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM, norm_type=1)


def test_sft_trainer_1gpu_dense_defers_clip_and_skips_nonfinite_steps(tmp_path):
    """End-to-end DistributedSFTTrainer CPU run (world=1, max_grad_norm=0.25, bf16_optimizer=True):
    verifies dense deferred clipping is installed, defers scale to AdamWBF16 without mutating grads,
    and skips a poisoned non-finite step cleanly without leaking _grad_scale."""
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = Qwen3ForCausalLM(
        Qwen3Config(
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
    )
    rows = [[3 + (i + j) % (vocab - 3) for j in range(16)] for i in range(16)]
    args = SFTConfig(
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
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        bf16_optimizer=True,
    )

    assert getattr(trainer.accelerator.clip_grad_norm_, "__func__", None) is not Accelerator.clip_grad_norm_
    assert getattr(trainer.accelerator.clip_grad_norm_, "__qualname__", "").startswith("GradientClippingMixin")

    # Inject NaN on step 3 via final norm forward hook; verify step 1-2 clip via defer_grad_scale and step 3 skips.
    armed = {"poison": False}
    weights_before_poison = []
    seen_deferred = []

    model.model.norm.register_forward_hook(lambda _m, _inp, out: out * float("nan") if armed["poison"] else None)
    orig_create = trainer.create_optimizer

    def wrapped_create_optimizer(m=None):
        opt = orig_create(m)
        inner = getattr(opt, "optimizer", opt)
        orig_defer = inner.defer_grad_scale

        def spy_defer(scale):
            seen_deferred.append(float(scale))
            return orig_defer(scale)

        inner.defer_grad_scale = spy_defer
        return opt

    trainer.create_optimizer = wrapped_create_optimizer

    orig_training_step = trainer.training_step

    def spy_training_step(m, inputs, num_items_in_batch=None):
        step = trainer.state.global_step + 1
        armed["poison"] = step == 3
        if step == 3:
            weights_before_poison.extend(p.detach().clone() for p in m.parameters())
        return orig_training_step(m, inputs, num_items_in_batch)

    trainer.training_step = spy_training_step
    trainer.train()

    inner_opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    assert isinstance(inner_opt, AdamWBF16)
    assert len(seen_deferred) == 4
    # Steps 1, 2, 4 clipped (< 1.0); step 3 saw NaN norm so clip_coefficient returned 1.0 and guard skipped it.
    assert any(s < 1.0 for s in seen_deferred), (
        f"expected active clipping below max_grad_norm=0.25, got {seen_deferred}"
    )
    assert inner_opt._grad_scale is None
    assert trainer._nonfinite_steps_skipped == 1
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
    assert [int(inner_opt.state[p]["step"]) for p in trainer.model.parameters() if p in inner_opt.state][0] == 3
    assert weights_before_poison, "step 3 poison ran"
    # After train() returns, model has no leftover fast zero_grad or train overrides.
    assert "zero_grad" not in trainer.model.__dict__
    assert "train" not in trainer.model.__dict__


def test_training_step_skips_redundant_train_walk_and_respects_eval_and_freeze():
    """Verify Wave 4 outer-loop CPU guards:
    1. ``training_step`` skips redundant ``model.train()`` walks once in training mode, and runs a full walk after
       ``model.eval()`` or ``prediction_step()``.
    2. ``_cached_clip_params`` respects live ``requires_grad`` flips without stale caching."""

    class _Base:
        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            return torch.tensor(0.0)

        def prediction_step(self, model, inputs, prediction_loss_only=True, ignore_keys=None):
            model.eval()
            return (None, None, None)

    class _Host(DistributedTrainerMixin, _Base):
        def __init__(self, model):
            self.model = model
            self._pp_runner = None
            self._trained_model_id = None
            self._clip_all_params_cache = None
            self._memory_margin_checked = True
            self._window_modules = []
            self._window_end_armed = True
            self.accelerator = SimpleNamespace(sync_gradients=False)

        def _accumulate_unmasked_output_tokens(self, *_a):
            pass

        def _extract_output_token_count(self, *_a):
            return 0

        def _accumulate_attention_flops(self, *_a):
            pass

        def _finish_fsdp2_backward(self, *_a):
            pass

    child_train_calls = 0

    class _CountingLinear(nn.Linear):
        def train(self, mode: bool = True):
            nonlocal child_train_calls
            child_train_calls += 1
            return super().train(mode)

    model = nn.Sequential(_CountingLinear(4, 4), _CountingLinear(4, 4))
    host = _Host(model)

    # First step walks children; second step skips the redundant walk.
    host.training_step(model, {})
    assert child_train_calls == 2 and model.training
    host.training_step(model, {})
    assert child_train_calls == 2

    # Direct model.eval() triggers a full train() walk on the next training_step.
    model.eval()
    assert not model.training and child_train_calls == 4
    host.training_step(model, {})
    assert model.training and child_train_calls == 6
    host.training_step(model, {})
    assert child_train_calls == 6

    # prediction_step() resets the cache too.
    host.prediction_step(model, {})
    assert child_train_calls == 8
    host.training_step(model, {})
    assert model.training and child_train_calls == 10

    # _cached_clip_params reflects live requires_grad flips.
    assert len(host._cached_clip_params(model)) == 4
    model[0].weight.requires_grad_(False)
    assert len(host._cached_clip_params(model)) == 3
    model[0].weight.requires_grad_(True)
    assert len(host._cached_clip_params(model)) == 4


def test_evaluate_with_zero_batches_and_optimized_module_rerun_model_train():
    """Verify P0 #2:
    1. ``EvaluationMixin.evaluate()`` invalidates ``_trained_model_id`` even when 0 eval batches run (so
       ``prediction_step`` is never called, e.g., empty eval split or ``on_evaluate`` callback).
    2. An ``OptimizedModule`` (having ``_orig_mod``) never skips ``model.train()``."""

    class _Base:
        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            return torch.tensor(0.0)

        def evaluate(self, *args, **kwargs):
            # Simulate HF's evaluation_loop putting model.eval() with 0 batches (no prediction_step).
            self.model.eval()
            return {}

    class _Host(DistributedTrainerMixin, _Base):
        def __init__(self, model):
            self.model = model
            self.eval_dataset = []
            self._pp_runner = None
            self._trained_model_id = None
            self._clip_all_params_cache = None
            self._memory_margin_checked = True
            self._window_modules = []
            self._window_end_armed = True
            self.accelerator = SimpleNamespace(sync_gradients=False)

        def _needs_custom_accelerator(self):
            return False

        def _accumulate_unmasked_output_tokens(self, *_a):
            pass

        def _extract_output_token_count(self, *_a):
            return 0

        def _accumulate_attention_flops(self, *_a):
            pass

        def _finish_fsdp2_backward(self, *_a):
            pass

    child_train_calls = 0

    class _CountingLinear(nn.Linear):
        def train(self, mode: bool = True):
            nonlocal child_train_calls
            child_train_calls += 1
            return super().train(mode)

    # 1. Zero-batch evaluate() invalidates _trained_model_id even if root.training were flipped back externally.
    model = nn.Sequential(_CountingLinear(4, 4))
    host = _Host(model)
    host.training_step(model, {})
    assert child_train_calls == 1 and host._trained_model_id == id(model)
    host.training_step(model, {})
    assert child_train_calls == 1

    host.evaluate()
    assert host._trained_model_id is None
    # Simulate a submodule stuck in eval while root.training was flipped back to True.
    model.training = True
    assert not model[0].training
    host.training_step(model, {})
    assert model[0].training and child_train_calls == 3

    # 2. OptimizedModule (_orig_mod wrapper) always runs model.train() on every training_step.
    class _FakeOptimizedModule(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self._orig_mod = inner

    inner = nn.Sequential(_CountingLinear(4, 4))
    compiled = _FakeOptimizedModule(inner)
    host2 = _Host(compiled)
    before = child_train_calls
    host2.training_step(compiled, {})
    assert host2._trained_model_id is None
    assert child_train_calls == before + 1
    inner.eval()
    assert compiled.training and not inner.training
    host2.training_step(compiled, {})
    assert inner.training and child_train_calls == before + 3


def test_model_is_training_tree_is_shallow_and_detects_eval_across_wrappers(monkeypatch):
    """``_model_is_training_tree`` never walks submodules via ``modules()``/``named_modules()``, yet catches
    ``.eval()`` on outer wrappers, inner ``PreTrainedModel``, backbone, and ``PeftModel``."""
    base = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
        )
    )
    peft_model = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj"]))

    class _OuterWrapper(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.module = inner

    wrapped = _OuterWrapper(peft_model)

    def _forbid_walk(self, *args, **kwargs):
        raise AssertionError("submodule tree walk must not be invoked by _model_is_training_tree")

    monkeypatch.setattr(nn.Module, "modules", _forbid_walk)
    monkeypatch.setattr(nn.Module, "named_modules", _forbid_walk)

    assert _model_is_training_tree(wrapped) is True
    assert _model_is_training_tree(peft_model) is True
    assert _model_is_training_tree(base) is True

    # Eval on any wrapper level (outer, PeftModel, LoraModel, PreTrainedModel, backbone) returns False.
    for target in (wrapped, peft_model, peft_model.base_model, base, base.model):
        target.training = False
        assert _model_is_training_tree(wrapped) is False
        target.training = True
        assert _model_is_training_tree(wrapped) is True

    # Wrapper depth exceeding _MAX_WRAPPER_WALK (16 nested .module wrappers over .eval()) fails closed (False).
    deep: nn.Module = nn.Linear(4, 4).eval()
    for _ in range(16):
        deep = _OuterWrapper(deep)
        deep.training = True
    assert _model_is_training_tree(deep) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
