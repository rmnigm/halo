#!/usr/bin/env python
"""Full-attention-prioritized selective gradient checkpointing: token scaling, fine-grained count solving,
layer-type selection, callback step-2 probing, and factory eligibility guards."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.callbacks.selective_checkpointing import SelectiveCheckpointingCallback
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_checkpointed_layer_indices,
    plan_budget_bytes_for_fraction,
    plan_layers,
    predict_peak_for_count,
    resolve_checkpointed_layer_count,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from tests.common.parallelism import make_parallelism_config

_NO_PARALLELISM = make_parallelism_config(world_size=1, gpus_per_node=1)
_MUSE_LAYER_TYPES = tuple(
    "full_attention" if (52 - 1 - i) % 4 == 0 else "sliding_attention" for i in range(52)
)


def _step_memory(**overrides) -> StepMemory:
    base = {
        "peak": 1000,
        "head_phase_peak": 900,
        "backward_peak": 1000,
        "layer_recompute_bytes": 110,
        "layer_input_bytes": 10,
        "reserved_peak": 1000,
        "non_torch_bytes": 0,
    }
    return StepMemory(**{**base, **overrides})


def _tiny_qwen3(layers: int = 8) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        use_sliding_window=True,
        sliding_window=16,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    cfg.layer_types = ["full_attention" if (layers - 1 - i) % 4 == 0 else "sliding_attention" for i in range(layers)]
    model = Qwen3ForCausalLM(cfg).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def test_scale_step_memory_scales_activations_not_static_weights():
    step = _step_memory(
        peak=60_000,
        head_phase_peak=58_000,
        backward_peak=59_000,
        layer_recompute_bytes=600,
        layer_input_bytes=50,
        reserved_peak=66_000,
    )
    assert scale_step_memory_for_max_tokens(step, 4096, 4096, num_layers=52) == step
    assert scale_step_memory_for_max_tokens(step, 4096, 2048, num_layers=52) == step
    assert scale_step_memory_for_max_tokens(step, 0, 4096, num_layers=52) == step

    scaled = scale_step_memory_for_max_tokens(step, 2048, 4096, num_layers=52)
    assert scaled.layer_recompute_bytes == 1200
    assert scaled.layer_input_bytes == 100
    # 52 checkpoint inputs grew by 52*50=2600 plus one recompute delta 600 -> 59000 + 3200 = 62200 (not 120000).
    assert scaled.backward_peak == 62_200
    assert scaled.peak == 62_200
    # Reserved-to-allocated ratio (1.1x) is preserved.
    assert scaled.reserved_peak == pytest.approx(62_200 * 1.1, abs=1)


def test_resolve_checkpointed_layer_count_is_finer_than_every_n():
    step = _step_memory()
    # 10 layers, each uncheckpointed layer adds 100 bytes; k=0 saves 110 in backward.
    assert predict_peak_for_count(step, 10, 10) == 1000
    assert predict_peak_for_count(step, 10, 7) == 1300
    assert predict_peak_for_count(step, 10, 0) == 1900

    assert resolve_checkpointed_layer_count(step, 10, 5000) == (0, 1900)
    assert resolve_checkpointed_layer_count(step, 10, 1300) == (7, 1300)
    assert resolve_checkpointed_layer_count(step, 10, 1350) == (7, 1300)
    assert resolve_checkpointed_layer_count(step, 10, 500) == (10, 1000)
    assert plan_budget_bytes_for_fraction(_step_memory(reserved_peak=1250), 10_000, 0.85) == 6800

    with pytest.raises(ValueError, match="checkpointed_count"):
        predict_peak_for_count(step, 10, 11)


def test_select_checkpointed_layer_indices_protects_full_attention_layers():
    full_indices = {i for i, kind in enumerate(_MUSE_LAYER_TYPES) if kind == "full_attention"}
    sliding_indices = {i for i, kind in enumerate(_MUSE_LAYER_TYPES) if kind == "sliding_attention"}
    assert len(full_indices) == 13 and len(sliding_indices) == 39

    assert select_checkpointed_layer_indices(52, 0, _MUSE_LAYER_TYPES) == set()
    # Up to 39 checkpointed layers: only sliding_attention layers are touched, earliest-first.
    chosen_20 = select_checkpointed_layer_indices(52, 20, _MUSE_LAYER_TYPES)
    assert len(chosen_20) == 20 and chosen_20.isdisjoint(full_indices)
    assert chosen_20 == set(sorted(sliding_indices)[:20])

    chosen_39 = select_checkpointed_layer_indices(52, 39, _MUSE_LAYER_TYPES)
    assert chosen_39 == sliding_indices and chosen_39.isdisjoint(full_indices)

    # Past 39: all sliding layers plus the earliest full_attention layers (3, 7, 11).
    chosen_42 = select_checkpointed_layer_indices(52, 42, _MUSE_LAYER_TYPES)
    assert chosen_42 == sliding_indices | {3, 7, 11}
    assert select_checkpointed_layer_indices(52, 52, _MUSE_LAYER_TYPES) == set(range(52))

    # Without layer_types: earliest-first.
    assert select_checkpointed_layer_indices(8, 3, None) == {0, 1, 2}


def test_selective_checkpointing_callback_measures_step_two_and_keeps_full_attention_uncheckpointed():
    model = _tiny_qwen3(layers=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Synthetic deterministic allocator readings so each layer recomputes 1000 bytes (input ~8192 -> clamp check).
    alloc = [10_000]
    peak = [10_000]

    def bump_alloc():
        alloc[0] += 500
        peak[0] = max(peak[0], alloc[0])
        return alloc[0]

    reader = MemoryReader(
        allocated=bump_alloc,
        peak=lambda: peak[0],
        reserved_peak=lambda: peak[0],
        reset_peak=lambda: peak.__setitem__(0, alloc[0]),
        non_torch=lambda: 0,
    )
    # Budget roomy enough for 0 checkpointed layers -> all 8 layers uncheckpointed (including full_attention 3 and 7).
    cb = SelectiveCheckpointingCallback(
        max_tokens=32,
        packed_rows=False,
        budget_fraction=0.85,
        total_device_bytes=10**9,
        reader=reader,
    )
    state = SimpleNamespace(global_step=0)
    ids = torch.randint(0, 256, (1, 16), generator=torch.Generator().manual_seed(0))

    for step in (1, 2, 3):
        cb.on_step_begin(None, state, None, model=model)
        model(input_ids=ids, labels=ids).loss.backward()
        cb.on_pre_optimizer_step(None, state, None)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        state.global_step = step
        cb.on_step_end(None, state, None, model=model)
        if step == 1:
            assert cb.checkpointed_indices is None
            assert all(layer.gradient_checkpointing for layer in plan_layers(model))
        else:
            assert cb.checkpointed_indices == set()
            assert not any(layer.gradient_checkpointing for layer in plan_layers(model))
            assert all(
                getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in plan_layers(model)
            )

    # apply_checkpointed_layer_indices keeps full_attention indices {3, 7} uncheckpointed when 6 layers checkpointed.
    chosen = select_checkpointed_layer_indices(8, 6, model.config.layer_types)
    assert chosen == {0, 1, 2, 4, 5, 6}
    assert apply_checkpointed_layer_indices(model, chosen) == 6
    assert [layer.gradient_checkpointing for layer in plan_layers(model)] == [i in chosen for i in range(8)]
    assert all(isinstance(layer, GradientCheckpointingLayer) for layer in plan_layers(model))


class _PlainTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = False


class _RolloutTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = True


def _args(**overrides) -> SimpleNamespace:
    base = {
        "enable_efficiency_metrics": False,
        "enable_moe_metrics": False,
        "enable_torch_profiler": False,
        "gradient_checkpointing_plan": "off",
        "router_balancing_rate": 1e-3,
        "num_full_model_params": None,
        "report_mfu_diagnostics": False,
    }
    return SimpleNamespace(**{**base, **overrides})


def _training_config(**overrides) -> SimpleNamespace:
    base = {
        "logging_steps": 1,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "torch_compile": False,
        "auto_find_batch_size": False,
        "max_length": 4096,
        "per_device_train_batch_size": 2,
    }
    return SimpleNamespace(**{**base, **overrides})


def test_factory_selective_gc_eligibility_guards(monkeypatch):
    model = _tiny_qwen3(layers=4)
    monkeypatch.delenv("HALO_SELECTIVE_GC", raising=False)

    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        cbs = build_run_callbacks(
            _args(),
            _training_config(),
            model,
            _NO_PARALLELISM,
            balancing_mode="none",
            trainer_cls=_PlainTrainer,
        )
        sel = [cb for cb in cbs if isinstance(cb, SelectiveCheckpointingCallback)]
        assert len(sel) == 1 and sel[0].max_tokens == 8192

        # Each guard alone suppresses SelectiveCheckpointingCallback.
        monkeypatch.setenv("HALO_SELECTIVE_GC", "0")
        assert not any(
            isinstance(cb, SelectiveCheckpointingCallback)
            for cb in build_run_callbacks(
                _args(), _training_config(), model, _NO_PARALLELISM, balancing_mode="none", trainer_cls=_PlainTrainer
            )
        )
        monkeypatch.delenv("HALO_SELECTIVE_GC")

        refusal_cases = [
            (_args(gradient_checkpointing_plan="auto"), _training_config(), _NO_PARALLELISM, False, _PlainTrainer),
            (_args(), _training_config(gradient_checkpointing=False), _NO_PARALLELISM, False, _PlainTrainer),
            (
                _args(),
                _training_config(gradient_checkpointing_kwargs={"every_n_layers": 2}),
                _NO_PARALLELISM,
                False,
                _PlainTrainer,
            ),
            (
                _args(),
                _training_config(gradient_checkpointing_kwargs={"offload": True}),
                _NO_PARALLELISM,
                False,
                _PlainTrainer,
            ),
            (
                _args(),
                _training_config(),
                make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2),
                False,
                _PlainTrainer,
            ),
            (
                _args(),
                _training_config(),
                make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2),
                False,
                _PlainTrainer,
            ),
            (_args(), _training_config(torch_compile=True), _NO_PARALLELISM, False, _PlainTrainer),
            (_args(), _training_config(auto_find_batch_size=True), _NO_PARALLELISM, False, _PlainTrainer),
            (_args(), _training_config(), _NO_PARALLELISM, True, _PlainTrainer),
            (_args(), _training_config(), _NO_PARALLELISM, False, _RolloutTrainer),
        ]
        for args, cfg, par, multimodal, trainer_cls in refusal_cases:
            cbs = build_run_callbacks(
                args, cfg, model, par, balancing_mode="none", multimodal_rows=multimodal, trainer_cls=trainer_cls
            )
            assert not any(isinstance(cb, SelectiveCheckpointingCallback) for cb in cbs)

    # Without CUDA available, callback is skipped.
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        cbs = build_run_callbacks(
            _args(), _training_config(), model, _NO_PARALLELISM, balancing_mode="none", trainer_cls=_PlainTrainer
        )
        assert not any(isinstance(cb, SelectiveCheckpointingCallback) for cb in cbs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
