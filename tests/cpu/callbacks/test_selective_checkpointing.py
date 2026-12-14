"""Selective checkpoint budgets, layer replay, factory gates and frozen backward cache reservations."""

from functools import partial
from itertools import count
from types import SimpleNamespace as NS

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks import selective_checkpointing as gc
from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.callbacks.selective_checkpointing import SelectiveCheckpointingCallback as Callback
from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.models import gradient_checkpointing_plan as plan
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import StepMemory
from halo.models.gradient_checkpointing_plan import select_checkpointed_layer_indices as select
from halo.models.packed_lora import FrozenQuantizedPackedBase, resolve_packable_projections
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config

GIB = 2**30
TYPES = ("sliding_attention",) * 3 + ("full_attention",)
SLIDING = {0, 1, 2, 4, 5, 6}


def _model(width=64, layers=8, dropout=0.0, first=None):
    torch.manual_seed(0)
    dims = dict(TINY_QWEN3_CONFIG, hidden_size=width, intermediate_size=2 * width, head_dim=width // 4)
    dims.update(num_hidden_layers=layers, vocab_size=256, max_position_embeddings=256, attention_dropout=dropout)
    cfg = Qwen3Config(**dims, use_sliding_window=True, sliding_window=16, attn_implementation="sdpa")
    cfg.layer_types = list((TYPES * 2)[-layers:])
    model = Qwen3ForCausalLM(cfg).train()
    if first is not None:
        model.model.layers[0] = first
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _reader(delta=500):
    read = count(10000, delta).__next__
    return MemoryReader(read, read, read, lambda: None, lambda: 0)


def _probe(model, step, total, base=80000, measured=16, maximum=16):
    cb = Callback(max_tokens=maximum, budget_fraction=1.0, total_device_bytes=total, reader=_reader())
    cb._steps_begun, cb._probe = 2, NS(max_measured_tokens=measured, baseline_bytes=base, close=lambda: step)
    cb.on_step_end(None, NS(global_step=2), None, model=model)
    return cb


def test_peak_budget_and_attention_priority():
    step = StepMemory(60000, 58000, 59000, 600, 50, 66000, 0)
    scale = partial(plan.scale_step_memory_for_max_tokens, step, num_layers=52)
    assert scale(4096, 4096) == scale(4096, 2048) == scale(0, 4096) == step
    assert scale(2048, 4096) == StepMemory(62200, 60600, 62200, 1200, 100, 68420, 0)
    s = StepMemory(1000, 900, 1000, 110, 10, 1000, 0)
    assert [plan.predict_peak_for_count(s, 10, c) for c in (10, 7, 0)] == [1000, 1300, 1900]
    with pytest.raises(ValueError, match="checkpointed_count"):
        plan.predict_peak_for_count(s, 10, 11)
    budgets = [(1250, 0, 0.9, 9150), (1000, 0, 0.9, 9200), (1000, 0, 1, 10000), (1250, 100, 1, 9650)]
    for reserve, external, frac, expected in budgets:
        sample = StepMemory(1000, 900, 1000, 110, 10, reserve, external)
        assert plan.plan_budget_bytes_fixed_slack(sample, 10000, frac) == expected
    assert plan.plan_budget_bytes_for_fraction(StepMemory(1000, 900, 1000, 110, 10, 1250, 0), 10000, 0.85) == 6800
    types, order = TYPES * 13, [i for i in range(52) if i % 4 != 3] + list(range(3, 52, 4))
    assert all(select(52, n, types) == set(order[:n]) for n in (0, 20, 39, 42, 52))
    assert select(8, 3, None) == {0, 1, 2}
    peak = StepMemory(*(int(x * GIB) for x in (71.23, 66, 71.23, 5.198, 0.203, 72.16, 0)))
    assert gc._predict_selective_peak(peak, 52, set(range(51))) == peak.backward_peak
    chosen, pred = gc._resolve_selective_checkpointed_layers(peak, 52, budget := int(78.91 * GIB), types)
    assert chosen == set(range(52)) - {47, 51} and pred <= budget
    odd = select(4, 3, ("full_attention", "sliding_attention") * 2)
    assert 3 in odd and gc._predict_selective_peak(StepMemory(1000, 800, 1000, 110, 10, 1000, 0), 4, odd) == 1100
    assert gc._predict_selective_peak(StepMemory(1500, 1500, 1000, 110, 10, 1000, 0), 4, {0, 1, 2}) == 1600


def _train(model, cb, steps, reference=None):
    state, layers = NS(global_step=0), plan.plan_layers(model)
    ids = torch.randint(0, 256, (1, 16), generator=torch.Generator().manual_seed(int(reference is None)))
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-4) for m in (model, reference)] if reference else []
    assert len(layers) == 8 and all(isinstance(l, GradientCheckpointingLayer) for l in layers)

    def step(m):
        torch.manual_seed(state.global_step)
        m.zero_grad(set_to_none=True)
        loss = m(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach(), torch.get_rng_state(), [p.grad for p in m.parameters()]

    for i, expected in enumerate((set(range(8)), set(), set(), SLIDING)[:steps]):
        if i == 3:
            assert plan.apply_checkpointed_layer_indices(model, SLIDING) == 6
        cb.on_step_begin(None, state, None, model=model)
        actual = step(model)
        cb.on_pre_optimizer_step(None, state, None)
        if reference:
            torch.testing.assert_close(actual, step(reference), rtol=0, atol=0)
            for opt in opts:
                opt.step()
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
        state.global_step += 1
        cb.on_step_end(None, state, None, model=model)
        assert cb.checkpointed_indices == (None if i == 0 else set())
        assert {j for j, l in enumerate(layers) if l.gradient_checkpointing} == expected
        assert all(l._gradient_checkpointing_func._ep_scoped for l in layers)


def test_step_two_relaxes_then_partial_replay_matches_retained_layers():
    model, ref = _model(dropout=0.1), _model(dropout=0.1)
    plan.apply_checkpointed_layer_indices(ref, set())
    _train(model, Callback(max_tokens=32, budget_fraction=0.85, total_device_bytes=10**9, reader=_reader()), 4, ref)
    fake = StepMemory(100000, 85000, 100000, 10000, 1000, 100000, 0)
    assert select(8, 6, model.config.layer_types) == _probe(model, fake, 110000).checkpointed_indices == SLIDING
    assert _probe(model, fake, 170000, measured=2048, maximum=4096).checkpointed_indices
    assert _probe(model, fake, 170000, measured=4096, maximum=4096).checkpointed_indices == set()


def test_factory_guards(monkeypatch):
    model = _model(layers=4)
    args = NS(enable_efficiency_metrics=False, enable_moe_metrics=False, enable_torch_profiler=False)
    monkeypatch.delenv("HALO_SELECTIVE_GC", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def installed(par=None, mm=False, rollout=False, policy="off", **kw):
        args.gradient_checkpointing_plan = policy
        cfg = NS(gradient_checkpointing=True, max_length=4096, per_device_train_batch_size=2)
        vars(cfg).update({"gradient_checkpointing_kwargs": {"use_reentrant": False}, **kw})
        par = par or make_parallelism_config(world_size=1, gpus_per_node=1)
        tc = NS(SYNCS_TO_EXTERNAL_GENERATOR=rollout)
        cbs = build_run_callbacks(args, cfg, model, par, balancing_mode="none", multimodal_rows=mm, trainer_cls=tc)
        return [cb.max_tokens for cb in cbs if isinstance(cb, Callback)]

    assert installed() == [8192]
    with env_pinned("HALO_SELECTIVE_GC", "0"):
        assert not installed()
    assert not installed(policy="auto") and not installed(gradient_checkpointing=False)
    assert not any(installed(gradient_checkpointing_kwargs=k) for k in ({"every_n_layers": 2}, {"offload": True}))
    assert not installed(make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2))
    assert not installed(make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2))
    assert not installed(torch_compile=True) and not installed(auto_find_batch_size=True)
    assert not installed(mm=True) and not installed(rollout=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not installed()


def _pack_first_mlp_fp8(width: int):
    model = _model(width).bfloat16()
    mlp, x = plan.plan_layers(model)[0].mlp, torch.randn(1, 4, width, dtype=torch.bfloat16)
    projs = mlp.gate_proj.requires_grad_(False), mlp.up_proj.requires_grad_(False)
    base, *_ = resolve_packable_projections(mlp, "_halo_packed_gate_up_w", projs, x, require_cuda=False, use_fp8=True)
    assert isinstance(base, FrozenQuantizedPackedBase)
    return model, base.weight


def test_fp8_col_cache_headroom():
    assert gc.FP8_COL_CACHE_SAFETY_RESERVE_BYTES == GIB
    model, fw = _pack_first_mlp_fp8(64)
    cb = Callback(max_tokens=16, budget_fraction=1.0, total_device_bytes=4 * GIB, reader=_reader())
    _train(model, cb, 2)
    assert cb.cached_fp8_col_count == 1 and fw.w_col_cache is not None
    step = StepMemory(50000, 45000, 50000, 10000, 1000, 50000, 0)
    threshold = gc._predict_selective_peak(step, 8, set()) + GIB + fw.w_fp8.nbytes
    for total, ckpt, cached in ((threshold - 1, False, 0), (threshold, False, 1), (92000, True, 0)):
        fw.clear_col_major_cache()
        cb = _probe(model, step, total, 40000)
        assert bool(cb.checkpointed_indices) == ckpt and cb.cached_fp8_col_count == cached
        assert (fw.w_col_cache is not None) == bool(cached)


def test_nvfp4_bwd_cache_headroom(monkeypatch):
    model, fw = _pack_first_mlp_fp8(128)
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda d: True)
    monkeypatch.setenv("HALO_FROZEN_FP8_BWD_NVFP4", "1")
    assert fw.col_cache_bytes == fl.nvfp4_quantized_nbytes(128, 512)
    step = StepMemory(*(int(n * GIB) for n in (40, 36, 40, 2.5, 0.1, 40, 0)))
    for total, cached in ((int(48.5 * GIB), 1), (int(47.5 * GIB), 0)):
        fw.clear_col_major_cache()
        cb = _probe(model, step, total, 30 * GIB)
        assert len(cb.checkpointed_indices) == 4 and cb.checkpointed_indices.isdisjoint({3, 7})
        assert cb.cached_fp8_col_count == cached and (fw.w_nvfp4_bwd_cache is not None) == bool(cached)


def test_nvfp4_cache_prioritizes_head_then_smallest_projections(monkeypatch):
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda d: True)
    monkeypatch.setenv("HALO_FROZEN_FP8_BWD_NVFP4", "1")
    rows = {"gate_up": 256, "o_proj.2": 128, "o_proj.1": 128, "o_proj.0": 128, "model._halo_packed_lm_head": 512}
    weights = {k: fl.FrozenFP8Weight.from_tensor(torch.ones(n, 128, dtype=torch.bfloat16)) for k, n in rows.items()}
    monkeypatch.setattr(gc, "iter_frozen_fp8_weights", lambda model: weights.items())
    step = StepMemory(1000, 900, 1000, 110, 10, 1000, 0)
    expected = {"model._halo_packed_lm_head", "o_proj.0", "o_proj.1"}
    room = sum(weights[k].col_cache_bytes for k in expected)
    _probe(_model(), step, gc._predict_selective_peak(step, 8, set()) + GIB + room)
    assert {k for k, w in weights.items() if w.w_nvfp4_bwd_cache is not None} == expected


@pytest.mark.parametrize("retained", [True, False])
def test_probe_discounts_only_unretained_input(retained):
    class Layer(GradientCheckpointingLayer):
        def forward(self, hidden_states):
            return (hidden_states if retained else hidden_states.clone()).square()

    model = _model(layers=1, first=Layer())
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    probe = gc._TokenAwareStepMemoryProbe(model, _reader(1000))
    try:
        model.model.layers[0](x).sum().backward()
    finally:
        reading = probe.close()
    assert reading.layer_recompute_bytes == (1000 if retained else 1000 - x.untyped_storage().nbytes())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
