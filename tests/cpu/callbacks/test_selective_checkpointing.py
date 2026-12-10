#!/usr/bin/env python
"""Full-attention-prioritized selective gradient checkpointing: token scaling, count solving,
layer-type selection, callback probing, FP8/NVFP4 backward cache reserve, and factory guards."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.callbacks.selective_checkpointing import (
    FP8_COL_CACHE_SAFETY_RESERVE_BYTES,
    SelectiveCheckpointingCallback,
    _predict_selective_peak,
    _resolve_selective_checkpointed_layers,
    _TokenAwareStepMemoryProbe,
)
from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_checkpointed_layer_indices,
    plan_budget_bytes_fixed_slack,
    plan_budget_bytes_for_fraction,
    plan_layers,
    predict_peak_for_count,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from halo.models.packed_lora import FrozenQuantizedPackedBase, resolve_packable_projections
from tests.common.parallelism import make_parallelism_config

_NO_PAR = make_parallelism_config(world_size=1, gpus_per_node=1)
_MUSE_TYPES = tuple("full_attention" if (51 - i) % 4 == 0 else "sliding_attention" for i in range(52))


def _sm(peak=1000, head=900, bwd=1000, rec=110, inp=10, res=1000, non_torch=0) -> StepMemory:
    return StepMemory(peak, head, bwd, rec, inp, res, non_torch)


def _reader(start: int = 10_000, step: int = 500, peak: int | None = None) -> MemoryReader:
    st = [start, start if peak is None else peak]

    def alloc():
        if step:
            st[0] += step
            st[1] = max(st[1], st[0])
        return st[0]

    def reset():
        if step:
            st[1] = st[0]

    return MemoryReader(alloc, lambda: st[1], lambda: st[1], reset, lambda: 0)


def _run_probe(model, step: StepMemory, *, max_tok: int, meas_tok: int, total: int, base: int = 80_000):
    cb = SelectiveCheckpointingCallback(
        max_tokens=max_tok, budget_fraction=1.0, total_device_bytes=total, reader=_reader(base, 0, step.peak)
    )
    cb._steps_begun = 2
    cb._probe = SimpleNamespace(max_measured_tokens=meas_tok, baseline_bytes=base, close=lambda: step)
    cb.on_step_end(None, SimpleNamespace(global_step=2), None, model=model)
    return cb


def _tiny_qwen3(layers: int = 8, hidden: int = 64) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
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


def _pack_layer0_gate_up(model: Qwen3ForCausalLM, hidden: int):
    mlp = plan_layers(model)[0].mlp
    for proj in (mlp.gate_proj, mlp.up_proj):
        proj.weight.requires_grad_(False)
    x = torch.randn(1, 4, hidden, dtype=torch.bfloat16)
    info = resolve_packable_projections(
        mlp, "_halo_packed_gate_up_w", (mlp.gate_proj, mlp.up_proj), x, require_cuda=False, use_fp8=True
    )
    assert info is not None and isinstance(info[0], FrozenQuantizedPackedBase)
    return mlp._halo_packed_gate_up_w.weight


def test_scaling_budget_and_layer_selection():
    step = _sm(60_000, 58_000, 59_000, 600, 50, 66_000)
    for m_tok, max_tok in ((4096, 4096), (4096, 2048), (0, 4096)):
        assert scale_step_memory_for_max_tokens(step, m_tok, max_tok, num_layers=52) == step
    sc = scale_step_memory_for_max_tokens(step, 2048, 4096, num_layers=52)
    assert (sc.layer_recompute_bytes, sc.layer_input_bytes, sc.backward_peak, sc.peak) == (1200, 100, 62_200, 62_200)
    assert sc.reserved_peak == pytest.approx(62_200 * 1.1, abs=1)

    s0 = _sm()
    assert tuple(predict_peak_for_count(s0, 10, c) for c in (10, 7, 0)) == (1000, 1300, 1900)
    assert plan_budget_bytes_for_fraction(_sm(res=1250), 10_000, 0.85) == 6800
    assert plan_budget_bytes_fixed_slack(_sm(res=1250), 10_000, 0.90) == 9150
    assert plan_budget_bytes_fixed_slack(_sm(res=1000), 10_000, 0.90) == 9200
    assert plan_budget_bytes_fixed_slack(_sm(res=1000), 10_000, 1.0) == 10_000
    assert plan_budget_bytes_fixed_slack(_sm(res=1250, non_torch=100), 10_000, 1.0) == 9650
    with pytest.raises(ValueError, match="checkpointed_count"):
        predict_peak_for_count(s0, 10, 11)

    full = {i for i, k in enumerate(_MUSE_TYPES) if k == "full_attention"}
    sliding = {i for i, k in enumerate(_MUSE_TYPES) if k == "sliding_attention"}
    assert len(full) == 13 and len(sliding) == 39 and select_checkpointed_layer_indices(52, 0, _MUSE_TYPES) == set()
    c20 = select_checkpointed_layer_indices(52, 20, _MUSE_TYPES)
    assert c20 == set(sorted(sliding)[:20]) and c20.isdisjoint(full)
    assert select_checkpointed_layer_indices(52, 39, _MUSE_TYPES) == sliding
    assert select_checkpointed_layer_indices(52, 42, _MUSE_TYPES) == sliding | {3, 7, 11}
    assert select_checkpointed_layer_indices(52, 52, _MUSE_TYPES) == set(range(52))
    assert select_checkpointed_layer_indices(8, 3, None) == {0, 1, 2}

    gib = 2**30
    st52 = _sm(int(71.23 * gib), int(66 * gib), int(71.23 * gib), int(5.198 * gib), int(0.203 * gib), int(72.16 * gib))
    assert _predict_selective_peak(st52, 52, set(range(51))) == st52.backward_peak
    chosen, pred = _resolve_selective_checkpointed_layers(st52, 52, int(78.91 * gib), _MUSE_TYPES)
    assert len(chosen) == 50 and {i for i in range(52) if i not in chosen} == {47, 51} and pred <= int(78.91 * gib)
    sl_last = ("full_attention", "sliding_attention", "full_attention", "sliding_attention")
    c_sl = select_checkpointed_layer_indices(4, 3, sl_last)
    assert 3 in c_sl and _predict_selective_peak(_sm(head=800), 4, c_sl) == 1100
    assert _predict_selective_peak(_sm(peak=1500, head=1500), 4, {0, 1, 2}) == 1600


def test_callback_measures_step2_relaxes_and_scales_packed_rows():
    model = _tiny_qwen3(layers=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cb = SelectiveCheckpointingCallback(
        max_tokens=32, budget_fraction=0.85, total_device_bytes=10**9, reader=_reader()
    )
    state = SimpleNamespace(global_step=0)
    ids = torch.randint(0, 256, (1, 16), generator=torch.Generator().manual_seed(0))
    for step in (1, 2, 3):
        cb.on_step_begin(None, state, None, model=model)
        model(input_ids=ids, labels=ids).loss.backward()
        cb.on_pre_optimizer_step(None, state, None)
        opt.step()
        opt.zero_grad(set_to_none=True)
        state.global_step = step
        cb.on_step_end(None, state, None, model=model)
        if step == 1:
            assert cb.checkpointed_indices is None and all(l.gradient_checkpointing for l in plan_layers(model))
        else:
            assert cb.checkpointed_indices == set() and not any(l.gradient_checkpointing for l in plan_layers(model))
            assert all(getattr(l._gradient_checkpointing_func, "_ep_scoped", False) for l in plan_layers(model))

    chosen = select_checkpointed_layer_indices(8, 6, model.config.layer_types)
    assert chosen == {0, 1, 2, 4, 5, 6} and apply_checkpointed_layer_indices(model, chosen) == 6
    assert [l.gradient_checkpointing for l in plan_layers(model)] == [i in chosen for i in range(8)]
    assert all(isinstance(l, GradientCheckpointingLayer) for l in plan_layers(model))

    fake = _sm(100_000, 85_000, 100_000, 10_000, 1_000, 100_000)
    assert _run_probe(model, fake, max_tok=16, meas_tok=16, total=110_000).checkpointed_indices == {0, 1, 2, 4, 5, 6}
    assert len(_run_probe(model, fake, max_tok=4096, meas_tok=2048, total=170_000).checkpointed_indices) > 0
    assert _run_probe(model, fake, max_tok=4096, meas_tok=4096, total=170_000).checkpointed_indices == set()


def test_factory_selective_gc_eligibility_guards(monkeypatch):
    plain, rollout = (
        SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False),
        SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=True),
    )
    base_a = {
        "enable_efficiency_metrics": False,
        "enable_moe_metrics": False,
        "enable_torch_profiler": False,
        "gradient_checkpointing_plan": "off",
        "router_balancing_rate": 1e-3,
        "num_full_model_params": None,
        "report_mfu_diagnostics": False,
    }
    base_c = {
        "logging_steps": 1,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "torch_compile": False,
        "auto_find_batch_size": False,
        "max_length": 4096,
        "per_device_train_batch_size": 2,
    }
    model = _tiny_qwen3(layers=4)
    monkeypatch.delenv("HALO_SELECTIVE_GC", raising=False)

    def sel_cbs(a_ov=None, c_ov=None, p=_NO_PAR, mm=False, tc=plain):
        a, c = SimpleNamespace(**{**base_a, **(a_ov or {})}), SimpleNamespace(**{**base_c, **(c_ov or {})})
        cbs = build_run_callbacks(a, c, model, p, balancing_mode="none", multimodal_rows=mm, trainer_cls=tc)
        return [cb for cb in cbs if isinstance(cb, SelectiveCheckpointingCallback)]

    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        sel = sel_cbs()
        assert len(sel) == 1 and sel[0].max_tokens == 8192
        with env_pinned("HALO_SELECTIVE_GC", "0"):
            assert not sel_cbs()
        for kw in (
            {"a_ov": {"gradient_checkpointing_plan": "auto"}},
            {"c_ov": {"gradient_checkpointing": False}},
            {"c_ov": {"gradient_checkpointing_kwargs": {"every_n_layers": 2}}},
            {"c_ov": {"gradient_checkpointing_kwargs": {"offload": True}}},
            {"p": make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2)},
            {"p": make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2)},
            {"c_ov": {"torch_compile": True}},
            {"c_ov": {"auto_find_batch_size": True}},
            {"mm": True},
            {"tc": rollout},
        ):
            assert not sel_cbs(**kw)
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert not sel_cbs()


def test_fp8_col_cache_and_nvfp4_leftover_headroom(monkeypatch):
    gib = 2**30
    assert 1 * gib == FP8_COL_CACHE_SAFETY_RESERVE_BYTES
    model = _tiny_qwen3(layers=8, hidden=64).bfloat16()
    fw0 = _pack_layer0_gate_up(model, 64)
    fw0_bytes = fw0.w_fp8.numel() * fw0.w_fp8.element_size()
    ids = torch.randint(0, 256, (1, 16), generator=torch.Generator().manual_seed(1))

    cb = SelectiveCheckpointingCallback(
        max_tokens=16, budget_fraction=1.0, total_device_bytes=4 * gib, reader=_reader()
    )
    state = SimpleNamespace(global_step=0)
    for step in (1, 2):
        cb.on_step_begin(None, state, None, model=model)
        model(input_ids=ids, labels=ids).loss.backward()
        cb.on_pre_optimizer_step(None, state, None)
        model.zero_grad(set_to_none=True)
        state.global_step = step
        cb.on_step_end(None, state, None, model=model)
    assert cb.checkpointed_indices == set() and cb.cached_fp8_col_count == 1 and fw0.w_col_cache is not None

    roomy = _sm(50_000, 45_000, 50_000, 10_000, 1_000, 50_000)
    pred0 = _predict_selective_peak(roomy, 8, set())
    for total_b, exp_ckpt, exp_cached in (
        (pred0 + FP8_COL_CACHE_SAFETY_RESERVE_BYTES + fw0_bytes - 1, False, 0),
        (pred0 + FP8_COL_CACHE_SAFETY_RESERVE_BYTES + fw0_bytes, False, 1),
        (92_000, True, 0),
    ):
        fw0.clear_col_major_cache()
        res = _run_probe(model, roomy, max_tok=16, meas_tok=16, total=total_b, base=40_000)
        assert bool(res.checkpointed_indices) is exp_ckpt and res.cached_fp8_col_count == exp_cached
        assert (fw0.w_col_cache is not None) is (exp_cached == 1)

    model_nv = _tiny_qwen3(layers=8, hidden=128).bfloat16()
    fw = _pack_layer0_gate_up(model_nv, 128)
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        assert fw.col_cache_bytes == fl.nvfp4_quantized_nbytes(128, 512)
        s16k = _sm(40 * gib, 36 * gib, 40 * gib, int(2.5 * gib), int(0.1 * gib), 40 * gib)
        for total_g, exp_cached in ((48.5, 1), (47.5, 0)):
            fw.clear_col_major_cache()
            res = _run_probe(model_nv, s16k, max_tok=16, meas_tok=16, total=int(total_g * gib), base=30 * gib)
            assert len(res.checkpointed_indices) == 4 and {3, 7}.isdisjoint(res.checkpointed_indices)
            assert res.cached_fp8_col_count == exp_cached and (fw.w_nvfp4_bwd_cache is not None) is bool(exp_cached)


@pytest.mark.parametrize("retain_input", [True, False], ids=["retains_input", "prunes_input"])
def test_probe_subtracts_input_bytes_when_recompute_does_not_retain_input(retain_input):
    class _Op(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor):
            ctx.save_for_backward(x if retain_input else x.detach().clone())
            return x * 2.0

        @staticmethod
        def backward(ctx, g: torch.Tensor):
            _ = ctx.saved_tensors
            return g * 2.0

    class _Layer(GradientCheckpointingLayer):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return _Op.apply(hidden_states)

    model = _tiny_qwen3(layers=1)
    model.model.layers[0] = _Layer().train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    probe = _TokenAwareStepMemoryProbe(model, _reader(start=10_000, step=1_000))
    model.model.layers[0](x).sum().backward()
    reading = probe.close()
    assert reading is not None
    expected = 1_000 if retain_input else 1_000 - x.untyped_storage().nbytes()
    assert reading.layer_recompute_bytes == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
