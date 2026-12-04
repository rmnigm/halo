#!/usr/bin/env python
"""Full-attention-prioritized selective gradient checkpointing: token scaling, fine-grained count solving,
layer-type selection, callback step-2 probing, FP8 col-cache safety reserve, and factory eligibility guards."""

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
    NVFP4_BWD_TRADE_MIN_LAYER_BYTES,
    SelectiveCheckpointingCallback,
    _predict_selective_peak,
    _resolve_selective_checkpointed_layers,
)
from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_checkpointed_layer_indices,
    plan_budget_bytes_for_fraction,
    plan_layers,
    predict_peak_for_count,
    scale_step_memory_for_max_tokens,
    select_checkpointed_layer_indices,
)
from halo.models.packed_lora import FrozenQuantizedPackedBase, resolve_packable_projections
from tests.common.parallelism import make_parallelism_config

_NO_PAR = make_parallelism_config(world_size=1, gpus_per_node=1)
_MUSE_TYPES = tuple("full_attention" if (52 - 1 - i) % 4 == 0 else "sliding_attention" for i in range(52))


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

    return MemoryReader(
        allocated=alloc, peak=lambda: st[1], reserved_peak=lambda: st[1], reset_peak=reset, non_torch=lambda: 0
    )


def _cb(max_tok: int, frac: float, total: int, reader: MemoryReader) -> SelectiveCheckpointingCallback:
    return SelectiveCheckpointingCallback(
        max_tokens=max_tok, budget_fraction=frac, total_device_bytes=total, reader=reader
    )


def _run_probe(model, step: StepMemory, *, max_tok: int, meas_tok: int, total: int, base: int = 80_000):
    cb = _cb(max_tok, 1.0, total, _reader(base, 0, step.peak))
    cb._steps_begun = 2
    cb._probe = SimpleNamespace(max_measured_tokens=meas_tok, baseline_bytes=base, close=lambda: step)
    cb.on_step_end(None, SimpleNamespace(global_step=2), None, model=model)
    return cb


def _tiny_qwen3(layers: int = 8) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    kw = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
    }
    kw.update(
        num_key_value_heads=2, head_dim=16, max_position_embeddings=256, use_sliding_window=True, sliding_window=16
    )
    cfg = Qwen3Config(**kw, tie_word_embeddings=False, attn_implementation="sdpa")
    cfg.layer_types = ["full_attention" if (layers - 1 - i) % 4 == 0 else "sliding_attention" for i in range(layers)]
    model = Qwen3ForCausalLM(cfg).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def test_scale_step_memory_scales_activations_not_static_weights():
    step = _sm(60_000, 58_000, 59_000, 600, 50, 66_000)
    for m_tok, max_tok in ((4096, 4096), (4096, 2048), (0, 4096)):
        assert scale_step_memory_for_max_tokens(step, m_tok, max_tok, num_layers=52) == step
    sc = scale_step_memory_for_max_tokens(step, 2048, 4096, num_layers=52)
    assert (sc.layer_recompute_bytes, sc.layer_input_bytes, sc.backward_peak, sc.peak) == (1200, 100, 62_200, 62_200)
    assert sc.reserved_peak == pytest.approx(62_200 * 1.1, abs=1)


def test_predict_peak_for_count_and_budget_fraction():
    step = _sm()
    preds = tuple(predict_peak_for_count(step, 10, c) for c in (10, 7, 0))
    assert preds == (1000, 1300, 1900) and plan_budget_bytes_for_fraction(_sm(res=1250), 10_000, 0.85) == 6800
    with pytest.raises(ValueError, match="checkpointed_count"):
        predict_peak_for_count(step, 10, 11)


def test_select_checkpointed_layer_indices_protects_full_attention_layers():
    full = {i for i, k in enumerate(_MUSE_TYPES) if k == "full_attention"}
    sliding = {i for i, k in enumerate(_MUSE_TYPES) if k == "sliding_attention"}
    assert len(full) == 13 and len(sliding) == 39 and select_checkpointed_layer_indices(52, 0, _MUSE_TYPES) == set()
    c20 = select_checkpointed_layer_indices(52, 20, _MUSE_TYPES)
    assert c20 == set(sorted(sliding)[:20]) and c20.isdisjoint(full)
    assert select_checkpointed_layer_indices(52, 39, _MUSE_TYPES) == sliding
    assert select_checkpointed_layer_indices(52, 42, _MUSE_TYPES) == sliding | {3, 7, 11}
    assert select_checkpointed_layer_indices(52, 52, _MUSE_TYPES) == set(range(52))
    assert select_checkpointed_layer_indices(8, 3, None) == {0, 1, 2}


def test_selective_checkpointing_callback_measures_step_two_and_keeps_full_attention_uncheckpointed():
    model = _tiny_qwen3(layers=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cb = _cb(32, 0.85, 10**9, _reader())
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


def test_factory_selective_gc_eligibility_guards(monkeypatch):
    class _Plain:
        SYNCS_TO_EXTERNAL_GENERATOR = False

    class _Rollout:
        SYNCS_TO_EXTERNAL_GENERATOR = True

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

    def sel_cbs(a_ov=None, c_ov=None, p=_NO_PAR, mm=False, tc=_Plain):
        a, c = SimpleNamespace(**{**base_a, **(a_ov or {})}), SimpleNamespace(**{**base_c, **(c_ov or {})})
        cbs = build_run_callbacks(a, c, model, p, balancing_mode="none", multimodal_rows=mm, trainer_cls=tc)
        return [cb for cb in cbs if isinstance(cb, SelectiveCheckpointingCallback)]

    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        sel = sel_cbs()
        assert len(sel) == 1 and sel[0].max_tokens == 8192
        monkeypatch.setenv("HALO_SELECTIVE_GC", "0")
        assert not sel_cbs()
        monkeypatch.delenv("HALO_SELECTIVE_GC")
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
            {"tc": _Rollout},
        ):
            assert not sel_cbs(**kw)
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert not sel_cbs()


def test_selective_peak_avoids_double_counting_last_uncheckpointed_layer_in_backward():
    gib = 2**30
    step = _sm(
        int(71.23 * gib), int(66.0 * gib), int(71.23 * gib), int(5.198 * gib), int(0.203 * gib), int(72.16 * gib)
    )
    budget = int(78.91 * gib)
    assert _predict_selective_peak(step, 52, set(range(51))) == step.backward_peak
    chosen, predicted = _resolve_selective_checkpointed_layers(step, 52, budget, _MUSE_TYPES)
    assert len(chosen) == 50 and {i for i in range(52) if i not in chosen} == {47, 51} and predicted <= budget

    sliding_last = ("full_attention", "sliding_attention", "full_attention", "sliding_attention")
    chosen_sl = select_checkpointed_layer_indices(4, 3, sliding_last)
    assert 3 in chosen_sl and _predict_selective_peak(_sm(head=800), 4, chosen_sl) == 1100
    assert _predict_selective_peak(_sm(peak=1500, head=1500), 4, {0, 1, 2}) == 1600


def test_selective_checkpointing_callback_frees_two_layers_and_scales_packed_rows():
    model = _tiny_qwen3(layers=8)
    fake_step = _sm(100_000, 85_000, 100_000, 10_000, 1_000, 100_000)

    cb = _run_probe(model, fake_step, max_tok=16, meas_tok=16, total=110_000)
    assert cb.checkpointed_indices == {0, 1, 2, 4, 5, 6}
    assert [l.gradient_checkpointing for l in plan_layers(model)] == [i in {0, 1, 2, 4, 5, 6} for i in range(8)]

    cb_half = _run_probe(model, fake_step, max_tok=4096, meas_tok=2048, total=170_000)
    cb_full = _run_probe(model, fake_step, max_tok=4096, meas_tok=4096, total=170_000)
    assert len(cb_half.checkpointed_indices) > 0 and cb_full.checkpointed_indices == set()


def test_selective_checkpointing_fp8_col_cache_headroom_and_safety_reserve():
    gib = 2**30
    assert 2 * gib == FP8_COL_CACHE_SAFETY_RESERVE_BYTES
    model = _tiny_qwen3(layers=8).bfloat16()
    layers, x = plan_layers(model), torch.randn(1, 4, 64, dtype=torch.bfloat16)
    for idx, mode in ((0, "fp8_bwd"), (1, "bf16_bwd")):
        mlp = layers[idx].mlp
        for proj in (mlp.gate_proj, mlp.up_proj):
            proj.weight.requires_grad_(False)
        projs = (mlp.gate_proj, mlp.up_proj)
        info = resolve_packable_projections(mlp, "_halo_packed_gate_up_w", projs, x, require_cuda=False, fp8_mode=mode)
        assert info is not None and isinstance(info[0], FrozenQuantizedPackedBase)

    fw0, fw1 = layers[0].mlp._halo_packed_gate_up_w.weight, layers[1].mlp._halo_packed_gate_up_w.weight
    fw0_bytes = fw0.w_fp8.numel() * fw0.w_fp8.element_size()
    ids = torch.randint(0, 256, (1, 16), generator=torch.Generator().manual_seed(1))

    cb = _cb(16, 1.0, 4 * gib, _reader())
    state = SimpleNamespace(global_step=0)
    for step in (1, 2):
        cb.on_step_begin(None, state, None, model=model)
        model(input_ids=ids, labels=ids).loss.backward()
        cb.on_pre_optimizer_step(None, state, None)
        model.zero_grad(set_to_none=True)
        state.global_step = step
        cb.on_step_end(None, state, None, model=model)
    assert cb.checkpointed_indices == set() and cb.cached_fp8_col_count == 1
    assert fw0.w_col_cache is not None and fw1.w_col_cache is None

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


def test_selective_checkpointing_nvfp4_bwd_trade_rules(monkeypatch):
    gib = 2**30
    assert 2 * gib == NVFP4_BWD_TRADE_MIN_LAYER_BYTES
    torch.manual_seed(0)
    kw = {
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "max_position_embeddings": 256,
        "use_sliding_window": True,
        "sliding_window": 16,
    }
    cfg = Qwen3Config(**kw, tie_word_embeddings=False, attn_implementation="sdpa")
    cfg.layer_types = ["full_attention" if (7 - i) % 4 == 0 else "sliding_attention" for i in range(8)]
    model = Qwen3ForCausalLM(cfg).train().bfloat16()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    layers, x = plan_layers(model), torch.randn(1, 4, 128, dtype=torch.bfloat16)
    mlp = layers[0].mlp
    for proj in (mlp.gate_proj, mlp.up_proj):
        proj.weight.requires_grad_(False)
    info = resolve_packable_projections(
        mlp, "_halo_packed_gate_up_w", (mlp.gate_proj, mlp.up_proj), x, require_cuda=False, fp8_mode="fp8_bwd"
    )
    assert info is not None
    fw = mlp._halo_packed_gate_up_w.weight
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)

    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        nv_bytes = fw.col_cache_bytes
        # 16k-like: layer_recompute >= 2 GiB, sliding layers uncheckpointed -> trade sliding for NVFP4, keep full_attn.
        step_16k = _sm(
            peak=40 * gib, head=36 * gib, bwd=40 * gib, rec=int(2.5 * gib), inp=int(0.1 * gib), res=40 * gib
        )
        # Baseline budget allows 4 uncheckpointed layers (2 full_attn + 2 sliding): 40 + 3 * 2.4 = 47.2 GiB.
        budget_16k = int(47.5 * gib)
        fw.clear_col_major_cache()
        res_16k = _run_probe(model, step_16k, max_tok=16, meas_tok=16, total=budget_16k, base=30 * gib)
        assert res_16k.cached_fp8_col_count == 1 and fw.w_nvfp4_bwd_cache is not None
        assert {3, 7}.isdisjoint(res_16k.checkpointed_indices)

        # 32k-like: only full_attention layers uncheckpointed (2/2) -> never trade full_attention layers away.
        step_32k = _sm(
            peak=60 * gib, head=55 * gib, bwd=60 * gib, rec=int(5.2 * gib), inp=int(0.2 * gib), res=60 * gib
        )
        # Baseline allows 2 uncheckpointed (both full_attn: 60 + 1*5.0 = 65 GiB), leaving 1.5 GiB < 2 GiB reserve.
        budget_32k = int(66.5 * gib)
        fw.clear_col_major_cache()
        res_32k = _run_probe(model, step_32k, max_tok=16, meas_tok=16, total=budget_32k, base=50 * gib)
        assert {3, 7}.isdisjoint(res_32k.checkpointed_indices)
        assert res_32k.cached_fp8_col_count == 0 and fw.w_nvfp4_bwd_cache is None

        # 8k-like: layer_recompute < 2 GiB with checkpointing active -> do not trade layers away.
        step_8k = _sm(peak=40 * gib, head=36 * gib, bwd=40 * gib, rec=int(1.3 * gib), inp=int(0.1 * gib), res=40 * gib)
        # Baseline allows 4 uncheckpointed (40 + 3*1.2 = 43.6 GiB), leaving 1.0 GiB < 2 GiB reserve.
        budget_8k = int(44.6 * gib)
        fw.clear_col_major_cache()
        res_8k = _run_probe(model, step_8k, max_tok=16, meas_tok=16, total=budget_8k, base=30 * gib)
        assert len(res_8k.checkpointed_indices) == 4 and res_8k.cached_fp8_col_count == 0
        assert nv_bytes == fl.nvfp4_quantized_nbytes(128, 512)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
