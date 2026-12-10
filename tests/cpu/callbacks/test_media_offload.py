#!/usr/bin/env python
"""Unused media tower CPU offload: eligibility, DTensor/trainable guards, one-shot forward restore, and factory."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from transformers import TrainerCallback

from halo.callbacks import media_offload
from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.media_offload import UnusedMediaOffloadCallback
from halo.env import env_pinned
from tests.common.parallelism import make_parallelism_config

_NO_PAR = make_parallelism_config(world_size=1, gpus_per_node=1)
_ARGS = SimpleNamespace(
    enable_efficiency_metrics=False,
    enable_moe_metrics=False,
    enable_torch_profiler=False,
    gradient_checkpointing_plan="off",
    router_balancing_rate=1e-3,
    num_full_model_params=None,
    report_mfu_diagnostics=False,
)


class _GenerateStandIn(TrainerCallback):
    pass


class _SubTensor(torch.Tensor):
    pass


class _CompositeModel(nn.Module):
    def __init__(self, *, trainable_projector: bool = False):
        super().__init__()
        self.vision_tower, self.vision_projection, self.language_model = (
            nn.Linear(4, 4, bias=False) for _ in range(3)
        )
        self.vision_tower.weight.requires_grad_(False)
        self.vision_projection.weight.requires_grad_(trainable_projector)
        self.config = SimpleNamespace(model_type="muse_glimmer")


def _patch_offload(monkeypatch, model: _CompositeModel):
    moved, clears, orig_to = [], [], nn.Module.to
    names = {
        model.vision_tower: "vision_tower",
        model.vision_projection: "vision_projection",
        model.language_model: "language_model",
    }

    def tracking_to(self, *args, **kwargs):
        if self in names:
            moved.append((names[self], str(args[0] if args else kwargs.get("device"))))
        return orig_to(self, "cpu")

    monkeypatch.setattr(media_offload, "_is_plain_cuda_tensor", lambda t: type(t.data) is torch.Tensor)
    monkeypatch.setattr(media_offload, "_empty_cuda_cache", lambda: clears.append(1))
    monkeypatch.setattr(media_offload, "_find_cuda_input_device", lambda _o: torch.device("cpu"))
    monkeypatch.setattr(nn.Module, "to", tracking_to)
    return moved, clears


def test_offload_guards_lazy_restore_and_train_end(monkeypatch):
    model = _CompositeModel(trainable_projector=True)
    moved, clears = _patch_offload(monkeypatch, model)
    cb = UnusedMediaOffloadCallback()
    cb.on_train_begin(None, None, None, model=model)
    cb.on_train_begin(None, None, None, model=model)
    assert cb.offloaded_modules == ["vision_tower"] and moved == [("vision_tower", "cpu")] and len(clears) == 1

    x = torch.randn(2, 4)
    model.vision_tower(x)
    model.vision_tower(x)
    assert moved == [("vision_tower", "cpu"), ("vision_tower", "cpu")]

    m_sub = _CompositeModel()
    m_sub.vision_tower.weight = nn.Parameter(_SubTensor(torch.zeros(4, 4)), requires_grad=False)
    cb_sub = UnusedMediaOffloadCallback()
    cb_sub.on_train_begin(None, None, None, model=m_sub)
    assert cb_sub.offloaded_modules == ["vision_projection"]

    m2 = _CompositeModel()
    moved2, _ = _patch_offload(monkeypatch, m2)
    cb2 = UnusedMediaOffloadCallback()
    cb2.on_train_begin(None, None, None, model=m2)
    assert cb2.offloaded_modules == ["vision_tower", "vision_projection"]
    assert len(m2.vision_tower._forward_pre_hooks) == len(m2.vision_projection._forward_pre_hooks) == 1
    m2.vision_tower(x)
    assert not m2.vision_tower._forward_pre_hooks and len(m2.vision_projection._forward_pre_hooks) == 1
    before_end = len(moved2)
    cb2.on_train_end(None, None, None, model=m2)
    assert moved2[before_end:] == [("vision_projection", "cpu")] and not m2.vision_projection._forward_pre_hooks
    assert cb2.offloaded_modules == []
    snap = list(moved2)
    cb2.on_train_end(None, None, None, model=m2)
    assert moved2 == snap


def test_factory_installs_media_offload_only_on_text_only_vlm_runs(monkeypatch):
    plain, rollout = (
        SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False),
        SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=True),
    )
    model = _CompositeModel()
    cfg = SimpleNamespace(logging_steps=1, gradient_accumulation_steps=1, gradient_checkpointing=False)

    def has_offload(m, **kw):
        return any(
            isinstance(cb, UnusedMediaOffloadCallback)
            for cb in build_run_callbacks(_ARGS, cfg, m, _NO_PAR, balancing_mode="none", **kw)
        )

    monkeypatch.delenv("HALO_OFFLOAD_UNUSED_VISION", raising=False)
    assert has_offload(model, multimodal_rows=False, trainer_cls=plain)
    with env_pinned("HALO_OFFLOAD_UNUSED_VISION", "0"):
        assert not has_offload(model, multimodal_rows=False, trainer_cls=plain)
    blocked = (
        {},
        {"multimodal_rows": None},
        {"multimodal_rows": True},
        {"multimodal_rows": False, "trainer_cls": rollout},
        {"multimodal_rows": False, "generate_callback": _GenerateStandIn()},
    )
    assert all(not has_offload(model, **kw) for kw in blocked)
    text_only = nn.Linear(4, 4)
    text_only.config = SimpleNamespace(model_type="qwen3")
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert not has_offload(text_only, multimodal_rows=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
