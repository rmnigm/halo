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
from tests.common.parallelism import make_parallelism_config

_NO_PARALLELISM = make_parallelism_config(world_size=1, gpus_per_node=1)


class _GenerateStandIn(TrainerCallback):
    pass


class _SubTensor(torch.Tensor):
    """Stand-in ``torch.Tensor`` subclass (like FSDP2 ``DTensor``) that must never be offloaded."""


class _CompositeModel(nn.Module):
    def __init__(self, *, trainable_projector: bool = False):
        super().__init__()
        self.vision_tower = nn.Linear(4, 4, bias=False)
        self.vision_projection = nn.Linear(4, 4, bias=False)
        self.language_model = nn.Linear(4, 4, bias=False)
        self.vision_tower.weight.requires_grad_(False)
        self.vision_projection.weight.requires_grad_(trainable_projector)
        self.config = SimpleNamespace(model_type="muse_glimmer")


def _script_args() -> SimpleNamespace:
    return SimpleNamespace(
        enable_efficiency_metrics=False,
        enable_moe_metrics=False,
        enable_torch_profiler=False,
        gradient_checkpointing_plan="off",
        router_balancing_rate=1e-3,
        num_full_model_params=None,
        report_mfu_diagnostics=False,
    )


def test_offload_moves_only_frozen_plain_media_modules_and_restores_once(monkeypatch):
    model = _CompositeModel(trainable_projector=True)
    moved: list[tuple[str, str]] = []
    cache_clears: list[int] = []

    orig_to = nn.Module.to

    def tracking_to(self, *args, **kwargs):
        if self is model.vision_tower:
            moved.append(("vision_tower", str(args[0] if args else kwargs.get("device"))))
        elif self is model.vision_projection:
            moved.append(("vision_projection", str(args[0] if args else kwargs.get("device"))))
        elif self is model.language_model:
            moved.append(("language_model", str(args[0] if args else kwargs.get("device"))))
        return orig_to(self, "cpu")

    monkeypatch.setattr(media_offload, "_is_plain_cuda_tensor", lambda t: type(t.data) is torch.Tensor)
    monkeypatch.setattr(media_offload, "_empty_cuda_cache", lambda: cache_clears.append(1))
    monkeypatch.setattr(nn.Module, "to", tracking_to)

    callback = UnusedMediaOffloadCallback()
    callback.on_train_begin(None, None, None, model=model)
    assert callback.offloaded_modules == ["vision_tower"]
    assert moved == [("vision_tower", "cpu")]
    assert len(cache_clears) == 1

    # Idempotent on a second on_train_begin call.
    callback.on_train_begin(None, None, None, model=model)
    assert moved == [("vision_tower", "cpu")]
    assert len(cache_clears) == 1

    # One-shot restore hook fires once when a CUDA input arrives, then removes itself.
    monkeypatch.setattr(media_offload, "_find_cuda_input_device", lambda _obj: torch.device("cpu"))
    x = torch.randn(2, 4)
    model.vision_tower(x)
    assert moved == [("vision_tower", "cpu"), ("vision_tower", "cpu")]
    model.vision_tower(x)
    assert len(moved) == 2


def test_offload_skips_tensor_subclasses_like_dtensor(monkeypatch):
    model = _CompositeModel(trainable_projector=False)
    sub = _SubTensor(torch.zeros(4, 4))
    model.vision_tower.weight = nn.Parameter(sub, requires_grad=False)
    monkeypatch.setattr(media_offload, "_is_plain_cuda_tensor", lambda t: type(t.data) is torch.Tensor)
    monkeypatch.setattr(media_offload, "_empty_cuda_cache", lambda: None)

    callback = UnusedMediaOffloadCallback()
    callback.on_train_begin(None, None, None, model=model)
    assert callback.offloaded_modules == ["vision_projection"]


def test_factory_installs_media_offload_only_on_text_only_vlm_runs(monkeypatch):
    model = _CompositeModel()
    training_config = SimpleNamespace(logging_steps=1, gradient_accumulation_steps=1, gradient_checkpointing=False)

    monkeypatch.delenv("HALO_OFFLOAD_UNUSED_VISION", raising=False)
    cbs = build_run_callbacks(_script_args(), training_config, model, _NO_PARALLELISM, balancing_mode="none")
    assert any(isinstance(cb, UnusedMediaOffloadCallback) for cb in cbs)

    # Disabled via env flag.
    monkeypatch.setenv("HALO_OFFLOAD_UNUSED_VISION", "0")
    cbs = build_run_callbacks(_script_args(), training_config, model, _NO_PARALLELISM, balancing_mode="none")
    assert not any(isinstance(cb, UnusedMediaOffloadCallback) for cb in cbs)
    monkeypatch.delenv("HALO_OFFLOAD_UNUSED_VISION")

    # Skipped on multimodal rows, with a generation callback, or on a text-only model without media modules.
    for kwargs in (
        {"multimodal_rows": True},
        {"generate_callback": _GenerateStandIn()},
    ):
        cbs = build_run_callbacks(
            _script_args(), training_config, model, _NO_PARALLELISM, balancing_mode="none", **kwargs
        )
        assert not any(isinstance(cb, UnusedMediaOffloadCallback) for cb in cbs), kwargs

    text_only = nn.Linear(4, 4)
    text_only.config = SimpleNamespace(model_type="qwen3")
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        cbs = build_run_callbacks(_script_args(), training_config, text_only, _NO_PARALLELISM, balancing_mode="none")
    assert not any(isinstance(cb, UnusedMediaOffloadCallback) for cb in cbs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
