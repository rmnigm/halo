"""Frozen media towers offload once and restore on use or teardown."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from transformers import TrainerCallback

from halo.callbacks import media_offload as media
from halo.callbacks.factory import build_run_callbacks
from halo.env import env_pinned
from tests.common.parallelism import make_parallelism_config


@pytest.fixture
def model():
    m = nn.Module()
    m.config = NS(model_type="muse_glimmer")
    m.vision_tower, m.vision_projection, m.language_model = (nn.Linear(4, 4, bias=False) for _ in range(3))
    m.requires_grad_(False).language_model.requires_grad_(True)
    return m


@pytest.mark.parametrize("case", ["plain", "trainable", "subclass"])
def test_restore_on_first_use_and_cleanup(monkeypatch, model, case):
    names = ["vision_tower", "vision_projection"]
    if case == "trainable":
        names.pop()
        model.vision_projection.requires_grad_(True)
    elif case == "subclass":
        names.pop(0)
        tensor = torch.zeros(4, 4).as_subclass(type("SubTensor", (torch.Tensor,), {}))
        model.vision_tower.weight = nn.Parameter(tensor, requires_grad=False)
    modules, moved, clear = dict(model.named_children()), [], Mock()
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(media, "_empty_cuda_cache", clear)
    for name, module in modules.items():
        monkeypatch.setattr(module, "to", lambda device, n=name: moved.append((n, str(device))))
    cb = media.UnusedMediaOffloadCallback()
    for _ in range(2):
        cb.on_train_begin(None, None, None, model=model)
    clear.assert_called_once_with()
    assert cb.offloaded_modules == names and moved == [(name, "cpu") for name in names]
    assert all(len(modules[n]._forward_pre_hooks) == 1 for n in names)
    assert media._find_cuda_input_device({"a": [torch.ones(1)]}) == torch.device("cpu")
    for record in cb._records.values():
        record.device = torch.device("cuda:0")
    monkeypatch.setattr(media, "_find_cuda_input_device", lambda _obj: torch.device("cuda:1"))
    for _ in range(2):
        modules[names[0]](torch.ones(2, 4))
    assert moved[len(names) :] == [(names[0], "cuda:1")]
    assert [n for n, m in modules.items() if m._forward_pre_hooks] == names[1:]
    expected_final = [(n, "cpu") for n in names] + [(names[0], "cuda:1")] + [(n, "cuda:0") for n in names[1:]]
    for _ in range(2):
        cb.on_train_end(None, None, None, model=model)
        assert moved == expected_final
        assert not cb.offloaded_modules and not any(m._forward_pre_hooks for m in modules.values())


def test_factory_uses_only_text_rows_without_generation(monkeypatch, model):
    args = NS(enable_efficiency_metrics=False, enable_moe_metrics=False, enable_torch_profiler=False)
    cfg, par = NS(gradient_checkpointing=False), make_parallelism_config(world_size=1, gpus_per_node=1)

    def installed(m=model, **kw):
        callbacks = build_run_callbacks(args, cfg, m, par, balancing_mode="none", **kw)
        return any(isinstance(cb, media.UnusedMediaOffloadCallback) for cb in callbacks)

    monkeypatch.delenv("HALO_OFFLOAD_UNUSED_VISION", raising=False)
    plain = NS(SYNCS_TO_EXTERNAL_GENERATOR=False)
    assert installed(multimodal_rows=False, trainer_cls=plain)
    with env_pinned("HALO_OFFLOAD_UNUSED_VISION", "0"):
        assert not installed(multimodal_rows=False, trainer_cls=plain)
    assert not installed() and not installed(multimodal_rows=None) and not installed(multimodal_rows=True)
    assert not installed(multimodal_rows=False, trainer_cls=NS(SYNCS_TO_EXTERNAL_GENERATOR=True))
    assert not installed(multimodal_rows=False, generate_callback=TrainerCallback())
    text = nn.Linear(4, 4)
    text.config = NS(model_type="qwen3")
    assert not installed(text, multimodal_rows=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
