"""Frozen NVFP4 projection selection, LoRA execution and checkpoint lifecycle."""

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F

from halo.env import frozen_nvfp4_base_mode
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.kernels.frozen_nvfp4_linear import FrozenNVFP4Weight
from halo.models.packed_lora import (
    FrozenQuantizedPackedBase,
    forward_packed_projections,
    iter_frozen_fp8_weights,
    resolve_packable_projections,
    restore_all_packed_base_weights,
)


class _Block(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.mlp = nn.Module()
        self.self_attn = nn.Module()
        for name, width_in, width_out in (
            ("gate_proj", hidden, 256),
            ("up_proj", hidden, 256),
            ("down_proj", 256, hidden),
        ):
            setattr(self.mlp, name, nn.Linear(width_in, width_out, bias=False))
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            setattr(self.self_attn, name, nn.Linear(hidden, hidden, bias=False))
        self.bfloat16().requires_grad_(False)


def _pack(owner, names, *, mode="all", fp8_mode="fp8_bwd"):
    projs = tuple(getattr(owner, name) for name in names)
    x = torch.randn(2, 7, projs[0].in_features, dtype=torch.bfloat16)
    info = resolve_packable_projections(
        owner, "_packed", projs, x, require_cuda=False, fp8_mode=fp8_mode, nvfp4_mode=mode
    )
    assert info is not None
    return x, projs, info


def _packed_lora_model():
    torch.manual_seed(31)
    model = get_peft_model(
        _Block(),
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["gate_proj", "up_proj", "down_proj"]),
    ).bfloat16()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.05)
    owner = model.base_model.model.mlp
    x, projs, info = _pack(owner, ("gate_proj", "up_proj"))
    assert isinstance(info[0].weight, FrozenNVFP4Weight)
    return model, owner, x, projs, info


@pytest.mark.parametrize(
    ("value", "expected"), [(None, "off"), ("", "off"), ("off", "off"), (" MLP ", "mlp"), ("ALL", "all")]
)
def test_nvfp4_env_modes(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("HALO_FROZEN_NVFP4_BASE", raising=False)
    else:
        monkeypatch.setenv("HALO_FROZEN_NVFP4_BASE", value)
    assert frozen_nvfp4_base_mode() == expected


def test_nvfp4_env_rejects_typo(monkeypatch):
    monkeypatch.setenv("HALO_FROZEN_NVFP4_BASE", "mip")
    with pytest.raises(ValueError, match="HALO_FROZEN_NVFP4_BASE"):
        frozen_nvfp4_base_mode()


@pytest.mark.parametrize(
    ("mode", "owner_name", "names", "weight_type"),
    [
        ("off", "mlp", ("gate_proj", "up_proj"), FrozenFP8Weight),
        ("mlp", "mlp", ("gate_proj", "up_proj"), FrozenNVFP4Weight),
        ("mlp", "mlp", ("down_proj",), FrozenNVFP4Weight),
        ("mlp", "self_attn", ("q_proj", "k_proj", "v_proj", "gate_proj"), FrozenFP8Weight),
        ("mlp", "self_attn", ("gate_proj",), FrozenFP8Weight),
        ("all", "self_attn", ("q_proj", "k_proj", "v_proj", "gate_proj"), FrozenNVFP4Weight),
        ("all", "self_attn", ("o_proj",), FrozenNVFP4Weight),
    ],
)
def test_nvfp4_projection_scope(mode, owner_name, names, weight_type):
    owner = getattr(_Block(), owner_name)
    _, _, info = _pack(owner, names, mode=mode)
    assert isinstance(info[0], FrozenQuantizedPackedBase)
    assert isinstance(info[0].weight, weight_type)
    assert all(base.weight.numel() == 0 for base in info[0].bases)


@pytest.mark.parametrize("mode", ["mlp", "all"])
def test_nvfp4_unaligned_width_uses_fp8_even_when_fp8_knob_off(mode):
    _, _, info = _pack(_Block(hidden=96).mlp, ("gate_proj", "up_proj"), mode=mode, fp8_mode="off")
    assert isinstance(info[0].weight, FrozenFP8Weight)
    assert info[0].mode == "fp8_bwd"


def test_nvfp4_off_preserves_dense_packing():
    _, _, info = _pack(_Block().mlp, ("gate_proj", "up_proj"), mode="off", fp8_mode="off")
    assert isinstance(info[0], torch.Tensor) and info[0].shape == (512, 128)


def test_selective_checkpoint_iterator_excludes_nvfp4_weights():
    model = _Block()
    _, _, nvfp4 = _pack(model.mlp, ("gate_proj", "up_proj"), mode="mlp")
    _, _, fp8 = _pack(model.self_attn, ("o_proj",), mode="mlp")
    assert list(iter_frozen_fp8_weights(model, mode="fp8_bwd")) == [("self_attn._packed", fp8[0].weight)]
    assert isinstance(nvfp4[0].weight, FrozenNVFP4Weight)
    assert not hasattr(nvfp4[0].weight, "w_col_cache")


def test_nvfp4_lora_forward_and_adapter_gradients():
    _, owner, x, projs, (bundle, dims, flags) = _packed_lora_model()
    x.requires_grad_()
    actual = forward_packed_projections(x, bundle, projs, dims, flags)
    base = bundle.weight.forward(x.detach().flatten(0, 1)).reshape(2, 7, -1)
    reference_parts = []
    offset = 0
    for proj, width in zip(projs, dims, strict=True):
        delta = proj.lora_B["default"](proj.lora_A["default"](x)) * proj.scaling["default"]
        reference_parts.append(base[..., offset : offset + width] + delta)
        offset += width
    reference = torch.cat(reference_parts, dim=-1)
    torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.01)
    cotangent = torch.randn_like(actual)
    actual.backward(cotangent)
    expected_dx = bundle.weight.backward_dx(cotangent.flatten(0, 1)).reshape_as(x)
    adapter_parameters = [
        parameter for proj in projs for name, parameter in proj.named_parameters() if "lora_" in name
    ]
    actual_grads = [parameter.grad.clone() for parameter in adapter_parameters]
    actual_dx = x.grad.clone()
    owner.zero_grad(set_to_none=True)
    x.grad = None
    reference.backward(cotangent)
    for actual_grad, parameter in zip(actual_grads, adapter_parameters, strict=True):
        torch.testing.assert_close(actual_grad, parameter.grad, rtol=0.02, atol=0.02)
    torch.testing.assert_close(actual_dx, x.grad + expected_dx, rtol=0.02, atol=0.02)


def test_nvfp4_state_dict_merge_and_restore_are_same_base():
    model, owner, x, projs, (bundle, _, _) = _packed_lora_model()
    expected = bundle.weight.dequantize()
    state = model.state_dict()
    prefix = "base_model.model.mlp."
    for index, name in enumerate(("gate_proj", "up_proj")):
        torch.testing.assert_close(
            state[f"{prefix}{name}.base_layer.weight"], expected[index * 256 : (index + 1) * 256], rtol=0, atol=0
        )
    merged = copy.deepcopy(model).merge_and_unload()
    for index, (name, proj) in enumerate(zip(("gate_proj", "up_proj"), projs, strict=True)):
        want = expected[index * 256 : (index + 1) * 256] + proj.get_delta_weight("default")
        torch.testing.assert_close(getattr(merged.mlp, name).weight, want, rtol=0, atol=0)
    assert owner.gate_proj.base_layer.weight.numel() == 0
    owner.gate_proj.enable_adapters(False)
    torch.testing.assert_close(owner.gate_proj(x), F.linear(x, expected[:256]), rtol=0, atol=0)
    owner.gate_proj.enable_adapters(True)
    assert restore_all_packed_base_weights(model) == 1
    assert not hasattr(owner, "_packed")
    torch.testing.assert_close(owner.up_proj.base_layer.weight, expected[256:], rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["load", "move", "disable"])
def test_nvfp4_lifecycle_removes_cache(operation):
    model, owner, x, projs, (bundle, _, _) = _packed_lora_model()
    expected = bundle.weight.dequantize()
    if operation == "load":
        state = model.state_dict()
        state["base_model.model.mlp.gate_proj.base_layer.weight"] = torch.full((256, 128), 0.25, dtype=torch.bfloat16)
        model.load_state_dict(state)
        expected[:256].fill_(0.25)
    elif operation == "move":
        owner.gate_proj.to(dtype=torch.float32)
    else:
        resolve_packable_projections(owner, "_packed", projs, x, require_cuda=False, fp8_mode="off", nvfp4_mode="off")
    assert not isinstance(getattr(owner, "_packed", None), FrozenQuantizedPackedBase)
    torch.testing.assert_close(owner.gate_proj.base_layer.weight.float(), expected[:256].float(), rtol=0, atol=0)
    torch.testing.assert_close(owner.up_proj.base_layer.weight, expected[256:], rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
