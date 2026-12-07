"""CPU tests for ``DecisionReadoutHead``, ``DecisionModel``, readout loading, and generic bidirectional hooks."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Gemma2Config, Gemma2Model, LlamaConfig, LlamaForCausalLM

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE
from halo.model_loading.decision import attach_decision_head, init_readout_from_lm_head
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.decision.readout import (
    DecisionModel,
    DecisionReadoutHead,
    DecisionReadoutSpec,
    read_decision_config,
    resolve_decision_readout_spec,
    write_decision_config,
)
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model


def _tiny_llama(*, attn_implementation: str = "eager", tie_word_embeddings: bool = False) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
        attn_implementation=attn_implementation,
    )
    return LlamaForCausalLM(cfg)


def _tiny_hybrid_gemma2(*, attn_implementation: str = "eager") -> Gemma2Model:
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        attn_implementation=attn_implementation,
    )
    return Gemma2Model(cfg)


def test_decision_readout_head_roundtrip_and_mismatch(tmp_path):
    head = DecisionReadoutHead(32, 6, bias=True)
    head.save_weights(tmp_path)
    assert (tmp_path / DECISION_READOUT_FILE).is_file()

    reloaded = DecisionReadoutHead(32, 6, bias=True)
    reloaded.load_weights(tmp_path)
    assert torch.equal(reloaded.weight, head.weight)
    assert torch.equal(reloaded.bias, head.bias)

    wrong = DecisionReadoutHead(32, 8, bias=True)
    with pytest.raises(ValueError, match="shape mismatches"):
        wrong.load_weights(tmp_path)


def test_decision_model_forwards_device_mesh_and_unwraps_through_peft():
    backbone = _tiny_llama()
    sentinel_mesh = object()
    backbone._device_mesh = sentinel_mesh
    peft_backbone = get_peft_model(
        backbone,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM),
    )
    model = DecisionModel(peft_backbone, DecisionReadoutHead(32, 5))

    assert model._device_mesh is sentinel_mesh
    assert find_peft_model(model) is peft_backbone
    assert base_transformers_model(model) is backbone
    assert backbone_with_layers(model) is backbone.model
    assert backbone_with_layers(peft_backbone.base_model) is backbone.model


def test_resolve_decision_readout_spec_reads_sidecars_and_per_type_temps(tmp_path):
    head = DecisionReadoutHead(32, 5, bias=False)
    head.save_weights(tmp_path)
    write_decision_config(
        str(tmp_path),
        {
            "mode": "linear_readout",
            "num_options": 5,
            "hidden_size": 32,
            "bias": False,
            "bidirectional_attention": True,
            "attention_mode": "noncausal_full_attention",
            "codes": ["A", "B", "C", "D", "E"],
            "calibration_temperature": 1.25,
            "calibration_temperatures": {"global": 1.25, "choice": 1.1, "noul": 1.4, "score": 1.3},
        },
    )
    assert (tmp_path / DECISION_CONFIG_FILE).is_file()
    assert read_decision_config(str(tmp_path))["mode"] == "linear_readout"

    spec = resolve_decision_readout_spec(str(tmp_path), _tiny_llama().config)
    assert spec.mode == "linear_readout"
    assert spec.num_options == 5
    assert spec.bidirectional_attention is True
    assert spec.attention_mode == "noncausal_full_attention"
    assert spec.calibration_temperature == pytest.approx(1.25)
    assert spec.calibration_temperatures == {"global": 1.25, "choice": 1.1, "noul": 1.4, "score": 1.3}


@pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
def test_init_readout_from_lm_head_copies_exact_rows(tie_word_embeddings: bool):
    backbone = _tiny_llama(tie_word_embeddings=tie_word_embeddings)
    head = DecisionReadoutHead(32, 6, bias=True)
    token_ids = (3, 7, 11, 15)
    init_readout_from_lm_head(head, backbone, token_ids)

    ref_weight = backbone.get_input_embeddings().weight if tie_word_embeddings else backbone.get_output_embeddings().weight
    expected = ref_weight.detach().index_select(0, torch.tensor(token_ids))
    assert torch.allclose(head.weight[: len(token_ids)], expected)
    assert torch.all(head.bias[: len(token_ids)] == 0)


def test_attach_decision_head_loads_or_requires_weights(tmp_path):
    backbone = _tiny_llama()
    spec = DecisionReadoutSpec(mode="linear_readout", num_options=4, hidden_size=32)
    with pytest.raises(FileNotFoundError, match=DECISION_READOUT_FILE):
        attach_decision_head(backbone, spec, sidecar_dir=str(tmp_path), require_weights=True)

    head = DecisionReadoutHead(32, 4)
    head.save_weights(tmp_path)
    wrapped = attach_decision_head(backbone, spec, sidecar_dir=str(tmp_path), require_weights=True)
    assert isinstance(wrapped, DecisionModel)
    assert torch.equal(wrapped.readout.weight, head.weight)


@pytest.mark.parametrize("use_lora", [False, True], ids=["full-ft", "lora"])
def test_apply_bidirectional_attention_dense_model_affects_prefix_tokens(use_lora: bool):
    """Lifting causality on a plain dense model (Llama, eager/SDPA) lets token 0 attend to later tokens for both full FT
    and LoRA without mutating ``config.use_bidirectional_attention``."""
    model = _tiny_llama(attn_implementation="eager")
    model.eval()
    if use_lora:
        model = get_peft_model(
            model,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM),
        )

    ids_a = torch.tensor([[5, 6, 7, 8]])
    ids_b = torch.tensor([[5, 6, 7, 19]])
    mask = torch.ones_like(ids_a)

    with torch.no_grad():
        causal_a = model(input_ids=ids_a, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        causal_b = model(input_ids=ids_b, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(causal_a[:, 0], causal_b[:, 0], atol=1e-5)

    handle = apply_bidirectional_attention(model, attn_implementation="eager", attention_mode="bidirectional")
    assert handle is not None
    assert getattr(model.config, "use_bidirectional_attention", None) is not True

    with torch.no_grad():
        bidir_a = model(input_ids=ids_a, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        bidir_b = model(input_ids=ids_b, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    assert not torch.allclose(bidir_a[:, 0], bidir_b[:, 0], atol=1e-4)

    # Pad tokens must stay isolated from real tokens under bidirectional attention.
    ids_pad_a = torch.tensor([[5, 6, 7, 10]])
    ids_pad_b = torch.tensor([[5, 6, 7, 25]])
    pad_mask = torch.tensor([[1, 1, 1, 0]])
    with torch.no_grad():
        out_pad_a = model(input_ids=ids_pad_a, attention_mask=pad_mask, output_hidden_states=True).hidden_states[-1]
        out_pad_b = model(input_ids=ids_pad_b, attention_mask=pad_mask, output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(out_pad_a[:, :3], out_pad_b[:, :3], atol=1e-5)
    handle.remove()


def test_apply_bidirectional_attention_hybrid_selective_and_mode_transition():
    """On a hybrid sliding+full model, ``noncausal_full_attention`` lifts full layers while keeping sliding layers
    causal, and switching modes updates causality and hooks cleanly."""
    model = _tiny_hybrid_gemma2(attn_implementation="eager")
    model.eval()
    apply_bidirectional_attention(model, attn_implementation="eager", attention_mode="bidirectional")
    assert model.layers[0].self_attn.is_causal is False
    assert model.layers[1].self_attn.is_causal is False

    handle = apply_bidirectional_attention(
        model, attn_implementation="eager", attention_mode="noncausal_full_attention"
    )
    assert model.layers[0].self_attn.is_causal is True
    assert model.layers[1].self_attn.is_causal is False

    ids_a = torch.tensor([[4, 5, 6, 7, 8]])
    ids_b = torch.tensor([[4, 5, 6, 7, 22]])
    mask = torch.ones_like(ids_a)
    with torch.no_grad():
        out_a = model(input_ids=ids_a, attention_mask=mask).last_hidden_state
        out_b = model(input_ids=ids_b, attention_mask=mask).last_hidden_state
    assert not torch.allclose(out_a[:, 0], out_b[:, 0], atol=1e-4)
    handle.remove()

    with pytest.raises(ValueError, match="Unsupported attention_mode"):
        apply_bidirectional_attention(model, attn_implementation="eager", attention_mode="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
