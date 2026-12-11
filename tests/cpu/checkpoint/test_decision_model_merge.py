"""CPU tests for decision ``readout.safetensors`` & ``decision_config.json`` merging in ``model_merge``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE
from halo.checkpoint.tools.model_merge import merge_models
from halo.models.decision.readout import DecisionReadoutHead, write_decision_config


def _write_decision_checkpoint(
    path: Path,
    *,
    scale: float,
    readout_fill: float,
    readout_dtype: torch.dtype = torch.float32,
    attention_mode: str = "noncausal_full_attention",
    calibration_temp: float = 1.8,
) -> None:
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaModel(cfg)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(scale)
    model.save_pretrained(path, safe_serialization=True)
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")

    head = DecisionReadoutHead(16, 4, bias=False, dtype=readout_dtype)
    with torch.no_grad():
        head.weight.fill_(readout_fill)
    save_file({"weight": head.weight.detach().cpu()}, str(path / DECISION_READOUT_FILE))
    write_decision_config(
        str(path),
        {
            "mode": "linear_readout",
            "num_options": 4,
            "hidden_size": 16,
            "bias": False,
            "bidirectional_attention": True,
            "attention_mode": attention_mode,
            "codes": ["A", "B", "C", "D"],
            "calibration_temperature": calibration_temp,
            "calibration_temperatures": {"global": calibration_temp, "choice": 1.5},
        },
    )


def test_merge_models_averages_readout_preserves_fp32_and_resets_calibration(tmp_path):
    ckpt_a = tmp_path / "a"
    ckpt_b = tmp_path / "b"
    out = tmp_path / "merged"
    _write_decision_checkpoint(ckpt_a, scale=1.0, readout_fill=2.0, readout_dtype=torch.float32)
    _write_decision_checkpoint(ckpt_b, scale=3.0, readout_fill=6.0, readout_dtype=torch.float32)

    merge_models(
        [f"{ckpt_a}:0.25", f"{ckpt_b}:0.75"],
        str(out),
        method="linear",
        dtype="bfloat16",
        verbose=False,
    )

    merged_readout = load_file(str(out / DECISION_READOUT_FILE))
    assert merged_readout["weight"].dtype == torch.float32
    assert torch.allclose(merged_readout["weight"], torch.full((4, 16), 5.0), atol=1e-5)

    meta = json.loads((out / DECISION_CONFIG_FILE).read_text(encoding="utf-8"))
    assert meta["calibration_temperature"] == 1.0
    assert "calibration_temperatures" not in meta


def test_merge_models_rejects_incompatible_decision_config_before_writing(tmp_path):
    ckpt_a = tmp_path / "a"
    ckpt_b = tmp_path / "b"
    out = tmp_path / "merged"
    _write_decision_checkpoint(ckpt_a, scale=1.0, readout_fill=1.0, attention_mode="noncausal_full_attention")
    _write_decision_checkpoint(ckpt_b, scale=2.0, readout_fill=2.0, attention_mode="bidirectional")

    with pytest.raises(ValueError, match="attention_mode"):
        merge_models([f"{ckpt_a}:0.5", f"{ckpt_b}:0.5"], str(out), method="linear", dtype="bfloat16", verbose=False)
    assert not out.exists()


def test_merge_models_prefers_contributor_decision_config_over_base_model(tmp_path):
    base = tmp_path / "base"
    ckpt_a = tmp_path / "a"
    ckpt_b = tmp_path / "b"
    out = tmp_path / "merged"
    _write_decision_checkpoint(base, scale=0.5, readout_fill=0.0, attention_mode="bidirectional")
    (base / DECISION_READOUT_FILE).unlink()
    _write_decision_checkpoint(ckpt_a, scale=1.0, readout_fill=2.0, attention_mode="noncausal_full_attention")
    _write_decision_checkpoint(ckpt_b, scale=2.0, readout_fill=4.0, attention_mode="noncausal_full_attention")

    merge_models(
        [f"{ckpt_a}:0.5", f"{ckpt_b}:0.5"],
        str(out),
        method="task_arithmetic",
        base_model=str(base),
        dtype="bfloat16",
        verbose=False,
    )
    meta = json.loads((out / DECISION_CONFIG_FILE).read_text(encoding="utf-8"))
    assert meta["attention_mode"] == "noncausal_full_attention"
    assert meta["calibration_temperature"] == 1.0


def _write_causal_base_checkpoint(path: Path, *, backbone_fill: float, lm_head_rows: torch.Tensor) -> None:
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "lm_head.weight":
                param.copy_(lm_head_rows)
            else:
                param.fill_(backbone_fill)
    model.save_pretrained(path, safe_serialization=True)
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_merge_models_decision_with_causal_base_projects_lm_head_and_preserves_norm(tmp_path):
    """Joint-readout WiSE-FT: merging a ``linear_readout`` DecisionModel with its pretrained CausalLM base maps
    ``model.*`` backbone keys, projects ``lm_head.weight[token_ids]`` into ``readout.weight``, and optionally restores
    per-row L2 norms to the trained readout."""
    dec_dir = tmp_path / "decision"
    base_dir = tmp_path / "causal_base"
    out_linear = tmp_path / "merged_linear"
    out_norm = tmp_path / "merged_norm"

    _write_decision_checkpoint(dec_dir, scale=2.0, readout_fill=0.0, readout_dtype=torch.float32)
    # Give decision readout orthogonal unit-scaled rows and explicit token_ids [3, 7, 11, 15].
    dec_ro = torch.zeros((4, 16), dtype=torch.float32)
    for i in range(4):
        dec_ro[i, i] = 2.0
    save_file({"weight": dec_ro}, str(dec_dir / DECISION_READOUT_FILE))
    meta = json.loads((dec_dir / DECISION_CONFIG_FILE).read_text(encoding="utf-8"))
    meta["token_ids"] = [3, 7, 11, 15]
    write_decision_config(str(dec_dir), meta)

    lm_head = torch.zeros((32, 16), dtype=torch.float32)
    for i, tid in enumerate([3, 7, 11, 15]):
        lm_head[tid, i + 4] = 2.0  # Orthogonal to dec_ro[i] so linear merge shrinks norm by sqrt(0.5^2 + 0.5^2).
    _write_causal_base_checkpoint(base_dir, backbone_fill=0.0, lm_head_rows=lm_head)

    merge_models(
        [f"{dec_dir}:0.5", f"{base_dir}:0.5"],
        str(out_linear),
        method="linear",
        dtype="float32",
        preserve_readout_norm=False,
        verbose=False,
    )
    ro_linear = load_file(str(out_linear / DECISION_READOUT_FILE))["weight"]
    expected_linear = 0.5 * dec_ro + 0.5 * lm_head[[3, 7, 11, 15]]
    assert torch.allclose(ro_linear, expected_linear, atol=1e-5)
    assert ro_linear.norm(dim=-1).mean().item() < dec_ro.norm(dim=-1).mean().item()
    # Backbone was merged 50/50 between 2.0 and 0.0 -> 1.0 under unprefixed DecisionModel keys.
    backbone_w = load_file(str(out_linear / "model.safetensors"))
    assert "lm_head.weight" not in backbone_w
    assert torch.allclose(
        backbone_w["embed_tokens.weight"], torch.ones_like(backbone_w["embed_tokens.weight"]), atol=1e-5
    )

    merge_models(
        [f"{dec_dir}:0.5", f"{base_dir}:0.5"],
        str(out_norm),
        method="linear",
        dtype="float32",
        preserve_readout_norm=True,
        verbose=False,
    )
    ro_norm = load_file(str(out_norm / DECISION_READOUT_FILE))["weight"]
    assert torch.allclose(ro_norm.norm(dim=-1), dec_ro.norm(dim=-1), atol=1e-5)
    # Direction matches the unnormalized linear merge exactly.
    cos = torch.nn.functional.cosine_similarity(ro_norm, expected_linear, dim=-1)
    assert torch.allclose(cos, torch.ones(4), atol=1e-5)


def test_merge_models_decision_with_causal_base_requires_token_ids(tmp_path):
    dec_dir = tmp_path / "decision"
    base_dir = tmp_path / "causal_base"
    out = tmp_path / "merged"
    _write_decision_checkpoint(dec_dir, scale=1.0, readout_fill=1.0)
    _write_causal_base_checkpoint(base_dir, backbone_fill=0.0, lm_head_rows=torch.ones((32, 16)))

    with pytest.raises(ValueError, match="token_ids"):
        merge_models([f"{dec_dir}:0.5", f"{base_dir}:0.5"], str(out), method="linear", dtype="float32", verbose=False)
    assert not out.exists()


def _write_composite_vlm_base_checkpoint(
    path: Path,
    *,
    backbone_fill: float,
    embed_rows: torch.Tensor,
    vision_fill: float = 0.0,
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    """Write a tied-embedding composite VLM base (Gemma4ForConditionalGeneration-style keys, no lm_head.weight)."""
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaModel(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        val = embed_rows.clone() if name == "embed_tokens.weight" else torch.full_like(param, backbone_fill)
        tensors[f"model.language_model.{name}"] = val
    tensors["model.vision_tower.encoder.weight"] = torch.full((8, 8), vision_fill, dtype=torch.float32)
    tensors["model.embed_vision.proj.weight"] = torch.full((16, 8), vision_fill, dtype=torch.float32)
    tensors["model.multi_modal_projector.linear.weight"] = torch.full((16, 8), vision_fill, dtype=torch.float32)
    if extra_tensors:
        tensors.update(extra_tensors)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    cfg.save_pretrained(path)
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")


def _write_composite_decision_checkpoint(
    path: Path,
    *,
    layout: str,
    scale: float,
    readout_rows: torch.Tensor,
    token_ids: list[int],
    vision_fill: float = 2.0,
) -> None:
    """Write a ``linear_readout`` DecisionModel under ``unprefixed``, ``language_model``, or ``composite`` layout."""
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaModel(cfg)
    prefix = "" if layout == "unprefixed" else "language_model."
    tensors = {f"{prefix}{name}": torch.full_like(param, scale) for name, param in model.named_parameters()}
    if layout == "composite":
        tensors["vision_tower.encoder.weight"] = torch.full((8, 8), vision_fill, dtype=torch.float32)
        tensors["embed_vision.proj.weight"] = torch.full((16, 8), vision_fill, dtype=torch.float32)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    cfg.save_pretrained(path)
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_file({"weight": readout_rows.detach().cpu()}, str(path / DECISION_READOUT_FILE))
    write_decision_config(
        str(path),
        {
            "mode": "linear_readout",
            "num_options": int(readout_rows.shape[0]),
            "hidden_size": int(readout_rows.shape[1]),
            "bias": False,
            "bidirectional_attention": True,
            "attention_mode": "noncausal_full_attention",
            "codes": ["A", "B", "C", "D"],
            "token_ids": token_ids,
            "calibration_temperature": 1.5,
        },
    )


@pytest.mark.parametrize("layout", ["composite", "language_model", "unprefixed"])
def test_merge_models_composite_tied_vlm_wiseft_preserves_ft_readout_norm(tmp_path, layout):
    """Composite tied-embedding VLM WiSE-FT maps ``model.language_model.embed_tokens.weight`` (and optional vision
    towers), excuses base-only media keys, and preserves ``||ft_readout||`` (never ``||base_embed||``)."""
    dec_dir = tmp_path / "decision"
    base_dir = tmp_path / "vlm_base"
    out_linear = tmp_path / "merged_linear"
    out_norm = tmp_path / "merged_norm"
    token_ids = [3, 7, 11, 15]

    ft_readout = torch.zeros((4, 16), dtype=torch.float32)
    for i in range(4):
        ft_readout[i, i] = 2.0  # ||ft_readout[i]|| == 2.0
    _write_composite_decision_checkpoint(
        dec_dir, layout=layout, scale=2.0, readout_rows=ft_readout, token_ids=token_ids, vision_fill=2.0
    )

    # Give tied base_embed a 5x larger norm (10.0) in orthogonal coordinates to mimic un-softcapped Gemma 4 embeddings.
    base_embed = torch.zeros((32, 16), dtype=torch.float32)
    for i, tid in enumerate(token_ids):
        base_embed[tid, i + 4] = 10.0  # ||base_embed[tid]|| == 10.0
    _write_composite_vlm_base_checkpoint(base_dir, backbone_fill=0.0, embed_rows=base_embed, vision_fill=0.0)

    merge_models(
        [f"{dec_dir}:0.65", f"{base_dir}:0.35"],
        str(out_linear),
        method="linear",
        dtype="float32",
        preserve_readout_norm=False,
        verbose=False,
    )
    expected_linear = 0.65 * ft_readout + 0.35 * base_embed[token_ids]
    ro_linear = load_file(str(out_linear / DECISION_READOUT_FILE))["weight"]
    assert torch.allclose(ro_linear, expected_linear, atol=1e-5)
    assert ro_linear.norm(dim=-1).mean().item() > ft_readout.norm(dim=-1).mean().item()

    backbone_w = load_file(str(out_linear / "model.safetensors"))
    assert "model.multi_modal_projector.linear.weight" not in backbone_w
    embed_key = "embed_tokens.weight" if layout == "unprefixed" else "language_model.embed_tokens.weight"
    expected_embed = 0.65 * torch.full_like(base_embed, 2.0) + 0.35 * base_embed
    assert torch.allclose(backbone_w[embed_key], expected_embed, atol=1e-5)
    if layout == "composite":
        assert torch.allclose(backbone_w["vision_tower.encoder.weight"], torch.full((8, 8), 1.3), atol=1e-5)
        assert torch.allclose(backbone_w["embed_vision.proj.weight"], torch.full((16, 8), 1.3), atol=1e-5)
    else:
        assert "vision_tower.encoder.weight" not in backbone_w
        assert "model.vision_tower.encoder.weight" not in backbone_w

    merge_models(
        [f"{dec_dir}:0.65", f"{base_dir}:0.35"],
        str(out_norm),
        method="linear",
        dtype="float32",
        preserve_readout_norm=True,
        verbose=False,
    )
    ro_norm = load_file(str(out_norm / DECISION_READOUT_FILE))["weight"]
    # Norm must match ||ft_readout|| (2.0), strictly NOT ||base_embed|| (10.0).
    assert torch.allclose(ro_norm.norm(dim=-1), ft_readout.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(ro_norm.norm(dim=-1), base_embed[token_ids].norm(dim=-1), atol=1.0)
    cos = torch.nn.functional.cosine_similarity(ro_norm, expected_linear, dim=-1)
    assert torch.allclose(cos, torch.ones(4), atol=1e-5)


@pytest.mark.parametrize(
    "unexpected_key",
    ["model.unexpected_extra.weight", "model.language_model.unexpected_extra.weight"],
)
def test_merge_models_composite_vlm_rejects_unexpected_extra_keys(tmp_path, unexpected_key):
    """Any unmapped key outside lm_head and composite vision/audio/projector towers must fail loud before writing."""
    dec_dir = tmp_path / "decision"
    base_dir = tmp_path / "vlm_base"
    out = tmp_path / "merged"
    token_ids = [3, 7, 11, 15]

    _write_composite_decision_checkpoint(
        dec_dir, layout="language_model", scale=1.0, readout_rows=torch.ones((4, 16)), token_ids=token_ids
    )
    _write_composite_vlm_base_checkpoint(
        base_dir,
        backbone_fill=0.0,
        embed_rows=torch.ones((32, 16)),
        extra_tensors={unexpected_key: torch.ones((4, 4))},
    )

    with pytest.raises(ValueError, match="unexpected tensor"):
        merge_models(
            [f"{dec_dir}:0.65", f"{base_dir}:0.35"], str(out), method="linear", dtype="float32", verbose=False
        )
    assert not out.exists()


@pytest.mark.parametrize("method", ["task_arithmetic", "ties"])
def test_merge_models_bias_true_decision_with_causal_base_task_arithmetic_and_ties(tmp_path, method: str):
    """Merging ``bias=True`` DecisionModels against a CausalLM ``--base_model`` under ``task_arithmetic``/``ties``
    treats the base readout bias as zero rather than raising ``KeyError: 'base'``."""
    base_dir = tmp_path / "causal_base"
    dec_a = tmp_path / "dec_a"
    dec_b = tmp_path / "dec_b"
    out = tmp_path / f"merged_{method}"
    token_ids = [3, 7, 11, 15]

    lm_head = torch.full((32, 16), 1.0, dtype=torch.float32)
    _write_causal_base_checkpoint(base_dir, backbone_fill=1.0, lm_head_rows=lm_head)

    for ckpt_dir, scale, w_fill, b_vals in (
        (dec_a, 2.0, 3.0, [0.4, -0.2, 0.8, 0.0]),
        (dec_b, 4.0, 5.0, [0.6, -0.4, 0.2, 1.0]),
    ):
        _write_decision_checkpoint(ckpt_dir, scale=scale, readout_fill=w_fill, readout_dtype=torch.float32)
        ro_tensors = {
            "weight": torch.full((4, 16), w_fill, dtype=torch.float32),
            "bias": torch.tensor(b_vals, dtype=torch.float32),
        }
        save_file(ro_tensors, str(ckpt_dir / DECISION_READOUT_FILE))
        meta = json.loads((ckpt_dir / DECISION_CONFIG_FILE).read_text(encoding="utf-8"))
        meta["bias"] = True
        meta["token_ids"] = token_ids
        write_decision_config(str(ckpt_dir), meta)

    knobs = {"density": 1.0, "lambda": 1.0} if method == "ties" else None
    merge_models(
        [f"{dec_a}:0.5", f"{dec_b}:0.5"],
        str(out),
        method=method,
        base_model=str(base_dir),
        knobs=knobs,
        dtype="float32",
        verbose=False,
    )
    merged_ro = load_file(str(out / DECISION_READOUT_FILE))
    assert "weight" in merged_ro and "bias" in merged_ro
    if method == "task_arithmetic":
        # base_w=1.0, delta_a=2.0*0.5=1.0, delta_b=4.0*0.5=2.0 -> 4.0; base_b=0.0 -> 0.5*b_a + 0.5*b_b
        assert torch.allclose(merged_ro["weight"], torch.full((4, 16), 4.0), atol=1e-5)
        expected_bias = torch.tensor([0.5, -0.3, 0.5, 0.5], dtype=torch.float32)
        assert torch.allclose(merged_ro["bias"], expected_bias, atol=1e-5)
    else:
        assert torch.all(torch.isfinite(merged_ro["weight"]))
        assert torch.all(torch.isfinite(merged_ro["bias"]))
        # All positive/negative signs agree across dec_a and dec_b for indices 0, 1, 2 -> mean of weighted deltas.
        expected_ties_bias = torch.tensor([0.25, -0.15, 0.25, 0.5], dtype=torch.float32)
        assert torch.allclose(merged_ro["bias"], expected_ties_bias, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
