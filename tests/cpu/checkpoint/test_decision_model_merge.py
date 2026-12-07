"""CPU tests for decision ``readout.safetensors`` & ``decision_config.json`` merging in ``model_merge``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaModel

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
