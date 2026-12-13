"""Decision-model linear readout head, backbone container and ``decision_config.json`` sidecar I/O."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

from halo.checkpoint.atomic import save_safetensors_file, staged_file
from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE, SAFETENSORS_METADATA
from halo.models.attention.bidirectional import (
    BIDIRECTIONAL_ATTENTION_MODES,
    BidirectionalAttentionMode,
    config_declares_full_bidirectional,
)
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import hidden_state_backbone

DECISION_MAX_OPTIONS = 255

ResolvedReadoutMode = Literal["lm_head", "linear_readout"]
RESOLVED_READOUT_MODES: tuple[str, ...] = get_args(ResolvedReadoutMode)


@dataclass(frozen=True)
class DecisionReadoutSpec:
    """Resolved readout geometry, attention mode and calibration settings for a decision checkpoint."""

    mode: ResolvedReadoutMode
    num_options: int
    hidden_size: int
    bias: bool = False
    bidirectional_attention: bool = False
    calibration_temperature: float = 1.0
    calibration_temperatures: dict[str, float] | None = None
    codes: tuple[str, ...] = ()
    token_ids: tuple[int, ...] = ()
    attention_mode: BidirectionalAttentionMode | None = None


def head_state_mismatch(
    saved: Mapping[str, torch.Tensor],
    live: Mapping[str, torch.Tensor],
    path: str | Path,
    *,
    artifact_name: str,
    module_name: str,
) -> str | None:
    """Return an error describing key or shape drift between ``saved`` and ``live``, or ``None`` if compatible."""
    missing = sorted(set(live) - set(saved))
    unexpected = sorted(set(saved) - set(live))
    mismatched = [
        f"{key} has shape {tuple(saved[key].shape)}, expected {tuple(live[key].shape)}"
        for key in sorted(set(live) & set(saved))
        if tuple(saved[key].shape) != tuple(live[key].shape)
    ]
    if not (missing or unexpected or mismatched):
        return None
    parts = []
    if missing:
        parts.append(f"missing keys={missing}")
    if unexpected:
        parts.append(f"unexpected keys={unexpected}")
    if mismatched:
        parts.append(f"shape mismatches={mismatched}")
    return f"{artifact_name} at {path} does not match live {module_name} ({'; '.join(parts)})."


class DecisionReadoutHead(nn.Linear):
    """Linear readout projecting hidden states to option logits with flat ``weight``/``bias`` keys matching
    ``readout.safetensors``."""

    def __init__(
        self,
        hidden_size: int,
        num_options: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if hidden_size <= 0:
            raise ValueError(f"DecisionReadoutHead requires hidden_size > 0, got {hidden_size}")
        if num_options <= 0:
            raise ValueError(f"DecisionReadoutHead requires num_options > 0, got {num_options}")
        super().__init__(hidden_size, num_options, bias=bias, device=device, dtype=dtype)

    @property
    def hidden_size(self) -> int:
        return self.in_features

    @property
    def num_options(self) -> int:
        return self.out_features

    def load_weights(self, path: str | Path) -> None:
        """Load readout weights from ``path`` (file or checkpoint directory), failing loud on key or shape drift."""
        target = Path(path)
        if target.is_dir():
            target = target / DECISION_READOUT_FILE
        tensors = load_file(os.fspath(target), device="cpu")
        expected = self.state_dict()
        mismatch = head_state_mismatch(
            tensors, expected, target, artifact_name=target.name, module_name="DecisionReadoutHead"
        )
        if mismatch is not None:
            raise ValueError(mismatch)
        aligned = {key: tensors[key].to(device=cur.device, dtype=cur.dtype) for key, cur in expected.items()}
        self.load_state_dict(aligned, strict=True)

    def save_weights(self, path: str | Path) -> None:
        """Persist readout weights to ``path`` (file or checkpoint directory) as ``safetensors``."""
        target = Path(path)
        if target.is_dir():
            target = target / DECISION_READOUT_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {name: tensor.detach().contiguous().cpu() for name, tensor in self.state_dict().items()}
        save_safetensors_file(tensors, target, metadata=SAFETENSORS_METADATA)


class DecisionModel(nn.Module):
    """Container pairing a backbone with a :class:`DecisionReadoutHead` while exposing the backbone's HF contract."""

    _toolkit_inner_model_attr = "backbone"

    def __init__(self, backbone: nn.Module, readout: DecisionReadoutHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.readout = readout

    @property
    def config(self) -> Any:
        return self.backbone.config

    @property
    def _device_mesh(self) -> Any:
        return getattr(self.backbone, "_device_mesh", None)

    @property
    def is_activation_checkpointing(self) -> bool:
        flag = getattr(self.backbone, "is_activation_checkpointing", None)
        if flag is not None:
            return bool(flag)
        return bool(getattr(self.backbone, "is_gradient_checkpointing", False))

    @property
    def is_gradient_checkpointing(self) -> bool:
        return self.is_activation_checkpointing

    def add_model_tags(self, tags: Any) -> None:
        adder = getattr(self.backbone, "add_model_tags", None)
        if callable(adder):
            adder(tags)

    def activation_checkpointing_enable(self, *args: Any, **kwargs: Any) -> None:
        enabler = getattr(self.backbone, "activation_checkpointing_enable", None)
        if callable(enabler):
            enabler(*args, **kwargs)
        else:
            self.backbone.gradient_checkpointing_enable(*args, **kwargs)

    def activation_checkpointing_disable(self) -> None:
        disabler = getattr(self.backbone, "activation_checkpointing_disable", None)
        if callable(disabler):
            disabler()
        else:
            self.backbone.gradient_checkpointing_disable()

    def gradient_checkpointing_enable(self, *args: Any, **kwargs: Any) -> None:
        self.backbone.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.backbone.gradient_checkpointing_disable()

    def get_input_embeddings(self) -> nn.Module | None:
        getter = getattr(self.backbone, "get_input_embeddings", None)
        return getter() if callable(getter) else None

    def get_output_embeddings(self) -> nn.Module | None:
        getter = getattr(self.backbone, "get_output_embeddings", None)
        return getter() if callable(getter) else None

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        tier = getattr(self.backbone, "tie_weights", None)
        if callable(tier):
            tier(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.backbone(*args, **kwargs)


def read_decision_config(source_dir: str) -> dict[str, Any] | None:
    """Read ``decision_config.json`` from ``source_dir``, or ``None`` if absent."""
    if not source_dir or not os.path.isdir(source_dir):
        return None
    path = os.path.join(source_dir, DECISION_CONFIG_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(payload).__name__}.")
    return payload


def write_decision_config(output_dir: str, metadata: dict[str, Any]) -> str:
    """Atomically write ``decision_config.json`` into ``output_dir`` and return its path."""
    os.makedirs(output_dir, exist_ok=True)
    with staged_file(output_dir, DECISION_CONFIG_FILE, durable=False) as staged:
        staged.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return os.path.join(output_dir, DECISION_CONFIG_FILE)


def _inspect_readout_file(readout_path: str) -> tuple[int, int, bool]:
    with safe_open(readout_path, framework="pt", device="cpu") as fh:
        keys = set(fh.keys())
        if "weight" not in keys:
            raise ValueError(f"{readout_path} does not contain a 'weight' tensor (keys={sorted(keys)}).")
        shape = fh.get_slice("weight").get_shape()
        if len(shape) != 2:
            raise ValueError(f"{readout_path} 'weight' must be 2-D, got shape {tuple(shape)}.")
        return int(shape[0]), int(shape[1]), "bias" in keys


def _parse_calibration_temperatures(raw: Any) -> dict[str, float] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    parsed: dict[str, float] = {}
    for key, val in raw.items():
        temp = float(val)
        if not math.isfinite(temp) or temp <= 0:
            raise ValueError(f"calibration_temperatures[{key!r}] must be finite and > 0, got {val!r}.")
        parsed[str(key)] = temp
    return parsed


def resolve_decision_readout_spec(
    source_dir: str,
    model_config: Any,
    *,
    readout_mode: str = "auto",
    num_options: int | None = None,
    bidirectional_attention: bool | None = None,
) -> DecisionReadoutSpec:
    """Derive a :class:`DecisionReadoutSpec` from checkpoint sidecars, ``model_config`` and explicit overrides."""
    valid_modes = ("auto", *RESOLVED_READOUT_MODES)
    if readout_mode not in valid_modes:
        raise ValueError(f"Unsupported readout_mode {readout_mode!r}; expected one of {valid_modes}.")

    decision_meta = read_decision_config(source_dir) or {}
    readout_path = os.path.join(source_dir, DECISION_READOUT_FILE) if source_dir and os.path.isdir(source_dir) else ""
    has_readout_file = bool(readout_path and os.path.isfile(readout_path))
    file_num_options, file_hidden_size, file_has_bias = (
        _inspect_readout_file(readout_path) if has_readout_file else (None, None, None)
    )

    mode: ResolvedReadoutMode
    if readout_mode == "lm_head" or readout_mode == "linear_readout":
        mode = readout_mode
    elif decision_meta.get("mode") in RESOLVED_READOUT_MODES:
        mode = decision_meta["mode"]
    elif has_readout_file:
        mode = "linear_readout"
    else:
        mode = "lm_head"

    raw_hidden = get_config_field(model_config, "hidden_size") if model_config is not None else None
    if raw_hidden is None:
        raw_hidden = decision_meta.get("hidden_size", file_hidden_size)
    if raw_hidden is None or int(raw_hidden) <= 0:
        raise ValueError("Could not determine a positive hidden_size from model_config or decision sidecars.")
    hidden_size = int(raw_hidden)

    raw_codes = decision_meta.get("codes") or decision_meta.get("option_labels") or ()
    codes = tuple(str(code) for code in raw_codes)
    raw_token_ids = decision_meta.get("token_ids") or decision_meta.get("option_token_ids") or ()
    token_ids = tuple(int(tid) for tid in raw_token_ids)

    raw_bias = decision_meta.get("bias")
    bias = bool(raw_bias) if raw_bias is not None else bool(file_has_bias)

    raw_attn_mode = decision_meta.get("attention_mode")
    attention_mode: BidirectionalAttentionMode | None = None
    if raw_attn_mode is not None:
        attn_mode_str = str(raw_attn_mode)
        if attn_mode_str == "bidirectional" or attn_mode_str == "noncausal_full_attention":
            attention_mode = attn_mode_str
        else:
            raise ValueError(
                f"Unsupported attention_mode={attn_mode_str!r} in {DECISION_CONFIG_FILE}; "
                f"expected one of {BIDIRECTIONAL_ATTENTION_MODES}."
            )

    raw_temp = decision_meta.get("calibration_temperature", decision_meta.get("temperature", 1.0))
    calibration_temperature = float(raw_temp)
    if not math.isfinite(calibration_temperature) or calibration_temperature <= 0:
        raise ValueError(f"calibration_temperature must be finite and > 0, got {raw_temp!r}.")
    calibration_temperatures = _parse_calibration_temperatures(decision_meta.get("calibration_temperatures"))

    resolved_options = num_options
    if resolved_options is None:
        if mode == "linear_readout" and file_num_options is not None:
            resolved_options = file_num_options
        elif decision_meta.get("num_options") is not None:
            resolved_options = int(decision_meta["num_options"])
        elif codes:
            resolved_options = len(codes)
        elif token_ids:
            resolved_options = len(token_ids)
        else:
            resolved_options = DECISION_MAX_OPTIONS
    if resolved_options <= 0:
        raise ValueError(f"num_options must be positive, got {resolved_options}.")

    if bidirectional_attention is not None:
        resolved_bidirectional = bool(bidirectional_attention)
    elif decision_meta.get("bidirectional_attention") is not None:
        resolved_bidirectional = bool(decision_meta["bidirectional_attention"])
    else:
        resolved_bidirectional = attention_mode is not None or config_declares_full_bidirectional(model_config)

    return DecisionReadoutSpec(
        mode=mode,
        num_options=int(resolved_options),
        hidden_size=hidden_size,
        bias=bias,
        bidirectional_attention=resolved_bidirectional,
        calibration_temperature=calibration_temperature,
        calibration_temperatures=calibration_temperatures,
        codes=codes,
        token_ids=token_ids,
        attention_mode=attention_mode,
    )


def resolve_readout_backbone(backbone: nn.Module) -> nn.Module:
    """Resolve the hidden-state module for a decision backbone (peeling PEFT and composite wrappers when present)."""
    if hasattr(backbone, "base_model"):
        resolved = hidden_state_backbone(backbone)
        if resolved is not None:
            return resolved
    return backbone
