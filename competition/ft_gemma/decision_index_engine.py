"""Custom apolinario/decision-index Engine adapter for Halo DecisionModel checkpoints."""

from __future__ import annotations

import gc
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from halo.data.collators.decision import DecisionDataCollator
from halo.data.decision_protocol import (
    build_default_option_codes,
    encode_decision_rows,
    normalize_question_options,
    resolve_option_tokens,
    resolve_question_type,
)
from halo.model_loading.decision import load_decision_model
from halo.models.decision.readout import DecisionModel, resolve_readout_backbone

try:
    from decision_index.engines.base import Engine, Unsupported
except ImportError:

    class Unsupported(RuntimeError):
        """Fallback raised when decision_index is not installed."""

    class Engine:
        """Minimal fallback matching decision_index.engines.base.Engine."""

        name = "engine"
        provenance: dict[str, Any] = {}
        latency = "In-process request wall time including prompt construction; excludes model loading."

        def __init__(self, **options: Any) -> None:
            self.options = options

        def warmup(self) -> None:
            """Warm up model state before timed evaluation."""

        def runtime(self) -> dict[str, Any]:
            """Return engine runtime metadata."""
            return {}

        def synchronize(self) -> None:
            """Synchronize accelerator work before timing boundaries."""

        def close(self) -> None:
            """Release engine resources."""


def _stringify_state(state: Any) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def _softmax(logits: Sequence[float], temperature: float) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    exps = np.exp(arr - np.max(arr))
    return exps / np.sum(exps)


def _numeric_level(key: str, idx: int) -> float:
    try:
        return float(key)
    except ValueError:
        return float(idx)


class HaloDecisionEngine(Engine):
    """Single-pass bidirectional Halo DecisionModel engine for official Decision Index 0.4.1 evaluation."""

    name = "halo-decision"
    provenance = {"framework": "halo", "readout": "linear_readout", "single_pass": True}
    latency = "In-process single-pass forward time including prompt encoding; excludes model loading."

    def __init__(
        self,
        model: str = "pinkmeme/gemma-4-26b-a4b-decision",
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        max_length: int | str = 4096,
        batch_size: int | str = 8,
        temperature: float | str | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            model=model,
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
            max_length=max_length,
            batch_size=batch_size,
            temperature=temperature,
            **options,
        )
        self.model_id = str(model)
        self.device = torch.device(str(device))
        self.dtype_name = str(dtype)
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.temperature_override = float(temperature) if temperature is not None else None
        torch_dtype = getattr(torch, self.dtype_name) if self.device.type == "cuda" else torch.float32
        attn = None if str(attn_implementation).lower() == "auto" else str(attn_implementation)

        self.model, self.tokenizer, self.spec = load_decision_model(
            self.model_id,
            dtype=torch_dtype,
            device=self.device,
            attn_implementation=attn,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.spec.mode == "lm_head":
            self.codes, self.code_token_ids = resolve_option_tokens(self.spec, self.tokenizer)
        else:
            self.codes = self.spec.codes or build_default_option_codes(self.spec.num_options)
            self.code_token_ids = ()
        self._backbone = (
            resolve_readout_backbone(self.model.backbone) if isinstance(self.model, DecisionModel) else None
        )
        self._collator = DecisionDataCollator(self.tokenizer, pad_to_multiple_of=8, padding_side="right")

    def _slot_temperature(self, q_type: str) -> float:
        if self.temperature_override is not None:
            return self.temperature_override
        if self.spec.calibration_temperatures:
            return float(
                self.spec.calibration_temperatures.get(q_type, self.spec.calibration_temperatures.get("global", 1.0))
            )
        return float(self.spec.calibration_temperature)

    @torch.inference_mode()
    def _forward_features(self, features: Sequence[dict[str, Any]]) -> list[list[float]]:
        logits_out: list[list[float]] = []
        for start in range(0, len(features), self.batch_size):
            batch = self._collator(list(features[start : start + self.batch_size]))
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            slot_pos = batch["slot_positions"][:, 0].to(self.device)
            if isinstance(self.model, DecisionModel) and self._backbone is not None:
                hidden = self._backbone(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                ).last_hidden_state
                slot_h = hidden[torch.arange(hidden.size(0), device=self.device), slot_pos]
                raw = self.model.readout(slot_h.to(self.model.readout.weight.dtype)).float()
            else:
                out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                raw = out.logits[torch.arange(out.logits.size(0), device=self.device), slot_pos].float()
            for b_idx in range(raw.size(0)):
                k = int(batch["option_mask"][b_idx, 0].sum().item())
                idx_t = batch["option_ids"][b_idx, 0, :k].to(self.device)
                logits_out.append(raw[b_idx].index_select(0, idx_t).cpu().tolist())
        return logits_out

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], None]:
        """Evaluate typed questions against ``state`` and return the Decision Index response payload."""
        state_text = _stringify_state(state)
        opt_ids = self.code_token_ids if self.spec.mode == "lm_head" else None
        features: list[dict[str, Any]] = []
        meta: list[tuple[str, str, list[str]]] = []

        for q_id, raw_q in questions.items():
            try:
                q_type = resolve_question_type(raw_q)
                option_keys, _ = normalize_question_options(raw_q)
            except ValueError as exc:
                raise Unsupported(f"Unsupported question {q_id!r}: {exc}") from exc
            if len(option_keys) > len(self.codes):
                raise Unsupported(
                    f"Question {q_id!r} has {len(option_keys)} options, exceeding model limit {len(self.codes)}."
                )
            encoded = encode_decision_rows(
                {"state": state_text, "questions": {q_id: dict(raw_q)}, "targets": {}},
                tokenizer=self.tokenizer,
                codes=self.codes,
                max_length=self.max_length,
                state_field="state",
                questions_field="questions",
                targets_field="targets",
                option_token_ids=opt_ids,
            )
            if not encoded:
                raise Unsupported(f"Prompt for question {q_id!r} exceeded max_length={self.max_length}.")
            features.append(encoded[0])
            meta.append((str(q_id), q_type, option_keys))

        raw_logits = self._forward_features(features)
        answers: dict[str, dict[str, Any]] = {}
        for (q_id, q_type, option_keys), logits in zip(meta, raw_logits, strict=True):
            probs = _softmax(logits, self._slot_temperature(q_type))
            if q_type == "noul":
                answers[q_id] = {"type": "noul", "noul": float(probs[1])}
            elif q_type == "score":
                expected = sum(
                    _numeric_level(k, i) * float(p) for i, (k, p) in enumerate(zip(option_keys, probs, strict=True))
                )
                answers[q_id] = {
                    "type": "score",
                    "score": float(expected),
                    "probabilities": {k: float(p) for k, p in zip(option_keys, probs, strict=True)},
                }
            else:
                best_idx = int(np.argmax(probs))
                answers[q_id] = {
                    "type": "choice",
                    "choice": option_keys[best_idx],
                    "probabilities": {k: float(p) for k, p in zip(option_keys, probs, strict=True)},
                }

        return {"model": self.model_id, "answers": answers}, None

    def warmup(self) -> None:
        """Run one tiny binary warmup request to initialize CUDA kernels."""
        self("Warmup state.", {"warmup": {"type": "noul", "instructions": "Is this a warmup?"}})
        self.synchronize()

    def runtime(self) -> dict[str, Any]:
        """Return model, device, dtype, and readout geometry metadata."""
        return {
            "model": self.model_id,
            "device": str(self.device),
            "dtype": self.dtype_name,
            "readout_mode": self.spec.mode,
            "num_options": self.spec.num_options,
            "bidirectional_attention": self.spec.bidirectional_attention,
            "attention_mode": self.spec.attention_mode,
            "max_length": self.max_length,
        }

    def synchronize(self) -> None:
        """Synchronize CUDA stream for accurate wall-time latency measurement."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def close(self) -> None:
        """Release model weights and clear CUDA cache."""
        self.model = None
        self._backbone = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
