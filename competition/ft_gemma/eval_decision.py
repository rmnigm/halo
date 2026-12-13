#!/usr/bin/env python3
"""OpenDecisions, JevBench, and offline K=150 smoke evaluator for Gemma-4 Halo decision checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE  # noqa: E402
from halo.data.collators.decision import DecisionDataCollator  # noqa: E402
from halo.data.decision_protocol import (  # noqa: E402
    build_default_option_codes,
    discover_single_token_codes,
    encode_decision_rows,
    resolve_option_tokens,
)
from halo.model_loading.decision import download_decision_sidecars, load_decision_model  # noqa: E402
from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: E402
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402
from halo.model_loading.model_preparation import (  # noqa: E402
    apply_family_patches,
    auto_load_model,
    resolve_build_config,
)
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer  # noqa: E402
from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: E402
from halo.models.attention.selection import resolve_attn_implementation  # noqa: E402
from halo.models.decision.readout import (  # noqa: E402
    DECISION_MAX_OPTIONS,
    DecisionModel,
    DecisionReadoutSpec,
    resolve_readout_backbone,
)

DEFAULT_HF_SUITES: dict[str, tuple[tuple[str, str | None], ...]] = {
    "opendecisions": (("jgeuter/OpenDecisions", None),),
    "jevbench": (("JevBench/jevbench", "questions"), ("JevBench/jevbench", None), ("tasksource/jevbench", None)),
}
QUESTION_TYPES: tuple[str, ...] = ("choice", "noul", "score")
ZERO_SHOT_SYSTEM_PROMPT = (
    "Read the state and answer the question by outputting ONLY the single option code with no explanation."
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LoadedDecisionModel:
    """Loaded Halo decision checkpoint with resolved readout spec and option codes."""

    model: Any
    tokenizer: Any
    spec: DecisionReadoutSpec
    codes: tuple[str, ...]
    code_token_ids: tuple[int, ...]
    device: torch.device


@dataclass(frozen=True, slots=True, kw_only=True)
class LoadedCausalModel:
    """Loaded base causal LM for zero-shot baseline comparison."""

    model: Any
    tokenizer: Any
    codes: tuple[str, ...]
    code_tensor: torch.Tensor
    device: torch.device


def softmax_probs(logits: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax probabilities at ``temperature``."""
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    exps = np.exp(arr - np.max(arr))
    return exps / np.sum(exps)


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, *, num_bins: int = 15) -> float:
    """Compute equal-width expected calibration error across ``num_bins`` bins."""
    if confidences.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = float(confidences.size)
    for idx in range(num_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if idx == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correctness[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def compute_macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute unweighted macro-F1 across observed classes."""
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return 0.0
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def compute_risk_metrics(
    confidences: np.ndarray, correctness: np.ndarray, *, target_risk: float = 0.05
) -> tuple[float, float]:
    """Return ``(aurc, cov_at_target_risk)`` sorted by descending confidence."""
    if confidences.size == 0:
        return 0.0, 0.0
    order = np.argsort(-confidences, kind="mergesort")
    risks = np.cumsum(1.0 - correctness[order]) / np.arange(1, confidences.size + 1, dtype=np.float64)
    valid = np.flatnonzero(risks <= target_risk)
    cov = float((int(valid[-1]) + 1) / confidences.size) if valid.size else 0.0
    return float(np.mean(risks)), cov


def slot_temperature(q_type: str, spec: DecisionReadoutSpec | None, *, override: float | None = None) -> float:
    """Resolve the calibration temperature for ``q_type``."""
    if override is not None:
        return float(override)
    if spec is None:
        return 1.0
    if spec.calibration_temperatures:
        return float(spec.calibration_temperatures.get(q_type, spec.calibration_temperatures.get("global", 1.0)))
    return float(spec.calibration_temperature)


def compute_suite_metrics(
    slot_records: Sequence[Mapping[str, Any]],
    *,
    spec: DecisionReadoutSpec | None = None,
    temperature_override: float | None = None,
) -> dict[str, Any]:
    """Compute accuracy, chance-corrected accuracy, macro-F1, NLL, Brier, ECE-15, and AURC."""
    if not slot_records:
        return {"n_slots": 0, "accuracy": 0.0}
    y_true: list[int] = []
    y_pred: list[int] = []
    confs: list[float] = []
    corrects: list[float] = []
    cc_scores: list[float] = []
    nlls: list[float] = []
    briers: list[float] = []
    by_type: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for rec in slot_records:
        q_type = str(rec["q_type"])
        temp = slot_temperature(q_type, spec, override=temperature_override)
        probs = softmax_probs(rec["logits"], temperature=temp)
        label = int(rec["label"])
        pred = int(np.argmax(probs))
        is_corr = 1.0 if pred == label else 0.0
        chance = 1.0 / max(2, len(probs))
        y_true.append(label)
        y_pred.append(pred)
        confs.append(float(probs[pred]))
        corrects.append(is_corr)
        cc_scores.append((is_corr - chance) / (1.0 - chance))
        nlls.append(-math.log(max(float(probs[label]), 1e-12)))
        one_hot = np.zeros_like(probs)
        one_hot[label] = 1.0
        briers.append(float(np.sum((probs - one_hot) ** 2)))
        by_type[q_type].append((label, pred))

    conf_arr = np.asarray(confs, dtype=np.float64)
    corr_arr = np.asarray(corrects, dtype=np.float64)
    aurc, cov5 = compute_risk_metrics(conf_arr, corr_arr, target_risk=0.05)
    out: dict[str, Any] = {
        "n_slots": len(slot_records),
        "accuracy": float(np.mean(corrects)),
        "chance_corrected_accuracy": float(np.mean(cc_scores)),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "nll": float(np.mean(nlls)),
        "brier": float(np.mean(briers)),
        "ece_15": compute_ece(conf_arr, corr_arr, num_bins=15),
        "aurc": aurc,
        "cov_at_5pct_err": cov5,
    }
    for q_type in QUESTION_TYPES:
        pairs = by_type.get(q_type, [])
        if pairs:
            out[f"{q_type}_accuracy"] = float(np.mean([1.0 if t == p else 0.0 for t, p in pairs]))
            out[f"{q_type}_n"] = len(pairs)
    return out


def _normalize_state_text(raw_state: Any) -> str:
    if raw_state is None:
        return ""
    if isinstance(raw_state, str):
        return raw_state.strip()
    if isinstance(raw_state, (Mapping, list)):
        return json.dumps(raw_state, ensure_ascii=False).strip() if raw_state else ""
    return str(raw_state).strip()


def _format_option_sequence(raw_opts: Sequence[Any]) -> tuple[list[str], list[str]]:
    opts: list[str] = []
    option_ids: list[str] = []
    for item in raw_opts:
        if isinstance(item, Mapping):
            oid = str(item.get("id") or item.get("key") or item.get("label") or "").strip()
            desc = str(item.get("description") or item.get("text") or "").strip()
            option_ids.append(oid or desc)
            opts.append(f"{oid}: {desc}" if oid and desc else (oid or desc))
        else:
            text = str(item)
            option_ids.append(text)
            opts.append(text)
    return opts, option_ids


def _extract_question_entries(raw: Mapping[str, Any]) -> list[tuple[str, dict[str, Any], Any]]:
    raw_qs = raw.get("questions")
    raw_targets = raw.get("targets") if "targets" in raw else raw.get("answers")
    if raw_qs:
        seq = (
            [(str(k), v) for k, v in raw_qs.items()]
            if isinstance(raw_qs, Mapping)
            else [(str(v.get("id", qi)) if isinstance(v, Mapping) else str(qi), v) for qi, v in enumerate(raw_qs)]
            if isinstance(raw_qs, Sequence) and not isinstance(raw_qs, str)
            else []
        )
        entries: list[tuple[str, dict[str, Any], Any]] = []
        for qi, (q_id, raw_q_item) in enumerate(seq):
            if not isinstance(raw_q_item, Mapping):
                continue
            q = dict(raw_q_item)
            raw_t = q.get("label")
            if raw_t is None and isinstance(raw_targets, Mapping):
                raw_t = raw_targets.get(q_id)
            elif (
                raw_t is None
                and isinstance(raw_targets, Sequence)
                and not isinstance(raw_targets, str)
                and qi < len(raw_targets)
            ):
                raw_t = raw_targets[qi]
            if raw_t is None:
                raw_t = q.get("target", q.get("answer"))
            entries.append((q_id, q, raw_t))
        return entries

    raw_q = raw.get("question")
    if isinstance(raw_q, str):
        try:
            raw_q = json.loads(raw_q)
        except json.JSONDecodeError:
            raw_q = None
    if isinstance(raw_q, Mapping):
        q = dict(raw_q)
        if "labels" not in q and raw.get("labels") is not None:
            q["labels"] = raw["labels"]
        raw_t = next(
            (v for v in (raw.get("expected"), q.get("label"), raw.get("label"), raw.get("gold")) if v is not None),
            None,
        )
        return [(str(q.get("id") or raw.get("question_key") or "q0"), q, raw_t)]

    if raw.get("type") is not None and any(
        k in raw for k in ("gold", "expected", "label", "instructions", "instruction", "options", "levels")
    ):
        raw_gold = raw.get("gold")
        if raw_gold is not None and str(raw_gold).strip().lower() == "unknown":
            return []
        raw_t = raw_gold if raw_gold is not None else raw.get("expected", raw.get("label"))
        return [(str(raw.get("question_key") or "q0"), dict(raw), raw_t)]
    return []


def _resolve_options(q: Mapping[str, Any], q_type: str) -> tuple[list[str], list[str]]:
    raw_opts = q.get("options")
    raw_levels = q.get("levels")
    raw_crit = q.get("criteria")
    raw_labels = q.get("labels")

    if q_type == "noul":
        if isinstance(raw_opts, Sequence) and not isinstance(raw_opts, str) and len(raw_opts) == 2:
            return _format_option_sequence(raw_opts)
        if isinstance(raw_crit, Mapping):
            opts = [
                str(raw_crit.get("false", raw_crit.get(False, "No / false"))),
                str(raw_crit.get("true", raw_crit.get(True, "Yes / true"))),
            ]
            return opts, ["false", "true"]
        return ["No / false", "Yes / true"], ["false", "true"]
    if isinstance(raw_opts, Sequence) and not isinstance(raw_opts, str) and raw_opts:
        return _format_option_sequence(raw_opts)
    if isinstance(raw_levels, Sequence) and not isinstance(raw_levels, str) and raw_levels:
        opts = [str(lv) for lv in raw_levels]
        return opts, [str(i) for i in range(len(opts))]
    if isinstance(raw_crit, Mapping) and raw_crit:
        crit_by_str = {str(k): v for k, v in raw_crit.items()}
        keys = (
            [str(k) for k in raw_labels]
            if isinstance(raw_labels, Sequence) and not isinstance(raw_labels, str) and raw_labels
            else list(crit_by_str.keys())
        )
        opts = [f"{k}: {crit_by_str[k]}" if crit_by_str.get(k) is not None else k for k in keys]
        return opts, keys
    if isinstance(raw_crit, Sequence) and not isinstance(raw_crit, str) and raw_crit:
        opts = [str(o) for o in raw_crit]
        return opts, [str(i) for i in range(len(opts))]
    return [], []


def _resolve_label(raw_t: Any, q_type: str, opts: Sequence[str], option_ids: Sequence[str]) -> int | None:
    if raw_t is None or not opts:
        return None
    if isinstance(raw_t, bool):
        lbl = 1 if raw_t else 0
    elif isinstance(raw_t, int):
        lbl = raw_t
    else:
        s_t = str(raw_t).strip()
        low = s_t.lower()
        if not s_t:
            return None
        if q_type == "noul":
            if low in ("true", "yes", "1"):
                lbl = 1
            elif low in ("false", "no", "0"):
                lbl = 0
            elif s_t in opts:
                lbl = opts.index(s_t)
            else:
                return None
        elif s_t in option_ids:
            lbl = option_ids.index(s_t)
        elif s_t in opts:
            lbl = opts.index(s_t)
        elif low.isdigit():
            lbl = int(low)
        else:
            low_ids = [oid.strip().lower() for oid in option_ids]
            keys = [o.split(":", 1)[0].strip().lower() for o in opts]
            if low in low_ids:
                lbl = low_ids.index(low)
            elif low in keys:
                lbl = keys.index(low)
            else:
                return None
    return lbl if 0 <= lbl < len(opts) else None


def load_eval_suite(suite_name: str, *, jsonl_path: Path | None = None, limit: int = 0) -> list[dict[str, Any]]:
    """Load OpenDecisions, JevBench, or a JSONL evaluation suite into canonical Halo eval rows."""
    raw_rows: list[Mapping[str, Any]] = []
    if jsonl_path is not None:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            raw_rows = [json.loads(line) for line in fh if line.strip()]
    else:
        last_err: Exception | None = None
        for hf_id, subset in DEFAULT_HF_SUITES[suite_name]:
            try:
                ds_dict = load_dataset(hf_id, subset)
                split_name = next((s for s in ("test", "validation", "train") if s in ds_dict), next(iter(ds_dict)))
                raw_rows = list(ds_dict[split_name])
                break
            except Exception as exc:
                last_err = exc
        if not raw_rows and last_err is not None:
            raise RuntimeError(f"Failed to load eval suite {suite_name!r}: {last_err}") from last_err

    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_rows):
        raw_state = raw.get("state") or raw.get("context") or raw.get("inputs") or raw.get("input") or raw.get("text")
        state = _normalize_state_text(raw_state)
        entries = _extract_question_entries(raw)
        if not state or not entries:
            continue
        qs_out: list[dict[str, Any]] = []
        tgs_out: list[int] = []
        for q_id, q, raw_t in entries:
            q_type = str(q.get("type") or "choice").strip().lower()
            if q_type not in QUESTION_TYPES:
                q_type = "choice"
            instr = str(q.get("instruction") or q.get("instructions") or q.get("prompt") or "Choose the best option.")
            opts, option_ids = _resolve_options(q, q_type)
            label = _resolve_label(raw_t, q_type, opts, option_ids)
            if not opts or label is None:
                continue
            qs_out.append(
                {
                    "id": q_id,
                    "type": q_type,
                    "instructions": instr.strip(),
                    "options": opts,
                    "label": label,
                }
            )
            tgs_out.append(label)
        if qs_out:
            rid = str(raw.get("id") or f"{suite_name}_{idx}")
            rows.append({"id": rid, "state": state, "questions": qs_out, "targets": tgs_out})
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def permute_choice_rows(rows: Sequence[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """Deterministically permute choice option order while leaving noul and score options fixed."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for row in rows:
        new_qs: list[dict[str, Any]] = []
        new_ts: list[int] = []
        for q, lbl in zip(row["questions"], row["targets"], strict=True):
            opts = list(q["options"])
            if q["type"] == "choice" and len(opts) >= 2:
                perm = list(range(len(opts)))
                rng.shuffle(perm)
                new_lbl = perm.index(lbl)
                new_qs.append({**q, "options": [opts[i] for i in perm], "label": new_lbl, "orig_indices": perm})
                new_ts.append(new_lbl)
            else:
                new_qs.append(q)
                new_ts.append(lbl)
        out.append({**row, "questions": new_qs, "targets": new_ts})
    return out


def _is_halo_decision_checkpoint(checkpoint: str) -> bool:
    local = Path(checkpoint)
    if local.is_dir():
        return (local / DECISION_READOUT_FILE).is_file() or (local / DECISION_CONFIG_FILE).is_file()
    return bool(download_decision_sidecars(checkpoint))


def load_halo_decision(checkpoint: str, *, device: str, attn_implementation: str) -> LoadedDecisionModel:
    """Load a trained Halo decision model, tokenizer, readout spec, and option codes."""
    t_dev = torch.device(device)
    dtype = torch.bfloat16 if t_dev.type == "cuda" else torch.float32
    attn = None if attn_implementation == "auto" else attn_implementation
    model, tok, spec = load_decision_model(checkpoint, dtype=dtype, device=t_dev, attn_implementation=attn)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if spec.mode == "lm_head":
        codes, code_token_ids = resolve_option_tokens(spec, tok)
    else:
        codes = spec.codes or build_default_option_codes(spec.num_options)
        code_token_ids = ()
    return LoadedDecisionModel(
        model=model,
        tokenizer=tok,
        spec=spec,
        codes=tuple(codes),
        code_token_ids=tuple(code_token_ids),
        device=t_dev,
    )


def load_base_causal(checkpoint: str, *, device: str, attn_implementation: str) -> LoadedCausalModel:
    """Load a base checkpoint through Halo's family patches and attention selection for zero-shot evaluation."""
    configure_float32_matmul_precision()
    t_dev = torch.device(device)
    dtype = torch.bfloat16 if t_dev.type == "cuda" else torch.float32
    attn = None if attn_implementation == "auto" else attn_implementation

    model_config = resolve_build_config(checkpoint, revision=None, trust_remote_code=False)
    selected_attn = resolve_attn_implementation(model_config, attn, dtype, sinks_policy=SinksPolicy.LIVE)
    effective_attn = apply_family_patches(model_config, selected_attn)

    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if effective_attn is not None:
        load_kwargs["attn_implementation"] = effective_attn
    model = auto_load_model(checkpoint, **load_kwargs).to(t_dev)
    finalize_loaded_model(model, weights_dir=checkpoint if os.path.isdir(checkpoint) else None)
    model.eval()

    processing = load_processing_class(checkpoint)
    tok = None if processing is None else resolve_tokenizer(processing)
    if tok is None:
        raise ValueError(f"Could not load a tokenizer from {checkpoint!r}.")
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    codes, code_ids = discover_single_token_codes(tok, max_options=DECISION_MAX_OPTIONS)
    if not codes:
        raise ValueError(f"Could not discover single-token option codes from {checkpoint!r}.")
    return LoadedCausalModel(
        model=model,
        tokenizer=tok,
        codes=tuple(codes),
        code_tensor=torch.tensor(code_ids, dtype=torch.long, device=t_dev),
        device=t_dev,
    )


@torch.inference_mode()
def score_suite_halo(
    loaded: LoadedDecisionModel,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Score decision rows in a single forward pass per slot using Halo's exact encoder."""
    opt_ids = loaded.code_token_ids if loaded.spec.mode == "lm_head" else None
    features: list[dict[str, Any]] = []
    meta: list[tuple[str, str, str, int, list[int] | None]] = []
    for idx, row in enumerate(rows):
        for q, lbl in zip(row["questions"], row["targets"], strict=True):
            encoded = encode_decision_rows(
                {**row, "questions": [q], "targets": [lbl]},
                tokenizer=loaded.tokenizer,
                codes=loaded.codes,
                max_length=max_length,
                state_field="state",
                questions_field="questions",
                targets_field="targets",
                option_token_ids=opt_ids,
                example_idx=idx,
            )
            if encoded:
                features.append(encoded[0])
                meta.append((row["id"], q["id"], q["type"], int(encoded[0]["labels"][0]), q.get("orig_indices")))

    collator = DecisionDataCollator(loaded.tokenizer, pad_to_multiple_of=8, padding_side="right")
    model = loaded.model
    backbone = resolve_readout_backbone(model.backbone) if isinstance(model, DecisionModel) else None
    if loaded.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(loaded.device)

    slot_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for start in range(0, len(features), batch_size):
        chunk = features[start : start + batch_size]
        chunk_meta = meta[start : start + batch_size]
        batch = collator(chunk)
        input_ids = batch["input_ids"].to(loaded.device)
        attention_mask = batch["attention_mask"].to(loaded.device)
        slot_pos = batch["slot_positions"][:, 0].to(loaded.device)
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if isinstance(model, DecisionModel) and backbone is not None:
            hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            slot_h = hidden[torch.arange(hidden.size(0), device=loaded.device), slot_pos]
            raw_logits = model.readout(slot_h.to(model.readout.weight.dtype)).float()
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            raw_logits = out.logits[torch.arange(out.logits.size(0), device=loaded.device), slot_pos].float()
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.extend([elapsed_ms / max(len(chunk), 1)] * len(chunk))
        for b_idx, (row_id, q_id, q_type, label, orig_indices) in enumerate(chunk_meta):
            k = int(batch["option_mask"][b_idx, 0].sum().item())
            idx_t = batch["option_ids"][b_idx, 0, :k].to(loaded.device)
            slot_logits = raw_logits[b_idx].index_select(0, idx_t).cpu().tolist()
            slot_records.append(
                {
                    "key": (row_id, q_id),
                    "q_type": q_type,
                    "label": label,
                    "logits": slot_logits,
                    "orig_indices": orig_indices,
                }
            )

    p50 = float(np.median(latencies_ms)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    vram = float(torch.cuda.max_memory_allocated(loaded.device) / (1024**3)) if loaded.device.type == "cuda" else 0.0
    return slot_records, p50, p95, vram


@torch.inference_mode()
def score_suite_causal(
    loaded: LoadedCausalModel,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Score zero-shot option codes on a base causal LM."""
    prompts: list[str] = []
    meta: list[tuple[str, str, str, int, int, list[int] | None]] = []
    for row in rows:
        for q, lbl in zip(row["questions"], row["targets"], strict=True):
            opts = list(q["options"])
            if len(opts) > len(loaded.codes):
                raise ValueError(f"Question {q['id']!r} has {len(opts)} options, exceeding {len(loaded.codes)} codes.")
            opt_lines = "\n".join(f"{loaded.codes[i]}. {opt}" for i, opt in enumerate(opts))
            user_body = (
                f"State:\n{row['state']}\n\nQuestion:\n{q['instructions']}\n\nOptions:\n{opt_lines}\n\n"
                "Respond with ONLY the single option code."
            )
            prompt = loaded.tokenizer.apply_chat_template(
                [{"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT}, {"role": "user", "content": user_body}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(str(prompt))
            meta.append((row["id"], q["id"], q["type"], int(lbl), len(opts), q.get("orig_indices")))

    if loaded.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(loaded.device)
    slot_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        chunk_meta = meta[start : start + batch_size]
        enc = loaded.tokenizer(
            chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length, add_special_tokens=False
        )
        input_ids = enc["input_ids"].to(loaded.device)
        attention_mask = enc["attention_mask"].to(loaded.device)
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_last = loaded.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1
        ).logits[:, -1, :]
        picked = logits_last.index_select(-1, loaded.code_tensor).float().cpu().tolist()
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.extend([elapsed_ms / max(len(chunk), 1)] * len(chunk))
        for vec, (row_id, q_id, q_type, label, k, orig_indices) in zip(picked, chunk_meta, strict=True):
            slot_records.append(
                {
                    "key": (row_id, q_id),
                    "q_type": q_type,
                    "label": label,
                    "logits": [float(v) for v in vec[:k]],
                    "orig_indices": orig_indices,
                }
            )

    p50 = float(np.median(latencies_ms)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    vram = float(torch.cuda.max_memory_allocated(loaded.device) / (1024**3)) if loaded.device.type == "cuda" else 0.0
    return slot_records, p50, p95, vram


def run_offline_smoke_test(loaded: LoadedDecisionModel, *, max_length: int) -> dict[str, Any]:
    """Run a tokenless offline probe across K=2 noul, K=4 choice, and K=150 High-K intent classification."""
    k150_options = [f"category_{i:03d}: synthetic intent class {i}" for i in range(149)]
    k150_options.insert(73, "billing_refund_request: customer asks for a refund on a duplicate charge")
    smoke_rows = [
        {
            "id": "smoke_noul_k2",
            "state": "Document: Paris is the capital of France.\nClaim: Paris is in France.",
            "questions": [
                {
                    "id": "q0",
                    "type": "noul",
                    "instructions": "Is the claim fully supported by the document?",
                    "options": ["No / false", "Yes / true"],
                    "label": 1,
                }
            ],
            "targets": [1],
        },
        {
            "id": "smoke_tool_k4",
            "state": "User Request: What is 2 + 2?\n\nAvailable Tools:\n- book_flight(origin, destination, date)",
            "questions": [
                {
                    "id": "q0",
                    "type": "choice",
                    "instructions": "Decide the best assistant action.",
                    "options": [
                        "Call an available tool",
                        "Ask the user for clarification",
                        "Abstain — no suitable tool is available",
                        "Answer directly without calling a tool",
                    ],
                    "label": 3,
                }
            ],
            "targets": [3],
        },
        {
            "id": "smoke_highk_k150",
            "state": "User Utterance: I was charged twice on my invoice and need a refund please.",
            "questions": [
                {
                    "id": "q0",
                    "type": "choice",
                    "instructions": "Classify the user utterance into the single best matching intent category.",
                    "options": k150_options,
                    "label": 73,
                }
            ],
            "targets": [73],
        },
    ]
    records, p50, p95, vram = score_suite_halo(loaded, smoke_rows, batch_size=3, max_length=max_length)
    if len(records) != len(smoke_rows):
        raise RuntimeError(f"Offline smoke test dropped rows: expected {len(smoke_rows)}, scored {len(records)}.")
    checks: list[dict[str, Any]] = []
    for rec in records:
        probs = softmax_probs(rec["logits"], temperature=slot_temperature(rec["q_type"], loaded.spec))
        if not np.all(np.isfinite(probs)) or not (0.999 <= float(probs.sum()) <= 1.001):
            raise RuntimeError(f"Non-finite or unnormalized probabilities on {rec['key']}.")
        checks.append(
            {
                "id": rec["key"][0],
                "k": len(probs),
                "gold": int(rec["label"]),
                "pred": int(np.argmax(probs)),
                "p_gold": round(float(probs[int(rec["label"])]), 4),
                "p_max": round(float(np.max(probs)), 4),
            }
        )
    return {
        "passed": True,
        "num_option_codes": len(loaded.codes),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "peak_vram_gib": round(vram, 2),
        "probes": checks,
    }


def _canonical_choice_preds(slot_records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], int]:
    preds: dict[tuple[str, str], int] = {}
    for rec in slot_records:
        if rec["q_type"] != "choice":
            continue
        pred = int(np.argmax(rec["logits"]))
        orig = rec.get("orig_indices")
        preds[rec["key"]] = int(orig[pred]) if orig is not None else pred
    return preds


def _compute_flip_rate(seed_preds: Sequence[Mapping[tuple[str, str], int]]) -> float | None:
    if len(seed_preds) < 2 or not seed_preds[0]:
        return None
    ref = seed_preds[0]
    rates: list[float] = []
    for other in seed_preds[1:]:
        shared = [k for k in ref if k in other]
        if shared:
            rates.append(sum(1 for k in shared if other[k] != ref[k]) / len(shared))
    return round(float(np.mean(rates)), 6) if rates else None


def _aggregate_seed_metrics(
    per_seed: Sequence[Mapping[str, Any]], *, flip_rate: float | None = None
) -> dict[str, Any]:
    keys = (
        "accuracy",
        "chance_corrected_accuracy",
        "macro_f1",
        "nll",
        "brier",
        "ece_15",
        "aurc",
        "cov_at_5pct_err",
        "choice_accuracy",
        "noul_accuracy",
        "score_accuracy",
        "p50_ms",
    )
    summary: dict[str, Any] = {"n_slots": int(per_seed[0]["n_slots"])}
    for key in keys:
        vals = [float(item[key]) for item in per_seed if key in item]
        if vals:
            summary[f"{key}_mean"] = round(float(np.mean(vals)), 6)
            summary[f"{key}_std"] = round(float(np.std(vals)), 6)
    if flip_rate is not None:
        summary["flip_rate"] = flip_rate
    return summary


def evaluate_checkpoint(
    label: str,
    checkpoint: str,
    suites: Mapping[str, list[dict[str, Any]]],
    *,
    seeds: Sequence[int],
    batch_size: int,
    max_length: int,
    device: str,
    attn_implementation: str,
    temperature_override: float | None,
    run_smoke: bool,
) -> dict[str, Any]:
    """Evaluate one checkpoint across all suites and seeds, optionally running the offline K=150 smoke probe."""
    is_decision = _is_halo_decision_checkpoint(checkpoint)
    loaded: LoadedDecisionModel | LoadedCausalModel = (
        load_halo_decision(checkpoint, device=device, attn_implementation=attn_implementation)
        if is_decision
        else load_base_causal(checkpoint, device=device, attn_implementation=attn_implementation)
    )
    spec = loaded.spec if isinstance(loaded, LoadedDecisionModel) else None
    suite_results: dict[str, Any] = {}
    for suite_name, rows in suites.items():
        per_seed: list[dict[str, Any]] = []
        choice_preds: list[dict[tuple[str, str], int]] = []
        for idx, seed in enumerate(seeds):
            eval_rows = rows if idx == 0 else permute_choice_rows(rows, seed=seed)
            if isinstance(loaded, LoadedDecisionModel):
                recs, p50, p95, vram = score_suite_halo(
                    loaded, eval_rows, batch_size=batch_size, max_length=max_length
                )
            else:
                recs, p50, p95, vram = score_suite_causal(
                    loaded, eval_rows, batch_size=batch_size, max_length=max_length
                )
            choice_preds.append(_canonical_choice_preds(recs))
            metrics = compute_suite_metrics(recs, spec=spec, temperature_override=temperature_override)
            metrics.update(
                {"seed": seed, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "peak_vram_gib": round(vram, 2)}
            )
            per_seed.append(metrics)
        suite_results[suite_name] = {
            "summary": _aggregate_seed_metrics(per_seed, flip_rate=_compute_flip_rate(choice_preds)),
            "per_seed": per_seed,
        }

    smoke_report = (
        run_offline_smoke_test(loaded, max_length=max_length)
        if run_smoke and isinstance(loaded, LoadedDecisionModel)
        else None
    )
    del loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "label": label,
        "checkpoint": checkpoint,
        "backend": "halo_decision" if is_decision else "base_causal",
        "suites": suite_results,
        "smoke_test": smoke_report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for OpenDecisions / JevBench / smoke evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Gemma-4 Halo decision checkpoints.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Entries as label=path_or_repo.")
    parser.add_argument("--suites", default="opendecisions,jevbench", help="Comma-separated suites to evaluate.")
    parser.add_argument("--extra-jsonl", type=Path, default=None, help="Optional extra JSONL eval suite.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated evaluation seeds.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="Run tokenless offline smoke probe incl. K=150.")
    parser.add_argument(
        "--smoke-only", action="store_true", help="Skip HF suites and run only the offline smoke probe."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    suites: dict[str, list[dict[str, Any]]] = {}
    if not args.smoke_only:
        for name in (s.strip() for s in args.suites.split(",") if s.strip()):
            suites[name] = load_eval_suite(name, limit=args.limit)
        if args.extra_jsonl is not None:
            suites[args.extra_jsonl.stem] = load_eval_suite(
                args.extra_jsonl.stem, jsonl_path=args.extra_jsonl, limit=args.limit
            )

    results: list[dict[str, Any]] = []
    for entry in args.checkpoints:
        label, ckpt = entry.split("=", 1) if "=" in entry else (Path(entry).name, entry)
        results.append(
            evaluate_checkpoint(
                label,
                ckpt,
                suites,
                seeds=seeds,
                batch_size=args.batch_size,
                max_length=args.max_length,
                device=args.device,
                attn_implementation=args.attn_implementation,
                temperature_override=args.temperature,
                run_smoke=args.smoke_test or args.smoke_only,
            )
        )

    payload = {"generated_at_utc": datetime.now(tz=UTC).isoformat(), "results": results}
    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "eval_results.json").write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
