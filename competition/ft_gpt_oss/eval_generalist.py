#!/usr/bin/env python3
"""Turnkey 3-seed OpenDecisions + JevBench evaluator for base causal and trained Halo decision checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import string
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
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE  # noqa: E402
from halo.data.collators.decision import DecisionDataCollator  # noqa: E402
from halo.data.decision_protocol import (  # noqa: E402
    build_default_option_codes,
    encode_decision_rows,
    resolve_option_tokens,
)
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env  # noqa: E402
from halo.model_loading.decision import download_decision_sidecars, load_decision_model  # noqa: E402
from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: E402
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402
from halo.model_loading.model_preparation import apply_family_patches, resolve_build_config  # noqa: E402
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, uses_gpt_oss_sinks  # noqa: E402
from halo.models.attention.selection import (  # noqa: E402
    effective_attn_implementation,
    resolve_attn_implementation,
    verify_live_sinks_carried,
)
from halo.models.decision.readout import DecisionModel, DecisionReadoutSpec, resolve_readout_backbone  # noqa: E402

DEFAULT_GPT_OSS_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja"
DEFAULT_HF_SUITES: dict[str, tuple[tuple[str, str | None], ...]] = {
    "opendecisions": (("jgeuter/OpenDecisions", None),),
    "jevbench": (("JevBench/jevbench", "questions"), ("JevBench/jevbench", None), ("tasksource/jevbench", None)),
}
QUESTION_TYPES: tuple[str, ...] = ("choice", "noul", "score")
OPTION_LETTERS: tuple[str, ...] = tuple(string.ascii_uppercase)
_SECTION_SPLIT_RE = re.compile(r"\n{2,}")
ZERO_SHOT_SYSTEM_PROMPT = (
    "Read the state and answer the question by outputting ONLY the single uppercase option letter."
)
HARMONY_ASSISTANT_FINAL_PREFIX = (
    "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
)


@dataclass(frozen=True)
class _LoadedCausal:
    checkpoint: str
    model: Any
    tokenizer: Any
    letter_tensor: torch.Tensor
    template_text: str | None
    is_chat_framed: bool
    device: torch.device


@dataclass(frozen=True)
class _LoadedHaloDecision:
    model: Any
    tokenizer: Any
    spec: DecisionReadoutSpec
    codes: tuple[str, ...]
    code_token_ids: tuple[int, ...]
    device: torch.device


def softmax_probs(logits: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, *, num_bins: int = 15) -> float:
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


def compute_selective_metrics(
    confidences: np.ndarray, correctness: np.ndarray, *, err_budget: float = 0.05
) -> tuple[float, float]:
    """Return ``(aurc, cov_at_err)`` using deterministic descending confidence order."""
    if confidences.size == 0:
        return 0.0, 0.0
    order = np.argsort(-confidences, kind="mergesort")
    risks = np.cumsum(1.0 - correctness[order]) / np.arange(1, confidences.size + 1, dtype=np.float64)
    aurc = float(np.mean(risks))
    eligible = np.nonzero(risks <= err_budget + 1e-12)[0]
    cov = float((int(eligible[-1]) + 1) / confidences.size) if eligible.size else 0.0
    return aurc, cov


def _slot_temperature(q_type: str, spec: DecisionReadoutSpec | None) -> float:
    if spec is None:
        return 1.0
    if spec.calibration_temperatures:
        return float(spec.calibration_temperatures.get(q_type, spec.calibration_temperatures.get("global", 1.0)))
    return float(spec.calibration_temperature)


def compute_suite_metrics(
    slot_records: Sequence[dict[str, Any]],
    *,
    spec: DecisionReadoutSpec | None = None,
) -> dict[str, Any]:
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
        probs = softmax_probs(rec["logits"], temperature=_slot_temperature(q_type, spec))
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
    aurc, cov_5pct = compute_selective_metrics(conf_arr, corr_arr, err_budget=0.05)

    out: dict[str, Any] = {
        "n_slots": len(slot_records),
        "accuracy": float(np.mean(corrects)),
        "chance_corrected_accuracy": float(np.mean(cc_scores)),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "nll": float(np.mean(nlls)),
        "brier": float(np.mean(briers)),
        "ece_15": compute_ece(conf_arr, corr_arr, num_bins=15),
        "aurc": aurc,
        "cov_at_5pct_err": cov_5pct,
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
    """Support plural ``questions`` (JevBench), singular ``question`` (JSON/dict), and flat rows (OpenDecisions)."""
    raw_qs = raw.get("questions")
    raw_targets = raw.get("targets") if "targets" in raw else raw.get("answers")
    if raw_qs:
        entries: list[tuple[str, dict[str, Any], Any]] = []
        seq = (
            [(str(k), v) for k, v in raw_qs.items()]
            if isinstance(raw_qs, Mapping)
            else [(str(v.get("id", qi)) if isinstance(v, Mapping) else str(qi), v) for qi, v in enumerate(raw_qs)]
            if isinstance(raw_qs, Sequence) and not isinstance(raw_qs, str)
            else []
        )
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
        q_id = str(q.get("id") or raw.get("question_key") or "q0")
        return [(q_id, q, raw_t)]

    if raw.get("type") is not None and any(
        k in raw for k in ("gold", "expected", "label", "instructions", "instruction", "options", "levels")
    ):
        raw_gold = raw.get("gold")
        if raw_gold is not None and str(raw_gold).strip().lower() == "unknown":
            return []
        raw_t = (
            raw_gold
            if raw_gold is not None
            else (raw.get("expected") if raw.get("expected") is not None else raw.get("label"))
        )
        q_id = str(raw.get("question_key") or "q0")
        return [(q_id, dict(raw), raw_t)]

    return []


def _resolve_question_options(q: Mapping[str, Any], q_type: str) -> tuple[list[str], list[str]]:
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
        if isinstance(raw_labels, Sequence) and not isinstance(raw_labels, str) and raw_labels:
            keys = [str(k) for k in raw_labels]
            opts = [f"{k}: {crit_by_str[k]}" if crit_by_str.get(k) is not None else k for k in keys]
        else:
            keys = list(crit_by_str.keys())
            opts = [str(k) if v is None else f"{k}: {v}" for k, v in crit_by_str.items()]
        return opts, keys
    if isinstance(raw_crit, Sequence) and not isinstance(raw_crit, str) and raw_crit:
        opts = [str(o) for o in raw_crit]
        return opts, [str(i) for i in range(len(opts))]
    return [], []


def _resolve_option_label(raw_t: Any, q_type: str, opts: Sequence[str], option_ids: Sequence[str]) -> int | None:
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
            if low in low_ids:
                lbl = low_ids.index(low)
            else:
                keys = [o.split(":", 1)[0].strip().lower() for o in opts]
                if low in keys:
                    lbl = keys.index(low)
                else:
                    return None
    return lbl if 0 <= lbl < len(opts) else None


def _normalize_eval_row(raw: Mapping[str, Any], idx: int, suite_name: str) -> dict[str, Any] | None:
    raw_state = raw.get("state")
    if raw_state is None or raw_state == "":
        raw_state = raw.get("context") or raw.get("inputs") or raw.get("input") or raw.get("text")
    state = _normalize_state_text(raw_state)
    q_entries = _extract_question_entries(raw)
    if not state or not q_entries:
        return None

    questions_out: list[dict[str, Any]] = []
    targets_out: list[int] = []
    for q_id, q, raw_t in q_entries:
        q_type = str(q.get("type") or "choice").strip().lower()
        if q_type not in QUESTION_TYPES:
            q_type = "choice"
        instr = str(
            q.get("instruction") or q.get("instructions") or q.get("prompt") or "Choose the best option."
        ).strip()
        opts, option_ids = _resolve_question_options(q, q_type)
        if not opts:
            continue
        label = _resolve_option_label(raw_t, q_type, opts, option_ids)
        if label is None:
            continue
        questions_out.append(
            {
                "id": q_id,
                "type": q_type,
                "instruction": instr,
                "instructions": instr,
                "options": opts,
                "label": label,
            }
        )
        targets_out.append(label)
    if not questions_out:
        return None

    row_id = str(raw.get("id") or "")
    if not row_id and raw.get("case_id") and raw.get("question_key"):
        row_id = f"{raw['case_id']}__{raw['question_key']}"
    if not row_id:
        row_id = f"{suite_name}_{idx}"
    return {
        "id": row_id,
        "state": state,
        "questions": questions_out,
        "targets": targets_out,
    }


def load_eval_suite(suite_name: str, *, jsonl_path: Path | None = None, limit: int = 0) -> list[dict[str, Any]]:
    raw_rows: list[Mapping[str, Any]] = []
    if jsonl_path is not None:
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Requested eval suite JSONL not found: {jsonl_path}")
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
        norm = _normalize_eval_row(raw, idx, suite_name)
        if norm is not None:
            rows.append(norm)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def build_option_perturbed_rows(
    rows: Sequence[dict[str, Any]], *, seed: int
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[int]]]:
    """Deterministically permute ``choice`` option order with a non-identity guarantee."""
    rng = random.Random(seed)
    perturbed: list[dict[str, Any]] = []
    perms: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        new_qs: list[dict[str, Any]] = []
        new_ts: list[int] = []
        for q, lbl in zip(row["questions"], row["targets"], strict=True):
            opts = list(q["options"])
            if q["type"] == "choice" and len(opts) >= 2:
                perm = list(range(len(opts)))
                rng.shuffle(perm)
                if perm == list(range(len(opts))):
                    perm = list(reversed(perm))
                new_lbl = perm.index(lbl)
                new_qs.append({**q, "options": [opts[i] for i in perm], "label": new_lbl})
                new_ts.append(new_lbl)
                perms[(row["id"], q["id"])] = perm
            else:
                new_qs.append(q)
                new_ts.append(lbl)
        perturbed.append({**row, "questions": new_qs, "targets": new_ts})
    return perturbed, perms


def build_state_shuffled_rows(rows: Sequence[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """Deterministically shuffle multi-paragraph state sections with a non-identity guarantee."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for row in rows:
        parts = _SECTION_SPLIT_RE.split(row["state"])
        if len(parts) > 1:
            shuffled = list(parts)
            rng.shuffle(shuffled)
            if shuffled == parts:
                shuffled = list(reversed(shuffled))
            state_str = "\n\n".join(shuffled)
        else:
            state_str = row["state"]
        out.append({**row, "state": state_str})
    return out


def _is_gpt_oss_checkpoint(checkpoint: str, tokenizer: Any | None = None) -> bool:
    names = [checkpoint]
    if tokenizer is not None and isinstance(getattr(tokenizer, "name_or_path", None), str):
        names.append(tokenizer.name_or_path)
    if any("gpt-oss" in n.lower() or "gpt_oss" in n.lower() for n in names if n):
        return True
    if tokenizer is not None:
        specials = set(getattr(tokenizer, "all_special_tokens", None) or ())
        if "<|channel|>" in specials and "<|message|>" in specials:
            return True
        tpl = getattr(tokenizer, "chat_template", None)
        if isinstance(tpl, str) and "<|channel|>" in tpl and "<|message|>" in tpl:
            return True
    return False


def _resolve_portable_attn(
    model_config: Any,
    requested: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    sinks_policy: SinksPolicy,
) -> str:
    """Resolve ``requested`` (or ``auto``) via Halo's public attention selector without dropping live sinks."""
    raw = (requested or "auto").strip()
    is_auto = raw.lower() == "auto"
    if not is_auto:
        return resolve_attn_implementation(model_config, raw, dtype, sinks_policy=sinks_policy)
    if device.type != "cuda":
        return resolve_attn_implementation(model_config, "eager", dtype, sinks_policy=sinks_policy)
    try:
        return resolve_attn_implementation(model_config, None, dtype, sinks_policy=sinks_policy)
    except ValueError:
        # Stock Hopper FA3 / Ampere FA2 builds lack live-sink support; auto-select flex_attention or eager.
        for fallback in ("flex_attention", "eager"):
            try:
                return resolve_attn_implementation(model_config, fallback, dtype, sinks_policy=sinks_policy)
            except ValueError:
                continue
        raise


def _render_zero_shot_prompt(
    state: str,
    instruction: str,
    options: Sequence[str],
    *,
    checkpoint: str,
    tokenizer: Any,
    template_text: str | None,
) -> str:
    if len(options) > len(OPTION_LETTERS):
        raise ValueError(f"Zero-shot eval supports up to {len(OPTION_LETTERS)} options, got {len(options)}.")
    opt_lines = [f"{OPTION_LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    user_body = (
        f"State:\n{state.strip()}\n\n"
        f"Question:\n{instruction.strip()}\n\n"
        "Options:\n" + "\n".join(opt_lines) + "\n\nRespond with ONLY the single uppercase option letter."
    )
    use_harmony = _is_gpt_oss_checkpoint(checkpoint, tokenizer)
    if not use_harmony and template_text is None:
        return f"{user_body}\nAnswer:"
    messages = [
        {"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]
    if template_text is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = str(
                tokenizer.apply_chat_template(
                    messages,
                    chat_template=template_text,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            if rendered:
                return rendered
        except (ImportError, TypeError):
            pass
    if use_harmony:
        return (
            f"<|start|>system<|message|>{ZERO_SHOT_SYSTEM_PROMPT}<|end|>"
            f"<|start|>user<|message|>{user_body}<|end|>"
            f"{HARMONY_ASSISTANT_FINAL_PREFIX}"
        )
    return f"{user_body}\nAnswer:"


def _detect_backend(checkpoint: str, requested: str) -> str:
    if requested != "auto":
        return requested
    local = Path(checkpoint)
    if local.is_dir():
        has_decision = (local / DECISION_READOUT_FILE).is_file() or (local / DECISION_CONFIG_FILE).is_file()
        return "halo_readout" if has_decision else "zero_shot_causal"
    sidecar_dir = download_decision_sidecars(checkpoint)
    if sidecar_dir and (
        (Path(sidecar_dir) / DECISION_READOUT_FILE).is_file() or (Path(sidecar_dir) / DECISION_CONFIG_FILE).is_file()
    ):
        return "halo_readout"
    return "zero_shot_causal"


def _resolve_letter_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    for letter in OPTION_LETTERS:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            enc = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Tokenizer does not map option letter {letter!r} to a single token (got {enc!r}).")
        ids.append(int(enc[0]))
    return ids


def _load_causal_model(checkpoint: str, *, attn_implementation: str, device: str) -> _LoadedCausal:
    configure_float32_matmul_precision()
    t_dev = torch.device(device)
    dtype = torch.bfloat16 if t_dev.type == "cuda" else torch.float32
    model_config = resolve_build_config(checkpoint, revision=None, trust_remote_code=False)
    sinks_policy = SinksPolicy.LIVE
    selected_attn = _resolve_portable_attn(
        model_config, attn_implementation, dtype=dtype, device=t_dev, sinks_policy=sinks_policy
    )
    effective_attn = apply_family_patches(model_config, selected_attn)
    if effective_attn == "flash_attention_4":
        ensure_fa4_kernel_cache_env()

    tok = AutoTokenizer.from_pretrained(checkpoint)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    use_harmony = _is_gpt_oss_checkpoint(checkpoint, tok)
    template_text = (
        DEFAULT_GPT_OSS_TEMPLATE.read_text(encoding="utf-8")
        if use_harmony and DEFAULT_GPT_OSS_TEMPLATE.is_file()
        else None
    )
    is_chat_framed = use_harmony or (template_text is not None and hasattr(tok, "apply_chat_template"))

    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if effective_attn is not None:
        load_kwargs["attn_implementation"] = effective_attn
    model = AutoModelForCausalLM.from_pretrained(checkpoint, **load_kwargs).to(t_dev)
    if uses_gpt_oss_sinks(model_config):
        apply_sinks_policy(
            model,
            model_config,
            policy=sinks_policy,
            attn_implementation=effective_attn_implementation(getattr(model, "config", None)),
        )
    finalize_loaded_model(model, weights_dir=checkpoint if Path(checkpoint).is_dir() else None)
    verify_live_sinks_carried(model)
    model.eval()

    letter_tensor = torch.tensor(_resolve_letter_token_ids(tok), dtype=torch.long, device=t_dev)
    return _LoadedCausal(
        checkpoint=checkpoint,
        model=model,
        tokenizer=tok,
        letter_tensor=letter_tensor,
        template_text=template_text,
        is_chat_framed=is_chat_framed,
        device=t_dev,
    )


def _load_halo_model(checkpoint: str, *, attn_implementation: str, device: str) -> _LoadedHaloDecision:
    ensure_fa4_kernel_cache_env()
    t_dev = torch.device(device)
    dtype = torch.bfloat16 if t_dev.type == "cuda" else torch.float32
    raw = (attn_implementation or "auto").strip()
    if raw.lower() == "auto":
        candidates: tuple[str | None, ...] = (None, "flex_attention", "eager") if t_dev.type == "cuda" else ("eager",)
    else:
        candidates = (raw,)
    last_err: Exception | None = None
    model = tok = spec = None
    for cand in candidates:
        try:
            model, tok, spec = load_decision_model(
                checkpoint,
                dtype=dtype,
                device=t_dev,
                attn_implementation=cand,
            )
            break
        except ValueError as exc:
            last_err = exc
    if model is None or tok is None or spec is None:
        raise RuntimeError(
            f"Failed to load decision model {checkpoint!r} with attn_implementation={attn_implementation!r}: {last_err}"
        ) from last_err
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if (
        _is_gpt_oss_checkpoint(checkpoint, tok)
        and DEFAULT_GPT_OSS_TEMPLATE.is_file()
        and not getattr(tok, "chat_template", None)
    ):
        tok.chat_template = DEFAULT_GPT_OSS_TEMPLATE.read_text(encoding="utf-8")
    if spec.mode == "lm_head":
        codes, code_token_ids = resolve_option_tokens(spec, tok)
    else:
        codes = spec.codes or build_default_option_codes(spec.num_options)
        code_token_ids = ()
    return _LoadedHaloDecision(
        model=model,
        tokenizer=tok,
        spec=spec,
        codes=codes,
        code_token_ids=code_token_ids,
        device=t_dev,
    )


@torch.inference_mode()
def _score_suite_causal(
    loaded: _LoadedCausal,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[list[dict[str, Any]], float, float, float]:
    prompts: list[str] = []
    meta: list[tuple[str, str, str, int, int]] = []
    for row in rows:
        for q, lbl in zip(row["questions"], row["targets"], strict=True):
            opts = list(q["options"])
            prompts.append(
                _render_zero_shot_prompt(
                    row["state"],
                    q["instruction"],
                    opts,
                    checkpoint=loaded.checkpoint,
                    tokenizer=loaded.tokenizer,
                    template_text=loaded.template_text,
                )
            )
            meta.append((row["id"], q["id"], q["type"], int(lbl), len(opts)))

    if loaded.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(loaded.device)

    slot_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        chunk_meta = meta[start : start + batch_size]
        enc = loaded.tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=not loaded.is_chat_framed,
        )
        input_ids = enc["input_ids"].to(loaded.device)
        attention_mask = enc["attention_mask"].to(loaded.device)
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            logits_last = loaded.model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1
            ).logits[:, -1, :]
        except TypeError:
            logits_last = loaded.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
                :, -1, :
            ]
        picked = logits_last.index_select(-1, loaded.letter_tensor).float().cpu().tolist()
        if loaded.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.extend([elapsed_ms / max(len(chunk), 1)] * len(chunk))
        for vec, (row_id, q_id, q_type, label, k) in zip(picked, chunk_meta, strict=True):
            slot_records.append(
                {"key": (row_id, q_id), "q_type": q_type, "label": label, "logits": [float(v) for v in vec[:k]]}
            )

    p50_ms = float(np.median(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(loaded.device) / (1024**3)) if loaded.device.type == "cuda" else 0.0
    )
    return slot_records, p50_ms, p95_ms, peak_vram_gib


@torch.inference_mode()
def _score_suite_halo(
    loaded: _LoadedHaloDecision,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[list[dict[str, Any]], float, float, float]:
    opt_ids = loaded.code_token_ids if loaded.spec.mode == "lm_head" else None
    features: list[dict[str, Any]] = []
    meta: list[tuple[str, str, str, int]] = []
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
                meta.append((row["id"], q["id"], q["type"], int(encoded[0]["labels"][0])))

    collator = DecisionDataCollator(loaded.tokenizer, pad_to_multiple_of=8, padding_side="right")
    slot_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    model = loaded.model
    backbone = resolve_readout_backbone(model.backbone) if isinstance(model, DecisionModel) else None

    if loaded.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(loaded.device)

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

        for b_idx, (row_id, q_id, q_type, label) in enumerate(chunk_meta):
            k = int(batch["option_mask"][b_idx, 0].sum().item())
            idx_t = batch["option_ids"][b_idx, 0, :k].to(loaded.device)
            slot_logits = raw_logits[b_idx].index_select(0, idx_t).cpu().tolist()
            slot_records.append({"key": (row_id, q_id), "q_type": q_type, "label": label, "logits": slot_logits})

    p50_ms = float(np.median(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(loaded.device) / (1024**3)) if loaded.device.type == "cuda" else 0.0
    )
    return slot_records, p50_ms, p95_ms, peak_vram_gib


def score_suite(
    loaded: _LoadedCausal | _LoadedHaloDecision,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[list[dict[str, Any]], float, float, float]:
    if isinstance(loaded, _LoadedCausal):
        return _score_suite_causal(loaded, rows, batch_size=batch_size, max_length=max_length)
    return _score_suite_halo(loaded, rows, batch_size=batch_size, max_length=max_length)


def _evaluate_checkpoint(
    name: str,
    checkpoint: str,
    suites: Mapping[str, list[dict[str, Any]]],
    *,
    backend: str,
    seeds: Sequence[int],
    batch_size: int,
    max_length: int,
    attn_implementation: str,
    device: str,
) -> dict[str, Any]:
    resolved_backend = _detect_backend(checkpoint, backend)
    loaded: _LoadedCausal | _LoadedHaloDecision = (
        _load_halo_model(checkpoint, attn_implementation=attn_implementation, device=device)
        if resolved_backend == "halo_readout"
        else _load_causal_model(checkpoint, attn_implementation=attn_implementation, device=device)
    )
    spec = loaded.spec if isinstance(loaded, _LoadedHaloDecision) else None
    suite_reports: dict[str, Any] = {}

    for suite_name, rows in suites.items():
        # Base forward pass is deterministic across seeds; run once per suite and vary perturbations by seed.
        base_recs, p50_ms, p95_ms, peak_vram_gib = score_suite(
            loaded, rows, batch_size=batch_size, max_length=max_length
        )
        base_metrics = compute_suite_metrics(base_recs, spec=spec)
        base_metrics["p50_ms_per_slot"] = p50_ms
        base_metrics["p95_ms_per_slot"] = p95_ms
        base_metrics["peak_vram_gib"] = peak_vram_gib
        orig_by_key = {r["key"]: int(np.argmax(r["logits"])) for r in base_recs}

        seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            metrics = dict(base_metrics)
            if suite_name == "jevbench":
                pert_rows, perms = build_option_perturbed_rows(rows, seed=seed)
                pert_recs, _, _, _ = score_suite(loaded, pert_rows, batch_size=batch_size, max_length=max_length)
                flips: list[float] = []
                for rec in pert_recs:
                    perm = perms.get(rec["key"])
                    if perm is not None and rec["key"] in orig_by_key:
                        mapped_pred = perm[int(np.argmax(rec["logits"]))]
                        flips.append(1.0 if mapped_pred != orig_by_key[rec["key"]] else 0.0)
                metrics["option_flip_rate"] = float(np.mean(flips)) if flips else 0.0

                shuf_rows = build_state_shuffled_rows(rows, seed=seed)
                shuf_recs, _, _, _ = score_suite(loaded, shuf_rows, batch_size=batch_size, max_length=max_length)
                matches = [
                    1.0 if int(np.argmax(r["logits"])) == orig_by_key[r["key"]] else 0.0
                    for r in shuf_recs
                    if r["key"] in orig_by_key
                ]
                metrics["state_shuffle_stability"] = float(np.mean(matches)) if matches else 1.0
            seed_runs.append(metrics)

        numeric_keys = [k for k in seed_runs[0] if isinstance(seed_runs[0][k], (int, float))]
        mean_metrics = {k: float(np.mean([run[k] for run in seed_runs if k in run])) for k in numeric_keys}
        std_metrics = {k: float(np.std([run[k] for run in seed_runs if k in run])) for k in numeric_keys}
        suite_reports[suite_name] = {"mean": mean_metrics, "std": std_metrics, "seeds": seed_runs}

    del loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"name": name, "checkpoint": checkpoint, "backend": resolved_backend, "suites": suite_reports}


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Decision Generalist Evaluation", "", f"Generated: `{report['generated_at_utc']}`", ""]
    for suite_name in report["suites"]:
        has_pert = suite_name == "jevbench"
        header = (
            "| Model | Backend | Slots | Acc (%) | CC-Acc (%) | choice / noul / score (%) | NLL | Brier | ECE-15 | Cov@5%Err (%) | Flip (%) | Shuffle (%) | p50 / p95 (ms) | VRAM (GiB) |"
            if has_pert
            else "| Model | Backend | Slots | Acc (%) | CC-Acc (%) | choice / noul / score (%) | NLL | Brier | ECE-15 | AURC | Cov@5%Err (%) | p50 / p95 (ms) | VRAM (GiB) |"
        )
        sep = (
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
            if has_pert
            else "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"
        )
        lines.extend([f"## {suite_name}", "", header, sep])
        for model_res in report["models"]:
            m = model_res["suites"][suite_name]["mean"]
            per_type = (
                f"{m.get('choice_accuracy', 0.0) * 100:.2f} / "
                f"{m.get('noul_accuracy', 0.0) * 100:.2f} / "
                f"{m.get('score_accuracy', 0.0) * 100:.2f}"
            )
            lat = f"{m['p50_ms_per_slot']:.2f} / {m.get('p95_ms_per_slot', 0.0):.2f}"
            vram = f"{m.get('peak_vram_gib', 0.0):.2f}"
            if has_pert:
                lines.append(
                    f"| `{model_res['name']}` | `{model_res['backend']}` | {int(m.get('n_slots', 0))} | "
                    f"{m['accuracy'] * 100:.2f} | {m['chance_corrected_accuracy'] * 100:.2f} | {per_type} | "
                    f"{m['nll']:.4f} | {m['brier']:.4f} | {m['ece_15']:.4f} | {m['cov_at_5pct_err'] * 100:.2f} | "
                    f"{m.get('option_flip_rate', 0.0) * 100:.2f} | {m.get('state_shuffle_stability', 0.0) * 100:.2f} | "
                    f"{lat} | {vram} |"
                )
            else:
                lines.append(
                    f"| `{model_res['name']}` | `{model_res['backend']}` | {int(m.get('n_slots', 0))} | "
                    f"{m['accuracy'] * 100:.2f} | {m['chance_corrected_accuracy'] * 100:.2f} | {per_type} | "
                    f"{m['nll']:.4f} | {m['brier']:.4f} | {m['ece_15']:.4f} | {m.get('aurc', 0.0):.4f} | "
                    f"{m['cov_at_5pct_err'] * 100:.2f} | {lat} | {vram} |"
                )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate base vs trained Halo decision models on OpenDecisions & JevBench."
    )
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Entries formatted as name=path_or_hf_id.")
    parser.add_argument("--backend", choices=("auto", "zero_shot_causal", "halo_readout"), default="auto")
    parser.add_argument("--opendecisions-jsonl", type=Path, default=None)
    parser.add_argument("--jevbench-jsonl", type=Path, default=None)
    parser.add_argument("--skip-opendecisions", action="store_true")
    parser.add_argument("--skip-jevbench", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="auto",
        help="Attention backend ('auto' selects FA4 on Blackwell, flex_attention/eager where live sinks require it).",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/ft-gpt-oss-eval"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    suites: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_opendecisions:
        suites["opendecisions"] = load_eval_suite(
            "opendecisions", jsonl_path=args.opendecisions_jsonl, limit=args.limit
        )
    if not args.skip_jevbench:
        suites["jevbench"] = load_eval_suite("jevbench", jsonl_path=args.jevbench_jsonl, limit=args.limit)

    models_out: list[dict[str, Any]] = []
    for entry in args.checkpoints:
        name, checkpoint = entry.split("=", 1) if "=" in entry else (Path(entry).name, entry)
        models_out.append(
            _evaluate_checkpoint(
                name,
                checkpoint,
                suites,
                backend=args.backend,
                seeds=seeds,
                batch_size=args.batch_size,
                max_length=args.max_length,
                attn_implementation=args.attn_implementation,
                device=args.device,
            )
        )

    report = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "seeds": seeds,
        "max_length": args.max_length,
        "attn_implementation": args.attn_implementation,
        "suites": list(suites.keys()),
        "models": models_out,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "eval_report.json"
    md_path = args.output_dir / "eval_report.md"
    md_text = render_markdown(report) + "\n"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    sys.stdout.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
