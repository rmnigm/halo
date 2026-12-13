#!/usr/bin/env python3
"""Local GPU multi-teacher 2-order logprob labeling (Gemma-4-31B-it, Qwen3.8-27B, etc.), pooling, and IDK probe."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from competition.ft_gpt_oss.data.common import (
    assert_general_purpose_model,
    iter_jsonl,
    iter_parquet,
    make_decision_row,
    normalize_distribution,
    render_option_prompt,
    softmax_probs,
    write_jsonl,
)
from halo.data.decision_protocol import discover_single_token_codes
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import (
    SinksPolicy,
    apply_sinks_policy,
    ensure_gpt_oss_local_flash,
    uses_gpt_oss_sinks,
)
from halo.models.attention.selection import (
    effective_attn_implementation,
    resolve_attn_implementation,
    verify_live_sinks_carried,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GPT_OSS_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja"
IDK_OPTION_TEXT = "Insufficient information to determine the answer from the given state."


def _load_prefill_model(
    model_name: str, *, attn_implementation: str, device: str
) -> tuple[Any, Any, list[str], list[int]]:
    """Load a general-purpose CausalLM or VLM teacher via Halo's standard preparation and finalization pipeline."""
    assert_general_purpose_model(model_name)
    configure_float32_matmul_precision()
    ensure_gpt_oss_local_flash()
    ensure_fa4_kernel_cache_env()

    processing = load_processing_class(model_name)
    tok = None if processing is None else resolve_tokenizer(processing)
    if tok is None:
        raise ValueError(f"Could not load a tokenizer from {model_name!r}.")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if "gpt-oss" in model_name.lower() and DEFAULT_GPT_OSS_TEMPLATE.is_file():
        tok.chat_template = DEFAULT_GPT_OSS_TEMPLATE.read_text(encoding="utf-8")

    model_config = resolve_build_config(model_name, revision=None, trust_remote_code=False)
    requested_attn = None if not attn_implementation or attn_implementation == "auto" else attn_implementation
    selected_attn = resolve_attn_implementation(
        model_config, requested_attn, torch.bfloat16, sinks_policy=SinksPolicy.LIVE
    )
    effective_attn = apply_family_patches(model_config, selected_attn)

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if effective_attn is not None:
        load_kwargs["attn_implementation"] = effective_attn
    model = auto_load_model(model_name, **load_kwargs).to(device)
    if uses_gpt_oss_sinks(model_config):
        apply_sinks_policy(
            model,
            model_config,
            policy=SinksPolicy.LIVE,
            attn_implementation=effective_attn_implementation(getattr(model, "config", None)),
        )
    finalize_loaded_model(model, weights_dir=model_name if os.path.isdir(model_name) else None)
    verify_live_sinks_carried(model)
    model.eval()

    codes_t, tids_t = discover_single_token_codes(tok, max_options=255)
    return model, tok, list(codes_t), list(tids_t)


def _format_chat_prompt(tokenizer: Any, user_text: str) -> str:
    messages = [
        {"role": "system", "content": "Select the single best option code letter."},
        {"role": "user", "content": user_text},
    ]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{messages[0]['content']}\n\n{user_text}\nAnswer:"


def _token_length(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def _build_bounded_prompt(
    tokenizer: Any,
    state: str,
    instruction: str,
    options: Sequence[str],
    codes: Sequence[str],
    *,
    max_length: int,
) -> str | None:
    """Format a prompt within ``max_length`` by clipping ``state`` first, never right-truncating options."""
    full_prompt = _format_chat_prompt(tokenizer, render_option_prompt(state, instruction, options, codes))
    if _token_length(tokenizer, full_prompt) <= max_length:
        return full_prompt

    empty_prompt = _format_chat_prompt(tokenizer, render_option_prompt("", instruction, options, codes))
    overhead = _token_length(tokenizer, empty_prompt)
    budget = max_length - overhead
    if budget <= 0:
        return None

    state_ids = tokenizer(state, add_special_tokens=False, truncation=False)["input_ids"]
    keep = min(len(state_ids), budget)
    while keep >= 0:
        clipped_state = tokenizer.decode(state_ids[:keep], skip_special_tokens=True) if keep > 0 else ""
        candidate = _format_chat_prompt(tokenizer, render_option_prompt(clipped_state, instruction, options, codes))
        tok_len = _token_length(tokenizer, candidate)
        if tok_len <= max_length:
            return candidate
        keep -= max(tok_len - max_length, 1)
    return None


def _question_instruction(q: Mapping[str, Any]) -> str:
    return str(q.get("instructions") or q.get("instruction") or "")


def _resolve_gold_label(rec: Mapping[str, Any], q: Mapping[str, Any], qi: int) -> int | None:
    raw = q.get("label")
    if raw is None:
        targets = rec.get("targets")
        if isinstance(targets, Sequence) and not isinstance(targets, (str, bytes)) and qi < len(targets):
            raw = targets[qi]
    if raw is None:
        return None
    lbl = int(raw)
    return lbl if 0 <= lbl < len(q["options"]) else None


@torch.inference_mode()
def _score_option_logits(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    option_counts: Sequence[int],
    code_token_ids: Sequence[int],
    *,
    max_length: int,
    device: str,
) -> list[list[float]]:
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=False).to(device)
    if enc["input_ids"].shape[1] > max_length:
        raise ValueError(
            f"Prompt batch token length {enc['input_ids'].shape[1]} exceeds max_length={max_length}; "
            "clip state before formatting instead of silently right-truncating options."
        )
    try:
        last_logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    except TypeError:
        last_logits = model(**enc, use_cache=False).logits[:, -1, :]
    out: list[list[float]] = []
    for idx, k in enumerate(option_counts):
        tids = torch.tensor(code_token_ids[:k], device=last_logits.device, dtype=torch.long)
        out.append(last_logits[idx].index_select(0, tids).float().cpu().tolist())
    return out


def _read_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = list(iter_parquet(path) if path.suffix == ".parquet" else iter_jsonl(path))
    return rows[:limit] if limit > 0 else rows


def run_teacher(args: argparse.Namespace) -> dict[str, Any]:
    """2-order prefill logprob labeling across all question slots with teacher temperature ``args.temperature``."""
    model, tok, codes, tids = _load_prefill_model(
        args.model, attn_implementation=args.attn_implementation, device=args.device
    )
    rows = _read_rows(args.input, args.limit)
    slot_probs_by_row: list[list[list[float] | None]] = [[None] * len(rec.get("questions") or []) for rec in rows]

    work_items: list[tuple[int, int, str, str, int]] = []
    skipped_over_length = 0
    for row_idx, rec in enumerate(rows):
        state = str(rec.get("state") or "")
        for qi, q in enumerate(rec.get("questions") or []):
            opts = q["options"]
            instr = _question_instruction(q)
            fwd_p = _build_bounded_prompt(tok, state, instr, opts, codes, max_length=args.max_length)
            rev_p = _build_bounded_prompt(tok, state, instr, list(reversed(opts)), codes, max_length=args.max_length)
            if fwd_p is None or rev_p is None:
                skipped_over_length += 1
                logger.warning(
                    "Skipping row %s slot %d: question + %d options exceed max_length=%d even with empty state.",
                    rec.get("id"),
                    qi,
                    len(opts),
                    args.max_length,
                )
                continue
            work_items.append((row_idx, qi, fwd_p, rev_p, len(opts)))

    for start in range(0, len(work_items), args.batch_size):
        chunk = work_items[start : start + args.batch_size]
        fwd_prompts = [item[2] for item in chunk]
        rev_prompts = [item[3] for item in chunk]
        counts = [item[4] for item in chunk]
        fwd_logits = _score_option_logits(
            model, tok, fwd_prompts, counts, tids, max_length=args.max_length, device=args.device
        )
        rev_logits = _score_option_logits(
            model, tok, rev_prompts, counts, tids, max_length=args.max_length, device=args.device
        )
        for (row_idx, qi, _, _, _), lf, lr in zip(chunk, fwd_logits, rev_logits, strict=True):
            pf = softmax_probs(lf, temperature=args.temperature)
            pr = list(reversed(softmax_probs(lr, temperature=args.temperature)))
            avg = normalize_distribution([0.5 * (a + b) for a, b in zip(pf, pr, strict=True)], len(pf))
            if avg is not None:
                slot_probs_by_row[row_idx][qi] = avg

    out_rows: list[dict[str, Any]] = []
    for rec, slot_probs in zip(rows, slot_probs_by_row, strict=True):
        if not any(p is not None for p in slot_probs):
            continue
        out_rows.append(
            {
                "id": rec["id"],
                "group_id": rec.get("group_id", rec["id"]),
                "model": args.model,
                "temperature": args.temperature,
                "probs": slot_probs[0],
                "slot_probs": slot_probs,
                "row": rec,
            }
        )
    written = write_jsonl(args.output, out_rows)
    return {
        "mode": "teacher",
        "model": args.model,
        "written": written,
        "skipped_over_length": skipped_over_length,
        "output": str(args.output),
    }


def _entry_slot_probs(entry: Mapping[str, Any], qi: int) -> Any:
    slot_probs = entry.get("slot_probs")
    if isinstance(slot_probs, list):
        return slot_probs[qi] if qi < len(slot_probs) else None
    return entry.get("probs") if qi == 0 else None


def _pool_distributions(distributions: Sequence[Sequence[float]]) -> tuple[list[float] | None, float, bool]:
    """Return ``(geometric_mean_probs, generalized_js_divergence, argmax_disagreed)`` across ``>= 2`` teachers."""
    m = len(distributions)
    k_len = len(distributions[0])
    geo = normalize_distribution(
        [math.exp(sum(math.log(max(p[k], 1e-9)) for p in distributions) / m) for k in range(k_len)],
        k_len,
    )
    if geo is None:
        return None, 0.0, False
    mean_p = [sum(p[k] for p in distributions) / m for k in range(k_len)]
    js = (
        sum(sum(p[k] * math.log(max(p[k], 1e-9) / max(mean_p[k], 1e-9)) for k in range(k_len)) for p in distributions)
        / m
    )
    disagreed = len({int(max(range(k_len), key=p.__getitem__)) for p in distributions}) > 1
    return geo, js, disagreed


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Log-linear pool across all distinct teachers (keyed by ``(teacher, id)``) and export top-K disagreements."""
    seen_teacher_id: set[tuple[str, str]] = set()
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for file_idx, path in enumerate(args.inputs):
        for rec in iter_jsonl(path):
            teacher = str(rec.get("model") or f"file:{file_idx}")
            rid = str(rec["id"])
            key = (teacher, rid)
            if key in seen_teacher_id:
                continue
            seen_teacher_id.add(key)
            by_id[rid].append(rec)

    pooled_rows: list[dict[str, Any]] = []
    disagreements: list[tuple[float, dict[str, Any]]] = []
    for entries in by_id.values():
        if len(entries) < 2:
            continue
        base = dict(entries[0]["row"])
        questions = base.get("questions") or []
        if not questions:
            continue

        new_questions: list[dict[str, Any]] = []
        pooled_slots: list[list[float] | None] = []
        max_disagreement_js = -1.0
        for qi, q in enumerate(questions):
            q_out = dict(q)
            k_len = len(q_out["options"])
            valid_probs: list[list[float]] = []
            for entry in entries:
                raw_p = _entry_slot_probs(entry, qi)
                norm_p = normalize_distribution(raw_p, k_len) if raw_p is not None else None
                if norm_p is not None:
                    valid_probs.append(norm_p)
            if len(valid_probs) < 2:
                pooled_slots.append(None)
                new_questions.append(q_out)
                continue
            geo, js, disagreed = _pool_distributions(valid_probs)
            if geo is None:
                pooled_slots.append(None)
                new_questions.append(q_out)
                continue
            q_out["soft_labels"] = geo
            pooled_slots.append(geo)
            new_questions.append(q_out)
            if disagreed and js > max_disagreement_js:
                max_disagreement_js = js

        if not any(p is not None for p in pooled_slots):
            continue
        base["questions"] = new_questions
        base["soft_labels"] = pooled_slots
        base["source"] = "phase3_pooled_soft"
        pooled_rows.append(base)
        if max_disagreement_js >= 0.0:
            disagreements.append((max_disagreement_js, base))

    written = write_jsonl(args.output, pooled_rows)
    or1_written = 0
    if args.disagreements_out is not None:
        disagreements.sort(key=lambda pair: -pair[0])
        or1_written = write_jsonl(args.disagreements_out, [row for _, row in disagreements[: args.top_disagreements]])
    return {"mode": "pool", "pooled": written, "or1_disagreements": or1_written}


def run_probe_idk(args: argparse.Namespace) -> dict[str, Any]:
    """Stage-0 zero-shot probe: convert slots where base ``P(gold) < threshold`` into self-calibrated IDK rows."""
    model, tok, codes, tids = _load_prefill_model(
        args.model, attn_implementation=args.attn_implementation, device=args.device
    )
    rows = _read_rows(args.input, args.limit)
    work_items: list[tuple[dict[str, Any], int, Mapping[str, Any], int, str]] = []
    skipped_over_length = 0
    for rec in rows:
        state = str(rec.get("state") or "")
        for qi, q in enumerate(rec.get("questions") or []):
            gold = _resolve_gold_label(rec, q, qi)
            if gold is None:
                continue
            prompt = _build_bounded_prompt(
                tok, state, _question_instruction(q), q["options"], codes, max_length=args.max_length
            )
            if prompt is None:
                skipped_over_length += 1
                logger.warning(
                    "Skipping IDK probe row %s slot %d: question + %d options exceed max_length=%d.",
                    rec.get("id"),
                    qi,
                    len(q["options"]),
                    args.max_length,
                )
                continue
            work_items.append((rec, qi, q, gold, prompt))

    idk_rows: list[dict[str, Any]] = []
    for start in range(0, len(work_items), args.batch_size):
        chunk = work_items[start : start + args.batch_size]
        prompts = [item[4] for item in chunk]
        counts = [len(item[2]["options"]) for item in chunk]
        logits_batch = _score_option_logits(
            model, tok, prompts, counts, tids, max_length=args.max_length, device=args.device
        )
        for (rec, qi, q, gold, _), logits in zip(chunk, logits_batch, strict=True):
            probs = softmax_probs(logits, temperature=1.0)
            if probs[gold] < args.idk_threshold:
                new_opts = [*q["options"], IDK_OPTION_TEXT]
                row_id = f"{rec['id']}__idk" if len(rec["questions"]) == 1 else f"{rec['id']}__q{qi}__idk"
                idk_rows.append(
                    make_decision_row(
                        row_id=row_id,
                        group_id=rec.get("group_id", rec["id"]),
                        source="student_self_calibrated_idk",
                        pillar="pillar5_safety_idk",
                        license_name=rec.get("license", "permissive"),
                        task="student_self_calibrated_idk",
                        state=rec["state"],
                        questions=[{**q, "options": new_opts, "label": len(new_opts) - 1}],
                    )
                )
    written = write_jsonl(args.output, idk_rows)
    return {
        "mode": "probe_idk",
        "model": args.model,
        "written": written,
        "skipped_over_length": skipped_over_length,
        "output": str(args.output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local GPU teacher labeling, log-linear pooling, and Stage-0 IDK probe."
    )
    parser.add_argument("--mode", choices=("teacher", "pool", "probe_idk"), required=True)
    parser.add_argument("--model", type=str, default="unsloth/gpt-oss-20b-BF16")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--inputs", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disagreements-out", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--idk-threshold", type=float, default=0.45)
    parser.add_argument("--top-disagreements", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.mode in ("teacher", "probe_idk") and args.input is None:
        parser.error("--input is required for teacher and probe_idk modes.")

    if args.mode == "teacher":
        res = run_teacher(args)
    elif args.mode == "pool":
        res = run_pool(args)
    else:
        res = run_probe_idk(args)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
