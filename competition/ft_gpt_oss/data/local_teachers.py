#!/usr/bin/env python3
"""Local GPU 2-teacher 2-order logprob labeling (Gemma-4-31B-it + Qwen3.8-27B), pooling, and Stage-0 GPT-OSS IDK probe."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
from halo.data.decision_protocol import build_default_option_codes
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.models.attention.gpt_oss_sinks import ensure_gpt_oss_local_flash

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GPT_OSS_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja"
IDK_OPTION_TEXT = "Insufficient information to determine the answer from the given state."


def _load_prefill_model(model_name: str, *, attn_implementation: str, device: str) -> tuple[Any, Any, list[str], list[int]]:
    assert_general_purpose_model(model_name)
    ensure_gpt_oss_local_flash()
    ensure_fa4_kernel_cache_env()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if "gpt-oss" in model_name.lower() and DEFAULT_GPT_OSS_TEMPLATE.is_file():
        tok.chat_template = DEFAULT_GPT_OSS_TEMPLATE.read_text(encoding="utf-8")
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if attn_implementation and attn_implementation != "auto":
        load_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).to(device).eval()

    codes: list[str] = []
    tids: list[int] = []
    for code in build_default_option_codes(64):
        enc = tok.encode(code, add_special_tokens=False)
        if len(enc) == 1:
            codes.append(code)
            tids.append(int(enc[0]))
    return model, tok, codes, tids


def _format_chat_prompt(tokenizer: Any, user_text: str) -> str:
    messages = [
        {"role": "system", "content": "Select the single best option code letter."},
        {"role": "user", "content": user_text},
    ]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{messages[0]['content']}\n\n{user_text}\nAnswer:"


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
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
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
    """2-order prefill logprob labeling with teacher temperature ``args.temperature``."""
    model, tok, codes, tids = _load_prefill_model(
        args.model, attn_implementation=args.attn_implementation, device=args.device
    )
    rows = _read_rows(args.input, args.limit)
    out_rows: list[dict[str, Any]] = []

    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        fwd_prompts: list[str] = []
        rev_prompts: list[str] = []
        counts: list[int] = []
        for rec in chunk:
            q = rec["questions"][0]
            opts = q["options"]
            fwd_prompts.append(_format_chat_prompt(tok, render_option_prompt(rec["state"], q["instructions"], opts, codes)))
            rev_prompts.append(_format_chat_prompt(tok, render_option_prompt(rec["state"], q["instructions"], list(reversed(opts)), codes)))
            counts.append(len(opts))

        fwd_logits = _score_option_logits(model, tok, fwd_prompts, counts, tids, max_length=args.max_length, device=args.device)
        rev_logits = _score_option_logits(model, tok, rev_prompts, counts, tids, max_length=args.max_length, device=args.device)
        for rec, lf, lr in zip(chunk, fwd_logits, rev_logits, strict=True):
            pf = softmax_probs(lf, temperature=args.temperature)
            pr = list(reversed(softmax_probs(lr, temperature=args.temperature)))
            avg = normalize_distribution([0.5 * (a + b) for a, b in zip(pf, pr, strict=True)], len(pf))
            if avg is None:
                continue
            out_rows.append(
                {
                    "id": rec["id"],
                    "group_id": rec.get("group_id", rec["id"]),
                    "model": args.model,
                    "temperature": args.temperature,
                    "probs": avg,
                    "row": rec,
                }
            )
    written = write_jsonl(args.output, out_rows)
    return {"mode": "teacher", "model": args.model, "written": written, "output": str(args.output)}


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Log-linear pool of 2 local teacher files + export top-K high-disagreement rows for OpenRouter OR1."""
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in args.inputs:
        for rec in iter_jsonl(path):
            by_id[str(rec["id"])].append(rec)

    pooled_rows: list[dict[str, Any]] = []
    disagreements: list[tuple[float, dict[str, Any]]] = []
    for rid, entries in by_id.items():
        if len(entries) < 2:
            continue
        p1, p2 = entries[0]["probs"], entries[1]["probs"]
        if len(p1) != len(p2):
            continue
        geo = normalize_distribution([math.sqrt(max(a, 1e-9) * max(b, 1e-9)) for a, b in zip(p1, p2, strict=True)], len(p1))
        if geo is None:
            continue
        base = dict(entries[0]["row"])
        q0 = dict(base["questions"][0])
        q0["soft_labels"] = geo
        base["questions"] = [q0, *base["questions"][1:]]
        base["soft_labels"] = [geo]
        base["source"] = "phase3_pooled_soft"
        pooled_rows.append(base)

        js = 0.5 * sum(
            (a * math.log(max(a, 1e-9) / max(0.5 * (a + b), 1e-9)) + b * math.log(max(b, 1e-9) / max(0.5 * (a + b), 1e-9)))
            for a, b in zip(p1, p2, strict=True)
        )
        if int(max(range(len(p1)), key=p1.__getitem__)) != int(max(range(len(p2)), key=p2.__getitem__)):
            disagreements.append((js, base))

    written = write_jsonl(args.output, pooled_rows)
    or1_written = 0
    if args.disagreements_out is not None:
        disagreements.sort(key=lambda pair: -pair[0])
        or1_written = write_jsonl(args.disagreements_out, [row for _, row in disagreements[: args.top_disagreements]])
    return {"mode": "pool", "pooled": written, "or1_disagreements": or1_written}


def run_probe_idk(args: argparse.Namespace) -> dict[str, Any]:
    """Stage-0 zero-shot GPT-OSS probe: convert rows where base ``P(gold) < threshold`` into self-calibrated IDK rows."""
    model, tok, codes, tids = _load_prefill_model(
        args.model, attn_implementation=args.attn_implementation, device=args.device
    )
    rows = _read_rows(args.input, args.limit)
    idk_rows: list[dict[str, Any]] = []

    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        prompts = [
            _format_chat_prompt(tok, render_option_prompt(r["state"], r["questions"][0]["instructions"], r["questions"][0]["options"], codes))
            for r in chunk
        ]
        counts = [len(r["questions"][0]["options"]) for r in chunk]
        logits_batch = _score_option_logits(model, tok, prompts, counts, tids, max_length=args.max_length, device=args.device)
        for rec, logits in zip(chunk, logits_batch, strict=True):
            q = rec["questions"][0]
            gold = int(q["label"])
            probs = softmax_probs(logits, temperature=1.0)
            if probs[gold] < args.idk_threshold:
                new_opts = [*q["options"], IDK_OPTION_TEXT]
                idk_rows.append(
                    make_decision_row(
                        row_id=f"{rec['id']}__idk",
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
    return {"mode": "probe_idk", "model": args.model, "written": written, "output": str(args.output)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local GPU teacher labeling, log-linear pooling, and Stage-0 IDK probe.")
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
    parser.add_argument("--attn-implementation", type=str, default="flash_attention_4")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    if args.mode == "teacher":
        res = run_teacher(args)
    elif args.mode == "pool":
        res = run_pool(args)
    else:
        res = run_probe_idk(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
