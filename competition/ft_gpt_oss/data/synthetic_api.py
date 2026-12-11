#!/usr/bin/env python3
"""Unified Nebius Token Factory (N1, N2, N3, N4, score_boost) & OpenRouter (OR1, OR2, OR3) data runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from competition.ft_gpt_oss.data.api_client import (
    ChatAPIClient,
    SpendTracker,
    extract_choice_text,
    extract_first_token_logprobs,
    run_resumable_batch,
)
from competition.ft_gpt_oss.data.common import (
    PROPRIETARY_PROSE_KEYS,
    iter_jsonl,
    iter_parquet,
    make_decision_row,
    normalize_distribution,
    render_option_prompt,
    softmax_probs,
    stable_hash_int,
    write_parquet,
)
from competition.ft_gpt_oss.data.decontaminate import ForbiddenIndex
from halo.data.decision_protocol import build_default_option_codes

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "N1": {
        "provider": "nebius",
        "cap_usd": 36.0,
        "models": (
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "google/gemma-3-27b-it",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        ),
    },
    "N2": {
        "provider": "nebius",
        "cap_usd": 32.0,
        "models": ("Qwen/Qwen3.8-27B", "Qwen/Qwen3-30B-A3B-Instruct-2507", "google/gemma-3-27b-it"),
    },
    "N3": {
        "provider": "nebius",
        "cap_usd": 20.0,
        "models": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "google/gemma-3-27b-it"),
    },
    "N4": {
        "provider": "nebius",
        "cap_usd": 10.21,
        "models": ("Qwen/Qwen3.8-27B", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        "verify_models": (
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "google/gemma-3-27b-it",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        ),
    },
    "score_boost": {
        "provider": "nebius",
        "cap_usd": 12.0,
        "models": (
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "google/gemma-3-27b-it",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        ),
    },
    "OR1": {
        "provider": "openrouter",
        "cap_usd": 11.0,
        "models": (
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5.5",
            "openai/gpt-6.1-terra",
            "anthropic/claude-sonnet-5.5",
        ),
    },
    "OR2": {
        "provider": "openrouter",
        "cap_usd": 5.0,
        "models": ("openai/gpt-6-luna", "anthropic/claude-haiku-5.5", "google/gemini-3.8-flash"),
    },
    "OR3": {
        "provider": "openrouter",
        "cap_usd": 5.0,
        "models": (
            "openai/gpt-6.2-sol",
            "anthropic/claude-sonnet-5.5",
            "google/gemini-3.8-flash",
            "openai/gpt-6-luna",
        ),
    },
}

_N2_TRACKS = (
    ("nebius_n2_tool_gatekeeping", "pillar3_tools_rag_rubric", "tool gatekeeping with abstain/ask/call options"),
    ("nebius_n2_rubric_scoring_0_4", "pillar3_tools_rag_rubric", "0-4 ordinal rubric evaluation with clear anchors"),
    ("nebius_n2_counterfactual_idk", "pillar5_safety_idk", "insufficient-information / IDK vs answerable twin"),
    ("nebius_n2_multi_format_decision", "pillar3_tools_rag_rubric", "structured JSON/table state with 3-5 options"),
)
_SCORE_DOMAINS = (
    "code_review_quality",
    "rag_groundedness",
    "customer_support_empathy",
    "instruction_adherence",
    "medical_triage_urgency",
    "financial_risk_severity",
    "legal_clause_compliance",
    "technical_writing_clarity",
)
_SCORE_SCALES: tuple[tuple[str, ...], ...] = (
    ("1", "2", "3"),
    ("1", "2", "3", "4"),
    ("0", "1", "2", "3", "4"),
    ("1", "2", "3", "4", "5"),
)


def _strip_proprietary_prose(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if k.lower() not in PROPRIETARY_PROSE_KEYS}


def _parse_json_object(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def _two_order_logprob_probs(
    client: ChatAPIClient,
    model: str,
    state: str,
    instruction: str,
    options: Sequence[str],
) -> list[float] | None:
    """Query ``model`` in original and reversed option order, averaging aligned softmax probabilities."""
    k = len(options)
    codes = build_default_option_codes(k)
    orders = [list(range(k)), list(reversed(range(k)))]
    aligned: list[list[float]] = []

    for perm in orders:
        perm_opts = [options[i] for i in perm]
        prompt = render_option_prompt(state, instruction, perm_opts, codes)
        resp = await client.chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": "Reply with ONLY the single option code letter (A, B, C, ...)."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=min(20, max(k, 5)),
        )
        lp_map = extract_first_token_logprobs(resp)
        if not lp_map:
            return None
        floor = min(lp_map.values()) - 6.0
        raw_lp = [lp_map.get(codes[j], floor) for j in range(k)]
        probs_perm = softmax_probs(raw_lp, temperature=1.0)
        unperm = [0.0] * k
        for new_i, orig_i in enumerate(perm):
            unperm[orig_i] = probs_perm[new_i]
        aligned.append(unperm)

    return normalize_distribution([0.5 * (aligned[0][i] + aligned[1][i]) for i in range(k)], k)


async def _n1_worker(item: dict[str, Any], *, client: ChatAPIClient) -> dict[str, Any] | None:
    """N1: 2-order logprob soft distillation (Qwen3-30B + Gemma3-27B) with DeepSeek-V4.1-Flash escalation."""
    q = item["questions"][0]
    p_qwen = await _two_order_logprob_probs(
        client, "Qwen/Qwen3-30B-A3B-Instruct-2507", item["state"], q["instructions"], q["options"]
    )
    p_gemma = await _two_order_logprob_probs(
        client, "google/gemma-3-27b-it", item["state"], q["instructions"], q["options"]
    )
    if p_qwen is None or p_gemma is None:
        return None
    if int(max(range(len(p_qwen)), key=p_qwen.__getitem__)) != int(max(range(len(p_gemma)), key=p_gemma.__getitem__)):
        # Disagreement -> escalate to DeepSeek-V4.1-Flash (label only, no CoT prose stored).
        codes = build_default_option_codes(len(q["options"]))
        resp = await client.chat_completion(
            model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            messages=[
                {"role": "system", "content": 'Think carefully, then return JSON: {"answer_code": "A"}.'},
                {
                    "role": "user",
                    "content": render_option_prompt(item["state"], q["instructions"], q["options"], codes),
                },
            ],
            max_tokens=384,
            temperature=0.0,
        )
        parsed = _parse_json_object(extract_choice_text(resp))
        code = str((parsed or {}).get("answer_code") or "").strip().upper()
        if code in codes:
            idx = codes.index(code)
            eps = 0.05
            k = len(q["options"])
            pooled = [(1.0 - eps if i == idx else eps / max(k - 1, 1)) for i in range(k)]
        else:
            pooled = [0.5 * (a + b) for a, b in zip(p_qwen, p_gemma, strict=True)]
    else:
        # Geometric (log-linear) pool on agreement.
        raw = [math.sqrt(max(a, 1e-9) * max(b, 1e-9)) for a, b in zip(p_qwen, p_gemma, strict=True)]
        pooled = normalize_distribution(raw, len(raw)) or p_qwen

    return {
        "id": item["id"],
        "group_id": item.get("group_id", item["id"]),
        "source": "nebius_n1_soft_distill",
        "pillar": item.get("pillar", "pillar3_tools_rag_rubric"),
        "license": item.get("license", "permissive"),
        "task": item.get("task", "n1_soft"),
        "state": item["state"],
        "questions": [{**q, "soft_labels": pooled}],
        "targets": [int(max(range(len(pooled)), key=pooled.__getitem__))],
        "soft_labels": [pooled],
    }


async def _n2_worker(
    item: dict[str, Any], *, client: ChatAPIClient, forbidden: ForbiddenIndex | None
) -> dict[str, Any] | None:
    """N2: Synthetic 4-track decision states generated via Nebius Token Factory."""
    track_idx = stable_hash_int(item["id"]) % len(_N2_TRACKS)
    source, pillar, desc = _N2_TRACKS[track_idx]
    model = STAGE_SPECS["N2"]["models"][stable_hash_int(f"m:{item['id']}") % len(STAGE_SPECS["N2"]["models"])]
    resp = await client.chat_completion(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Generate one realistic, self-contained decision example as strict JSON: "
                    '{"state": "...", "type": "choice|noul|score", "instructions": "...", '
                    '"options": ["..."], "label": 0}. Keep options mutually exclusive and verifiable from state.'
                ),
            },
            {"role": "user", "content": f"Topic seed #{item['idx']}: create a {desc} case."},
        ],
        max_tokens=768,
        temperature=0.7,
    )
    parsed = _parse_json_object(extract_choice_text(resp))
    if not parsed:
        return None
    opts = parsed.get("options")
    lbl = parsed.get("label")
    state = str(parsed.get("state") or "").strip()
    instr = str(parsed.get("instructions") or "").strip()
    if not state or not instr or not isinstance(opts, list) or len(opts) < 2 or not isinstance(lbl, int):
        return None
    if not (0 <= lbl < len(opts)):
        return None
    if forbidden is not None and (forbidden.match_reason(state) or forbidden.match_reason(instr)):
        return None
    return make_decision_row(
        row_id=item["id"],
        group_id=item["id"],
        source=source,
        pillar=pillar,
        license_name="apache-2.0",
        task=source,
        state=state,
        questions=[
            {
                "id": "q0",
                "type": str(parsed.get("type") or "choice"),
                "instructions": instr,
                "options": [str(o) for o in opts],
                "label": lbl,
            }
        ],
    )


async def _n3_worker(item: dict[str, Any], *, client: ChatAPIClient) -> dict[str, Any] | None:
    """N3: 2-family label-noise and options-only shortcut audit."""
    q = item["questions"][0]
    gold = int(q["label"])
    p_full_1 = await _two_order_logprob_probs(
        client, "Qwen/Qwen3-30B-A3B-Instruct-2507", item["state"], q["instructions"], q["options"]
    )
    p_full_2 = await _two_order_logprob_probs(
        client, "google/gemma-3-27b-it", item["state"], q["instructions"], q["options"]
    )
    p_opt_only = await _two_order_logprob_probs(
        client, "Qwen/Qwen3-30B-A3B-Instruct-2507", "[STATE REDACTED]", q["instructions"], q["options"]
    )
    if p_full_1 is None or p_full_2 is None or p_opt_only is None:
        return None
    pred1 = int(max(range(len(p_full_1)), key=p_full_1.__getitem__))
    pred2 = int(max(range(len(p_full_2)), key=p_full_2.__getitem__))
    double_disagree = pred1 != gold and pred2 != gold and p_full_1[pred1] >= 0.75 and p_full_2[pred2] >= 0.75
    shortcut = int(max(range(len(p_opt_only)), key=p_opt_only.__getitem__)) == gold and p_opt_only[gold] >= 0.85
    verdict = "drop_or_escalate" if (double_disagree or shortcut) else "keep"
    return {
        "id": item["id"],
        "verdict": verdict,
        "double_confident_gold_disagreement": double_disagree,
        "options_only_shortcut": shortcut,
    }


async def _n4_worker(
    item: dict[str, Any], *, client: ChatAPIClient, forbidden: ForbiddenIndex | None
) -> dict[str, Any] | None:
    """N4: Error-mined counterfactual hard-negative twin + 3-model soft verification."""
    q = item["questions"][0]
    gen_model = STAGE_SPECS["N4"]["models"][stable_hash_int(item["id"]) % len(STAGE_SPECS["N4"]["models"])]
    resp = await client.chat_completion(
        model=gen_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the state minimally so the correct answer flips to a different option while staying "
                    'realistic and unambiguous. Return JSON: {"state": "...", "label": <int>}.'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "state": item["state"],
                        "instructions": q["instructions"],
                        "options": q["options"],
                        "old_label": q["label"],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        max_tokens=768,
        temperature=0.6,
    )
    parsed = _parse_json_object(extract_choice_text(resp))
    if not parsed:
        return None
    new_state = str(parsed.get("state") or "").strip()
    if not new_state or (forbidden is not None and forbidden.match_reason(new_state)):
        return None

    # 3-model soft verification over the generated twin (prevents noisy synthetic labels).
    probs_list: list[list[float]] = []
    for v_model in STAGE_SPECS["N4"]["verify_models"]:
        p = await _two_order_logprob_probs(client, v_model, new_state, q["instructions"], q["options"])
        if p is not None:
            probs_list.append(p)
    if not probs_list:
        return None
    k = len(q["options"])
    avg = normalize_distribution([sum(p[i] for p in probs_list) / len(probs_list) for i in range(k)], k)
    if avg is None:
        return None
    verified_label = int(max(range(k), key=avg.__getitem__))
    return make_decision_row(
        row_id=f"{item['id']}__n4",
        group_id=f"{item.get('group_id', item['id'])}__n4",
        source="nebius_n4_hard_negative",
        pillar=item.get("pillar", "pillar3_tools_rag_rubric"),
        license_name="apache-2.0",
        task=item.get("task", "n4_hard_negative"),
        state=new_state,
        questions=[{**q, "label": verified_label, "soft_labels": avg}],
        soft_labels=[avg],
    )


async def _score_boost_worker(
    item: dict[str, Any], *, client: ChatAPIClient, forbidden: ForbiddenIndex | None
) -> dict[str, Any] | None:
    """Nebius multi-scale ordinal score rubric synthesis (28,021 rows)."""
    domain = _SCORE_DOMAINS[item["idx"] % len(_SCORE_DOMAINS)]
    scale = _SCORE_SCALES[(item["idx"] // len(_SCORE_DOMAINS)) % len(_SCORE_SCALES)]
    target_level = (item["idx"] // (len(_SCORE_DOMAINS) * len(_SCORE_SCALES))) % len(scale)
    model = STAGE_SPECS["score_boost"]["models"][item["idx"] % len(STAGE_SPECS["score_boost"]["models"])]
    resp = await client.chat_completion(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Create a concrete rubric-scoring state clearly earning the requested ordinal level. "
                    'Return strict JSON: {"state": "...", "instructions": "..."}.'
                ),
            },
            {
                "role": "user",
                "content": f"Domain: {domain}. Scale: {list(scale)}. Target level: {scale[target_level]} (index {target_level}).",
            },
        ],
        max_tokens=640,
        temperature=0.7,
    )
    parsed = _parse_json_object(extract_choice_text(resp))
    if not parsed:
        return None
    state = str(parsed.get("state") or "").strip()
    instr = str(parsed.get("instructions") or f"Score {domain} on scale {scale[0]}-{scale[-1]}.").strip()
    if not state or (forbidden is not None and forbidden.match_reason(state)):
        return None
    return make_decision_row(
        row_id=item["id"],
        group_id=item["id"],
        source="nebius_score_boost",
        pillar="pillar3_tools_rag_rubric",
        license_name="apache-2.0",
        task=f"score_{domain}",
        state=state,
        questions=[
            {"id": "score", "type": "score", "instructions": instr, "options": list(scale), "label": target_level}
        ],
    )


async def _openrouter_consensus_worker(
    item: dict[str, Any], *, client: ChatAPIClient, stage: str
) -> dict[str, Any] | None:
    """OR1 / OR2 / OR3: Multi-judge frontier consensus via OpenRouter (stores calibrated votes/probs, zero CoT prose)."""
    q = item["questions"][0]
    k = len(q["options"])
    codes = build_default_option_codes(k)
    prompt = render_option_prompt(item["state"], q["instructions"], q["options"], codes)
    votes = [0.0] * k
    judges_used: list[str] = []

    for model in STAGE_SPECS[stage]["models"]:
        resp = await client.chat_completion(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": 'Return strict JSON with only the winning option code: {"answer_code": "A"}.',
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=32,
            temperature=0.0,
        )
        parsed = _parse_json_object(extract_choice_text(resp))
        code = str((parsed or {}).get("answer_code") or "").strip().upper()
        if code in codes:
            votes[codes.index(code)] += 1.0
            judges_used.append(model)

    soft = normalize_distribution(votes, k)
    if soft is None:
        return None
    winner = int(max(range(k), key=soft.__getitem__))
    return _strip_proprietary_prose(
        {
            "id": item["id"],
            "group_id": item.get("group_id", item["id"]),
            "source": f"openrouter_{stage.lower()}_consensus",
            "pillar": item.get("pillar", "pillar3_tools_rag_rubric"),
            "license": item.get("license", "permissive"),
            "task": item.get("task", stage.lower()),
            "state": item["state"],
            "questions": [_strip_proprietary_prose({**q, "label": winner, "soft_labels": soft})],
            "targets": [winner],
            "soft_labels": [soft],
            "judges": judges_used,
        }
    )


def _load_stage_inputs(stage: str, data_root: Path, limit: int) -> list[dict[str, Any]]:
    if stage in ("N2", "score_boost"):
        n = limit if limit > 0 else (126_052 if stage == "N2" else 28_021)
        return [{"id": f"{stage.lower()}_{i}", "idx": i} for i in range(n)]
    if stage == "OR1":
        src = data_root / "or1_candidates.jsonl"
        rows = list(iter_jsonl(src))
    elif stage == "N4":
        src = data_root / "stage1_errors.jsonl"
        rows = list(iter_jsonl(src))
    else:
        src = data_root / "frontier_2m" / ("val.parquet" if stage in ("OR2", "OR3") else "train.parquet")
        rows = list(iter_parquet(src))
    return rows[:limit] if limit > 0 else rows


async def _run_stage(args: argparse.Namespace) -> dict[str, Any]:
    spec = STAGE_SPECS[args.stage]
    cap = args.cap_usd if args.cap_usd > 0 else float(spec["cap_usd"])
    tracker = SpendTracker(cap_usd=cap)
    if args.forbidden_index is not None and not args.forbidden_index.is_file():
        raise FileNotFoundError(f"--forbidden-index file not found: {args.forbidden_index}")
    forbidden = ForbiddenIndex.load(args.forbidden_index) if args.forbidden_index is not None else None
    items = _load_stage_inputs(args.stage, args.data_root, args.limit)
    out_dir = args.data_root / "credits"
    out_jsonl = out_dir / f"{args.stage.lower()}_output.jsonl"

    async with ChatAPIClient(spec["provider"], tracker=tracker) as client:
        if args.stage == "N1":
            worker = partial(_n1_worker, client=client)
        elif args.stage == "N2":
            worker = partial(_n2_worker, client=client, forbidden=forbidden)
        elif args.stage == "N3":
            worker = partial(_n3_worker, client=client)
        elif args.stage == "N4":
            worker = partial(_n4_worker, client=client, forbidden=forbidden)
        elif args.stage == "score_boost":
            worker = partial(_score_boost_worker, client=client, forbidden=forbidden)
        else:
            worker = partial(_openrouter_consensus_worker, client=client, stage=args.stage)

        stats = await run_resumable_batch(
            items, output_jsonl=out_jsonl, worker_fn=worker, concurrency=args.concurrency
        )

    if args.stage == "score_boost":
        write_parquet(args.data_root / "nebius_score_boost.parquet", iter_jsonl(out_jsonl))
    return {
        "stage": args.stage,
        "provider": spec["provider"],
        "output": str(out_jsonl),
        "stats": stats,
        "spent_usd": round(tracker.spent_usd, 4),
        "calls": tracker.calls,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Nebius Token Factory & OpenRouter data stages.")
    parser.add_argument("--stage", choices=tuple(STAGE_SPECS), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--forbidden-index", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cap-usd", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args(argv)
    sys.stdout.write(json.dumps(asyncio.run(_run_stage(args)), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
