"""Option-code-locked single-pass soft-target teacher distillation using google/gemma-4-31B-it."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from halo.data.decision_protocol import (
    DECISION_SYSTEM_PROMPT,
    build_special_token_escapes,
    discover_single_token_codes,
    escape_special_tokens,
    format_value,
    normalize_question_options,
    render_question_text,
)
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import (
    apply_family_patches,
    auto_load_model,
    resolve_build_config,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation

from .sources import canonicalize_row, is_strict_gold_argmax, read_parquet_rows, write_parquet_atomic

log = logging.getLogger(__name__)

DEFAULT_TEACHER_MODEL = "google/gemma-4-31B-it"
DEFAULT_STUDENT_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_DISTILL_TEMPERATURE = 1.25
DEFAULT_NUM_OPTION_CODES = 255
HIGHK_FALLBACK_PASS_RATE = 0.40
PARITY_MAX_ABS_DIFF = 1e-2

_FORBIDDEN_DECISION_TEACHER_TOKENS: tuple[str, ...] = (
    "decision",
    "jev",
    "sieve",
    "crivo",
    "d3-",
    "d3_",
    "deciformer",
    "decisionformer",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class OptionCodeLock:
    """Frozen single-token option-code vocabulary shared between student and teacher tokenizers."""

    student_model: str
    codes: tuple[str, ...]
    student_token_ids: tuple[int, ...]

    def save(self, path: Path) -> None:
        """Write frozen option codes to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.student_model,
            "num_options": len(self.codes),
            "codes": list(self.codes),
            "token_ids": list(self.student_token_ids),
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True, kw_only=True)
class LogitParityResult:
    """Startup numerical parity check result for fast last-token logit extraction."""

    selected_mode: str
    softcap: float | None
    diff_logits_to_keep_1: float | None
    diff_backbone_lm_head: float | None
    passed: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class DistillConfig:
    """Configuration for local single-pass teacher distillation."""

    teacher_model: str = DEFAULT_TEACHER_MODEL
    student_tokenizer: str = DEFAULT_STUDENT_MODEL
    temperature: float = DEFAULT_DISTILL_TEMPERATURE
    max_length: int = 4096
    num_option_codes: int = DEFAULT_NUM_OPTION_CODES
    device: str = "cuda:0"
    attn_implementation: str = "sdpa"


def assert_general_purpose_teacher(model_id: str) -> None:
    """Reject any decision-model checkpoint as a distillation teacher."""
    lowered = model_id.strip().lower()
    for token in _FORBIDDEN_DECISION_TEACHER_TOKENS:
        if token in lowered:
            raise ValueError(f"Forbidden decision-model teacher {model_id!r} (matched {token!r}).")


def assert_single_token_roundtrip(tokenizer: Any, codes: Sequence[str], *, label: str = "tokenizer") -> list[int]:
    """Assert every option code maps to a distinct single non-special token and round-trips cleanly."""
    special_ids = {int(tid) for tid in (getattr(tokenizer, "all_special_ids", None) or ())}
    raw_unk = getattr(tokenizer, "unk_token_id", None)
    unk_id = int(raw_unk) if raw_unk is not None else None
    token_ids: list[int] = []
    seen_ids: set[int] = set()
    failures: list[str] = []

    for idx, code in enumerate(codes):
        encoded = tokenizer.encode(code, add_special_tokens=False)
        if len(encoded) != 1:
            failures.append(f"[{idx}] {code!r} -> {len(encoded)} tokens")
            continue
        tid = int(encoded[0])
        if tid in special_ids or (unk_id is not None and tid == unk_id):
            failures.append(f"[{idx}] {code!r} -> special/unk {tid}")
            continue
        if tid in seen_ids:
            failures.append(f"[{idx}] {code!r} -> duplicate token {tid}")
            continue
        if tokenizer.decode([tid], skip_special_tokens=False) != code:
            failures.append(f"[{idx}] {code!r} -> round-trip mismatch")
            continue
        seen_ids.add(tid)
        token_ids.append(tid)

    if failures:
        raise ValueError(f"[{label}] {len(failures)}/{len(codes)} option codes failed: {'; '.join(failures[:8])}")
    return token_ids


def freeze_option_codes(
    tokenizer: Any,
    *,
    student_model: str = DEFAULT_STUDENT_MODEL,
    num_options: int = DEFAULT_NUM_OPTION_CODES,
) -> OptionCodeLock:
    """Discover and verify ``num_options`` single-token option codes via Halo's canonical protocol."""
    codes, token_ids = discover_single_token_codes(tokenizer, num_options)
    if len(codes) != num_options:
        raise ValueError(f"Expected {num_options} single-token option codes, discovered {len(codes)}.")
    verified_ids = assert_single_token_roundtrip(tokenizer, codes, label=student_model)
    if verified_ids != token_ids:
        raise ValueError("Discovered option token IDs diverged from round-trip verification.")
    return OptionCodeLock(student_model=student_model, codes=tuple(codes), student_token_ids=tuple(token_ids))


def softmax_temperature(
    logits: Sequence[float] | np.ndarray, temperature: float = DEFAULT_DISTILL_TEMPERATURE
) -> np.ndarray:
    """Compute numerically stable fp64 softmax(logits / temperature)."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float64)


def compute_prob_stats(probs: Sequence[float] | np.ndarray, gold: int) -> dict[str, float | int]:
    """Return argmax, p_gold, margin against runner-up, and 0-indexed rank of ``gold``."""
    arr = np.asarray(probs, dtype=np.float64)
    k = int(arr.size)
    argmax = int(np.argmax(arr))
    p_gold = float(arr[gold])
    order = np.argsort(-arr, kind="mergesort")
    rank_gold = int(np.where(order == gold)[0][0])
    margin = p_gold - float(np.max(np.delete(arr, gold))) if k > 1 else p_gold
    return {"k": k, "argmax": argmax, "p_gold": p_gold, "margin": margin, "rank_gold": rank_gold}


def gate_teacher_probs(
    bucket: str, probs: Sequence[float] | np.ndarray, gold: int
) -> tuple[bool, dict[str, float | int]]:
    """Apply K-aware teacher soft-logit acceptance gates for Lever 1, Lever 2, and Lever 3A/3B."""
    stats = compute_prob_stats(probs, gold)
    k = int(stats["k"])
    strict_top1 = is_strict_gold_argmax(probs, gold)
    if bucket == "lever2":
        passed = strict_top1 and float(stats["p_gold"]) >= 0.45
    elif bucket in ("lever3a", "lever3b"):
        passed = strict_top1 and float(stats["p_gold"]) >= 0.35
    elif bucket == "lever1":
        if k >= 20:
            p_thresh = max(0.15, 2.5 / float(k))
            passed = strict_top1 and float(stats["p_gold"]) >= p_thresh and float(stats["margin"]) >= 0.03
        else:
            passed = strict_top1 and float(stats["p_gold"]) >= 0.35
    else:
        raise ValueError(f"Unknown distillation bucket: {bucket!r}.")
    return passed, stats


def choose_dynamic_batch_size(max_seq_len: int) -> int:
    """Select length-bucketed batch size for single-pass 31B bf16 scoring."""
    if max_seq_len <= 1024:
        return 48
    if max_seq_len <= 2048:
        return 24
    return 12


def make_length_sorted_batches(lengths: Sequence[int]) -> list[list[int]]:
    """Pack token-length indices longest-first into dynamic batches."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    pos = 0
    while pos < len(order):
        bs = choose_dynamic_batch_size(lengths[order[pos]])
        batches.append(order[pos : pos + bs])
        pos += bs
    return batches


def render_single_pass_prompt(
    tokenizer: Any,
    state: Any,
    question: Mapping[str, Any],
    codes: Sequence[str],
    escapes: Sequence[str],
) -> tuple[str, int]:
    """Render Halo's exact single-pass decision prompt with ``enable_thinking=False``."""
    _, option_descriptions = normalize_question_options(question)
    k = len(option_descriptions)
    if k > len(codes):
        raise ValueError(f"Question requires {k} option codes, only {len(codes)} available.")
    safe_state = escape_special_tokens(format_value(state), escapes)
    q_text = render_question_text(question, codes[:k], escapes, option_descriptions=option_descriptions)
    messages = [
        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
        {"role": "user", "content": f"State:\n{safe_state}\n\n{q_text}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return str(prompt), k


def verify_last_token_logit_parity(model: Any, tokenizer: Any, device: torch.device) -> LogitParityResult:
    """Verify ``logits_to_keep=1`` matches full-sequence last-token logits within ``1e-2``."""
    text_cfg = getattr(model.config, "text_config", model.config)
    raw_cap = getattr(text_cfg, "final_logit_softcapping", None)
    softcap = float(raw_cap) if raw_cap is not None else None

    probes = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": "State:\nSky.\n\nQuestion:\nColor?\nOptions:\nA: Blue\nB: Red"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": "State:\n2 + 2 = 4.\n\nQuestion:\nValue?\nOptions:\nA: 3\nB: 4\nC: 5"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
    ]
    enc = tokenizer(probes, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.inference_mode():
        ref_last = (
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=0)
            .logits[:, -1, :]
            .float()
        )
        diff_k1 = float("inf")
        try:
            k1_last = (
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1)
                .logits[:, -1, :]
                .float()
            )
            diff_k1 = float((ref_last - k1_last).abs().max().item())
        except TypeError:
            pass

        diff_bb = float("inf")
        bb_attr = ""
        for attr in ("model", "language_model"):
            bb = getattr(model, attr, None)
            if bb is None:
                continue
            bb_out = bb(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
            lm_out = model.lm_head(bb_out.last_hidden_state[:, -1, :]).float()
            if softcap is not None:
                lm_out = torch.tanh(lm_out / softcap) * softcap
            cand_diff = float((ref_last - lm_out).abs().max().item())
            if cand_diff < diff_bb:
                diff_bb = cand_diff
                bb_attr = attr

    if diff_k1 < PARITY_MAX_ABS_DIFF:
        mode = "logits_to_keep"
    elif diff_bb < PARITY_MAX_ABS_DIFF:
        mode = f"backbone:{bb_attr}"
    else:
        raise RuntimeError(
            f"Last-token logit parity check failed (diff_k1={diff_k1:.6f}, diff_backbone={diff_bb:.6f})."
        )
    return LogitParityResult(
        selected_mode=mode,
        softcap=softcap,
        diff_logits_to_keep_1=round(diff_k1, 6) if math.isfinite(diff_k1) else None,
        diff_backbone_lm_head=round(diff_bb, 6) if math.isfinite(diff_bb) else None,
        passed=True,
    )


def _extract_last_token_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    mode: str,
    softcap: float | None,
) -> torch.Tensor:
    with torch.inference_mode():
        if mode == "logits_to_keep":
            return (
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1)
                .logits[:, -1, :]
                .float()
            )
        bb = getattr(model, mode.split(":", 1)[1])
        last_h = bb(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state[:, -1, :]
        logits = model.lm_head(last_h).float()
        return torch.tanh(logits / softcap) * softcap if softcap is not None else logits


def _score_subbatch(
    model: Any,
    sub_indices: Sequence[int],
    prompt_ids: Sequence[Sequence[int]],
    slot_ks: Sequence[int],
    option_ids_t: torch.Tensor,
    *,
    pad_id: int,
    device: torch.device,
    mode: str,
    softcap: float | None,
    temperature: float,
) -> list[tuple[int, np.ndarray, float]]:
    max_len = max(len(prompt_ids[i]) for i in sub_indices)
    bs = len(sub_indices)
    ids_t = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    mask_t = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for bi, idx in enumerate(sub_indices):
        seq = prompt_ids[idx]
        ids_t[bi, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
        mask_t[bi, max_len - len(seq) :] = 1
    last_logits = _extract_last_token_logits(model, ids_t, mask_t, mode=mode, softcap=softcap)
    lse_cpu = torch.logsumexp(last_logits, dim=-1).cpu().numpy()
    opt_cpu = last_logits.index_select(dim=-1, index=option_ids_t).cpu().numpy()
    results: list[tuple[int, np.ndarray, float]] = []
    for bi, idx in enumerate(sub_indices):
        k = slot_ks[idx]
        opt_logits = opt_cpu[bi, :k]
        probs = softmax_temperature(opt_logits, temperature=temperature)
        mass = float(np.sum(np.exp(opt_logits.astype(np.float64) - float(lse_cpu[bi]))))
        results.append((idx, probs, mass))
    return results


def score_prompt_batches(
    model: Any,
    prompt_ids: Sequence[Sequence[int]],
    slot_ks: Sequence[int],
    option_ids_t: torch.Tensor,
    *,
    pad_id: int,
    device: torch.device,
    mode: str,
    softcap: float | None,
    temperature: float = DEFAULT_DISTILL_TEMPERATURE,
) -> tuple[list[np.ndarray], list[float]]:
    """Score length-sorted prompt batches with automatic OOM half-batch splitting."""
    n = len(prompt_ids)
    out_probs: list[np.ndarray | None] = [None] * n
    out_mass: list[float] = [0.0] * n
    for batch in make_length_sorted_batches([len(ids) for ids in prompt_ids]):
        queue: list[list[int]] = [batch]
        while queue:
            sub = queue.pop(0)
            try:
                scored = _score_subbatch(
                    model,
                    sub,
                    prompt_ids,
                    slot_ks,
                    option_ids_t,
                    pad_id=pad_id,
                    device=device,
                    mode=mode,
                    softcap=softcap,
                    temperature=temperature,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(sub) <= 1:
                    raise
                mid = len(sub) // 2
                queue.insert(0, sub[mid:])
                queue.insert(0, sub[:mid])
                continue
            for idx, probs, mass in scored:
                out_probs[idx] = probs
                out_mass[idx] = mass
    return [p for p in out_probs if p is not None], out_mass


def attach_and_gate_scores(
    bucket: str,
    raw_rows: Sequence[Mapping[str, Any]],
    score_map: Mapping[tuple[str, int], Mapping[str, Any]],
    *,
    highk_total_quota: int = 36_000,
) -> tuple[list[tuple[dict[str, Any], float, bool]], dict[str, Any]]:
    """Attach teacher probabilities to candidate rows and apply K-aware acceptance gates."""
    passed_by_src: dict[str, list[tuple[dict[str, Any], float, bool]]] = defaultdict(list)
    fallback_by_src: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    total_by_src: Counter[str] = Counter()
    passed_by_src_n: Counter[str] = Counter()
    vocab_masses: list[float] = []

    for raw in raw_rows:
        rid = str(raw["id"])
        src = str(raw.get("source") or "unknown")
        total_by_src[src] += 1
        qs = raw["questions"]
        tgs = raw.get("targets")
        slot_probs: list[list[float]] = []
        all_scored = True
        all_passed = True
        all_top3 = True
        min_margin = float("inf")
        min_pgold = float("inf")

        for s_idx, q in enumerate(qs):
            sc = score_map.get((rid, s_idx))
            if sc is None:
                all_scored = False
                break
            vocab_masses.append(float(sc["vocab_opt_mass"]))
            gold = int(q["label"]) if q.get("label") is not None else int(tgs[s_idx])
            probs_arr = np.asarray(sc["probs"], dtype=np.float64)
            ok, st = gate_teacher_probs(bucket, probs_arr, gold)
            if not ok:
                all_passed = False
            if int(st["rank_gold"]) >= 3:
                all_top3 = False
            min_margin = min(min_margin, float(st["margin"]))
            min_pgold = min(min_pgold, float(st["p_gold"]))
            slot_probs.append(probs_arr.tolist())

        if not all_scored:
            continue
        if all_passed:
            patched = {
                **raw,
                "questions": [{**q, "soft_labels": slot_probs[i]} for i, q in enumerate(qs)],
                "soft_labels": slot_probs,
            }
            passed_by_src[src].append((canonicalize_row(patched), min_margin, True))
            passed_by_src_n[src] += 1
        elif bucket == "lever1" and all_top3:
            patched = {
                **raw,
                "questions": [{**q, "soft_labels": None} for q in qs],
                "soft_labels": [None for _ in qs],
            }
            fallback_by_src[src].append((canonicalize_row(patched), min_pgold))

    kept: list[tuple[dict[str, Any], float, bool]] = []
    fallback_stats: dict[str, dict[str, Any]] = {}
    per_src_quota = max(1, math.ceil(highk_total_quota / max(1, len(total_by_src))))

    for src in sorted(total_by_src):
        n_tot = total_by_src[src]
        n_pass = passed_by_src_n[src]
        pass_rate = n_pass / max(1, n_tot)
        kept.extend(passed_by_src[src])
        if bucket == "lever1" and pass_rate < HIGHK_FALLBACK_PASS_RATE:
            src_quota = min(n_tot, max(per_src_quota, int(round(highk_total_quota * (n_tot / max(1, len(raw_rows)))))))
            deficit = max(0, src_quota - len(passed_by_src[src]))
            chosen_fb = sorted(fallback_by_src[src], key=lambda x: -x[1])[:deficit]
            for fb_row, fb_pgold in chosen_fb:
                kept.append((fb_row, fb_pgold - 1.0, False))
            fallback_stats[src] = {
                "total": n_tot,
                "soft_passed": n_pass,
                "pass_rate_pct": round(pass_rate * 100.0, 2),
                "top3_hard_fallback_added": len(chosen_fb),
                "quota": src_quota,
            }

    stats = {
        "bucket": bucket,
        "candidates": len(raw_rows),
        "soft_passed": sum(passed_by_src_n.values()),
        "total_kept_incl_fallback": len(kept),
        "soft_pass_rate_pct": round(100.0 * sum(passed_by_src_n.values()) / max(1, len(raw_rows)), 2),
        "mean_vocab_opt_mass": round(float(np.mean(vocab_masses)), 4) if vocab_masses else 0.0,
        "highk_fallback_sources": fallback_stats,
    }
    return kept, stats


def load_score_parquet(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load a teacher-score Parquet file into a ``(row_id, slot_idx) -> score`` dictionary."""
    table = pq.read_table(str(path))
    cols = {c: table[c].to_pylist() for c in table.column_names}
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for i in range(table.num_rows):
        lookup[(str(cols["row_id"][i]), int(cols["slot_idx"][i]))] = {
            "source": str(cols["source"][i]),
            "k": int(cols["k"][i]),
            "gold": int(cols["gold"][i]),
            "vocab_opt_mass": float(cols["vocab_opt_mass"][i]),
            "probs": [float(v) for v in cols["probs"][i]],
        }
    return lookup


def distill_candidates(
    candidate_parquets: Mapping[str, Path],
    output_dir: Path,
    config: DistillConfig,
) -> dict[str, Any]:
    """Run option-code-locked single-pass soft-target teacher distillation over candidate buckets."""
    assert_general_purpose_teacher(config.teacher_model)
    output_dir.mkdir(parents=True, exist_ok=True)

    student_tok = AutoTokenizer.from_pretrained(config.student_tokenizer)
    lock = freeze_option_codes(
        student_tok,
        student_model=config.student_tokenizer,
        num_options=config.num_option_codes,
    )
    lock.save(output_dir / "option_codes.json")

    teacher_tok = AutoTokenizer.from_pretrained(config.teacher_model)
    teacher_tok.padding_side = "left"
    if teacher_tok.pad_token_id is None:
        teacher_tok.pad_token = teacher_tok.eos_token
    teacher_option_ids = assert_single_token_roundtrip(teacher_tok, lock.codes, label=config.teacher_model)

    configure_float32_matmul_precision()
    device = torch.device(config.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model_config = resolve_build_config(config.teacher_model, revision=None, trust_remote_code=False)
    selected_attn = resolve_attn_implementation(
        model_config, config.attn_implementation, dtype, sinks_policy=SinksPolicy.LIVE
    )
    effective_attn = apply_family_patches(model_config, selected_attn)
    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if effective_attn is not None:
        load_kwargs["attn_implementation"] = effective_attn
    model = auto_load_model(config.teacher_model, **load_kwargs).to(device)
    finalize_loaded_model(model, weights_dir=config.teacher_model if os.path.isdir(config.teacher_model) else None)
    model.eval()

    parity = verify_last_token_logit_parity(model, teacher_tok, device)
    escapes = build_special_token_escapes(teacher_tok)
    pad_id = int(teacher_tok.pad_token_id)
    option_ids_t = torch.tensor(teacher_option_ids, dtype=torch.long, device=device)

    bucket_summaries: dict[str, dict[str, Any]] = {}
    for bucket, pq_path in candidate_parquets.items():
        if not pq_path.is_file():
            continue
        rows = read_parquet_rows(pq_path)
        slot_meta: list[tuple[str, int, str, int]] = []
        prompt_ids: list[list[int]] = []
        slot_ks: list[int] = []
        for row in rows:
            for s_idx, q in enumerate(row["questions"]):
                prompt_str, k = render_single_pass_prompt(teacher_tok, row["state"], q, lock.codes, escapes)
                ids = teacher_tok.encode(prompt_str, add_special_tokens=False)[: config.max_length]
                slot_meta.append((row["id"], s_idx, row["source"], int(q["label"])))
                prompt_ids.append(ids)
                slot_ks.append(k)

        probs_list, mass_list = score_prompt_batches(
            model,
            prompt_ids,
            slot_ks,
            option_ids_t,
            pad_id=pad_id,
            device=device,
            mode=parity.selected_mode,
            softcap=parity.softcap,
            temperature=config.temperature,
        )
        score_tbl = pa.table(
            {
                "row_id": pa.array([m[0] for m in slot_meta], type=pa.string()),
                "slot_idx": pa.array([m[1] for m in slot_meta], type=pa.int64()),
                "source": pa.array([m[2] for m in slot_meta], type=pa.string()),
                "k": pa.array(slot_ks, type=pa.int64()),
                "gold": pa.array([m[3] for m in slot_meta], type=pa.int64()),
                "vocab_opt_mass": pa.array(mass_list, type=pa.float64()),
                "probs": pa.array([p.tolist() for p in probs_list], type=pa.list_(pa.float64())),
            }
        )
        out_path = output_dir / f"scores_{bucket}.parquet"
        write_parquet_atomic(score_tbl, out_path)
        bucket_summaries[bucket] = {"scored_slots": score_tbl.num_rows, "path": str(out_path)}
        log.info("distill_bucket_done bucket=%s slots=%d", bucket, score_tbl.num_rows)

    return {
        "teacher_model": config.teacher_model,
        "temperature": config.temperature,
        "num_option_codes": len(lock.codes),
        "logit_parity": asdict(parity),
        "buckets": bucket_summaries,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for standalone Gemma-4-31B-it single-pass soft-target distillation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Distill single-pass teacher soft labels with 255-code lock.")
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--student-tokenizer", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_DISTILL_TEMPERATURE)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    candidates = {
        "lever1": args.candidates_dir / "lever1_highk.parquet",
        "lever2": args.candidates_dir / "lever2_tool4way.parquet",
        "lever3a": args.candidates_dir / "lever3a_reasoning.parquet",
        "lever3b": args.candidates_dir / "lever3b_reasoning.parquet",
    }
    summary = distill_candidates(
        candidates,
        args.output_dir,
        DistillConfig(
            teacher_model=args.teacher,
            student_tokenizer=args.student_tokenizer,
            temperature=args.temperature,
            max_length=args.max_length,
            device=args.device,
        ),
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
