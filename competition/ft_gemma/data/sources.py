"""Permissive public data source loaders, v2.1 sanitization filters, and Halo Decision Parquet I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from halo.data.decision_protocol import normalize_question_options

from .decontaminate import FORBIDDEN_COT_MARKERS, has_cot_marker, is_strict_gold_argmax, normalize_ws, sha256_text

log = logging.getLogger(__name__)

GOLD_ANCHOR_ALPHA = 0.80
_LETTER_OPT_RE = re.compile(r"(?m)^\s*\(?([A-J])[\).\:]\s+(.+)$")

QUESTION_STRUCT_TYPE = pa.struct(
    [
        pa.field("id", pa.string()),
        pa.field("type", pa.string()),
        pa.field("instruction", pa.string()),
        pa.field("instructions", pa.string()),
        pa.field("options", pa.list_(pa.string())),
        pa.field("label", pa.int64()),
        pa.field("soft_labels", pa.list_(pa.float64())),
    ]
)

DECISION_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("group_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("pillar", pa.string()),
        pa.field("license", pa.string()),
        pa.field("task", pa.string()),
        pa.field("state", pa.string()),
        pa.field("questions", pa.list_(QUESTION_STRUCT_TYPE)),
        pa.field("targets", pa.list_(pa.int64())),
        pa.field("soft_labels", pa.list_(pa.list_(pa.float64()))),
    ]
)

DROPPED_NOISY_SOURCES: frozenset[str] = frozenset(
    {
        "student_self_calibrated_idk",
        "v2_halueval_dialogue",
        "v2_highk_goemotions28",
    }
)

BROKEN_3WAY_GROUNDEDNESS_OPTS: tuple[str, ...] = (
    "Fully supported by the source context",
    "Partially unsupported or unverified claim",
    "Directly contradicts or fabricates facts against the source",
)

REPLAY_PRESERVE_SOURCES: frozenset[str] = frozenset(
    {
        "multipico",
        "v2_multipico_en_soft",
        "openrouter_or1_consensus",
        "deciformer_15k",
        "helpsteer2",
        "helpsteer3",
        "ultrafeedback",
        "wanli",
        "wanli_det_twin",
        "v2_doc_nli_longdoc",
        "v2_vitaminc",
        "faithdial",
        "faithdial_det_twin",
        "v2_faithdial",
        "v2_halueval_summarization",
        "v2_halueval_qa",
        "halueval_qa",
        "halueval_qa_det_twin",
        "v2_summedits",
    }
)

REPLAY_PRESERVE_TASK_KEYWORDS: tuple[str, ...] = (
    "humor",
    "irony",
    "sarcasm",
    "pragmat",
    "arts",
    "nli",
    "ground",
    "faith",
    "halluc",
    "summedits",
    "vitaminc",
    "wanli",
    "preference",
)

REPLAY_PRESERVE_PILLARS: frozenset[str] = frozenset({"pillar4_human_soft"})

ANCHOR_PRIORITY_SOURCES: frozenset[str] = frozenset(
    {
        "openrouter_or1_consensus",
        "multipico",
        "v2_multipico_en_soft",
        "helpsteer2",
        "helpsteer3",
        "ultrafeedback",
        "nebius_score_boost",
        "nebius_n4_hard_negative",
        "v2_halueval_summarization",
        "v2_summedits",
        "v2_doc_nli_longdoc",
        "v2_faithdial",
        "faithdial",
        "wanli",
        "deciformer_15k",
    }
)

BITEXT_VERTICALS: tuple[tuple[str, str], ...] = (
    ("customer-support", "bitext/Bitext-customer-support-llm-chatbot-training-dataset"),
    ("retail-banking", "bitext/Bitext-retail-banking-llm-chatbot-training-dataset"),
    ("retail-ecommerce", "bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset"),
    ("insurance", "bitext/Bitext-insurance-llm-chatbot-training-dataset"),
    ("telco", "bitext/Bitext-telco-llm-chatbot-training-dataset"),
    ("travel", "bitext/Bitext-travel-llm-chatbot-training-dataset"),
)

TOOL4WAY_PHRASINGS: tuple[tuple[str, tuple[str, str, str, str]], ...] = (
    (
        "Decide the best assistant action given the user request and available tools.",
        (
            "Call an available tool",
            "Ask the user for clarification",
            "Abstain — no suitable tool is available",
            "Answer directly without calling a tool",
        ),
    ),
    (
        "Choose how the assistant should handle this request given the provided functions.",
        (
            "Invoke tool",
            "Request missing or ambiguous information",
            "Decline — required capability is unavailable",
            "Respond directly from knowledge",
        ),
    ),
    (
        "Determine the appropriate next step for the assistant.",
        (
            "Execute a provided function",
            "Clarify ambiguous or missing parameters",
            "Refuse / abstain (missing required tool)",
            "Direct response (no tool needed)",
        ),
    ),
    (
        "Select the single most accurate action policy for this user query.",
        (
            "Use an available tool",
            "Ask a clarifying follow-up question",
            "Cannot fulfill with the available tools",
            "Answer directly without tools",
        ),
    ),
    (
        "Classify whether the assistant should call a tool, ask for clarification, abstain, or reply directly.",
        (
            "CALL: run an available function",
            "CLARIFY: ask user for required details",
            "ABSTAIN: no matching tool can perform this",
            "DIRECT: answer directly without external tools",
        ),
    ),
    (
        "Given the tool schemas and user prompt, pick the single right behavior.",
        (
            "Trigger tool call",
            "Seek clarification from the user",
            "Abstain due to unsupported external action",
            "Provide a direct answer",
        ),
    ),
    (
        "Evaluate the user request against the available tools and choose the right action.",
        (
            "Select and call a tool",
            "Prompt the user to specify missing arguments",
            "Unavailable action — abstain",
            "Reply directly without tool invocation",
        ),
    ),
    (
        "What is the correct tool-use decision for this request?",
        (
            "Function call required",
            "Clarification required before acting",
            "No applicable tool — decline",
            "Self-contained — answer directly",
        ),
    ),
)

_OOS_OPTION_TEXT = "Out of scope — none of the listed categories apply"


def clean_label(label: str, max_chars: int = 80) -> str:
    """Collapse whitespace and bound a class label string to ``max_chars``."""
    cleaned = re.sub(r"\s+", " ", str(label).strip())
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[: max_chars - 1].rsplit(" ", 1)[0]
    if len(cut) < max_chars // 2:
        cut = cleaned[: max_chars - 1]
    return cut.rstrip(" ,;:-") + "…"


def cap_head_tail(text: str, max_chars: int = 2400) -> str:
    """Truncate long text while preserving both leading context and trailing query."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    head_len = int(max_chars * 0.62)
    tail_len = max_chars - head_len - 5
    return stripped[:head_len].rstrip() + "\n...\n" + stripped[-tail_len:].lstrip()


def strip_cot_markers(text: str) -> str:
    """Strip any stray chain-of-thought or channel tags from raw source text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    for marker in FORBIDDEN_COT_MARKERS:
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def normalize_probs(probs: Sequence[float]) -> list[float]:
    """Clamp non-negative values and renormalize to sum to 1.0."""
    vals = [max(0.0, float(v)) for v in probs]
    total = sum(vals)
    if total <= 0.0:
        return [1.0 / len(vals)] * len(vals)
    return [v / total for v in vals]


def gold_anchor_probs(probs: Sequence[float], gold: int, alpha: float = GOLD_ANCHOR_ALPHA) -> list[float]:
    """Blend ``alpha * one_hot(gold) + (1 - alpha) * probs`` so argmax strictly matches ``gold``."""
    norm = normalize_probs(probs)
    k = len(norm)
    blended = [(alpha if i == gold else 0.0) + (1.0 - alpha) * norm[i] for i in range(k)]
    anchored = normalize_probs(blended)
    if not is_strict_gold_argmax(anchored, gold):
        raise ValueError(f"Gold anchoring failed for gold={gold} with alpha={alpha}")
    return anchored


def make_decision_row(
    *,
    row_id: str,
    group_id: str,
    source: str,
    pillar: str,
    license_str: str,
    task: str,
    state: str,
    instruction: str,
    options: Sequence[str],
    label: int,
    q_type: str = "choice",
    q_id: str = "q0",
    soft_labels: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Construct a single-slot row conforming strictly to ``DECISION_SCHEMA``."""
    opt_list = [str(o) for o in options]
    if not (0 <= label < len(opt_list)):
        raise ValueError(f"Label {label} out of range for K={len(opt_list)} options in row {row_id!r}.")
    soft_clean = normalize_probs(soft_labels) if soft_labels is not None else None
    return {
        "id": str(row_id),
        "group_id": str(group_id),
        "source": str(source),
        "pillar": str(pillar),
        "license": str(license_str),
        "task": str(task),
        "state": str(state),
        "questions": [
            {
                "id": str(q_id),
                "type": str(q_type).strip().lower(),
                "instruction": str(instruction),
                "instructions": str(instruction),
                "options": opt_list,
                "label": int(label),
                "soft_labels": soft_clean,
            }
        ],
        "targets": [int(label)],
        "soft_labels": [soft_clean],
    }


def canonicalize_row(row: Mapping[str, Any], *, new_id: str | None = None) -> dict[str, Any]:
    """Normalize any decision row to ``DECISION_SCHEMA`` with aligned questions, targets, and soft labels."""
    qs_in = row["questions"]
    targets_in = row.get("targets")
    softs_in = row.get("soft_labels")
    new_qs: list[dict[str, Any]] = []
    new_targets: list[int] = []
    new_softs: list[list[float] | None] = []

    for idx, q in enumerate(qs_in):
        opts = [str(o) for o in (q.get("options") or normalize_question_options(q)[1])]
        k = len(opts)
        if q.get("label") is not None:
            gold = int(q["label"])
        elif targets_in is not None and idx < len(targets_in):
            gold = int(targets_in[idx])
        else:
            raise ValueError(f"Missing gold label in row {row.get('id')!r} slot {idx}.")
        if not (0 <= gold < k):
            raise ValueError(f"Gold label {gold} out of range for K={k} in row {row.get('id')!r}.")

        sl = q.get("soft_labels")
        if sl is None and softs_in is not None and idx < len(softs_in):
            sl = softs_in[idx]
        if sl is not None:
            sl_f = [float(v) for v in sl]
            valid = len(sl_f) == k and all(math.isfinite(v) and v >= 0.0 for v in sl_f) and sum(sl_f) > 0.0
            sl_clean: list[float] | None = normalize_probs(sl_f) if valid else None
        else:
            sl_clean = None

        instr = str(q.get("instructions") or q.get("instruction") or "Choose the best matching option.")
        new_qs.append(
            {
                "id": str(q.get("id", f"q{idx}")),
                "type": str(q.get("type", "choice")).strip().lower(),
                "instruction": str(q.get("instruction") or instr),
                "instructions": instr,
                "options": opts,
                "label": gold,
                "soft_labels": sl_clean,
            }
        )
        new_targets.append(gold)
        new_softs.append(sl_clean)

    return {
        "id": str(new_id if new_id is not None else row.get("id", "")),
        "group_id": str(row.get("group_id") or ""),
        "source": str(row.get("source") or ""),
        "pillar": str(row.get("pillar") or ""),
        "license": str(row.get("license") or ""),
        "task": str(row.get("task") or ""),
        "state": str(row.get("state") or ""),
        "questions": new_qs,
        "targets": new_targets,
        "soft_labels": new_softs,
    }


def sanitize_replay_row(
    row: Mapping[str, Any],
    *,
    drop_if_disagree: bool = False,
    require_all_soft: bool = False,
) -> dict[str, Any] | None:
    """Apply v2.1 hygiene filters: drop noisy/IDK/CoT/broken-3way rows and enforce gold-argmax soft labels."""
    src = str(row.get("source") or "")
    if src in DROPPED_NOISY_SOURCES:
        return None
    if has_cot_marker(str(row.get("state") or "")):
        return None
    try:
        canon = canonicalize_row(row)
    except ValueError:
        return None

    clean_qs: list[dict[str, Any]] = []
    clean_softs: list[list[float] | None] = []
    for q, gold in zip(canon["questions"], canon["targets"], strict=True):
        opts = q["options"]
        if len(opts) < 2 or tuple(opts) == BROKEN_3WAY_GROUNDEDNESS_OPTS:
            return None
        if has_cot_marker(q["instruction"]) or any(has_cot_marker(o) for o in opts):
            return None
        sl = q["soft_labels"]
        if sl is None:
            if require_all_soft:
                return None
            clean_sl: list[float] | None = None
        elif is_strict_gold_argmax(sl, gold):
            clean_sl = sl
        elif drop_if_disagree:
            return None
        else:
            clean_sl = gold_anchor_probs(sl, gold)
        clean_qs.append({**q, "soft_labels": clean_sl})
        clean_softs.append(clean_sl)

    return {**canon, "questions": clean_qs, "soft_labels": clean_softs}


def row_all_soft(row: Mapping[str, Any]) -> bool:
    """Return True if every slot in ``row`` has gold-argmax-consistent soft probabilities."""
    sls = row.get("soft_labels") or []
    tgs = row.get("targets") or []
    if not sls or len(sls) != len(tgs):
        return False
    return all(sl is not None and is_strict_gold_argmax(sl, int(g)) for sl, g in zip(sls, tgs, strict=True))


def row_dedup_key(row: Mapping[str, Any]) -> str:
    """Compute a deterministic state+instruction SHA-256 deduplication key."""
    state_head = normalize_ws(row.get("state"))[:400]
    q0 = row["questions"][0] if row.get("questions") else {}
    instr_head = normalize_ws(q0.get("instructions") or q0.get("instruction"))[:200]
    return sha256_text(f"{state_head}||{instr_head}")


def is_replay_preserved(row: Mapping[str, Any]) -> bool:
    """Return True for Arts/Humor/Pragmatics/NLI/Groundedness replay rows preserved at 100%."""
    src = str(row.get("source") or "")
    pillar = str(row.get("pillar") or "")
    task = str(row.get("task") or "").lower()
    if src in REPLAY_PRESERVE_SOURCES or pillar in REPLAY_PRESERVE_PILLARS:
        return True
    return any(kw in task for kw in REPLAY_PRESERVE_TASK_KEYWORDS)


def classify_tool_action(row: Mapping[str, Any]) -> str:
    """Classify a Lever-2 tool-decision row into CALL, CLARIFY, ABSTAIN, DIRECT, or MULTI_TOOL_NOUL."""
    q0 = row["questions"][0]
    if str(q0.get("type", "choice")).lower() == "noul" or len(q0["options"]) == 2:
        return "MULTI_TOOL_NOUL"
    task = str(row.get("task") or "").lower()
    for key in ("clarify", "abstain", "direct", "call"):
        if key in task:
            return key.upper()
    gold_opt = str(q0["options"][int(q0["label"])]).lower()
    if any(tok in gold_opt for tok in ("clarif", "ask", "missing", "ambiguous")):
        return "CLARIFY"
    if any(tok in gold_opt for tok in ("abstain", "cannot", "refuse", "unavailable", "decline")):
        return "ABSTAIN"
    if any(tok in gold_opt for tok in ("direct", "without tool", "from knowledge", "self-contained")):
        return "DIRECT"
    if any(tok in gold_opt for tok in ("call", "invoke", "trigger", "execute", "function")):
        return "CALL"
    return f"OPT_{int(q0['label'])}"


def rows_to_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Convert canonical decision rows into a PyArrow table matching ``DECISION_SCHEMA``."""
    arrays = [pa.array([r[field.name] for r in rows], type=field.type) for field in DECISION_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=DECISION_SCHEMA)


def write_parquet_atomic(table: pa.Table, out_path: Path) -> None:
    """Atomically write ``table`` to ``out_path`` using ZSTD compression."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    pq.write_table(table, str(tmp_path), compression="zstd")
    os.replace(str(tmp_path), str(out_path))


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Read a Parquet file into canonical decision row dicts."""
    table = pq.read_table(str(path), columns=DECISION_SCHEMA.names)
    cols = {name: table[name].to_pylist() for name in DECISION_SCHEMA.names}
    return [{name: cols[name][i] for name in DECISION_SCHEMA.names} for i in range(table.num_rows)]


def _stable_mod(text: str, mod: int) -> int:
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod


def _build_intent_highk_rows(
    *,
    prefix: str,
    source: str,
    license_str: str,
    by_label: Mapping[str, list[str]],
    oos_donors: Sequence[str],
    target_n: int,
    k_choices: Sequence[int],
    rng: random.Random,
) -> list[dict[str, Any]]:
    vocab = sorted(by_label.keys())
    if len(vocab) < 2:
        return []
    pools: dict[str, list[str]] = {}
    for label in vocab:
        uniq = list(dict.fromkeys(by_label[label]))
        rng.shuffle(uniq)
        pools[label] = uniq
    cursors = dict.fromkeys(vocab, 0)
    ordered: list[tuple[str, str]] = []
    while len(ordered) < target_n:
        progressed = False
        for label in vocab:
            c = cursors[label]
            if c < len(pools[label]):
                ordered.append((pools[label][c], label))
                cursors[label] = c + 1
                progressed = True
                if len(ordered) >= target_n:
                    break
        if not progressed:
            break
    rng.shuffle(ordered)

    rows: list[dict[str, Any]] = []
    n_oos = int(target_n * 0.08)
    donors = list(oos_donors)
    rng.shuffle(donors)

    for idx, (utterance, gold_label) in enumerate(ordered):
        k_base = min(rng.choice(k_choices), len(vocab))
        include_oos = idx < int(target_n * 0.14) and bool(donors)
        distractors = [lbl for lbl in vocab if lbl != gold_label]
        rng.shuffle(distractors)
        opts = [gold_label, *distractors[: max(1, k_base - 1)]]
        if include_oos:
            opts.append(_OOS_OPTION_TEXT)
        rng.shuffle(opts)
        rows.append(
            make_decision_row(
                row_id=f"{prefix}_{idx}",
                group_id=f"{prefix}_{idx}",
                source=source,
                pillar="stage5_lever1_highk",
                license_str=license_str,
                task=f"highk_intent_{len(opts)}way",
                state=f"User Utterance:\n{cap_head_tail(utterance, 1600)}",
                instruction="Classify the user utterance into the single best matching intent category.",
                options=opts,
                label=opts.index(gold_label),
            )
        )

    for idx, donor_utt in enumerate(donors[:n_oos]):
        k_base = min(rng.choice(k_choices), len(vocab))
        sampled = rng.sample(vocab, k_base)
        opts = [*sampled, _OOS_OPTION_TEXT]
        rng.shuffle(opts)
        rows.append(
            make_decision_row(
                row_id=f"{prefix}_oos_{idx}",
                group_id=f"{prefix}_oos_{idx}",
                source=source,
                pillar="stage5_lever1_highk",
                license_str=license_str,
                task=f"highk_oos_{len(opts)}way",
                state=f"User Utterance:\n{cap_head_tail(donor_utt, 1600)}",
                instruction="Classify the user utterance into the single best matching intent category.",
                options=opts,
                label=opts.index(_OOS_OPTION_TEXT),
            )
        )
    return rows


def load_highk_candidates(rng: random.Random, *, target_per_source: int = 4000) -> list[dict[str, Any]]:
    """Stream permissive High-K (K=32..180 + OOS) public datasets into canonical candidate rows."""
    bitext_by_intent: dict[str, list[str]] = defaultdict(list)
    for _, repo in BITEXT_VERTICALS:
        for rec in load_dataset(repo, split="train", streaming=True):
            utt = strip_cot_markers(str(rec.get("instruction") or ""))
            intent = clean_label(str(rec.get("intent") or ""), 78)
            if len(utt) >= 6 and intent and _stable_mod(utt, 20) != 0 and len(bitext_by_intent[intent]) < 250:
                bitext_by_intent[intent].append(utt)

    mtop_by_intent: dict[str, list[str]] = defaultdict(list)
    for rec in load_dataset("WillHeld/mtop", split="train_en", streaming=True):
        utt = strip_cot_markers(str(rec.get("utterance") or rec.get(" utterance") or ""))
        raw_int = str(rec.get("intent") or rec.get(" intent") or "").replace("IN:", "").strip().lower()
        dom = str(rec.get("domain") or rec.get(" domain") or "").strip()
        if utt and raw_int:
            mtop_by_intent[clean_label(f"{dom}: {raw_int}" if dom else raw_int, 78)].append(utt)

    hwu_id2name = {
        int(rec["id"]): clean_label(rec["name"], 78)
        for rec in load_dataset("DeepPavlov/hwu64", "intents", split="intents", streaming=True)
    }
    hwu_by_intent: dict[str, list[str]] = defaultdict(list)
    for rec in load_dataset("DeepPavlov/hwu64", split="train", streaming=True):
        utt = strip_cot_markers(str(rec.get("utterance") or ""))
        if utt:
            hwu_by_intent[hwu_id2name[int(rec["label"])]].append(utt)

    massive_by_intent: dict[str, list[str]] = defaultdict(list)
    for rec in load_dataset("mteb/amazon_massive_intent", "en", split="train", streaming=True):
        utt = strip_cot_markers(str(rec.get("text") or ""))
        lbl = clean_label(str(rec.get("label_text") or rec.get("label") or ""), 78)
        if utt and lbl:
            massive_by_intent[lbl].append(utt)

    bitext_pool = [u for v in bitext_by_intent.values() for u in v]
    mtop_pool = [u for v in mtop_by_intent.values() for u in v]
    hwu_pool = [u for v in hwu_by_intent.values() for u in v]
    massive_pool = [u for v in massive_by_intent.values() for u in v]

    rows: list[dict[str, Any]] = []
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_bitext",
            source="stage5_highk_bitext174",
            license_str="CDLA-Sharing-1.0",
            by_label=bitext_by_intent,
            oos_donors=mtop_pool + hwu_pool,
            target_n=int(target_per_source * 2.5),
            k_choices=(64, 96, 128, 174),
            rng=rng,
        )
    )
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_mtop",
            source="stage5_highk_mtop113",
            license_str="CC-BY-SA-4.0",
            by_label=mtop_by_intent,
            oos_donors=bitext_pool + massive_pool,
            target_n=int(target_per_source * 1.5),
            k_choices=(64, 96, 113),
            rng=rng,
        )
    )
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_hwu64",
            source="stage5_highk_hwu64",
            license_str="CC-BY-4.0",
            by_label=hwu_by_intent,
            oos_donors=bitext_pool + mtop_pool,
            target_n=target_per_source,
            k_choices=(32, 48, 64),
            rng=rng,
        )
    )
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_massive60",
            source="stage5_highk_massive60",
            license_str="CC-BY-4.0",
            by_label=massive_by_intent,
            oos_donors=bitext_pool + hwu_pool,
            target_n=target_per_source,
            k_choices=(32, 48, 60),
            rng=rng,
        )
    )

    ledgar_by_lbl: dict[str, list[str]] = defaultdict(list)
    ledgar_ds = load_dataset("coastalcph/lex_glue", "ledgar", split="train", streaming=True)
    ledgar_names = ledgar_ds.features["label"].names
    for idx, rec in enumerate(ledgar_ds):
        if idx >= 40_000:
            break
        txt = strip_cot_markers(str(rec.get("text") or ""))
        lbl = clean_label(ledgar_names[int(rec["label"])], 78)
        if len(txt) >= 20 and len(ledgar_by_lbl[lbl]) < 150:
            ledgar_by_lbl[lbl].append(txt)
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_ledgar",
            source="stage5_highk_lexglue_ledgar",
            license_str="CC-BY-4.0",
            by_label=ledgar_by_lbl,
            oos_donors=(),
            target_n=target_per_source,
            k_choices=(64, 100),
            rng=rng,
        )
    )

    dbpedia_by_lbl: dict[str, list[str]] = defaultdict(list)
    for idx, rec in enumerate(load_dataset("DeveloperOats/DBPedia_Classes", split="train", streaming=True)):
        if idx >= 60_000:
            break
        txt = strip_cot_markers(str(rec.get("text") or ""))
        lbl = clean_label(str(rec.get("l3") or ""), 78)
        if len(txt) >= 20 and lbl and len(dbpedia_by_lbl[lbl]) < 120:
            dbpedia_by_lbl[lbl].append(txt)
    rows.extend(
        _build_intent_highk_rows(
            prefix="l1_dbpedia",
            source="stage5_highk_dbpedia_l3",
            license_str="CC-BY-SA-3.0",
            by_label=dbpedia_by_lbl,
            oos_donors=(),
            target_n=target_per_source,
            k_choices=(64, 128, 180),
            rng=rng,
        )
    )
    log.info("highk_candidates_loaded count=%d", len(rows))
    return rows


def _format_tool_list(tools: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for tool in tools:
        name = str(tool.get("name") or "tool").strip()
        desc = clean_label(str(tool.get("description") or ""), 140)
        params = tool.get("parameters") or {}
        if isinstance(params, Mapping):
            props = params.get("properties") if isinstance(params.get("properties"), Mapping) else params
            keys = list(props.keys())[:6] if isinstance(props, Mapping) else []
            param_sig = ", ".join(str(k) for k in keys)
        else:
            param_sig = ""
        lines.append(f"- {name}({param_sig}): {desc}" if desc else f"- {name}({param_sig})")
    return "\n".join(lines)


def _make_tool4way_row(
    *,
    row_id: str,
    source: str,
    license_str: str,
    task: str,
    query: str,
    tools_text: str,
    action_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    instruction, opts = rng.choice(TOOL4WAY_PHRASINGS)
    state = f"User Request:\n{cap_head_tail(query, 1200)}\n\nAvailable Tools:\n{cap_head_tail(tools_text, 1800)}"
    return make_decision_row(
        row_id=row_id,
        group_id=row_id,
        source=source,
        pillar="stage5_lever2_tool4way",
        license_str=license_str,
        task=task,
        state=state,
        instruction=instruction,
        options=opts,
        label=action_idx,
    )


def _parse_json_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def load_tool4way_candidates(rng: random.Random, *, target_per_action: int = 8000) -> list[dict[str, Any]]:
    """Build balanced 4-way tool-decision counterfactuals (CALL / CLARIFY / ABSTAIN / DIRECT)."""
    rows: list[dict[str, Any]] = []
    call_n = 0
    clarify_n = 0
    abstain_n = 0
    direct_n = 0
    tool_catalog: list[dict[str, Any]] = []

    for idx, rec in enumerate(load_dataset("argilla/apigen-function-calling", split="train", streaming=True)):
        if call_n >= target_per_action and clarify_n >= target_per_action // 2:
            break
        query = strip_cot_markers(str(rec.get("query") or ""))
        tools = _parse_json_list(rec.get("tools"))
        answers = _parse_json_list(rec.get("answers"))
        if not query or not tools or not answers:
            continue
        if len(tool_catalog) < 2000:
            tool_catalog.extend(tools[:3])
        tools_text = _format_tool_list(tools[:6])
        if call_n < target_per_action:
            rows.append(
                _make_tool4way_row(
                    row_id=f"l2_apigen_call_{idx}",
                    source="stage5_apigen_call",
                    license_str="CC-BY-4.0",
                    task="tool4way_call",
                    query=query,
                    tools_text=tools_text,
                    action_idx=0,
                    rng=rng,
                )
            )
            call_n += 1
        elif clarify_n < target_per_action // 2:
            args = answers[0].get("arguments") if isinstance(answers[0].get("arguments"), dict) else {}
            excised = next((str(v).strip() for v in args.values() if isinstance(v, str) and len(v.strip()) >= 3), "")
            if excised and excised.lower() in query.lower():
                masked_q = re.sub(re.escape(excised), "[unspecified]", query, count=1, flags=re.IGNORECASE)
                rows.append(
                    _make_tool4way_row(
                        row_id=f"l2_apigen_clar_{idx}",
                        source="stage5_apigen_clarify2a",
                        license_str="CC-BY-4.0",
                        task="tool4way_clarify_excised",
                        query=masked_q,
                        tools_text=tools_text,
                        action_idx=1,
                        rng=rng,
                    )
                )
                clarify_n += 1

    for idx, rec in enumerate(load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train", streaming=True)):
        if abstain_n >= target_per_action:
            break
        query = strip_cot_markers(str(rec.get("query") or ""))
        tools = _parse_json_list(rec.get("tools"))
        if not query or not tools:
            continue
        rows.append(
            _make_tool4way_row(
                row_id=f"l2_xlam_abs_{idx}",
                source="stage5_xlam_irrelevance",
                license_str="CC-BY-4.0",
                task="tool4way_abstain_xlam",
                query=query,
                tools_text=_format_tool_list(tools[:6]),
                action_idx=2,
                rng=rng,
            )
        )
        abstain_n += 1

    for idx, rec in enumerate(load_dataset("sewon/ambig_qa", "light", split="train", streaming=True)):
        if clarify_n >= target_per_action:
            break
        question = strip_cot_markers(str(rec.get("question") or ""))
        if not question or not tool_catalog:
            continue
        sample_tools = rng.sample(tool_catalog, min(4, len(tool_catalog)))
        rows.append(
            _make_tool4way_row(
                row_id=f"l2_ambig_clar_{idx}",
                source="stage5_ambig_qa",
                license_str="CC-BY-SA-3.0",
                task="tool4way_clarify_ambig",
                query=question,
                tools_text=_format_tool_list(sample_tools),
                action_idx=1,
                rng=rng,
            )
        )
        clarify_n += 1

    for idx, rec in enumerate(
        load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)
    ):
        if direct_n >= target_per_action:
            break
        msgs = rec.get("messages") or []
        user_msg = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
        query = strip_cot_markers(user_msg)
        if len(query) < 12 or not tool_catalog:
            continue
        sample_tools = rng.sample(tool_catalog, min(4, len(tool_catalog)))
        rows.append(
            _make_tool4way_row(
                row_id=f"l2_smoltalk_dir_{idx}",
                source="stage5_smoltalk_everyday-conversations_direct",
                license_str="Apache-2.0",
                task="tool4way_direct",
                query=query,
                tools_text=_format_tool_list(sample_tools),
                action_idx=3,
                rng=rng,
            )
        )
        direct_n += 1

    log.info(
        "tool4way_candidates_loaded total=%d call=%d clarify=%d abstain=%d direct=%d",
        len(rows),
        call_n,
        clarify_n,
        abstain_n,
        direct_n,
    )
    return rows


def _parse_lettered_mcq(raw_text: str) -> tuple[str, list[str], list[str]] | None:
    matches = list(_LETTER_OPT_RE.finditer(raw_text))
    if len(matches) < 2:
        return None
    stem = strip_cot_markers(raw_text[: matches[0].start()])
    letters = [m.group(1).upper() for m in matches]
    options = [clean_label(strip_cot_markers(m.group(2)), 240) for m in matches]
    if not stem or len(set(letters)) != len(letters):
        return None
    return stem, letters, options


def load_reasoning_candidates(
    rng: random.Random,
    *,
    target_per_source: int = 4000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream permissive STEM, logic, and groundedness reasoning sources into Lever-3A and Lever-3B pools."""
    rows_3a: list[dict[str, Any]] = []
    rows_3b: list[dict[str, Any]] = []

    osr_a = 0
    osr_b = 0
    for idx, rec in enumerate(load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True)):
        if idx >= 80_000 or (osr_a >= target_per_source and osr_b >= target_per_source):
            break
        raw_in = str(rec.get("input") or "")
        exp = str(rec.get("expected_answer") or "").strip().upper()
        parsed = _parse_lettered_mcq(raw_in)
        if parsed is None or exp not in parsed[1]:
            continue
        stem, letters, opts = parsed
        gold_idx = letters.index(exp)
        is_hard = len(opts) >= 8 and len(stem) >= 220
        if is_hard and osr_a < target_per_source:
            rows_3a.append(
                make_decision_row(
                    row_id=f"l3a_osr2_{idx}",
                    group_id=f"l3a_osr2_{idx}",
                    source="stage5_openscience_r2",
                    pillar="stage5_lever3a_cot",
                    license_str="CC-BY-4.0",
                    task="stem_openscience_10way",
                    state=f"Graduate Science Problem:\n{cap_head_tail(stem, 2400)}",
                    instruction="Select the single best answer to this graduate science problem.",
                    options=opts,
                    label=gold_idx,
                )
            )
            osr_a += 1
        elif osr_b < target_per_source:
            rows_3b.append(
                make_decision_row(
                    row_id=f"l3b_osr2_{idx}",
                    group_id=f"l3b_osr2_{idx}",
                    source="stage5_openscience_r2",
                    pillar="stage5_lever3b_singlepass",
                    license_str="CC-BY-4.0",
                    task="stem_openscience_mcq",
                    state=f"Graduate Science Problem:\n{cap_head_tail(stem, 2400)}",
                    instruction="Select the single best answer to this graduate science problem.",
                    options=opts,
                    label=gold_idx,
                )
            )
            osr_b += 1

    folio_map = {"True": 0, "False": 1, "Uncertain": 2}
    folio_opts = (
        "True (entailed by premises)",
        "False (contradicted by premises)",
        "Uncertain (neither entailed nor contradicted)",
    )
    for idx, rec in enumerate(load_dataset("tasksource/folio", split="train", streaming=True)):
        if idx >= target_per_source:
            break
        lbl_str = str(rec.get("label") or "").strip()
        if lbl_str not in folio_map:
            continue
        premises = strip_cot_markers(str(rec.get("premises") or ""))
        conclusion = strip_cot_markers(str(rec.get("conclusion") or ""))
        if not premises or not conclusion:
            continue
        rows_3a.append(
            make_decision_row(
                row_id=f"l3a_folio_{idx}",
                group_id=f"l3a_folio_{idx}",
                source="stage5_folio",
                pillar="stage5_lever3a_cot",
                license_str="CC-BY-SA-4.0",
                task="logic_folio_nli",
                state=f"Premises:\n{cap_head_tail(premises, 1800)}\n\nConclusion:\n{conclusion}",
                instruction="Determine whether the conclusion logically follows from the premises.",
                options=folio_opts,
                label=folio_map[lbl_str],
            )
        )

    for idx, rec in enumerate(load_dataset("datatune/LogiQA2.0", split="train", streaming=True)):
        if idx >= target_per_source:
            break
        ctx = strip_cot_markers(str(rec.get("text") or ""))
        q_txt = strip_cot_markers(str(rec.get("question") or ""))
        opts = [strip_cot_markers(str(o)) for o in (rec.get("options") or [])]
        ans = rec.get("answer")
        if not ctx or not q_txt or len(opts) < 2 or not isinstance(ans, int) or not (0 <= ans < len(opts)):
            continue
        rows_3a.append(
            make_decision_row(
                row_id=f"l3a_logiqa2_{idx}",
                group_id=f"l3a_logiqa2_{idx}",
                source="stage5_logiqa2",
                pillar="stage5_lever3a_cot",
                license_str="MIT",
                task="logic_logiqa2",
                state=f"Passage:\n{cap_head_tail(ctx, 1800)}",
                instruction=q_txt,
                options=opts,
                label=ans,
            )
        )

    for idx, rec in enumerate(load_dataset("openlifescienceai/medmcqa", split="train", streaming=True)):
        if idx >= target_per_source:
            break
        q_txt = strip_cot_markers(str(rec.get("question") or ""))
        opts = [strip_cot_markers(str(rec.get(k) or "")) for k in ("opa", "opb", "opc", "opd")]
        cop = rec.get("cop")
        if not q_txt or any(not o for o in opts) or not isinstance(cop, int) or not (0 <= cop < 4):
            continue
        rows_3b.append(
            make_decision_row(
                row_id=f"l3b_medmcqa_{idx}",
                group_id=f"l3b_medmcqa_{idx}",
                source="stage5_medmcqa",
                pillar="stage5_lever3b_singlepass",
                license_str="MIT",
                task="medical_medmcqa",
                state=f"Medical Examination Question:\n{cap_head_tail(q_txt, 1800)}",
                instruction="Select the single correct medical answer.",
                options=opts,
                label=cop,
            )
        )

    for idx, rec in enumerate(load_dataset("rajpurkar/squad_v2", split="train", streaming=True)):
        if idx >= target_per_source:
            break
        ctx = strip_cot_markers(str(rec.get("context") or ""))
        q_txt = strip_cot_markers(str(rec.get("question") or ""))
        answers = rec.get("answers") or {}
        has_answer = bool(answers.get("text"))
        if not ctx or not q_txt:
            continue
        rows_3b.append(
            make_decision_row(
                row_id=f"l3b_squadv2_faith_{idx}",
                group_id=f"l3b_squadv2_faith_{idx}",
                source="stage5_squad_v2_faithfulness",
                pillar="stage5_lever3b_singlepass",
                license_str="CC-BY-SA-4.0",
                task="groundedness_answerability_noul",
                state=f"Context:\n{cap_head_tail(ctx, 1800)}\n\nQuestion:\n{q_txt}",
                instruction="Does the provided context contain enough information to answer the question?",
                options=("No — unanswerable from context", "Yes — answerable from context"),
                label=1 if has_answer else 0,
                q_type="noul",
            )
        )

    rng.shuffle(rows_3a)
    rng.shuffle(rows_3b)
    log.info("reasoning_candidates_loaded lever3a=%d lever3b=%d", len(rows_3a), len(rows_3b))
    return rows_3a, rows_3b
