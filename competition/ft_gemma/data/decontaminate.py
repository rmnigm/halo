"""Unified zero-overlap decontamination against OpenDecisions, JevBench, and Decision Index 0.4.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import pickle
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import load_dataset

log = logging.getLogger(__name__)

DEFAULT_NGRAM_WORDS = 13
_WORD_RE = re.compile(r"[a-z0-9]+")

FORBIDDEN_COT_MARKERS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "reasoning_content",
)

DECISION_INDEX_TASK_BLOCKLIST: frozenset[str] = frozenset(
    {
        "mmlu",
        "mmlu_pro",
        "mmlu-pro",
        "mmlupro",
        "bbh",
        "big_bench_hard",
        "big-bench-hard",
        "bigbench_hard",
        "bigbenchhard",
        "gpqa",
        "hle",
        "humanitys_last_exam",
        "humanity_last_exam",
        "gsm8k",
        "winogrande",
        "anli",
        "hellaswag",
        "boolq",
        "arc",
        "openbookqa",
        "commonsenseqa",
        "banking77",
        "clinc",
        "clinc150",
        "clinc_oos",
        "clinc-oos",
        "bright",
        "ragtruth",
        "hover",
        "musr",
        "bfcl",
        "berkeley_function_calling",
        "api_bank",
        "api-bank",
        "apibank",
        "toolret",
        "when2call",
        "routerbench",
        "new_yorker",
        "new-yorker",
        "newyorker",
        "phishnchips",
        "phish_n_chips",
        "phish-n-chips",
        "opendecisions",
        "jevbench",
        "decision_pivot",
        "decisionpivot",
        "decision_index",
        "decision-index",
        "ifbench",
        "halubench",
        "mcjudgebench",
        "theoremqa",
        "theorem_qa",
        "theorem-qa",
        "scibench",
        "sciq",
        "megascience",
        "contractnli",
        "contract_nli",
        "contract-nli",
        "cruxeval",
        "crux_eval",
        "crux-eval",
        "cladder",
        "sata_bench",
        "chessbench",
        "enron_spam",
        "apigen-mt",
        "apigen_mt",
        "hermes_reasoning_tool_use",
    }
)

DEFAULT_HF_EVAL_SUITES: tuple[tuple[str, tuple[tuple[str, str | None], ...], tuple[str, ...]], ...] = (
    ("opendecisions", (("jgeuter/OpenDecisions", None),), ("test", "validation", "train")),
    (
        "jevbench",
        (("JevBench/jevbench", "questions"), ("JevBench/jevbench", None), ("tasksource/jevbench", None)),
        ("test", "validation", "train"),
    ),
)

_BLOCKLIST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(r"(?:^|[^a-z0-9])" + re.escape(name.lower()) + r"(?:[^a-z0-9]|$)"))
    for name in sorted(DECISION_INDEX_TASK_BLOCKLIST)
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditReport:
    """Post-assembly zero-overlap, zero-CoT, and gold-argmax consistency report for a Parquet file."""

    path: str
    num_rows: int
    total_slots: int
    soft_slots: int
    hard_slots: int
    soft_pct: float
    max_k: int
    k_distribution: dict[str, int]
    overlap_count: int
    zero_cot_leakage: bool
    gold_argmax_consistency_pct: float


@dataclass
class ForbiddenIndex:
    """Exact SHA-256, prefix-200, and 13-word-gram decontamination index over held-out evaluation suites."""

    ngram_words: int = DEFAULT_NGRAM_WORDS
    exact_norm_hashes: set[str] = field(default_factory=set)
    prefix200_norm: set[str] = field(default_factory=set)
    exact_ws_hashes: set[str] = field(default_factory=set)
    prefix200_ws: set[str] = field(default_factory=set)
    ngram_hashes: set[bytes] = field(default_factory=set)
    suite_counts: dict[str, int] = field(default_factory=dict)

    def add_text(self, text: str, *, suite: str) -> None:
        """Index one held-out text span under exact, prefix-200, and word-ngram tables."""
        norm = normalize_alnum(text)
        ws = normalize_ws(text)
        added = False
        if len(norm) >= 20:
            self.exact_norm_hashes.add(sha256_text(norm))
            if len(norm) >= 200:
                self.prefix200_norm.add(norm[:200])
            for ng in word_ngrams(norm, self.ngram_words):
                self.ngram_hashes.add(_ngram_digest(ng))
            added = True
        if len(ws) >= 20:
            self.exact_ws_hashes.add(sha256_text(ws))
            if len(ws) >= 200:
                self.prefix200_ws.add(ws[:200])
            added = True
        if added:
            self.suite_counts[suite] = self.suite_counts.get(suite, 0) + 1

    def match_reason(self, text: str) -> str | None:
        """Return the contamination trigger name for ``text``, or ``None`` if clean."""
        norm = normalize_alnum(text)
        if len(norm) >= 20:
            if sha256_text(norm) in self.exact_norm_hashes:
                return "exact_sha256"
            if len(norm) >= 200 and norm[:200] in self.prefix200_norm:
                return "prefix200_norm"
            for ng in word_ngrams(norm, self.ngram_words):
                if _ngram_digest(ng) in self.ngram_hashes:
                    return f"ngram_{self.ngram_words}"
        ws = normalize_ws(text)
        if len(ws) >= 20:
            if sha256_text(ws) in self.exact_ws_hashes:
                return "exact_ws_sha256"
            if len(ws) >= 200 and ws[:200] in self.prefix200_ws:
                return "prefix200_ws"
        return None

    def save(self, path: Path) -> None:
        """Persist this index to disk as a binary pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> ForbiddenIndex:
        """Load a previously persisted ``ForbiddenIndex`` from ``path``."""
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ForbiddenIndex in {path}, got {type(obj).__name__}.")
        return obj


def normalize_alnum(text: Any) -> str:
    """Lowercase and collapse ``text`` to space-separated alphanumeric tokens."""
    if text is None:
        return ""
    raw = text if isinstance(text, str) else json.dumps(text, sort_keys=True, ensure_ascii=False)
    return " ".join(_WORD_RE.findall(raw.lower()))


def normalize_ws(text: Any) -> str:
    """Lowercase and collapse whitespace in ``text`` while preserving punctuation."""
    if text is None:
        return ""
    raw = text if isinstance(text, str) else json.dumps(text, sort_keys=True, ensure_ascii=False)
    return " ".join(raw.lower().split())


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 digest of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ngram_digest(ngram: str) -> bytes:
    return hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()


def word_ngrams(norm_text: str, n: int = DEFAULT_NGRAM_WORDS) -> list[str]:
    """Return contiguous ``n``-word shingles from normalized text."""
    words = norm_text.split()
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def has_cot_marker(text: str) -> bool:
    """Return True if ``text`` contains any forbidden chain-of-thought or channel marker."""
    low = text.lower()
    return any(marker in low for marker in FORBIDDEN_COT_MARKERS)


def is_blocked_metadata(*values: Any) -> str | None:
    """Return the matched blocklist entry if any metadata field references a held-out benchmark."""
    for val in values:
        if not val:
            continue
        lowered = str(val).strip().lower()
        if not lowered:
            continue
        for entry, pattern in _BLOCKLIST_PATTERNS:
            if pattern.search(lowered):
                return entry
    return None


def _extract_option_texts(raw_opts: Any) -> list[str]:
    if not isinstance(raw_opts, Sequence) or isinstance(raw_opts, (str, bytes)):
        return []
    parts: list[str] = []
    for item in raw_opts:
        if isinstance(item, str) and item.strip():
            parts.append(item)
        elif isinstance(item, Mapping):
            val = item.get("text") or item.get("content") or item.get("option") or item.get("label")
            if val:
                parts.append(str(val))
    out = [p for p in parts if len(p) >= 40]
    if 1 < len(parts) <= 12:
        out.append(" ".join(parts))
    return out


def extract_row_texts(row: Mapping[str, Any]) -> list[str]:
    """Extract state, instruction, and substantive option texts from a decision or eval record."""
    texts: list[str] = []
    for key in ("state", "context", "input", "question", "prompt", "text", "instruction", "instructions"):
        val = row.get(key)
        if not val:
            continue
        if isinstance(val, str) and val.strip():
            texts.append(val)
        elif isinstance(val, (Mapping, list)):
            texts.append(json.dumps(val, ensure_ascii=False))
    for opt_key in ("options", "choices"):
        if opt_key in row:
            texts.extend(_extract_option_texts(row[opt_key]))
    raw_qs = row.get("questions")
    q_items: list[Any] = (
        list(raw_qs.values())
        if isinstance(raw_qs, Mapping)
        else list(raw_qs)
        if isinstance(raw_qs, Sequence) and not isinstance(raw_qs, (str, bytes))
        else []
    )
    for q in q_items:
        if not isinstance(q, Mapping):
            continue
        instr = q.get("instruction") or q.get("instructions") or q.get("prompt") or ""
        if isinstance(instr, str) and instr.strip():
            texts.append(instr)
        opts = q.get("options") or q.get("choices") or ()
        texts.extend(_extract_option_texts(opts))
        if isinstance(opts, Sequence) and not isinstance(opts, (str, bytes)) and 0 < len(opts) <= 12 and instr:
            texts.append(f"{instr} " + " ".join(str(o) for o in opts))
    return list(dict.fromkeys(texts))


def build_forbidden_index(
    *,
    extra_jsonl_files: Sequence[Path] = (),
    include_hf_evals: bool = True,
    ngram_words: int = DEFAULT_NGRAM_WORDS,
) -> ForbiddenIndex:
    """Build a held-out decontamination index across OpenDecisions, JevBench, and optional JSONL suites."""
    index = ForbiddenIndex(ngram_words=ngram_words)
    if include_hf_evals:
        for suite_name, hf_candidates, splits in DEFAULT_HF_EVAL_SUITES:
            loaded = False
            last_err: Exception | None = None
            for hf_id, subset in hf_candidates:
                try:
                    ds_dict = load_dataset(hf_id, subset)
                    before = index.suite_counts.get(suite_name, 0)
                    for split in splits:
                        if split in ds_dict:
                            for row in ds_dict[split]:
                                for text in extract_row_texts(row):
                                    index.add_text(text, suite=suite_name)
                    if index.suite_counts.get(suite_name, 0) > before:
                        loaded = True
                        break
                except Exception as exc:
                    last_err = exc
            if not loaded:
                raise RuntimeError(
                    f"Failed to populate decontamination suite {suite_name!r} from {hf_candidates}: {last_err}"
                ) from last_err
    for extra in extra_jsonl_files:
        if not extra.is_file():
            raise FileNotFoundError(f"Decontamination JSONL file not found: {extra}")
        with extra.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    for text in extract_row_texts(json.loads(line)):
                        index.add_text(text, suite=extra.stem)
    log.info("decontaminate_index_built suites=%s exact=%d", index.suite_counts, len(index.exact_norm_hashes))
    return index


def row_contamination_reason(row: Mapping[str, Any], index: ForbiddenIndex) -> str | None:
    """Return the first decontamination failure reason for ``row``, or ``None`` if clean."""
    blocked = is_blocked_metadata(row.get("source"), row.get("task"), row.get("id"), row.get("group_id"))
    if blocked is not None:
        return f"task_blocklist:{blocked}"
    texts = extract_row_texts(row)
    if any(has_cot_marker(t) for t in texts):
        return "cot_marker"
    for text in texts:
        reason = index.match_reason(text)
        if reason is not None:
            return reason
    return None


def decontaminate_rows(
    rows: Iterable[Mapping[str, Any]],
    index: ForbiddenIndex,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter ``rows`` through metadata, CoT-marker, SHA-256, prefix-200, and 13-gram gates."""
    kept: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row in rows:
        stats["total"] += 1
        reason = row_contamination_reason(row, index)
        if reason is None:
            kept.append(dict(row))
            stats["kept"] += 1
        else:
            stats[f"dropped_{reason}"] += 1
    return kept, dict(stats)


def is_strict_gold_argmax(probs: Sequence[float], gold: int, eps: float = 1e-12) -> bool:
    """Return True iff ``probs[gold]`` strictly exceeds every other probability by ``eps``."""
    if not (0 <= gold < len(probs)):
        return False
    if not all(math.isfinite(float(p)) and float(p) >= 0.0 for p in probs) or sum(float(p) for p in probs) <= 0.0:
        return False
    if len(probs) == 1:
        return True
    p_gold = float(probs[gold])
    other_max = max(float(p) for i, p in enumerate(probs) if i != gold)
    return p_gold > other_max + eps


def _k_bucket(k: int) -> str:
    if k <= 4:
        return "K<=4"
    if k <= 16:
        return "5<=K<=16"
    if k < 60:
        return "17<=K<=59"
    return "K>=60"


def audit_parquet(
    parquet_path: Path,
    index: ForbiddenIndex | None = None,
    *,
    require_all_soft: bool = False,
) -> AuditReport:
    """Reload a decision Parquet and enforce zero CoT leakage, zero eval overlap, and 100% gold argmax."""
    table = pq.read_table(str(parquet_path))
    n_rows = table.num_rows
    states = table["state"].to_pylist()
    questions_col = table["questions"].to_pylist()
    targets_col = table["targets"].to_pylist()
    softs_col = table["soft_labels"].to_pylist()
    sources_col = table["source"].to_pylist() if "source" in table.column_names else [""] * n_rows
    tasks_col = table["task"].to_pylist() if "task" in table.column_names else [""] * n_rows
    ids_col = table["id"].to_pylist() if "id" in table.column_names else [""] * n_rows

    total_slots = 0
    soft_slots = 0
    hard_slots = 0
    max_k = 0
    overlap_count = 0
    k_hist: Counter[str] = Counter()

    for r_idx in range(n_rows):
        st = str(states[r_idx] or "")
        if has_cot_marker(st):
            raise ValueError(f"CoT leakage in {parquet_path.name} row {r_idx} state")
        qs = questions_col[r_idx]
        tgs = targets_col[r_idx]
        sls = softs_col[r_idx]
        if len(qs) != len(tgs) or len(qs) != len(sls):
            raise ValueError(f"Slot column mismatch in {parquet_path.name} row {r_idx}")
        if index is not None:
            row_view = {
                "id": ids_col[r_idx],
                "source": sources_col[r_idx],
                "task": tasks_col[r_idx],
                "state": st,
                "questions": qs,
            }
            if row_contamination_reason(row_view, index) is not None:
                overlap_count += 1
        for s_idx, q in enumerate(qs):
            total_slots += 1
            for fld in ("instruction", "instructions"):
                if has_cot_marker(str(q.get(fld) or "")):
                    raise ValueError(f"CoT leakage in {parquet_path.name} row {r_idx} slot {s_idx} {fld}")
            opts = q.get("options") or []
            for opt in opts:
                if has_cot_marker(str(opt or "")):
                    raise ValueError(f"CoT leakage in {parquet_path.name} row {r_idx} slot {s_idx} options")
            k = len(opts)
            max_k = max(max_k, k)
            k_hist[_k_bucket(k)] += 1
            gold = int(tgs[s_idx])
            if not (0 <= gold < k):
                raise ValueError(f"Out-of-bounds gold={gold} (k={k}) at {parquet_path.name} row {r_idx}")
            sl = sls[s_idx]
            if sl is not None:
                soft_slots += 1
                if len(sl) != k or not is_strict_gold_argmax(sl, gold):
                    raise ValueError(f"Soft-label argmax mismatch at {parquet_path.name} row {r_idx} slot {s_idx}")
                s_sum = float(sum(sl))
                if not (0.999 <= s_sum <= 1.001):
                    raise ValueError(f"Soft-label sum {s_sum:.6f} != 1.0 at {parquet_path.name} row {r_idx}")
            else:
                hard_slots += 1
                if require_all_soft:
                    raise ValueError(f"Missing soft_labels at {parquet_path.name} row {r_idx} slot {s_idx}")

    if overlap_count > 0:
        raise ValueError(f"Eval contamination detected in {parquet_path.name}: {overlap_count} overlapping rows")

    return AuditReport(
        path=str(parquet_path),
        num_rows=n_rows,
        total_slots=total_slots,
        soft_slots=soft_slots,
        hard_slots=hard_slots,
        soft_pct=round(100.0 * soft_slots / max(1, total_slots), 2),
        max_k=max_k,
        k_distribution=dict(k_hist),
        overlap_count=overlap_count,
        zero_cot_leakage=True,
        gold_argmax_consistency_pct=100.0,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building a decontamination index or auditing a decision Parquet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build or apply held-out evaluation decontamination.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build and save a ForbiddenIndex pickle.")
    p_build.add_argument("--output", type=Path, required=True)
    p_build.add_argument("--extra-jsonl", type=Path, nargs="*", default=[])
    p_build.add_argument("--ngram-words", type=int, default=DEFAULT_NGRAM_WORDS)

    p_audit = sub.add_parser("audit", help="Audit a decision Parquet against a ForbiddenIndex.")
    p_audit.add_argument("--parquet", type=Path, required=True)
    p_audit.add_argument("--index", type=Path, default=None)
    p_audit.add_argument("--require-all-soft", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "build":
        idx = build_forbidden_index(extra_jsonl_files=args.extra_jsonl, ngram_words=args.ngram_words)
        idx.save(args.output)
        sys.stdout.write(json.dumps({"output": str(args.output), "suite_counts": idx.suite_counts}, indent=2) + "\n")
        return 0

    idx = ForbiddenIndex.load(args.index) if args.index is not None else None
    report = audit_parquet(args.parquet, idx, require_all_soft=args.require_all_soft)
    sys.stdout.write(json.dumps(asdict(report), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
