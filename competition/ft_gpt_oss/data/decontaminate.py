#!/usr/bin/env python3
"""Zero-dependency decontamination index: SHA-256, 128-perm MinHash LSH, 13-word-gram, and 20-task / IFBench guards."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import load_dataset

from competition.ft_gpt_oss.data.common import iter_jsonl, write_jsonl

DEFAULT_NGRAM_WORDS = 13
_NUM_PERM = 128
_NUM_BANDS = 16
_ROWS_PER_BAND = _NUM_PERM // _NUM_BANDS
_PRIME = (1 << 61) - 1
_WORD_RE = re.compile(r"[a-z0-9]+")

# Canonical Decision Index 0.4.1 benchmark names + held-out eval suites.
DECISION_INDEX_TASK_BLOCKLIST: frozenset[str] = frozenset(
    {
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
        "banking77",
        "clinc150",
        "clinc_oos",
        "clinc-oos",
        "bright",
        "ragtruth",
        "hover",
        "bfcl",
        "berkeley_function_calling",
        "api_bank",
        "api-bank",
        "apibank",
        "toolret",
        "when2call",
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
        "contractnli",
        "contract_nli",
        "contract-nli",
        "cruxeval",
        "crux_eval",
        "crux-eval",
        "cladder",
    }
)

# All 58 IFBench OOD constraint IDs excluded from training datasets.
IFBENCH_OOD_IDS: frozenset[str] = frozenset(
    {
        "count:conjunctions",
        "count:numbers",
        "count:person_names",
        "count:pronouns",
        "count:punctuation",
        "count:unique_word_count",
        "count:word_count_range",
        "format:emoji",
        "format:line_indent",
        "format:list",
        "format:newline",
        "format:no_bullets",
        "format:no_whitespace",
        "format:output_template",
        "format:parentheses",
        "format:quote_unquote",
        "format:sub-bullets",
        "format:thesis",
        "format:title_case",
        "ratio:overlap",
        "ratio:sentence_balance",
        "ratio:sentence_type",
        "ratio:sentence_words",
        "ratio:stop_words",
        "repeat:repeat_change",
        "repeat:repeat_simple",
        "repeat:repeat_span",
        "sentence:alliteration_increment",
        "sentence:increment",
        "sentence:keyword",
        "words:alphabet",
        "words:consonants",
        "words:keywords_specific_position",
        "words:last_first",
        "words:no_consecutive",
        "words:odd_even_syllables",
        "words:palindrome",
        "words:paragraph_last_first",
        "words:prime_lengths",
        "words:repeats",
        "words:start_verb",
        "words:vowel",
        "count:capital_letters",
        "count:sentences_range",
        "count:paragraphs_range",
        "format:bold_text",
        "format:italic_text",
        "format:markdown_table",
        "format:numbered_list",
        "format:code_block",
        "format:blockquote",
        "sentence:ends_with",
        "sentence:starts_with",
        "sentence:word_count",
        "words:alliteration",
        "words:forbidden_letter",
        "words:min_word_length",
        "words:max_word_length",
    }
)

DEFAULT_HF_EVAL_SOURCES: tuple[tuple[str, tuple[tuple[str, str | None], ...], tuple[str, ...]], ...] = (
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

# Deterministic MinHash affine coefficients (a_i * x + b_i) mod _PRIME.
_MH_A: tuple[int, ...] = tuple(
    (int.from_bytes(hashlib.blake2b(f"a:{i}".encode(), digest_size=8).digest(), "little") % (_PRIME - 1)) + 1
    for i in range(_NUM_PERM)
)
_MH_B: tuple[int, ...] = tuple(
    int.from_bytes(hashlib.blake2b(f"b:{i}".encode(), digest_size=8).digest(), "little") % _PRIME
    for i in range(_NUM_PERM)
)


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def word_ngrams(norm_text: str, n: int = DEFAULT_NGRAM_WORDS) -> list[str]:
    words = norm_text.split()
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def minhash_signature(tokens: Sequence[str], *, shingle_size: int = 5) -> tuple[int, ...]:
    if len(tokens) < shingle_size:
        shingles = {" ".join(tokens)} if tokens else set()
    else:
        shingles = {" ".join(tokens[i : i + shingle_size]) for i in range(len(tokens) - shingle_size + 1)}
    if not shingles:
        return (0,) * _NUM_PERM
    hashes = [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") for s in shingles]
    return tuple(min(((a * h + b) % _PRIME) for h in hashes) for a, b in zip(_MH_A, _MH_B, strict=True))


def jaccard_from_sigs(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    return sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y) / _NUM_PERM


def is_blocked_task_name(name: str) -> str | None:
    lowered = name.lower().strip()
    for entry, pat in _BLOCKLIST_PATTERNS:
        if pat.search(lowered):
            return entry
    return None


@dataclass
class ForbiddenIndex:
    """In-memory exact SHA-256, 13-word-gram, and MinHash-LSH near-duplicate index over held-out eval texts."""

    ngram_words: int = DEFAULT_NGRAM_WORDS
    minhash_threshold: float = 0.80
    exact_hashes: set[str] = field(default_factory=set)
    ngram_hashes: set[bytes] = field(default_factory=set)
    signatures: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)
    lsh_buckets: dict[tuple[int, tuple[int, ...]], list[int]] = field(default_factory=lambda: defaultdict(list))
    suite_counts: dict[str, int] = field(default_factory=dict)

    def add_text(self, text: str, *, suite: str) -> None:
        norm = normalize_text(text)
        if len(norm) < 20:
            return
        self.suite_counts[suite] = self.suite_counts.get(suite, 0) + 1
        self.exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        for ng in word_ngrams(norm, self.ngram_words):
            self.ngram_hashes.add(hashlib.blake2b(ng.encode("utf-8"), digest_size=8).digest())
        sig = minhash_signature(norm.split())
        doc_idx = len(self.signatures)
        self.signatures.append((suite, sig))
        for band in range(_NUM_BANDS):
            key = (band, sig[band * _ROWS_PER_BAND : (band + 1) * _ROWS_PER_BAND])
            self.lsh_buckets[key].append(doc_idx)

    def match_reason(self, text: str) -> str | None:
        norm = normalize_text(text)
        if len(norm) < 20:
            return None
        if hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.exact_hashes:
            return "exact_sha256"
        for ng in word_ngrams(norm, self.ngram_words):
            if hashlib.blake2b(ng.encode("utf-8"), digest_size=8).digest() in self.ngram_hashes:
                return f"ngram_{self.ngram_words}"
        sig = minhash_signature(norm.split())
        candidates: set[int] = set()
        for band in range(_NUM_BANDS):
            key = (band, sig[band * _ROWS_PER_BAND : (band + 1) * _ROWS_PER_BAND])
            candidates.update(self.lsh_buckets.get(key, ()))
        for idx in candidates:
            suite, ref_sig = self.signatures[idx]
            if jaccard_from_sigs(sig, ref_sig) >= self.minhash_threshold:
                return f"minhash_lsh:{suite}"
        return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> ForbiddenIndex:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ForbiddenIndex in {path}, got {type(obj).__name__}.")
        return obj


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
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            parts.extend(_extract_option_texts(item))
    if not parts:
        return []
    out = list(parts)
    if len(parts) > 1:
        out.append(" ".join(parts))
    return out


def _extract_question_texts(q: Any) -> list[str]:
    if isinstance(q, str):
        return [q] if q.strip() else []
    if not isinstance(q, Mapping):
        return []
    texts: list[str] = []
    for key in ("instructions", "instruction", "prompt", "question", "text"):
        val = q.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for item in val:
                texts.extend(_extract_question_texts(item))
    for opt_key in ("options", "choices"):
        if opt_key in q:
            texts.extend(_extract_option_texts(q[opt_key]))
    for key, val in q.items():
        if key in ("instructions", "instruction", "prompt", "question", "text", "options", "choices"):
            continue
        if isinstance(val, Mapping):
            texts.extend(_extract_question_texts(val))
    return texts


def _row_texts(row: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("state", "context", "input", "question", "prompt", "text", "instruction", "instructions"):
        val = row.get(key)
        if not val:
            continue
        if isinstance(val, str):
            texts.append(val)
        elif isinstance(val, (Mapping, list)):
            texts.append(json.dumps(val, ensure_ascii=False))
        else:
            texts.append(str(val))
    for opt_key in ("options", "choices"):
        if opt_key in row:
            texts.extend(_extract_option_texts(row[opt_key]))
    qs = row.get("questions")
    if isinstance(qs, list):
        for q in qs:
            texts.extend(_extract_question_texts(q))
    elif isinstance(qs, Mapping):
        texts.extend(_extract_question_texts(qs))
    elif isinstance(qs, str) and qs.strip():
        texts.append(qs)
    return list(dict.fromkeys(texts))


def build_forbidden_index(
    *,
    extra_jsonl_files: Sequence[Path] = (),
    ngram_words: int = DEFAULT_NGRAM_WORDS,
) -> ForbiddenIndex:
    index = ForbiddenIndex(ngram_words=ngram_words)
    for suite_name, hf_candidates, splits in DEFAULT_HF_EVAL_SOURCES:
        loaded = False
        last_err: Exception | None = None
        for hf_id, subset in hf_candidates:
            try:
                ds_dict = load_dataset(hf_id, subset)
                before = index.suite_counts.get(suite_name, 0)
                for split in splits:
                    if split in ds_dict:
                        for row in ds_dict[split]:
                            for text in _row_texts(row):
                                index.add_text(text, suite=suite_name)
                if index.suite_counts.get(suite_name, 0) > before:
                    loaded = True
                    break
                last_err = RuntimeError(
                    f"Loaded {hf_id!r} (subset={subset!r}) but extracted 0 indexable texts for suite {suite_name!r}."
                )
            except Exception as exc:
                last_err = exc
        if not loaded or index.suite_counts.get(suite_name, 0) <= 0:
            raise RuntimeError(
                f"Failed to populate decontamination suite {suite_name!r} from {hf_candidates}: {last_err}"
            ) from last_err
        assert index.suite_counts.get(suite_name, 0) > 0
    for extra in extra_jsonl_files:
        for row in iter_jsonl(extra):
            for text in _row_texts(row):
                index.add_text(text, suite=extra.stem)
    return index


def scrub_records(
    records: Iterable[Mapping[str, Any]],
    index: ForbiddenIndex,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    stats: dict[str, int] = defaultdict(int)
    for rec in records:
        stats["total"] += 1
        blocked: str | None = None
        for candidate in (rec.get("task"), rec.get("source")):
            if candidate:
                blocked = is_blocked_task_name(str(candidate))
                if blocked is not None:
                    break
        if blocked is not None:
            stats[f"dropped_task_blocklist:{blocked}"] += 1
            continue
        matched: str | None = None
        for text in _row_texts(rec):
            matched = index.match_reason(text)
            if matched is not None:
                break
        if matched is not None:
            stats[f"dropped_{matched}"] += 1
            continue
        kept.append(dict(rec))
        stats["kept"] += 1
    return kept, dict(stats)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or apply the held-out decontamination index.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--output", type=Path, required=True)
    p_build.add_argument("--extra-jsonl", type=Path, nargs="*", default=[])
    p_build.add_argument("--ngram-words", type=int, default=DEFAULT_NGRAM_WORDS)

    p_scrub = sub.add_parser("scrub")
    p_scrub.add_argument("--index", type=Path, required=True)
    p_scrub.add_argument("--input", type=Path, required=True)
    p_scrub.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        idx = build_forbidden_index(extra_jsonl_files=args.extra_jsonl, ngram_words=args.ngram_words)
        idx.save(args.output)
        sys.stdout.write(json.dumps({"output": str(args.output), "suite_counts": idx.suite_counts}, indent=2) + "\n")
        return 0

    idx = ForbiddenIndex.load(args.index)
    kept, stats = scrub_records(iter_jsonl(args.input), idx)
    write_jsonl(args.output, kept)
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
