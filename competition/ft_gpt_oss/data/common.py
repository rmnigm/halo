"""Shared Arrow schema, row normalization, JSONL/Parquet streaming I/O, and teacher-compliance guards."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FORBIDDEN_MODEL_SUBSTRINGS = ("decider", "clef", "decision-model", "decision_model")
PROPRIETARY_PROSE_KEYS = frozenset({"reasoning", "cot", "chain_of_thought", "explanation", "rationale", "raw_text"})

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

DECISION_PARQUET_SCHEMA = pa.schema(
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


def assert_general_purpose_model(model_id: str) -> None:
    """Refuse any existing decision model as teacher/judge (zero decision-model distillation invariant)."""
    lowered = model_id.lower()
    for bad in FORBIDDEN_MODEL_SUBSTRINGS:
        if bad in lowered:
            raise ValueError(f"Model {model_id!r} matches forbidden decision-model token {bad!r}.")


def stable_hash_int(text: str) -> int:
    """Deterministic 64-bit integer hash independent of ``PYTHONHASHSEED``."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def stable_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def softmax_probs(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    exps = np.exp(arr - np.max(arr))
    return (exps / np.sum(exps)).tolist()


def normalize_distribution(raw: Any, expected_len: int) -> list[float] | None:
    """Validate and normalize a probability vector of length ``expected_len``, returning ``None`` if invalid."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != expected_len or expected_len <= 0:
        return None
    vals: list[float] = []
    total = 0.0
    for item in raw:
        try:
            v = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v) or v < 0.0:
            return None
        vals.append(v)
        total += v
    if total <= 0.0 or not math.isfinite(total):
        return None
    return [v / total for v in vals]


def make_decision_row(
    *,
    row_id: str,
    group_id: str,
    source: str,
    pillar: str,
    license_name: str,
    task: str,
    state: str,
    questions: Sequence[Mapping[str, Any]],
    soft_labels: Sequence[Sequence[float] | None] | None = None,
) -> dict[str, Any]:
    """Build a canonical 10-column decision row matching ``DECISION_PARQUET_SCHEMA``."""
    norm_qs: list[dict[str, Any]] = []
    targets: list[int] = []
    norm_soft: list[list[float] | None] = []
    for idx, q in enumerate(questions):
        opts = [str(o) for o in q["options"]]
        lbl = int(q["label"])
        instr = str(q.get("instructions") or q.get("instruction") or "")
        raw_sl = soft_labels[idx] if soft_labels is not None and idx < len(soft_labels) else q.get("soft_labels")
        sl = normalize_distribution(raw_sl, len(opts)) if raw_sl is not None else None
        norm_qs.append(
            {
                "id": str(q.get("id") or f"q{idx}"),
                "type": str(q.get("type") or "choice"),
                "instruction": instr,
                "instructions": instr,
                "options": opts,
                "label": lbl,
                "soft_labels": sl,
            }
        )
        targets.append(lbl)
        norm_soft.append(sl)
    return {
        "id": row_id,
        "group_id": group_id,
        "source": source,
        "pillar": pillar,
        "license": license_name,
        "task": task,
        "state": state,
        "questions": norm_qs,
        "targets": targets,
        "soft_labels": norm_soft if any(s is not None for s in norm_soft) else None,
    }


def normalize_row(
    rec: Mapping[str, Any],
    *,
    default_source: str,
    soft_override: Sequence[Sequence[float] | None] | None = None,
) -> dict[str, Any] | None:
    """Coerce a raw JSONL/Parquet record into the canonical 10-column schema, returning ``None`` if invalid."""
    rid = str(rec.get("id") or "").strip()
    state = str(rec.get("state") or "").strip()
    raw_qs = rec.get("questions")
    if not rid or not state or not isinstance(raw_qs, list) or not raw_qs:
        return None

    raw_targets = rec.get("targets")
    row_soft = soft_override if soft_override is not None else rec.get("soft_labels")
    qs_in: list[dict[str, Any]] = []
    sls_in: list[list[float] | None] = []
    for idx, q in enumerate(raw_qs):
        if not isinstance(q, Mapping):
            return None
        opts = q.get("options")
        if not isinstance(opts, Sequence) or isinstance(opts, str) or len(opts) < 2:
            return None
        raw_lbl = q.get("label")
        if raw_lbl is None and isinstance(raw_targets, Sequence) and idx < len(raw_targets):
            raw_lbl = raw_targets[idx]
        if raw_lbl is None:
            return None
        lbl = int(raw_lbl)
        if not (0 <= lbl < len(opts)):
            return None
        q_soft = row_soft[idx] if isinstance(row_soft, Sequence) and idx < len(row_soft) else q.get("soft_labels")
        qs_in.append(
            {
                "id": str(q.get("id") or f"q{idx}"),
                "type": str(q.get("type") or "choice"),
                "instructions": str(q.get("instructions") or q.get("instruction") or ""),
                "options": [str(o) for o in opts],
                "label": lbl,
            }
        )
        sls_in.append(normalize_distribution(q_soft, len(opts)) if q_soft is not None else None)

    return make_decision_row(
        row_id=rid,
        group_id=str(rec.get("group_id") or rid),
        source=str(rec.get("source") or default_source),
        pillar=str(rec.get("pillar") or "unknown"),
        license_name=str(rec.get("license") or "permissive"),
        task=str(rec.get("task") or default_source),
        state=state,
        questions=qs_in,
        soft_labels=sls_in if any(s is not None for s in sls_in) else None,
    )


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                yield json.loads(raw)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def iter_parquet(path: Path, *, columns: list[str] | None = None, batch_size: int = 16384) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def write_parquet(path: Path, rows: Iterable[Mapping[str, Any]], *, chunk_size: int = 16384) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    count = 0
    buf: list[dict[str, Any]] = []
    with pq.ParquetWriter(str(tmp), DECISION_PARQUET_SCHEMA, compression="zstd") as writer:
        for row in rows:
            buf.append(dict(row))
            count += 1
            if len(buf) >= chunk_size:
                writer.write_table(pa.Table.from_pylist(buf, schema=DECISION_PARQUET_SCHEMA))
                buf.clear()
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=DECISION_PARQUET_SCHEMA))
    os.replace(tmp, path)
    return count


def render_option_prompt(state: str, instruction: str, options: Sequence[str], codes: Sequence[str]) -> str:
    opt_lines = [f"{c}: {o}" for c, o in zip(codes[: len(options)], options, strict=True)]
    return f"State:\n{state}\n\nQuestion:\n{instruction}\nOptions:\n" + "\n".join(opt_lines)
