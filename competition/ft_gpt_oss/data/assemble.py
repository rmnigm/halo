#!/usr/bin/env python3
"""Unified streaming PyArrow assembler for Stage-1 (2.51M rows) and Stage-2 polish (165k rows) with 0-leakage check."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from competition.ft_gpt_oss.data.common import iter_jsonl, iter_parquet, normalize_row, write_parquet

# Exact 23-bucket Stage-2 generalist replay quotas (40,000 rows total).
SOURCE_TO_BUCKET: dict[str, str] = {
    "tasksource_jev": "p1_tasksource_jev",
    "deciformer_15k": "p1_deciformer",
    "helpsteer3": "p3_helpsteer3",
    "helpsteer2": "p3_helpsteer2",
    "ultrafeedback": "p3_ultrafeedback",
    "glaive_function_calling": "p3_glaive",
    "toolace": "p3_toolace",
    "faithdial": "p3_faithdial",
    "faithdial_det_twin": "p3_faithdial",
    "halueval_qa": "p3_halueval",
    "halueval_qa_det_twin": "p3_halueval",
    "wanli": "p3_wanli",
    "wanli_det_twin": "p3_wanli",
    "nebius_n2_tool_gatekeeping": "p3_nebius_n2",
    "nebius_n2_rubric_scoring_0_4": "p3_nebius_n2",
    "nebius_n2_multi_format_decision": "p3_nebius_n2",
    "nebius_n2_counterfactual_idk": "p5_idk",
    "aegis_safety_2": "p5_aegis",
    "salad_data": "p5_salad",
    "salad_benign_pair": "p5_salad",
    "student_self_calibrated_idk": "p5_idk",
    "gold_dropped_idk": "p5_gold_idk",
    "procedural_typed_decisions": "p2_procedural",
    "openr1_math": "p2_math",
    "if_multi_constraints": "p2_if",
    "taco_verified": "p2_taco",
    "taco_verified_mutated_fail": "p2_taco",
    "glue_stsb": "p4_stsb",
    "multipico": "p4_multipico",
    "measuring_hate_speech": "p4_mhs",
    "civil_comments": "p4_civil_comments",
}

STAGE2_REPLAY_QUOTAS: dict[str, int] = {
    "p1_tasksource_jev": 13500,
    "p1_deciformer": 2500,
    "p3_helpsteer3": 2500,
    "p3_helpsteer2": 2000,
    "p3_ultrafeedback": 2500,
    "p3_glaive": 1600,
    "p3_toolace": 1200,
    "p3_faithdial": 1300,
    "p3_halueval": 1300,
    "p3_wanli": 600,
    "p3_nebius_n2": 1000,
    "p5_aegis": 1600,
    "p5_salad": 1600,
    "p5_idk": 1200,
    "p5_gold_idk": 600,
    "p2_procedural": 900,
    "p2_math": 900,
    "p2_if": 850,
    "p2_taco": 850,
    "p4_stsb": 550,
    "p4_multipico": 450,
    "p4_mhs": 250,
    "p4_civil_comments": 250,
}


def load_excluded_group_ids(data_root: Path) -> set[str]:
    """Collect held-out ``group_id``s from OR2 and validation parquets."""
    excluded: set[str] = set()
    or2_path = data_root / "credits" / "or2_heldout_group_ids.json"
    if or2_path.is_file():
        payload = json.loads(or2_path.read_text(encoding="utf-8"))
        raw = payload.get("group_ids", []) if isinstance(payload, dict) else payload
        excluded.update(str(g) for g in raw if g)
    for val_rel in ("frontier_2m/val.parquet", "ablation_150k/val.parquet"):
        val_path = data_root / val_rel
        if val_path.is_file():
            for rec in iter_parquet(val_path, columns=["group_id"]):
                if rec.get("group_id"):
                    excluded.add(str(rec["group_id"]))
    return excluded


def load_n3_drop_ids(paths: Iterable[Path]) -> set[str]:
    drops: set[str] = set()
    for path in paths:
        for rec in iter_jsonl(path):
            if rec.get("verdict") == "drop_or_escalate" and rec.get("id"):
                drops.add(str(rec["id"]))
    return drops


def verify_zero_leakage(parquet_path: Path, excluded_group_ids: set[str]) -> dict[str, Any]:
    pf = pq.ParquetFile(str(parquet_path))
    seen: set[str] = set()
    overlap = 0
    total = 0
    for batch in pf.iter_batches(batch_size=32768, columns=["group_id"]):
        for g in batch.column(0).to_pylist():
            total += 1
            gid = str(g or "")
            seen.add(gid)
            if gid in excluded_group_ids:
                overlap += 1
    if overlap > 0:
        raise RuntimeError(f"Zero-leakage check failed on {parquet_path}: {overlap} overlapping group_ids.")
    return {"zero_leakage_verified": True, "verified_rows": total, "unique_group_ids": len(seen), "overlap_count": 0}


def _iter_stage1_rows(
    sources: list[tuple[Path, str]],
    *,
    excluded: set[str],
    n3_drops: set[str],
    soft_overlay: dict[str, list[list[float] | None]],
    counts: Counter[str],
    dropped: Counter[str],
) -> Iterable[dict[str, Any]]:
    for path, default_src in sources:
        rows = iter_parquet(path) if path.suffix == ".parquet" else iter_jsonl(path)
        for rec in rows:
            rid = str(rec.get("id") or "")
            gid = str(rec.get("group_id") or rid)
            if gid in excluded:
                dropped["excluded_group_id"] += 1
                continue
            overlay = soft_overlay.get(rid)
            if rid in n3_drops and overlay is None:
                dropped["n3_drop"] += 1
                continue
            norm = normalize_row(rec, default_source=default_src, soft_override=overlay)
            if norm is not None:
                counts[norm["source"]] += 1
                yield norm


def assemble_stage1(data_root: Path, output: Path) -> dict[str, Any]:
    """Stream Stage-1 inputs, apply N3 drop + OR1/pooled/N1 soft-label overlay, and verify 0 leakage."""
    excluded = load_excluded_group_ids(data_root)
    n3_drops = load_n3_drop_ids([data_root / "credits" / "n3_output.jsonl", data_root / "n3_extra_output.jsonl"])

    # Priority order: OpenRouter OR1 > local 2-teacher pooled > Nebius N1.
    soft_overlay: dict[str, list[list[float] | None]] = {}
    for rel in ("credits/n1_output.jsonl", "pooled_soft.jsonl", "credits/or1_output.jsonl"):
        for rec in iter_jsonl(data_root / rel):
            rid = str(rec.get("id") or "")
            sl = rec.get("soft_labels")
            if rid and isinstance(sl, list):
                soft_overlay[rid] = sl

    sources: list[tuple[Path, str]] = [
        (data_root / "frontier_2m" / "train.parquet", "frontier_2m_train"),
        (data_root / "frontier_topup" / "train.parquet", "frontier_topup_train"),
        (data_root / "credits" / "n2_output.jsonl", "nebius_n2_clean"),
        (data_root / "nebius_score_boost.parquet", "nebius_score_boost"),
        (data_root / "stage0_student_idk.jsonl", "stage0_student_idk"),
    ]
    counts: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    written = write_parquet(
        output,
        _iter_stage1_rows(
            sources,
            excluded=excluded,
            n3_drops=n3_drops,
            soft_overlay=soft_overlay,
            counts=counts,
            dropped=dropped,
        ),
    )
    leakage = verify_zero_leakage(output, excluded)
    return {
        "stage": "stage1",
        "output": str(output),
        "written": written,
        "dropped": dict(dropped),
        "leakage": leakage,
        "sources": dict(sorted(counts.items())),
    }


def assemble_stage2(data_root: Path, stage1_parquet: Path, output: Path, *, seed: int = 2026) -> dict[str, Any]:
    """Assemble Stage-2 polish mix (OR1 3x, N4 2x, pooled 1x, N1 1x, score_boost 1x + 40k stratified replay)."""
    rng = random.Random(seed)
    excluded = load_excluded_group_ids(data_root)
    n3_drops = load_n3_drop_ids([data_root / "credits" / "n3_output.jsonl", data_root / "n3_extra_output.jsonl"])

    rows: list[dict[str, Any]] = []
    covered: set[str] = set()
    comp_counts: Counter[str] = Counter()

    components: list[tuple[str, Path, str, int]] = [
        ("or1_r1_3x", data_root / "credits" / "or1_output.jsonl", "openrouter_or1_consensus", 3),
        ("or1_r2_3x", data_root / "credits" / "or1_round2_output.jsonl", "openrouter_or1_consensus", 3),
        ("nebius_n4_2x", data_root / "credits" / "n4_output.jsonl", "nebius_n4_hard_negative", 2),
        ("phase3_pooled_soft", data_root / "pooled_soft.jsonl", "phase3_pooled_soft", 1),
        ("nebius_n1_soft", data_root / "credits" / "n1_output.jsonl", "nebius_n1_soft_distill", 1),
        ("nebius_score_boost", data_root / "nebius_score_boost.parquet", "nebius_score_boost", 1),
    ]
    for tag, path, default_src, upsample in components:
        it = iter_parquet(path) if path.suffix == ".parquet" else iter_jsonl(path)
        for rec in it:
            rid = str(rec.get("id") or "")
            gid = str(rec.get("group_id") or rid)
            if not rid or rid in covered or gid in excluded:
                continue
            norm = normalize_row(rec, default_source=default_src)
            if norm is None:
                continue
            covered.add(rid)
            for copy_idx in range(upsample):
                row_copy = norm if copy_idx == 0 else {**norm, "id": f"{rid}__up{copy_idx}"}
                rows.append(row_copy)
                comp_counts[tag] += 1

    # Stratified reservoir sampling for 40,000 generalist replay rows from Stage-1.
    reservoirs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_bucket: Counter[str] = Counter()
    for rec in iter_parquet(stage1_parquet):
        rid = str(rec.get("id") or "")
        gid = str(rec.get("group_id") or rid)
        if not rid or rid in covered or gid in excluded or rid in n3_drops:
            continue
        bucket = SOURCE_TO_BUCKET.get(str(rec.get("source") or ""))
        if bucket is None:
            continue
        quota = STAGE2_REPLAY_QUOTAS[bucket]
        seen_bucket[bucket] += 1
        buf = reservoirs[bucket]
        if len(buf) < quota:
            buf.append(rec)
        else:
            j = rng.randrange(seen_bucket[bucket])
            if j < quota:
                buf[j] = rec

    for bucket in STAGE2_REPLAY_QUOTAS:
        for rec in reservoirs.get(bucket, []):
            rows.append(rec)
            comp_counts["generalist_replay"] += 1

    rng.shuffle(rows)
    written = write_parquet(output, rows)
    leakage = verify_zero_leakage(output, excluded)
    return {
        "stage": "stage2",
        "output": str(output),
        "written": written,
        "components": dict(sorted(comp_counts.items())),
        "leakage": leakage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble Stage-1 or Stage-2 decision training Parquet.")
    sub = parser.add_subparsers(dest="stage", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--data-root", type=Path, required=True)
    p1.add_argument("--output", type=Path, required=True)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--data-root", type=Path, required=True)
    p2.add_argument("--stage1-parquet", type=Path, default=None)
    p2.add_argument("--output", type=Path, required=True)
    p2.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args(argv)
    if args.stage == "stage1":
        res = assemble_stage1(args.data_root, args.output)
    else:
        s1 = args.stage1_parquet or (args.data_root / "stage1_train_final.parquet")
        res = assemble_stage2(args.data_root, s1, args.output, seed=args.seed)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
