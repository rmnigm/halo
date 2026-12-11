"""Single CLI entrypoint assembling decontaminated Stage 5A and Stage 5B Parquets (v1 or v2)."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset

from .decontaminate import (
    ForbiddenIndex,
    audit_parquet,
    build_forbidden_index,
    decontaminate_rows,
    row_contamination_reason,
)
from .distill_teacher import (
    DEFAULT_DISTILL_TEMPERATURE,
    DEFAULT_STUDENT_MODEL,
    DEFAULT_TEACHER_MODEL,
    DistillConfig,
    attach_and_gate_scores,
    compute_prob_stats,
    distill_candidates,
    load_score_parquet,
)
from .sources import (
    ANCHOR_PRIORITY_SOURCES,
    DECISION_SCHEMA,
    canonicalize_row,
    classify_tool_action,
    is_replay_preserved,
    load_highk_candidates,
    load_reasoning_candidates,
    load_tool4way_candidates,
    read_parquet_rows,
    row_all_soft,
    row_dedup_key,
    rows_to_table,
    sanitize_replay_row,
    write_parquet_atomic,
)

log = logging.getLogger(__name__)

DEFAULT_BASE_DATA_REPO = "pinkmeme/gemma-4-26b-a4b-decision-data"

STAGE5A_V1_QUOTAS: dict[str, int] = {
    "lever1": 36_000,
    "lever2": 26_000,
    "lever3a_eff": 28_000,
    "lever3b": 30_000,
    "replay_s3_elite": 60_000,
    "replay_v2_clean": 140_000,
}

STAGE5B_V1_QUOTAS: dict[str, int] = {
    "lever3a": 12_000,
    "lever2": 12_000,
    "lever1": 12_000,
    "replay_elite": 14_000,
}

STAGE5A_V2_TARGET = 520_000
STAGE5B_V2_BUCKET = 10_000


def _source_key(row: Mapping[str, Any]) -> str:
    return str(row.get("source") or "unknown")


def stratified_take(
    items: Sequence[tuple[dict[str, Any], float, bool]],
    target_n: int,
    *,
    key_fn: Callable[[Mapping[str, Any]], str],
    prefer_high_margin: bool = False,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Water-fill balanced selection across strata, prioritizing real-soft rows (and margin when enabled)."""
    if len(items) <= target_n:
        return [row for row, _, _ in items]
    groups: dict[str, list[tuple[dict[str, Any], float, bool]]] = defaultdict(list)
    for item in items:
        groups[str(key_fn(item[0]))].append(item)
    for group in groups.values():
        if prefer_high_margin:
            group.sort(key=lambda x: (not x[2], -x[1]))
        else:
            rng.shuffle(group)
            group.sort(key=lambda x: not x[2])

    keys = sorted(groups.keys())
    cursors = dict.fromkeys(keys, 0)
    selected: list[dict[str, Any]] = []
    while len(selected) < target_n:
        progressed = False
        for k in keys:
            if len(selected) >= target_n:
                break
            c = cursors[k]
            if c < len(groups[k]):
                selected.append(groups[k][c][0])
                cursors[k] = c + 1
                progressed = True
        if not progressed:
            break
    return selected


def _load_replay_split(
    local_path: Path | None,
    *,
    repo_id: str,
    split_name: str,
    index: ForbiddenIndex,
) -> list[dict[str, Any]]:
    if local_path is not None and local_path.is_file():
        raw_rows = read_parquet_rows(local_path)
    else:
        ds = load_dataset(repo_id, split=split_name)
        raw_rows = [{col: row[col] for col in DECISION_SCHEMA.names} for row in ds]
    cleaned: list[dict[str, Any]] = []
    for raw in raw_rows:
        sanitized = sanitize_replay_row(raw)
        if sanitized is not None and row_contamination_reason(sanitized, index) is None:
            cleaned.append(sanitized)
    return cleaned


def _row_min_margin(row: Mapping[str, Any]) -> float:
    return float(
        min(
            compute_prob_stats(np.asarray(sl, dtype=np.float64), int(gold))["margin"]
            for sl, gold in zip(row["soft_labels"], row["targets"], strict=True)
        )
    )


def _assemble_v1(
    *,
    gated: Mapping[str, list[tuple[dict[str, Any], float, bool]]],
    s3_rows: Sequence[dict[str, Any]],
    v2_rows: Sequence[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    s5a_l1 = stratified_take(gated["lever1"], STAGE5A_V1_QUOTAS["lever1"], key_fn=_source_key, rng=rng)
    s5a_l2 = stratified_take(gated["lever2"], STAGE5A_V1_QUOTAS["lever2"], key_fn=classify_tool_action, rng=rng)
    s5a_l3a_uniq = stratified_take(
        gated["lever3a"],
        STAGE5A_V1_QUOTAS["lever3a_eff"] // 2,
        key_fn=_source_key,
        prefer_high_margin=True,
        rng=rng,
    )
    s5a_l3a = list(s5a_l3a_uniq) + [canonicalize_row(r, new_id=f"{r['id']}__cot_up2") for r in s5a_l3a_uniq]
    s5a_l3b = stratified_take(gated["lever3b"], STAGE5A_V1_QUOTAS["lever3b"], key_fn=_source_key, rng=rng)

    seen_ids = {r["id"] for r in s3_rows}
    seen_keys = {row_dedup_key(r) for r in s3_rows}
    v2_preserved: list[dict[str, Any]] = []
    v2_other: list[dict[str, Any]] = []
    for row in v2_rows:
        dk = row_dedup_key(row)
        if row["id"] in seen_ids or dk in seen_keys:
            continue
        seen_ids.add(row["id"])
        seen_keys.add(dk)
        if is_replay_preserved(row):
            v2_preserved.append(row)
        else:
            v2_other.append(row)

    target_v2 = STAGE5A_V1_QUOTAS["replay_v2_clean"]
    if len(v2_preserved) >= target_v2:
        rng.shuffle(v2_preserved)
        s5a_v2 = v2_preserved[:target_v2]
    else:
        other_wrapped = [(r, 0.0, row_all_soft(r)) for r in v2_other]
        s5a_v2 = v2_preserved + stratified_take(
            other_wrapped, target_v2 - len(v2_preserved), key_fn=_source_key, rng=rng
        )

    stage5a_rows = s5a_l1 + s5a_l2 + s5a_l3a + s5a_l3b + list(s3_rows) + s5a_v2
    rng.shuffle(stage5a_rows)

    l3a_soft = [it for it in gated["lever3a"] if it[2]]
    s5b_l3a = stratified_take(
        l3a_soft, STAGE5B_V1_QUOTAS["lever3a"], key_fn=_source_key, prefer_high_margin=True, rng=rng
    )
    l2_soft = [it for it in gated["lever2"] if it[2]]
    s5b_l2 = stratified_take(
        l2_soft, STAGE5B_V1_QUOTAS["lever2"], key_fn=classify_tool_action, prefer_high_margin=True, rng=rng
    )
    l1_k60 = [it for it in gated["lever1"] if it[2] and len(it[0]["questions"][0]["options"]) >= 60]
    l1_rest = [it for it in gated["lever1"] if it[2] and len(it[0]["questions"][0]["options"]) < 60]
    s5b_l1 = stratified_take(l1_k60, STAGE5B_V1_QUOTAS["lever1"], key_fn=_source_key, prefer_high_margin=True, rng=rng)
    if len(s5b_l1) < STAGE5B_V1_QUOTAS["lever1"] and l1_rest:
        s5b_l1 += stratified_take(
            l1_rest,
            STAGE5B_V1_QUOTAS["lever1"] - len(s5b_l1),
            key_fn=_source_key,
            prefer_high_margin=True,
            rng=rng,
        )

    replay_pool: list[tuple[dict[str, Any], float, bool]] = []
    seen_5b: set[str] = set()
    for row in [*s3_rows, *v2_preserved]:
        if row["id"] in seen_5b or not row_all_soft(row) or not is_replay_preserved(row):
            continue
        seen_5b.add(row["id"])
        replay_pool.append((row, _row_min_margin(row), True))
    s5b_replay = stratified_take(
        replay_pool, STAGE5B_V1_QUOTAS["replay_elite"], key_fn=_source_key, prefer_high_margin=True, rng=rng
    )

    stage5b_rows = s5b_l3a + s5b_l2 + s5b_l1 + s5b_replay
    rng.shuffle(stage5b_rows)

    comp = {
        "stage5a": {
            "lever1_highk": len(s5a_l1),
            "lever2_tool4way": len(s5a_l2),
            "lever3a_effective_2x": len(s5a_l3a),
            "lever3b_singlepass": len(s5a_l3b),
            "replay_s3_elite": len(s3_rows),
            "replay_v2_total": len(s5a_v2),
            "total_rows": len(stage5a_rows),
        },
        "stage5b": {
            "lever3a": len(s5b_l3a),
            "lever2_tool4way": len(s5b_l2),
            "lever1_highk": len(s5b_l1),
            "replay_elite": len(s5b_replay),
            "total_rows": len(stage5b_rows),
        },
    }
    return stage5a_rows, stage5b_rows, comp


def _stream_stage1_fill(
    stage1_path: Path | None,
    *,
    repo_id: str,
    fill_needed: int,
    seen_ids: set[str],
    seen_keys: set[str],
    index: ForbiddenIndex,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if fill_needed <= 0:
        return []
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    max_per_source = max(15_000, int(0.22 * fill_needed))

    if stage1_path is not None and stage1_path.is_file():
        pf = pq.ParquetFile(str(stage1_path))
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=DECISION_SCHEMA.names)
            cols = {c: tbl[c].to_pylist() for c in DECISION_SCHEMA.names}
            for i in range(tbl.num_rows):
                raw = {c: cols[c][i] for c in DECISION_SCHEMA.names}
                rid = str(raw["id"])
                if rid in seen_ids:
                    continue
                dk = row_dedup_key(raw)
                if dk in seen_keys:
                    continue
                san = sanitize_replay_row(raw)
                if san is None or row_contamination_reason(san, index) is not None:
                    continue
                seen_ids.add(rid)
                seen_keys.add(dk)
                by_src[san["source"]].append(san)
    else:
        for raw in load_dataset(repo_id, split="stage1_train_final", streaming=True):
            rid = str(raw["id"])
            if rid in seen_ids:
                continue
            dk = row_dedup_key(raw)
            if dk in seen_keys:
                continue
            san = sanitize_replay_row(raw)
            if san is None or row_contamination_reason(san, index) is not None:
                continue
            seen_ids.add(rid)
            seen_keys.add(dk)
            by_src[san["source"]].append(san)

    candidates: list[tuple[dict[str, Any], float, bool]] = []
    for src in sorted(by_src):
        soft_rows = [r for r in by_src[src] if row_all_soft(r)]
        hard_rows = [r for r in by_src[src] if not row_all_soft(r)]
        rng.shuffle(soft_rows)
        rng.shuffle(hard_rows)
        for row in (soft_rows + hard_rows)[:max_per_source]:
            candidates.append((row, 0.0, row_all_soft(row)))
    return stratified_take(candidates, fill_needed, key_fn=_source_key, rng=rng)


def _assemble_v2(
    *,
    gated: Mapping[str, list[tuple[dict[str, Any], float, bool]]],
    s3_rows: Sequence[dict[str, Any]],
    v2_rows: Sequence[dict[str, Any]],
    stage1_path: Path | None,
    repo_id: str,
    index: ForbiddenIndex,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    l1_rows = [r for r, _, _ in gated["lever1"]]
    l2_rows = [r for r, _, _ in gated["lever2"]]
    l3a_uniq = [r for r, _, _ in gated["lever3a"]]
    l3a_rows = list(l3a_uniq) + [canonicalize_row(r, new_id=f"{r['id']}__cot_up2") for r in l3a_uniq]
    l3b_rows = [r for r, _, _ in gated["lever3b"]]
    distilled_rows = l1_rows + l2_rows + l3a_rows + l3b_rows

    seen_ids = {r["id"] for r in distilled_rows}
    seen_keys = {row_dedup_key(r) for r in distilled_rows}
    s3_kept: list[dict[str, Any]] = []
    for row in s3_rows:
        seen_ids.add(row["id"])
        seen_keys.add(row_dedup_key(row))
        s3_kept.append(row)

    v2_unique: list[dict[str, Any]] = []
    for row in v2_rows:
        dk = row_dedup_key(row)
        if row["id"] in seen_ids or dk in seen_keys:
            continue
        seen_ids.add(row["id"])
        seen_keys.add(dk)
        v2_unique.append(row)

    fill_needed = max(0, STAGE5A_V2_TARGET - (len(distilled_rows) + len(s3_kept) + len(v2_unique)))
    s1_fill = _stream_stage1_fill(
        stage1_path,
        repo_id=repo_id,
        fill_needed=fill_needed,
        seen_ids=seen_ids,
        seen_keys=seen_keys,
        index=index,
        rng=rng,
    )
    stage5a_rows = distilled_rows + s3_kept + v2_unique + s1_fill
    rng.shuffle(stage5a_rows)

    l1_k60 = [it for it in gated["lever1"] if it[2] and len(it[0]["questions"][0]["options"]) >= 60]
    l1_rest = [it for it in gated["lever1"] if it[2] and len(it[0]["questions"][0]["options"]) < 60]
    b5_l1 = stratified_take(l1_k60, STAGE5B_V2_BUCKET, key_fn=_source_key, rng=rng)
    if len(b5_l1) < STAGE5B_V2_BUCKET and l1_rest:
        b5_l1 += stratified_take(l1_rest, STAGE5B_V2_BUCKET - len(b5_l1), key_fn=_source_key, rng=rng)

    l2_soft = [it for it in gated["lever2"] if it[2]]
    b5_l2 = stratified_take(l2_soft, STAGE5B_V2_BUCKET, key_fn=classify_tool_action, rng=rng)

    l3a_soft = [it for it in gated["lever3a"] if it[2]]
    l3b_soft = [it for it in gated["lever3b"] if it[2]]
    b5_l3a = stratified_take(l3a_soft, 6_000, key_fn=_source_key, rng=rng)
    b5_l3 = b5_l3a + stratified_take(l3b_soft, STAGE5B_V2_BUCKET - len(b5_l3a), key_fn=_source_key, rng=rng)

    s3_anchor = [(r, 0.0, True) for r in s3_kept if row_all_soft(r) and r["source"] in ANCHOR_PRIORITY_SOURCES]
    b5_s3 = stratified_take(s3_anchor, STAGE5B_V2_BUCKET, key_fn=_source_key, rng=rng)
    if len(b5_s3) < STAGE5B_V2_BUCKET:
        taken = {r["id"] for r in b5_s3}
        rem = [(r, 0.0, True) for r in s3_kept if row_all_soft(r) and r["id"] not in taken]
        b5_s3 += stratified_take(rem, STAGE5B_V2_BUCKET - len(b5_s3), key_fn=_source_key, rng=rng)

    stage5b_rows = b5_l1 + b5_l2 + b5_l3 + b5_s3
    rng.shuffle(stage5b_rows)

    comp = {
        "stage5a": {
            "stage5_31b_distilled": len(distilled_rows),
            "s3_elite": len(s3_kept),
            "v2_clean_unique": len(v2_unique),
            "stage1_fill": len(s1_fill),
            "total_rows": len(stage5a_rows),
        },
        "stage5b": {
            "lever1_highk": len(b5_l1),
            "lever2_tool4way": len(b5_l2),
            "lever3a_3b_reasoning": len(b5_l3),
            "s3_elite_anchor": len(b5_s3),
            "total_rows": len(stage5b_rows),
        },
    }
    return stage5a_rows, stage5b_rows, comp


def _prepare_candidates(
    candidates_dir: Path,
    index: ForbiddenIndex,
    rng: random.Random,
) -> tuple[dict[str, Path], dict[str, dict[str, int]]]:
    paths = {
        "lever1": candidates_dir / "lever1_highk.parquet",
        "lever2": candidates_dir / "lever2_tool4way.parquet",
        "lever3a": candidates_dir / "lever3a_reasoning.parquet",
        "lever3b": candidates_dir / "lever3b_reasoning.parquet",
    }
    if all(p.is_file() for p in paths.values()):
        return paths, {"reused": {"files": len(paths)}}

    candidates_dir.mkdir(parents=True, exist_ok=True)
    l1_raw = load_highk_candidates(rng)
    l2_raw = load_tool4way_candidates(rng)
    l3a_raw, l3b_raw = load_reasoning_candidates(rng)

    decontam_stats: dict[str, dict[str, int]] = {}
    for bucket, raw_rows in (("lever1", l1_raw), ("lever2", l2_raw), ("lever3a", l3a_raw), ("lever3b", l3b_raw)):
        kept, stats = decontaminate_rows(raw_rows, index)
        write_parquet_atomic(rows_to_table([canonicalize_row(r) for r in kept]), paths[bucket])
        decontam_stats[bucket] = stats
    return paths, decontam_stats


def build_stage5_datasets(args: argparse.Namespace) -> dict[str, Any]:
    """Run candidate curation, decontamination, 31B-it distillation, Stage 5A/5B assembly, and reload audit."""
    t0 = time.monotonic()
    rng = random.Random(args.seed)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    index = build_forbidden_index(extra_jsonl_files=args.eval_jsonl)
    if args.dry_run_audit:
        p5a = out_dir / f"stage5a_{args.variant}.parquet"
        p5b = out_dir / f"stage5b_{args.variant}.parquet"
        return {
            "variant": args.variant,
            "audit_stage5a": asdict(audit_parquet(p5a, index, require_all_soft=False)),
            "audit_stage5b": asdict(audit_parquet(p5b, index, require_all_soft=True)),
        }

    cand_dir = args.candidates_dir or (out_dir / "candidates")
    score_dir = args.scores_dir or (out_dir / "scores")
    cand_paths, decontam_stats = _prepare_candidates(cand_dir, index, rng)

    distill_summary: dict[str, Any] = {"skipped": True}
    if not args.skip_distill:
        distill_summary = distill_candidates(
            cand_paths,
            score_dir,
            DistillConfig(
                teacher_model=args.teacher,
                student_tokenizer=args.student_tokenizer,
                temperature=args.temperature,
                max_length=args.max_length,
                device=args.device,
            ),
        )

    gated: dict[str, list[tuple[dict[str, Any], float, bool]]] = {}
    gating_stats: dict[str, dict[str, Any]] = {}
    for bucket, cand_path in cand_paths.items():
        score_path = score_dir / f"scores_{bucket}.parquet"
        if not score_path.is_file():
            raise FileNotFoundError(f"Missing teacher score Parquet: {score_path}")
        kept, stats = attach_and_gate_scores(bucket, read_parquet_rows(cand_path), load_score_parquet(score_path))
        gated[bucket] = kept
        gating_stats[bucket] = stats

    s3_rows = _load_replay_split(
        args.replay_s3_elite, repo_id=args.base_data_repo, split_name="s3_elite_60k", index=index
    )
    v2_rows = _load_replay_split(
        args.replay_v2_clean, repo_id=args.base_data_repo, split_name="v2_clean_240k", index=index
    )

    if args.variant == "v1":
        stage5a_rows, stage5b_rows, comp = _assemble_v1(gated=gated, s3_rows=s3_rows, v2_rows=v2_rows, rng=rng)
    else:
        stage5a_rows, stage5b_rows, comp = _assemble_v2(
            gated=gated,
            s3_rows=s3_rows,
            v2_rows=v2_rows,
            stage1_path=args.replay_stage1,
            repo_id=args.base_data_repo,
            index=index,
            rng=rng,
        )

    p5a = out_dir / f"stage5a_{args.variant}.parquet"
    p5b = out_dir / f"stage5b_{args.variant}.parquet"
    write_parquet_atomic(rows_to_table(stage5a_rows), p5a)
    write_parquet_atomic(rows_to_table(stage5b_rows), p5b)

    audit_5a = audit_parquet(p5a, index, require_all_soft=False)
    audit_5b = audit_parquet(p5b, index, require_all_soft=True)

    manifest = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "variant": args.variant,
        "teacher_model": args.teacher,
        "temperature": args.temperature,
        "decontamination": {"suite_counts": index.suite_counts, "candidates": decontam_stats},
        "distillation": distill_summary,
        "gating": gating_stats,
        "composition": comp,
        "audit_stage5a": asdict(audit_5a),
        "audit_stage5b": asdict(audit_5b),
    }
    manifest_path = out_dir / f"dataset_manifest_{args.variant}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info(
        "dataset_build_complete variant=%s elapsed=%.1fs manifest=%s",
        args.variant,
        manifest["elapsed_seconds"],
        manifest_path,
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the unified Stage 5A/5B dataset builder."""
    parser = argparse.ArgumentParser(description="Build decontaminated Stage 5A/5B Parquets for Gemma-4 Pure Full-FT.")
    parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-data-repo", default=DEFAULT_BASE_DATA_REPO)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--student-tokenizer", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_DISTILL_TEMPERATURE)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates-dir", type=Path, default=None)
    parser.add_argument("--scores-dir", type=Path, default=None)
    parser.add_argument("--replay-s3-elite", type=Path, default=None)
    parser.add_argument("--replay-v2-clean", type=Path, default=None)
    parser.add_argument("--replay-stage1", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, nargs="*", default=[])
    parser.add_argument("--skip-distill", action="store_true")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--seed", type=int, default=505)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest = build_stage5_datasets(parse_args(argv))
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
