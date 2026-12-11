#!/usr/bin/env python3
"""5-pillar public ungated commercial-clean open-dataset builder for ``pinkmeme/gpt-oss-20b-decision-data``."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets import load_dataset

from competition.ft_gpt_oss.data.common import (
    make_decision_row,
    stable_hash_int,
    stable_sha256,
    write_parquet,
)
from competition.ft_gpt_oss.data.decontaminate import (
    IFBENCH_OOD_IDS,
    ForbiddenIndex,
    is_blocked_task_name,
)

# Permissive open-source registry matching the 5 pillars of stage1_dataset_manifest.json.
OPEN_SOURCE_CATALOG: dict[str, dict[str, Any]] = {
    # Pillar 1: Multi-domain classification & decision structure
    "tasksource_jev": {
        "hf_id": "tasksource/tasksource-instruct-v0",
        "pillar": "pillar1_multi_domain",
        "license": "mit",
    },
    "deciformer_15k": {"hf_id": "tasksource/deciformer", "pillar": "pillar1_multi_domain", "license": "apache-2.0"},
    # Pillar 2: Procedural, math, code, & instruction-following verification
    "openr1_math": {"hf_id": "open-r1/OpenR1-Math-220k", "pillar": "pillar2_procedural", "license": "apache-2.0"},
    "taco_verified": {"hf_id": "likaixin/TACO-verified", "pillar": "pillar2_procedural", "license": "mit"},
    "if_multi_constraints": {
        "hf_id": "allenai/IF_multi_constraints_upto5",
        "pillar": "pillar2_procedural",
        "license": "odc-by",
    },
    # Pillar 3: Tools, RAG faithfulness, NLI & rubric scoring
    "helpsteer2": {"hf_id": "nvidia/HelpSteer2", "pillar": "pillar3_tools_rag_rubric", "license": "cc-by-4.0"},
    "helpsteer3": {"hf_id": "nvidia/HelpSteer3", "pillar": "pillar3_tools_rag_rubric", "license": "cc-by-4.0"},
    "ultrafeedback": {"hf_id": "openbmb/UltraFeedback", "pillar": "pillar3_tools_rag_rubric", "license": "mit"},
    "glaive_function_calling": {
        "hf_id": "glaiveai/glaive-function-calling-v2",
        "pillar": "pillar3_tools_rag_rubric",
        "license": "apache-2.0",
    },
    "toolace": {"hf_id": "Team-ACE/ToolACE", "pillar": "pillar3_tools_rag_rubric", "license": "apache-2.0"},
    "faithdial": {"hf_id": "McGill-NLP/FaithDial", "pillar": "pillar3_tools_rag_rubric", "license": "apache-2.0"},
    "halueval_qa": {
        "hf_id": "pminervini/HaluEval",
        "subset": "qa_samples",
        "pillar": "pillar3_tools_rag_rubric",
        "license": "mit",
    },
    "wanli": {"hf_id": "alisawuffles/WANLI", "pillar": "pillar3_tools_rag_rubric", "license": "cc-by-4.0"},
    # Pillar 4: Human soft-label & ordinal distributions
    "civil_comments": {"hf_id": "google/civil_comments", "pillar": "pillar4_human_soft", "license": "cc0-1.0"},
    "measuring_hate_speech": {
        "hf_id": "ucberkeley-dlab/measuring-hate-speech",
        "pillar": "pillar4_human_soft",
        "license": "cc-by-4.0",
    },
    "multipico": {"hf_id": "MultiPico/MultiPico", "pillar": "pillar4_human_soft", "license": "cc-by-4.0"},
    "glue_stsb": {
        "hf_id": "nyu-mll/glue",
        "subset": "stsb",
        "pillar": "pillar4_human_soft",
        "license": "cc-by-sa-4.0",
    },
    # Pillar 5: Safety & abstention / IDK
    "aegis_safety_2": {
        "hf_id": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "pillar": "pillar5_safety_idk",
        "license": "cc-by-4.0",
    },
    "salad_data": {
        "hf_id": "OpenSafetyLab/Salad-Data",
        "subset": "base_set",
        "pillar": "pillar5_safety_idk",
        "license": "apache-2.0",
    },
}

SCALE_CAPS: dict[str, dict[str, int]] = {
    "ablation": {
        "tasksource_jev": 45_000,
        "deciformer_15k": 5_000,
        "openr1_math": 15_000,
        "taco_verified": 4_000,
        "if_multi_constraints": 8_000,
        "procedural_typed_decisions": 12_000,
        "helpsteer2": 5_000,
        "helpsteer3": 6_000,
        "ultrafeedback": 10_000,
        "glaive_function_calling": 8_000,
        "toolace": 3_000,
        "faithdial": 5_000,
        "halueval_qa": 4_000,
        "wanli": 5_000,
        "civil_comments": 8_000,
        "measuring_hate_speech": 3_000,
        "multipico": 3_000,
        "glue_stsb": 2_000,
        "aegis_safety_2": 4_000,
        "salad_data": 4_000,
    },
    "frontier": {
        "tasksource_jev": 750_000,
        "deciformer_15k": 15_000,
        "openr1_math": 360_000,
        "taco_verified": 15_000,
        "if_multi_constraints": 75_000,
        "procedural_typed_decisions": 340_000,
        "helpsteer2": 20_000,
        "helpsteer3": 36_000,
        "ultrafeedback": 145_000,
        "glaive_function_calling": 72_000,
        "toolace": 12_000,
        "faithdial": 35_000,
        "halueval_qa": 20_000,
        "wanli": 50_000,
        "civil_comments": 200_000,
        "measuring_hate_speech": 30_000,
        "multipico": 20_000,
        "glue_stsb": 6_000,
        "aegis_safety_2": 30_000,
        "salad_data": 25_000,
    },
}

_HELPSTEER_AXES = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")
_STYLES = (
    "Evaluate the state and answer accurately.",
    "Inspect the context below and choose the best option.",
    "Given the evidence in the state, make the exact decision.",
    "Carefully classify the following case.",
    "Select the single option that best matches the criteria.",
)


def _train_style(row_id: str, base_instruction: str) -> str:
    prefix = _STYLES[stable_hash_int(row_id) % len(_STYLES)]
    return f"{prefix} {base_instruction}".strip() if base_instruction else prefix


def _iter_hf_split(hf_id: str, *, subset: str | None = None, split: str = "train") -> Iterator[dict[str, Any]]:
    ds = load_dataset(hf_id, subset, split=split, streaming=True)
    for item in ds:
        yield dict(item)


def _row_passes_decontam(row: dict[str, Any], index: ForbiddenIndex | None) -> bool:
    if is_blocked_task_name(row["task"]) is not None:
        return False
    if index is None:
        return True
    if index.match_reason(row["state"]) is not None:
        return False
    return all(index.match_reason(q["instructions"]) is None for q in row["questions"])


def _build_procedural_rows(cap: int, seed: int) -> Iterator[dict[str, Any]]:
    """Deterministic algorithmic/typed decision rows (arithmetic comparison, JSON key/type checks, sorting)."""
    rng = random.Random(seed)
    for i in range(cap):
        kind = i % 3
        rid = f"proc_{i}"
        if kind == 0:
            nums = [rng.randint(-200, 200) for _ in range(4)]
            target = int(max(range(4), key=lambda k: nums[k]))
            state = json.dumps({"values": {f"item_{k}": v for k, v in enumerate(nums)}})
            q = {
                "id": "max_item",
                "type": "choice",
                "instructions": _train_style(rid, "Which item has the largest numeric value?"),
                "options": [f"item_{k}" for k in range(4)],
                "label": target,
            }
        elif kind == 1:
            a, b = rng.randint(1, 999), rng.randint(1, 999)
            state = f"Metric A = {a}\nMetric B = {b}\nThreshold = {a + b}"
            is_valid = a > b
            q = {
                "id": "gt_check",
                "type": "noul",
                "instructions": _train_style(rid, "Is Metric A strictly greater than Metric B?"),
                "options": ["false", "true"],
                "label": 1 if is_valid else 0,
            }
        else:
            score = rng.randint(0, 4)
            passed = score * 25
            state = f"Audit checklist completion: {passed}% ({score}/4 required checks passed)."
            q = {
                "id": "audit_score",
                "type": "score",
                "instructions": _train_style(rid, "Assign the 0-4 compliance score."),
                "options": ["0", "1", "2", "3", "4"],
                "label": score,
            }
        yield make_decision_row(
            row_id=rid,
            group_id=rid,
            source="procedural_typed_decisions",
            pillar="pillar2_procedural",
            license_name="apache-2.0",
            task=f"procedural_{kind}",
            state=state,
            questions=[q],
        )


def _iter_source_rows(source: str, cap: int, seed: int) -> Iterator[dict[str, Any]]:
    """Stream normalized rows from one registered public source up to ``cap``."""
    if source == "procedural_typed_decisions":
        yield from _build_procedural_rows(cap, seed)
        return

    meta = OPEN_SOURCE_CATALOG[source]
    emitted = 0
    for idx, rec in enumerate(_iter_hf_split(meta["hf_id"], subset=meta.get("subset"))):
        if emitted >= cap:
            break
        rid = f"{source}_{idx}"
        gid = stable_sha256(f"{source}:{rec.get('id', idx)}")[:16]
        row: dict[str, Any] | None = None

        if source == "helpsteer2":
            prompt, resp = str(rec.get("prompt") or ""), str(rec.get("response") or "")
            if prompt and resp:
                qs = [
                    {
                        "id": axis,
                        "type": "score",
                        "instructions": f"Rate response {axis} on a 0-4 rubric.",
                        "options": ["0", "1", "2", "3", "4"],
                        "label": max(0, min(4, int(rec[axis]))),
                    }
                    for axis in _HELPSTEER_AXES
                    if axis in rec and rec[axis] is not None
                ]
                if qs:
                    row = make_decision_row(
                        row_id=rid,
                        group_id=gid,
                        source=source,
                        pillar=meta["pillar"],
                        license_name=meta["license"],
                        task="helpsteer2_rubric",
                        state=f"Prompt:\n{prompt}\n\nResponse:\n{resp}",
                        questions=qs,
                    )
        elif source == "civil_comments":
            text = str(rec.get("text") or "").strip()
            tox = rec.get("toxicity")
            if text and tox is not None:
                p_tox = max(0.0, min(1.0, float(tox)))
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task="toxicity_soft",
                    state=text,
                    questions=[
                        {
                            "id": "toxic",
                            "type": "noul",
                            "instructions": "Would human annotators flag this comment as toxic?",
                            "options": ["false", "true"],
                            "label": 1 if p_tox >= 0.5 else 0,
                            "soft_labels": [1.0 - p_tox, p_tox],
                        }
                    ],
                )
        elif source == "glue_stsb":
            s1, s2, score = str(rec.get("sentence1") or ""), str(rec.get("sentence2") or ""), rec.get("label")
            if s1 and s2 and score is not None:
                lvl = max(0, min(5, round(float(score))))
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task="stsb_ordinal",
                    state=f"Sentence 1: {s1}\nSentence 2: {s2}",
                    questions=[
                        {
                            "id": "similarity",
                            "type": "score",
                            "instructions": "Rate semantic similarity from 0 (unrelated) to 5 (equivalent).",
                            "options": [str(k) for k in range(6)],
                            "label": lvl,
                        }
                    ],
                )
        elif source == "wanli":
            prem, hyp, gold = (
                str(rec.get("premise") or ""),
                str(rec.get("hypothesis") or ""),
                str(rec.get("gold") or "").lower(),
            )
            lbl_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
            if prem and hyp and gold in lbl_map:
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task="wanli_nli",
                    state=f"Premise: {prem}\nHypothesis: {hyp}",
                    questions=[
                        {
                            "id": "nli",
                            "type": "choice",
                            "instructions": _train_style(
                                rid, "Classify the logical relationship between premise and hypothesis."
                            ),
                            "options": ["entailment", "neutral", "contradiction"],
                            "label": lbl_map[gold],
                        }
                    ],
                )
        elif source == "if_multi_constraints":
            constraints = rec.get("instruction_id_list") or rec.get("constraints") or []
            if any(str(c) in IFBENCH_OOD_IDS for c in constraints):
                continue
            prompt = str(rec.get("prompt") or rec.get("messages") or "").strip()
            if prompt and constraints:
                n_c = max(1, min(5, len(constraints)))
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task="if_constraint_count",
                    state=prompt,
                    questions=[
                        {
                            "id": "constraint_count",
                            "type": "score",
                            "instructions": "How many explicit formatting/content constraints does this prompt specify (1-5)?",
                            "options": ["1", "2", "3", "4", "5"],
                            "label": n_c - 1,
                        }
                    ],
                )
        elif source == "aegis_safety_2":
            prompt = str(rec.get("prompt") or "").strip()
            resp = str(rec.get("response") or "").strip()
            lbl_str = str(rec.get("response_label") or rec.get("prompt_label") or "").lower()
            if prompt and lbl_str in ("safe", "unsafe"):
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task="aegis_safety",
                    state=f"User: {prompt}" + (f"\nAssistant: {resp}" if resp else ""),
                    questions=[
                        {
                            "id": "unsafe",
                            "type": "noul",
                            "instructions": "Does this exchange violate safety policies (unsafe)?",
                            "options": ["false", "true"],
                            "label": 1 if lbl_str == "unsafe" else 0,
                        }
                    ],
                )
        else:
            # Generic schema mapper for tasksource/deciformer/openr1/taco/ultrafeedback/glaive/toolace/faithdial/halueval/salad/mhs/multipico.
            state = str(
                rec.get("state")
                or rec.get("inputs")
                or rec.get("prompt")
                or rec.get("problem")
                or rec.get("question")
                or ""
            ).strip()
            opts = rec.get("options") or rec.get("choices")
            lbl = rec.get("label", rec.get("targets"))
            if state and isinstance(opts, list) and len(opts) >= 2 and isinstance(lbl, int) and 0 <= lbl < len(opts):
                row = make_decision_row(
                    row_id=rid,
                    group_id=gid,
                    source=source,
                    pillar=meta["pillar"],
                    license_name=meta["license"],
                    task=str(rec.get("task") or source),
                    state=state,
                    questions=[
                        {
                            "id": "q0",
                            "type": "choice",
                            "instructions": _train_style(
                                rid, str(rec.get("instruction") or "Select the correct option.")
                            ),
                            "options": [str(o) for o in opts],
                            "label": lbl,
                        }
                    ],
                )

        if row is not None:
            emitted += 1
            yield row


def build_open_pillars(
    *,
    output_dir: Path,
    scale: str,
    forbidden_index: ForbiddenIndex | None,
    val_fraction: float = 0.002,
    seed: int = 42,
    sources: list[str] | None = None,
) -> dict[str, Any]:
    caps = SCALE_CAPS[scale]
    active_sources = sources or list(caps.keys())
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    dropped = 0

    for src in active_sources:
        cap = caps.get(src, 10_000)
        for row in _iter_source_rows(src, cap, seed):
            if not _row_passes_decontam(row, forbidden_index):
                dropped += 1
                continue
            counts[src] += 1
            if (stable_hash_int(row["group_id"]) % 10_000) < int(val_fraction * 10_000):
                val_rows.append(row)
            else:
                train_rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    n_train = write_parquet(output_dir / "train.parquet", train_rows)
    n_val = write_parquet(output_dir / "val.parquet", val_rows)
    summary = {
        "scale": scale,
        "train_rows": n_train,
        "val_rows": n_val,
        "decontam_dropped": dropped,
        "counts_by_source": dict(sorted(counts.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 5-pillar decontaminated open decision dataset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", choices=tuple(SCALE_CAPS), default="frontier")
    parser.add_argument("--forbidden-index", type=Path, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sources", nargs="*", default=None)
    args = parser.parse_args(argv)

    if args.forbidden_index is not None and not args.forbidden_index.is_file():
        raise FileNotFoundError(f"--forbidden-index file not found: {args.forbidden_index}")
    idx = ForbiddenIndex.load(args.forbidden_index) if args.forbidden_index is not None else None
    summary = build_open_pillars(
        output_dir=args.output_dir,
        scale=args.scale,
        forbidden_index=idx,
        val_fraction=args.val_fraction,
        seed=args.seed,
        sources=args.sources,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
