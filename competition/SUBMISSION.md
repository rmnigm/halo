# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: nebius, openrouter
- Team lead: @rmnigm
- Branch of the public fork that holds the final code: ft-gpt-oss
- Checkpoint: https://huggingface.co/pinkmeme/gpt-oss-20b-decision
- Dataset: https://huggingface.co/datasets/pinkmeme/gpt-oss-20b-decision-data

## What changed and why

We added native **Decision Model SFT, inference, and model-merging support** to Halo and full fine-tuned **`openai/gpt-oss-20b`** (`unsloth/gpt-oss-20b-BF16`, 20.7B total / 3.6B active MoE) into a single-pass bidirectional decision model (`G1_x_S2_50_50`) with **zero decision-model distillation**:

1. **Generic Halo Decision Model stack (`halo/configs/decision.py`, `halo/data/decision_protocol.py`, `halo/data/collators/decision.py`, `halo/models/decision/readout.py`, `halo/model_loading/decision.py`, `halo/trainers/decision/*`, `halo/checkpoint/tools/model_merge.py`, `scripts/training/decision.py`):** Adds 255-way `lm_head`-initialized `DecisionReadoutHead`, fp32 `hybrid_ce` + Brier + ordinal EMD² loss, `load_decision_model`, `model_merge.py` readout-head averaging, and generic recipes (`examples/decision/`).
2. **Generic bidirectional attention hooks (`halo/models/attention/bidirectional.py`, `layout.py`, `backend_setup.py`):** Lifts causality cleanly for both LoRA and full fine-tuning (`bidirectional` or selective `noncausal_full_attention`, preserving causality on the 12/24 GPT-OSS sliding-window layers while lifting the 12/24 global full-attention layers on native Blackwell `flash_attention_4` with live FP32 trainable sinks).
3. **Decontaminated 5-pillar dataset & 50/50 cross-stage weight soup (`competition/ft_gpt_oss/`):** Combines Stage-1 Full-FT (`2,514,204` rows, 4-ckpt tail SWA) + 3-branch Stage-2 polish soup (`164,894` rows) with `G1_direct_165k` (direct 1-epoch Full-FT on the Stage-2 polish mix) in an equal 50/50 linear soup (`G1_x_S2_50_50`, native `T=1.0`).

## Result

Measured on **2× NVIDIA B300 SXM6** (`unsloth/gpt-oss-20b-BF16` base causal vs `pinkmeme/gpt-oss-20b-decision` `G1_x_S2_50_50`, `max_length=4096`, `flash_attention_4`, **3 seeds `[42, 43, 44]`**, native `T=1.0`):

- **OpenDecisions (2,352 slots):** Accuracy `65.26%` → **`75.64%`** (`choice` `68.34% → 76.49%`, `noul` `70.31% → 81.74%`, `score` `54.08% → 67.86%`), CC-Acc `49.25%` → **`64.88%`**, NLL `1.0226` → **`0.6064`**, ECE-15 `0.1505` → **`0.0365`**, Cov@5%Err `23.85%` → **`43.49%`**, p50 latency `8.32` → **`7.76 ms/slot`**.
- **JevBench (1,938 slots):** Accuracy `86.27%` → **`89.27%`** (`choice` `88.14% → 89.23%`, `noul` `94.62% → 98.18%`, `score` `41.60% → 46.22%`), CC-Acc `79.60%` → **`84.99%`**, NLL `0.4006` → **`0.2799`**, ECE-15 `0.0645` → **`0.0289`**, Flip rate `5.66%` → **`2.68%`**, State-shuffle `97.14%` → **`98.43%`**, p50 latency `7.16` → **`6.89 ms/slot`**.
- **Decision Index 0.4.1 OOD (15 public panel tasks, 9,426 slots, zero overlap):** Matched 15-task skill **`57.42%`** (12 strict **`52.42%`**), ECE-15 **`0.0352`**, p50 latency **`3.65 ms/slot`**.

## How to reproduce

```bash
python competition/ft_gpt_oss/eval_generalist.py --checkpoints base=unsloth/gpt-oss-20b-BF16 trained=pinkmeme/gpt-oss-20b-decision --max-length 4096 --seeds 42,43,44 --attn-implementation auto --output-dir /tmp/ft-gpt-oss-eval
```

Needs 2× NVIDIA B300 (or 1–2 Hopper/Blackwell GPUs with >= 48 GiB VRAM for inference); full 3-seed base vs trained evaluation takes ~8 minutes on B300 (tokenless, writes outputs to `/tmp/ft-gpt-oss-eval`).

## What it builds on

`openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`, Apache-2.0), the White Circle Halo framework (`db5cca3f`), and permissive open datasets recorded in `pinkmeme/gpt-oss-20b-decision-data`.

## Limits

At 3.6B active parameters, single-pass inference trades multi-step reasoning depth on hard knowledge tasks relative to dense 27B–31B models or frontier CoT APIs; ordinal `score` remains the hardest slot type (`67.86%` OpenDecisions, `46.22%` JevBench), and gated/private Decision Index 0.4.1 tasks are outside local public OOD evaluation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rmnigm, 2026-12-02
