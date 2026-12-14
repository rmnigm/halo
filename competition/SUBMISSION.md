# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: nebius, openrouter
- Team lead: @rmnigm
- Branch of the public fork that holds the final code: ft-gemma
- Checkpoint: https://huggingface.co/pinkmeme/gemma-4-26b-a4b-decision
- Dataset: https://huggingface.co/datasets/pinkmeme/gemma-4-26b-a4b-decision-data

## What changed and why

I extended Halo with generic Decision Model SFT support and full fine-tuned `google/gemma-4-26B-A4B-it` (26B total / ~4B active MoE) via 100% unmerged Pure Full-FT (`alpha = 0.0`, no model soups, WiSE-FT, or LoRA merges):

1. **Generic Halo Decision Model stack (`halo/configs/decision.py`, `halo/data/decision_protocol.py`, `halo/data/collators/decision.py`, `halo/models/decision/readout.py`, `halo/model_loading/decision.py`, `halo/models/attention/bidirectional.py`, `halo/trainers/decision/*`, `scripts/training/decision.py`):** Replaces the 262k-vocab `lm_head` with a 255-way tied-embedding `DecisionReadoutHead`, adds fp32 `hybrid_ce` + Brier + ordinal EMD² loss, and lifts causality selectively on the `5/30` global wide-head (`d=512`) layers (`noncausal_full_attention`) while keeping the `25/30` local sliding-window layers causal.
2. **Gemma-4 SM103 throughput kernels (`halo/kernels/wide_head_tiled.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/gemma4_{attn,norms}.py`, `halo/data/rank_balanced_sampler.py`, `halo/models/families/gemma4.py`):** Lifts 2× B300 throughput from stock Halo `15,641` to `82,802.6` eff tok/s (Frozen-Experts DP2) and `55,715.1–60,527.2` eff tok/s (Full-FT EP2).
3. **Zero-overlap Pure Full-FT SFT (`competition/ft_gemma/`):** Uses `google/gemma-4-31B-it` 255-option-code-locked soft distillation (`T=1.25`, `0%` CoT leakage, `0` eval overlap) plus sanitized Nebius/OpenRouter replay anchors across Stage 5A (`307,756` rows, `lr=3.5e-6`, `seed=501`) and Stage 5B (`49,966` rows, `lr=1.2e-6`, `seed=502`, `weight_decay=0.05`, native `T=1.0`).

## Result

Paired same-job 3-seed base (`google/gemma-4-26B-A4B-it`) vs. trained (`pinkmeme/gemma-4-26b-a4b-decision`, Stage 5B-v1) evaluation ran via tokenless `eval_decision.py` on **1× NVIDIA RTX PRO 6000 Blackwell 96 GB** (`competition/artifacts/ft-gemma/base_vs_trained_eval_rtx6000.json`, matching 2× B300 trained metrics within `0.05 pp`), alongside official `apolinario/decision-index` Edition 0.3 (`complete=True`) on 1× RTX PRO 6000 and local DI-15 OOD / R6 throughput on 2× B300:

- **OpenDecisions (2,352 slots, paired 3-seed):** NLL `1.4420 → 0.4950` (`-65.7%`), ECE-15 `0.1541 → 0.0552` (`-64.2%`), Brier `0.3225 → 0.2569`, Flip `5.35% → 3.78%`, Acc `82.70% → 83.04%` (`choice 86.02% → 84.49%`, `noul 88.05% → 88.74%`, `score 70.69% → 74.43%`), CC-Acc `75.16% → 75.82%`, Cov@5%Err `67.29% → 59.93%`, p50 `29.02 → 29.24 ms/slot`.
- **JevBench (1,938 slots, paired 3-seed):** NLL `0.9378 → 0.2775` (`-70.4%`), ECE-15 `0.0847 → 0.0429` (`-49.3%`), Brier `0.1732 → 0.1387`, Flip `4.01% → 1.73%`, Acc `91.00% → 90.61%` (`choice 91.97% → 92.09%`, `noul 99.02% → 98.90%`, `score 50.00% → 47.06%`), CC-Acc `87.65% → 87.07%`, Cov@5%Err `92.64% → 91.28%`, State-shuffle `98.73%` (2× B300), p50 `26.07 → 26.16 ms/slot`.
- **Official Decision Index 0.3 (`complete=True`, 43 benchmarks / `140,178` rows):** Public Decision Index `54.36` (`balanced_skill`), Balanced Raw `65.50`, Breadth Skill `53.48` (Tools `70.80%`, Retrieval `59.07%`, Language `56.85%`, Knowledge `42.34%`, Arts `39.54%`; p50 `86.96 ms/request`, `99.47%` parity, `35,367.4 tok/s`). Beats Stage 5B-v2 (`54.05`) `20–14` (`3` ties) H2H.
- **Local DI-15 OOD & R6 throughput (2× B300):** DI-15 `70.32%` (Strict-12 `65.04%`, NLL `0.5950`, ECE-15 `0.0618`, RAGTruth `49.97%`, When2Call `63.11%`, CLINC150 `85.84%`, BANKING77 `76.54%`, p50 `6.79 ms/slot`, router `1.452%` drift, `4/4` smoke PASS incl. `K=150`); R6 DP2 `82,802.6` and EP2 `55,715.1–60,527.2` eff tok/s vs stock `15,641`.

## How to reproduce

```bash
python competition/ft_gemma/eval_decision.py --checkpoints base=google/gemma-4-26B-A4B-it trained=pinkmeme/gemma-4-26b-a4b-decision --seeds 42,43,44 --output-dir /tmp/ft-gemma-eval
```

Needs 1× NVIDIA RTX PRO 6000 Blackwell (52.32 GiB peak VRAM; or any Hopper/Blackwell GPU >= 64 GB); full paired 3-seed evaluation takes ~15 minutes tokenless and writes outputs to `/tmp/ft-gemma-eval`. Training uses 2× B300 via `bash competition/ft_gemma/train.sh`.

## What it builds on

`google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it` (local soft distillation and natural CLARIFY rewrites), White Circle Halo (`db5cca3f`), and permissive open datasets recorded in `pinkmeme/gemma-4-26b-a4b-decision-data`.

## Limits

Single-pass ~4B-active MoE inference trades multi-step reasoning depth on hard zero-shot benchmarks (`HLE 7.78%` raw / `0.00%` skill, `ChessBench 12.93%`, `GPQA Diamond 27.21%`, `CLadder 40.48%`) and sparse symbolic/multi-slot domains (`POP909-CL 13.38%`, `ACOS 24.66%`, `Home appliance simulator 52.27%`). Paired JevBench raw accuracy (`90.61%` vs `91.00%`) and OpenDecisions Cov@5%Err (`59.93%` vs `67.29%`) trail the overconfident zero-shot base despite large NLL, ECE, and flip-rate gains. Native ECE on Stage 5B-v1 (`0.0552` OD / `0.0618` DI-15) is higher than Stage 5B-v2 (`0.0409` / `0.0376`). Private Decision Index 0.4.1 splits are not runnable locally.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rmnigm, 2026-12-02
