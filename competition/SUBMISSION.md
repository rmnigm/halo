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

We extended Halo with native **Decision Model SFT, Gemma-4 SM103 Blackwell varlen kernels, and rank-balanced packing**, and full fine-tuned **`google/gemma-4-26B-A4B-it`** (26B total / ~4B active MoE) via **100% unmerged Pure Full-FT SFT** (`α = 0.0`; zero model soups, zero WiSE-FT base interpolation, zero LoRA adapter merges):

1. **Generic Halo Decision Model stack (`halo/configs/decision.py`, `halo/data/decision_protocol.py`, `halo/data/collators/decision.py`, `halo/models/decision/readout.py`, `halo/model_loading/decision.py`, `halo/models/attention/bidirectional.py`, `halo/trainers/decision/*`, `scripts/training/decision.py`):** Replaces the 262k-vocab `lm_head` with a 255-way tied-embedding-initialized `DecisionReadoutHead`, adds fp32 `hybrid_ce` + Brier + ordinal EMD² loss, and lifts causality selectively on the `5/30` global wide-head (`d=512`) layers (`noncausal_full_attention`) while preserving causal sliding-window attention on the `25/30` local layers.
2. **Gemma-4 SM103 R1–R6 throughput & parity kernels (`halo/kernels/wide_head_tiled.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/gemma4_{attn,norms}.py`, `halo/data/rank_balanced_sampler.py`, `halo/models/families/gemma4.py`):** Delivers `7.48×` faster global `d=512` varlen attention, `1.58×` faster FA2 strided varlen SWA, `28.2×` NCCL comm reduction via `RankBalancedSampler`, and zero-sync `PackedDocumentMask` / `valid_logit_indices` scatter — lifting 2× B300 throughput from stock Halo `15,641` to **`82,802.6` eff tok/s** (Frozen-Experts DP2) and **`55,715.1–60,527.2` eff tok/s** (`97.78%`-trainable Full-FT EP2).
3. **Zero-contamination, 255-option-code-locked Pure Full-FT SFT (`competition/ft_gemma/`):** Uses `google/gemma-4-31B-it` soft distillation (`T=1.25`, `0%` CoT leakage, `100%` gold-argmax consistency, `0` eval overlap) across High-K, balanced Tool counterfactuals with natural CLARIFY rewrites, hard reasoning, and sanitized replay anchors with `weight_decay=0.05` and gentle cosine decay (Stage 5A `307,756` rows `lr=3.5e-6` → Stage 5B `49,966` rows `lr=1.2e-6`, native `T=1.0`).

## Result

Measured for `google/gemma-4-26B-A4B-it` → `pinkmeme/gemma-4-26b-a4b-decision` (**Stage 5B-v1**, 100% unmerged Pure Full-FT SFT `α = 0.0`, `noncausal_full_attention` `5/30`, native `T=1.0`) in the **same 3-seed job (`[42, 43, 44]`)** on **1× NVIDIA RTX PRO 6000 Blackwell 96 GB** (paired `eval_decision.py` base vs. trained, archived in `competition/artifacts/ft-gemma/base_vs_trained_eval_rtx6000.json`, reproducing `2× B300` trained metrics within `0.05 pp`, plus full official `apolinario/decision-index` Edition 0.3 `complete=True`), alongside **2× NVIDIA B300 SXM6** (local DI-15 OOD, JevBench state-shuffle, and R6 training throughput):

- **Official `apolinario/decision-index` Edition 0.3 (`complete=True`, 43 benchmarks / `140,178` rows, `0` errors):** Public Decision Index **`54.36`** (`balanced_skill`), Balanced Raw **`65.50`**, Breadth Skill **`53.48`** — **Tools `70.80%`**, **Retrieval `59.07%`**, **Language `56.85%`**, **Knowledge `42.34%`**, **Arts `39.54%`**; batch-1 p50 latency **`86.96 ms/request`** (`sample-100`, `99.47%` argmax parity), packed throughput **`35,367.4 tok/s`** (`174.8M` tokens). Beats Stage 5B-v2 (`54.05` balanced_skill / `65.37` raw / `53.09` breadth) on every official aggregate and **`20–14`** (`3` ties) H2H across the 37 in-index benchmarks (`competition/artifacts/ft-gemma/decision_index_041_official_summary.json`).
- **OpenDecisions (2,352 slots, paired 3-seed base → trained):** NLL **`1.4420 → 0.4950`** (**`-65.7%`**), ECE-15 **`0.1541 → 0.0552`** (**`-64.2%`**), Brier **`0.3225 → 0.2569`**, Flip rate **`5.35% → 3.78%`**, Accuracy **`82.70% → 83.04%`** (`choice 86.02% → 84.49%`, `noul 88.05% → 88.74%`, `score 70.69% → 74.43%`), CC-Acc **`75.16% → 75.82%`**, Cov@5%Err **`67.29% → 59.93%`**, p50 latency **`29.02 → 29.24 ms/slot`** (1× RTX PRO 6000; 2× B300 trained `82.99%` / `0.4934` NLL).
- **JevBench (1,938 slots, paired 3-seed base → trained):** NLL **`0.9378 → 0.2775`** (**`-70.4%`**), ECE-15 **`0.0847 → 0.0429`** (**`-49.3%`**), Brier **`0.1732 → 0.1387`**, Flip rate **`4.01% → 1.73%`** (**`-56.8%`**), Accuracy **`91.00% → 90.61%`** (`choice 91.97% → 92.09%`, `noul 99.02% → 98.90%`, `score 50.00% → 47.06%`), CC-Acc **`87.65% → 87.07%`**, Cov@5%Err **`92.64% → 91.28%`**, State-shuffle **`98.73%`** (2× B300), p50 latency **`26.07 → 26.16 ms/slot`** (1× RTX PRO 6000; 2× B300 trained `90.61%` / `0.2782` NLL).
- **Local Decision Index 0.4.1 OOD (15 public panel tasks, 8,826 evaluated slots, zero overlap):** Matched 15-task skill **`70.32%`** (Strict-12 **`65.04%`**, eval-15 micro NLL **`0.5950`**, ECE-15 **`0.0618`**), RAGTruth **`49.97%`**, When2Call **`63.11%`**, CLINC150 **`85.84%`**, BANKING77 **`76.54%`**, p50 latency **`6.79 ms/slot`**, MoE router **`HEALTHY`** (`1.452%` drift), offline tokenless smoke **`4/4` PASS** incl. `K=150` (`50.36 GiB` VRAM).
- **Training throughput (2× B300 vs stock Halo `15,641` tok/s):** R6 Frozen-Experts DP2 **`82,802.6` eff tok/s**, R6 Full-FT EP2 **`55,715.1` eff tok/s** (`bs=16`) / **`60,527.2` eff tok/s** (`bs=24`).

## How to reproduce

```bash
python competition/ft_gemma/eval_decision.py --checkpoints base=google/gemma-4-26B-A4B-it trained=pinkmeme/gemma-4-26b-a4b-decision --seeds 42,43,44 --output-dir /tmp/ft-gemma-eval
```

Needs 1× NVIDIA B300 (or Hopper/Blackwell GPU for inference; training uses 2× B300 via `bash competition/ft_gemma/train.sh`); full 3-seed evaluation takes ~10 minutes on B300 (tokenless, writes outputs to `/tmp/ft-gemma-eval`).

## What it builds on

`google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it` (local soft distillation & natural CLARIFY rewrites), the White Circle Halo framework (`db5cca3f`), and permissive open datasets recorded in `pinkmeme/gemma-4-26b-a4b-decision-data`.

## Limits

Single-pass ~4B-active MoE inference trades multi-step reasoning depth on hard zero-shot benchmarks (`HLE 7.78%` raw / `0.00%` skill, `ChessBench 12.93%` skill, `GPQA Diamond 27.21%` skill, `CLadder 40.48%` skill) and underrepresented symbolic/multi-slot domains (`POP909-CL 13.38%`, `ACOS 24.66%`, `Home appliance simulator 52.27%`) relative to dense CoT models or public-suite-tuned fine-tunes; in paired same-job 3-seed eval, raw JevBench accuracy slightly trails the overconfident zero-shot base (`90.61%` vs `91.00%`, driven by JevBench ordinal `score` `47.06%` vs `50.00%`) and OpenDecisions Cov@5%Err is lower (`59.93%` vs `67.29%`) despite massive calibration and permutation-stability gains (`OD NLL -65.7%`, `ECE -64.2%`, `JB NLL -70.4%`, `Flip -56.8%`); native ECE on Stage 5B-v1 (`0.0552` OD / `0.0618` DI eval-15) is looser than Stage 5B-v2 (`0.0409` / `0.0376`); official private 0.4.1 splits (`same_skills` / `new_domains`) are held privately by the Decision Index maintainers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rmnigm, 2026-12-02
