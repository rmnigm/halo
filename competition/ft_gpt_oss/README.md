# `ft-gpt-oss`: GPT-OSS-20B Single-Pass Bidirectional Decision Model

Reproducible end-to-end recipe for [`pinkmeme/gpt-oss-20b-decision`](https://huggingface.co/pinkmeme/gpt-oss-20b-decision) (`G1_x_S2_50_50`, native `T=1.0`) and [`pinkmeme/gpt-oss-20b-decision-data`](https://huggingface.co/datasets/pinkmeme/gpt-oss-20b-decision-data).

## 1. Evaluate the published model (tokenless, ~8 min on 1× B300)

```bash
python competition/ft_gpt_oss/eval_generalist.py \
  --checkpoints base=unsloth/gpt-oss-20b-BF16 trained=pinkmeme/gpt-oss-20b-decision \
  --max-length 4096 --seeds 42,43,44 --attn-implementation auto \
  --output-dir /tmp/ft-gpt-oss-eval
```

## 2. Train from the published HuggingFace dataset (2× B300)

All 5 configs under `configs/` read directly from `pinkmeme/gpt-oss-20b-decision-data` (`stage1_train_final` and `stage2_polish_train`) and default to `report_to: none`.

```bash
# Step A: Stage-1 Full-FT (2.51M rows, 1 epoch / 27,630 steps)
torchrun --nproc_per_node=2 scripts/training/decision.py \
  competition/ft_gpt_oss/configs/stage1_fullft_2xb300.yaml

# Step B: 4-checkpoint Stage-1 Tail SWA
python scripts/after_training/merge_models.py --method linear --dtype bfloat16 \
  --models checkpoints/ft-gpt-oss/stage1/checkpoint-22000:0.25 \
           checkpoints/ft-gpt-oss/stage1/checkpoint-24000:0.25 \
           checkpoints/ft-gpt-oss/stage1/checkpoint-26000:0.25 \
           checkpoints/ft-gpt-oss/stage1/checkpoint-27630:0.25 \
  --output_dir checkpoints/ft-gpt-oss/stage1_swa

# Step C: Stage-2 3-branch polish (164,894 rows, 800 steps each) + 3-branch soup
for cfg in stage2_B1_generalist stage2_B2_brier stage2_B3_score_n4; do
  torchrun --nproc_per_node=2 scripts/training/decision.py \
    "competition/ft_gpt_oss/configs/${cfg}.yaml"
done
python scripts/after_training/merge_models.py --method linear --dtype bfloat16 \
  --models checkpoints/ft-gpt-oss/stage2_B1/checkpoint-800:0.333333 \
           checkpoints/ft-gpt-oss/stage2_B2/checkpoint-800:0.333333 \
           checkpoints/ft-gpt-oss/stage2_B3/checkpoint-800:0.333334 \
  --output_dir checkpoints/ft-gpt-oss/stage2_soup

# Step D: Direct 1-epoch generalist branch G1 on Stage-2 mix + final 50/50 soup
torchrun --nproc_per_node=2 scripts/training/decision.py \
  competition/ft_gpt_oss/configs/stage2_G1_direct_165k.yaml
python scripts/after_training/merge_models.py --method linear --dtype bfloat16 \
  --models checkpoints/ft-gpt-oss/G1_direct_165k/checkpoint-1334:0.50 \
           checkpoints/ft-gpt-oss/stage2_soup:0.50 \
  --output_dir checkpoints/ft-gpt-oss/G1_x_S2_50_50
```

## 3. Rebuild the dataset from scratch (Open Pillars + Nebius Token Factory + OpenRouter)

Zero decision-model distillation (`assert_general_purpose_model` enforced across all local teachers and API calls). Set `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in the environment, and choose a scratch directory `DATA_ROOT`.

```bash
export DATA_ROOT=/tmp/ft-gpt-oss-data

# 1. Build held-out decontamination index (OpenDecisions + JevBench + 20-task Decision Index blocklist + 58 IFBench OOD IDs)
python -m competition.ft_gpt_oss.data.decontaminate build --output "$DATA_ROOT/forbidden_index.pkl"

# 2. Build the 5-pillar public ungated commercial-clean base (~2.34M rows)
python -m competition.ft_gpt_oss.data.open_pillars \
  --output-dir "$DATA_ROOT/frontier_2m" --forbidden-index "$DATA_ROOT/forbidden_index.pkl" --scale frontier

# 3. Local GPU teacher prefill soft labeling (Gemma-4-31B-it T=8.0 + Qwen3.8-27B T=1.5) & Stage-0 GPT-OSS IDK probe
python -m competition.ft_gpt_oss.data.local_teachers --mode probe_idk \
  --input "$DATA_ROOT/frontier_2m/train.parquet" --output "$DATA_ROOT/stage0_student_idk.jsonl"
python -m competition.ft_gpt_oss.data.local_teachers --mode teacher \
  --model google/gemma-4-31B-it --temperature 8.0 \
  --input "$DATA_ROOT/frontier_2m/train.parquet" --output "$DATA_ROOT/teacher_gemma31b.jsonl" --limit 50000
python -m competition.ft_gpt_oss.data.local_teachers --mode teacher \
  --model Qwen/Qwen3.8-27B --temperature 1.5 \
  --input "$DATA_ROOT/frontier_2m/train.parquet" --output "$DATA_ROOT/teacher_qwen27b.jsonl" --limit 50000
python -m competition.ft_gpt_oss.data.local_teachers --mode pool \
  --inputs "$DATA_ROOT/teacher_gemma31b.jsonl" "$DATA_ROOT/teacher_qwen27b.jsonl" \
  --output "$DATA_ROOT/pooled_soft.jsonl" --disagreements-out "$DATA_ROOT/or1_candidates.jsonl"

# 4. Nebius Token Factory (N1, N2, N3, score_boost, N4) & OpenRouter (OR1, OR2, OR3)
for stage in N1 N2 N3 score_boost OR1 OR2; do
  python -m competition.ft_gpt_oss.data.synthetic_api \
    --stage "$stage" --data-root "$DATA_ROOT" --forbidden-index "$DATA_ROOT/forbidden_index.pkl"
done

# 5. Assemble Stage-1 (2,514,204 rows) and Stage-2 (164,894 rows) Parquet files with 0-leakage verification
python -m competition.ft_gpt_oss.data.assemble stage1 --data-root "$DATA_ROOT" --output "$DATA_ROOT/stage1_train_final.parquet"
python -m competition.ft_gpt_oss.data.assemble stage2 --data-root "$DATA_ROOT" --output "$DATA_ROOT/stage2_polish_train.parquet"
```
