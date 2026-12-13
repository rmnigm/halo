# `ft-gemma`: Pure Full-FT Gemma-4-26B-A4B Single-Pass Decision Model

Reproducible end-to-end data curation, single-pass `google/gemma-4-31B-it` teacher distillation, Pure Full-FT SFT training (zero soups, zero merging, zero WiSE-FT, zero LoRA), and evaluation recipe for [`pinkmeme/gemma-4-26b-a4b-decision`](https://huggingface.co/pinkmeme/gemma-4-26b-a4b-decision) and [`pinkmeme/gemma-4-26b-a4b-decision-data`](https://huggingface.co/datasets/pinkmeme/gemma-4-26b-a4b-decision-data).

## 1. Build Decontaminated Stage 5A & Stage 5B Datasets

Assembles High-K (`K=32..180` + OOS), 4-way Tool counterfactuals (`CALL / CLARIFY / ABSTAIN / DIRECT`), STEM/Logic/NLI/Groundedness candidates, decontaminates against OpenDecisions, JevBench, and Decision Index 0.4.1 (`overlap_count == 0`), distills soft labels from `google/gemma-4-31B-it` (`T=1.25`, 255-option-code lock, `logits_to_keep=1` exact parity, zero decision-model distillation), merges sanitized `v2.1` replay pools, and audits `zero_cot_leakage == true` + `gold_argmax_consistency_pct == 100.0`:

```bash
python -m competition.ft_gemma.data.build_dataset \
  --variant v1 \
  --output-dir /tmp/ft-gemma-data \
  --base-data-repo pinkmeme/gemma-4-26b-a4b-decision-data \
  --teacher google/gemma-4-31B-it \
  --student-tokenizer google/gemma-4-26B-A4B-it \
  --temperature 1.25
```

Pass `--variant v2` to build the 520k + 40k Stage 5-v2 datasets.

## 2. Train with Pure Full-FT SFT (2× B300, EP=2)

Runs Stage 5A (`google/gemma-4-26B-A4B-it`, `noncausal_full_attention`, `linear_readout`, `hybrid_ce`) followed directly by Stage 5B Elite Polish from the published HuggingFace dataset (or pass `--data-dir /tmp/ft-gemma-data` to train on local Parquets):

```bash
bash competition/ft_gemma/train.sh --variant v1 --nproc 2
```

Use `--variant v2` for the Stage 5A-v2 (520k) → Stage 5B-v2 (40k) recipe.

## 3. Evaluate on OpenDecisions, JevBench, and Offline `K=150` Smoke Probe

```bash
python competition/ft_gemma/eval_decision.py \
  --checkpoints base=google/gemma-4-26B-A4B-it trained=pinkmeme/gemma-4-26b-a4b-decision \
  --suites opendecisions,jevbench \
  --seeds 42,43,44 \
  --max-length 4096 \
  --attn-implementation sdpa \
  --smoke-test \
  --output-dir /tmp/ft-gemma-eval
```

## 4. Evaluate on the Official 37-Benchmark Decision Index 0.4.1 Suite

Install [`apolinario/decision-index`](https://github.com/apolinario/decision-index) and run `HaloDecisionEngine` directly in-process:

```bash
pip install "decision-index @ git+https://github.com/apolinario/decision-index"

python -m decision_index run \
  --edition 0.3 \
  --engine competition.ft_gemma.decision_index_engine:HaloDecisionEngine \
  --option model=pinkmeme/gemma-4-26b-a4b-decision \
  --option device=cuda:0 \
  --option max_length=4096 \
  --out /tmp/ft-gemma-decision-index
```
