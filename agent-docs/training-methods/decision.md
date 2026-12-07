# Decision Model SFT

Decision Model SFT (`scripts/training/decision.py`, `DecisionTrainer`) trains a causal or bidirectional language model to score structured `choice`, binary `noul`, and ordinal `score` questions over a shared state in one forward pass, computing option-restricted losses in fp32 without materializing full `[B, T, V]` vocabulary logits.

## Readout modes

- `lm_head`: projects slot hidden states through the backbone's output embedding restricted to the active single-token option IDs (`HeadProjector.project_rows`).
- `linear_readout`: attaches a `DecisionReadoutHead` (`nn.Linear(hidden_size, num_options)`) wrapped in `DecisionModel`, persisted alongside the backbone as `readout.safetensors` and `decision_config.json`. Fresh heads can warm-start from pretrained `lm_head` (or tied input embedding) rows via `init_readout_from_lm_head: true`.
- `auto`: selects `linear_readout` when `readout.safetensors` or `decision_config.json` declares it, otherwise `lm_head`.

## Bidirectional attention hooks

`apply_bidirectional_attention` (`halo/models/attention/bidirectional.py`) lifts causality on decoder attention modules for both LoRA and full fine-tuning without mutating `config.use_bidirectional_attention`:

- `attention_mode: bidirectional`: all decoder attention layers attend bidirectionally.
- `attention_mode: noncausal_full_attention`: global full-attention layers attend bidirectionally while sliding-window and recurrent layers stay causal.

Hooks install on the unwrapped decoder backbone (and composite input-embedding owner when present) so they survive PEFT wrapping and FSDP2 sharding, and FA4 warmup (`warm_fa4_kernels`) compiles non-causal kernel variants ahead of step 1.

## Loading and model merging

- `load_decision_model` (`halo/model_loading/decision.py`) loads local or HuggingFace Hub decision checkpoints (including PEFT adapters) through Halo's attention selection, sinks policy, finalization, bidirectional hook, and `DecisionReadoutHead` attachment.
- `scripts/after_training/merge_models.py` (`halo/checkpoint/tools/model_merge.py`) validates `decision_config.json` compatibility across contributors, merges `readout.safetensors` in its native stored dtype, and resets stale calibration temperatures to `1.0`.
- `scripts/after_training/merge_peft_adapters.py --streaming` folds `FEATURE_EXTRACTION` LoRA adapters trained under `linear_readout` back into the base checkpoint.

## Configuration and recipes

All config fields and defaults are tabled in [Configuration Reference → DecisionConfig](../reference/configuration-reference.md#decisionconfig). Examples:

- `examples/decision/qwen3_5/decision-qwen3.5-9b-lora.yaml` (single-GPU LoRA + bidirectional attention)
- `examples/decision/gptoss/decision-gptoss-20b-ep.yaml` (multi-GPU EP full fine-tuning + `linear_readout` + `noncausal_full_attention`)
