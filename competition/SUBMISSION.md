# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @rmnigm
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

This submission accelerates single-GPU LoRA SFT on `meta-models/Muse-Glimmer-30B` across `halo/kernels/`, `halo/models/`, `halo/callbacks/`, `halo/optimizers/`, and `halo/trainers/parallelism/grad_clipping.py`:

- **Packed FP8 frozen LoRA bases + Blackwell NVFP4 backward (`frozen_lora_linear.py`, `frozen_nvfp4_linear.py`, `packed_lora.py`):** Quantizes frozen packed QKVG, gate/up, O, down, and LM-head bases to row-wise FP8 E4M3 on SM90+, with SM100+ 2-level NVFP4 backward `dX` caching (plus single-pass streaming FP8→NVFP4 fallback) and L2-friendly backward ordering.
- **Fused Muse Glimmer decoder, GLU-NVFP4, and LoRA dropout kernels (`muse_glimmer.py`, `muse_glimmer_glu_nvfp4.py`, `lora_dropout_linear.py`, `families/muse_glimmer.py`):** Fuses centered RMSNorm, sandwich residual norms, in-place BSHD QKVG split/norm/RoPE, sigmoid output gating, forward producer→FP8 activation epilogues, FP8-saved packed `gate_up`, 2D-tiled SiLU-GLU backward with `SWIZZLE_32_4_4` NVFP4 gradient quantization, and SM120 tile-tuned Philox-8x LoRA dropout linears that reconstruct activations from FP8-saved producer state.
- **Fused sparse softcapped head CE (`muse_glimmer_head.py`, `families/muse_glimmer_head.py`):** Runs chunked frozen FP8/NVFP4 linear cross-entropy with direct shifted-gather compaction of `-100` masked tokens and low-VRAM chunked FP32 backward scaling.
- **Memory headroom, attention routing, and optimizer/clipping (`selective_checkpointing.py`, `media_offload.py`, `selection.py`, `adamw_bf16.py`, `grad_clipping.py`):** Routes SM120 to native `flash_attention_2`, offloads the unused frozen vision tower to CPU with lazy restore, uses a token-aware step-2 memory probe to relax gradient checkpointing (keeping full-attention layers uncheckpointed first) and cache NVFP4 backward weights in leftover VRAM, consolidates fused `AdamWBF16` launch staging, and defers dense gradient clipping into the optimizer step.

## Result

Measured by official 3-repeat `compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` on `1× NVIDIA RTX 6000 PRO` (`competition/artifacts/opt-meta/result.json`, `verdict.pass = true`, all 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline (geometric mean over 7 base-passing points):** `1,348.8 → 5,390.7 tokens/s/GPU` (**`3.997×`**, `+299.7%`, all 7 points outside noise)
- `seq 1k, batch 1`: `1,351.0 → 4,815.0` (`3.564×`, peak `61.0 → 52.8 GiB`)
- `seq 1k, batch 8`: `1,353.7 → 5,791.5` (`4.278×`, peak `84.7 → 81.5 GiB`)
- `seq 2k, batch 1`: `1,479.4 → 5,402.8` (`3.652×`, peak `64.4 → 53.6 GiB`)
- `seq 2k, batch 5`: `1,313.6 → 5,583.2` (`4.250×`, peak `91.5 → 85.2 GiB`)
- `seq 4k, batch 1`: `1,334.5 → 5,494.4` (`4.117×`, peak `71.2 → 62.5 GiB`)
- `seq 4k, batch 2`: `1,322.4 → 5,441.8` (`4.115×`, peak `84.7 → 81.5 GiB`)
- `seq 8k, batch 1`: `1,294.9 → 5,259.3` (`4.061×`, peak `84.7 → 81.5 GiB`)
- `seq 16k, batch 1`: `OOM → 4,262.4` (unlocked, peak `84.9 GiB`)
- `seq 32k, batch 1`: `OOM → 2,758.0` (unlocked, peak `84.3 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Full reference comparison sweep against `base_commit`:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
```

- GPUs: 1 (`RTX 6000 PRO`)
- Config: `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml`
- Wall-clock minutes: ~2 minutes per `compare.py measure --point 4096x1` launch (~169 minutes for the full 9-point 3-repeat `compare.py run`).

## What it builds on

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) — fused chunked cross-entropy Triton kernel reused inside the frozen FP8/NVFP4 softcapped LM head.
- [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) — native attention backend routed automatically on SM120.

## Limits

- Row-wise FP8 frozen bases require CUDA SM90+; 2-level NVFP4 backward caching/streaming requires Blackwell SM100+ with `torch.float4_e2m1fn_x2` and `F.scaled_mm` (cleanly falling back to FP8/BF16 on older GPUs).
- FP8-saved activations and EMA-scaled NVFP4 backward gradients introduce minor numerical approximation relative to pure BF16 while staying within the reference kit's loss checks.
- Vision-tower CPU offload targets text-only runs (with lazy auto-restore on vision forward calls), and this branch targets single-GPU LoRA SFT rather than multi-GPU FSDP2/CP/TP full fine-tuning.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rmnigm, 2026-12-02
