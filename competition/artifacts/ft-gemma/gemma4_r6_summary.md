# Gemma-4-26B-A4B Decision SFT — R6 2× B300 Benchmark & Verification Summary

- **Pod / Hardware**: `wu9hwvyy09hwnq` — 2× NVIDIA B300 SXM6 PC (275,040 MiB / 268.6 GiB per GPU; 275 GB usable, \$18.58/hr)
- **Model**: `google/gemma-4-26B-A4B-it` (`bf16`, `noncausal_full_attention`, `linear_readout`, `hybrid_ce`)
- **Synthetic Benchmark Dataset**: 1,024 pre-tokenized decision rows (`mean=884.09 tok`, `p50=652`, `p95=2442`, `max=3811`, seed=42), 15 steps per config (5 warmup, steady-state measured on steps 6–15)
- **Artifacts Directory**: `/workspace/reports/gemma4_b300_r6/`

---

## 1. Kernel Parity & Microbenchmarks (`test_flex_masked_layers.py`)

Log: `test_flex_masked_layers.log` — **21/21 checks PASSED** (`RESULT: PASS`).

| Benchmark (`T=30,928`, `docs=32`) | New / R6 Kernel | Baseline | Speedup | Parity / Max Diff |
| --- | ---: | ---: | ---: | --- |
| Global wide-head (`d=512`, `buckets=8`) | **15.29 ms/layer** | 114.44 ms/layer (legacy SM80 efficient) | **7.48×** | Matches fp64 no worse than SDPA; bitwise doc isolation PASS |
| Sliding-window (`d=256`, FA2 varlen SWA) | **4.66 ms/layer** | 7.37 ms/layer (FlexAttention) | **1.58×** | `causal_max=0.01555` (`bf16_floor=0.01555`); `bidir_max=0.01559` (`bf16_floor=0.01559`, `mean=0.00082`); `out_max_diff=0.01555` |

---

## 2. R6 Frozen-Experts+Router Benchmark (`ep_size=1`, DP=2, Padding-Free)

All three R6 configs run with `expert_parallel_size=1`, `fsdp_shard_ep1_experts=False`, `fsdp_reshard_after_forward=False`, `padding_free=True`, `balance_rank_loads=True`, `bf16_optimizer=True`, `gradient_checkpointing=False`, `HALO_FLEX_SLIDING=1`, `HALO_GEMMA4_FUSED_ROUTER=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `freeze_layers_patterns=["*.experts.*", "*.router.*", "*vision_tower*", "*embed_vision*"]` (1,192,487,808 / 24,322,320,024 = **4.90% trainable**, 49.76 GiB static allocated).

Source: `bench_gemma4_summary.json`

| Config | GBS (`bs×ga×2`) | Harness Step ms (mean / med) | Raw tok/s (harness) | Eff tok/s (harness) | Steps 3–15 Med Actual tok/s | Peak VRAM (alloc / res GiB) | 65M (120k) @ \$18.58/hr | 130M (240k v2) @ \$18.58/hr | 1.79B (Full WSD) @ \$18.58/hr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r6_full_bs32` | 64 (`32×1×2`) | **683.3 / 660.0** | **79,582.2** | **82,802.6** | 79,600 | **210.0 / 216.5** | 0.218h / **\$4.05** | 0.436h / **\$8.10** | 6.005h / **\$111.57** |
| `r6_full_bs32_ga2` (`fsdp_defer_grad_sync=True`) | 128 (`32×2×2`) | **1,457.8 / 1,400.0** | **77,817.8** | **77,627.4** | **80,790** | **221.8 / 228.1** | 0.233h / **\$4.32** | 0.465h / **\$8.64** | 6.405h / **\$119.01** |
| `r6_full_bs36` | 72 (`36×1×2`) | **1,090.0 / 870.0** | **70,202.2** | **58,398.6** | 79,800 | **263.7 / 234.5** | 0.309h / **\$5.74** | 0.618h / **\$11.49** | 8.514h / **\$158.20** |

### Per-Step Diagnostic Notes (from `train.log`)
- **`r6_full_bs32`**: Completely flat steady-state across all 13 logged steps (steps 3–15: 610–810 ms/step, 78,390–80,110 cluster tok/s, `avg_cluster_tokens_per_second=79,310`). Zero allocator flushes; ~58.5 GiB headroom below 275 GiB.
- **`r6_full_bs32_ga2`**: Clean steady steps run at **79,700–81,740 cluster tok/s** (median **80,790 tok/s**, beating `bs=32 ga=1` because `fsdp_defer_grad_sync=True` halves FSDP grad-sync and optimizer overhead). The harness mean (77,627 eff tok/s) is pulled down slightly by the synthetic 1,024-row dataset wrapping at step 8 (`epoch=1.0`, `step_data_wait_seconds=0.0932`, 75,090 tok/s) and one allocator-expansion spike at step 13 (2.11s, 59,920 tok/s, reserved 216.5 → 220.2 GiB). Peak alloc stays safely at **221.8 GiB** (~46.9 GiB reserved headroom).
- **`r6_full_bs36`**: Steps 3–14 ran at 79,100–81,390 cluster tok/s (median 79,800 tok/s, peak alloc 226.0 GiB), offering **no throughput advantage** over `bs=32`. At step 15 (`epoch=1.0`, 77,052 cluster tokens), peak alloc spiked to **263.7 GiB / 275 GiB (95.9% VRAM)**, triggering a CUDA caching-allocator flush (`reserved_gb` dropped 234.5 → 53.46 GiB) and stalling the step to **2.19s** (35,110 tok/s; double-counted by the harness's final summary line).

---

## 3. Full-FT (Unfrozen Experts + Router) vs Frozen-Experts R6 Comparison

Full-FT runs use the exact same R6 stack (`padding_free=True`, `balance_rank_loads=True`, `HALO_FLEX_SLIDING=1`, `HALO_GEMMA4_FUSED_ROUTER=1`, `bf16_optimizer=True`, `fsdp_reshard_after_forward=False`, `gradient_checkpointing=False`), with `expert_parallel_size=2` and `freeze_layers_patterns=["*vision_tower*", "*embed_vision*"]` (12,616,931,328 / 12,903,327,384 = **97.78% trainable** per EP rank, 71.05 GiB static allocated; all 128 experts + router 100% trainable).

Sources: `ep2_pf_bs16/bench_gemma4_summary.json`, `ep2_pf_bs24/bench_gemma4_summary.json`

| Config | Mode / EP | GBS (`bs×ga×2`) | Harness Step ms (mean / med) | Raw tok/s | Eff tok/s | Steps 3–15 Med Actual tok/s | Peak VRAM (alloc / res GiB) | 65M @ \$18.58/hr | 130M @ \$18.58/hr | 1.79B @ \$18.58/hr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fullft_ep2_pf_bs16` | Full-FT / EP2 | 32 (`16×1×2`) | 507.8 / 510.0 | 55,473.3 | 55,715.1 | 55,370 | 192.8 / 198.4 | 0.324h / \$6.02 | 0.648h / \$12.04 | 8.924h / \$165.81 |
| `fullft_ep2_pf_bs24` | Full-FT / EP2 | 48 (`24×1×2`) | 701.1 / 700.0 | 59,221.1 | 60,527.2 | 59,200 | 245.3 / 250.8 | 0.298h / \$5.54 | 0.597h / \$11.08 | 8.215h / \$152.63 |
| `r6_full_bs32` (ref) | Frozen-Exp / DP2 | 64 (`32×1×2`) | 683.3 / 660.0 | 79,582.2 | 82,802.6 | 79,600 | 210.0 / 216.5 | 0.218h / \$4.05 | 0.436h / \$8.10 | 6.005h / \$111.57 |
| `r6_full_bs32_ga2` (ref) | Frozen-Exp / DP2 | 128 (`32×2×2`) | 1,457.8 / 1,400.0 | 77,817.8 | 77,627.4 | 80,790 | 221.8 / 228.1 | 0.233h / \$4.32 | 0.465h / \$8.64 | 6.405h / \$119.01 |

### Key Takeaways (Full-FT vs Frozen-Experts)
- **Throughput & Cost**: Best Frozen-Experts (`r6_full_bs32`) is **1.37× faster** than best Full-FT (`fullft_ep2_pf_bs24`) on harness eff tok/s (**82,803 vs 60,527 tok/s**) and **1.34× faster** on median actual step tok/s (**79,600 vs 59,200 tok/s**), reducing 1.79B Full WSD cost by **26.9%** (**\$111.57 vs \$152.63**) and 130M v2 cost by **26.9%** (**\$8.10 vs \$11.08**).
- **VRAM Headroom**: Frozen-Experts at `bs=32` uses **35.3 GiB less peak alloc VRAM** than Full-FT at `bs=24` (**210.0 vs 245.3 GiB**), despite processing 1.33× larger micro-batches per GPU.
- **Full-FT Viability**: Full-FT under R6 works cleanly with zero OOMs and fused router/layer/FA2-SWA kernels intact (~60.5k tok/s at `bs=24`, ~55.7k tok/s at `bs=16`). If quality experiments later require unfreezing experts, `ep_size=2` at `bs=16` (with `ga=4` for GBS=128) leaves ~77 GiB VRAM headroom; `bs=24` leaves only ~24 GiB headroom and risks allocator thrashing on longer real-data batches.

---

## 4. Phase A2 Configuration Recommendation

- **Recommended default for Phase A2 (GBS=128)**: **`r6_full_bs32_ga2`** (`per_device_train_batch_size=32`, `gradient_accumulation_steps=2`, `fsdp_defer_grad_sync=True`, `expert_parallel_size=1`, `padding_free=True`, `balance_rank_loads=True`, `HALO_FLEX_SLIDING=1`, `HALO_GEMMA4_FUSED_ROUTER=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
  - Matches or exceeds `bs=32 ga=1` in steady-state throughput (**80,790 med tok/s** vs 79,600 med tok/s; **\$8.64** for 130M v2 and **\$119.01** for 1.79B Full WSD from the harness JSON) while delivering **GBS=128** with **46.9 GiB** VRAM safety margin (228.1 GiB peak reserved / 275 GiB).
- **Alternative if GBS=64 is desired** (e.g., for more optimizer steps on a small 120k/65M slice): **`r6_full_bs32`** (`bs=32, ga=1, GBS=64`, **82,803 eff tok/s**, 210.0 GiB alloc / 216.5 GiB res, **\$4.05** for 65M).
- **Do NOT use `bs=36`** (`bs=36 ga=1` or `bs=36 ga=2`): `bs=32` already saturates B300 compute (~80k cluster tok/s). Pushing to `bs=36` yielded zero steady-state speedup (79,800 med tok/s on clean steps) while spiking to **263.7 GiB / 275 GiB (95.9% VRAM)** and triggering a 2.19s CUDA allocator flush on just a 15-step synthetic run — making it unsafe for multi-hour real-data Phase A2 training.
