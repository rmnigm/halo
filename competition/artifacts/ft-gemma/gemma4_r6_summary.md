# Gemma-4-26B-A4B Decision SFT — R6 2× B300 Benchmark & Verification Summary

- **Hardware**: 2× NVIDIA B300 SXM6 (275,040 MiB / 268.6 GiB per GPU; 275 GB usable)
- **Model**: `google/gemma-4-26B-A4B-it` (`bf16`, `noncausal_full_attention`, `linear_readout`, `hybrid_ce`)
- **Synthetic Benchmark Dataset**: 1,024 pre-tokenized decision rows (`mean=884.09 tok`, `p50=652`, `p95=2442`, `max=3811`, seed=42), 15 steps per config (5 warmup, steady-state measured on steps 6–15)

## 1. Kernel Parity & Microbenchmarks (`test_flex_masked_layers.py`)

**21/21 checks PASSED** (`RESULT: PASS`).

| Benchmark (`T=30,928`, `docs=32`) | R6 Kernel | Baseline | Speedup | Parity / Max Diff |
| --- | ---: | ---: | ---: | --- |
| Global wide-head (`d=512`, `buckets=8`) | **15.29 ms/layer** | 114.44 ms/layer (legacy SM80 efficient) | **7.48×** | Matches fp64 no worse than SDPA; bitwise doc isolation PASS |
| Sliding-window (`d=256`, FA2 varlen SWA) | **4.66 ms/layer** | 7.37 ms/layer (FlexAttention) | **1.58×** | `causal_max=0.01555` (`bf16_floor=0.01555`); `bidir_max=0.01559` (`bf16_floor=0.01559`, `mean=0.00082`); `out_max_diff=0.01555` |

## 2. R6 Frozen-Experts+Router Benchmark (`ep_size=1`, DP=2, Padding-Free)

Settings: `expert_parallel_size=1`, `fsdp_shard_ep1_experts=False`, `fsdp_reshard_after_forward=False`, `padding_free=True`, `balance_rank_loads=True`, `bf16_optimizer=True`, `gradient_checkpointing=False`, `HALO_FLEX_SLIDING=1`, `HALO_GEMMA4_FUSED_ROUTER=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `freeze_layers_patterns=["*.experts.*", "*.router.*", "*vision_tower*", "*embed_vision*"]` (1,192,487,808 / 24,322,320,024 = **4.90% trainable**, 49.76 GiB static allocated).

| Config | GBS (`bs×ga×2`) | Harness Step ms (mean / med) | Raw tok/s (harness) | Eff tok/s (harness) | Steps 3–15 Med Actual tok/s | Peak VRAM (alloc / res GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r6_full_bs32` | 64 (`32×1×2`) | **683.3 / 660.0** | **79,582.2** | **82,802.6** | 79,600 | **210.0 / 216.5** |
| `r6_full_bs32_ga2` (`fsdp_defer_grad_sync=True`) | 128 (`32×2×2`) | **1,457.8 / 1,400.0** | **77,817.8** | **77,627.4** | **80,790** | **221.8 / 228.1** |
| `r6_full_bs36` | 72 (`36×1×2`) | **1,090.0 / 870.0** | **70,202.2** | **58,398.6** | 79,800 | **263.7 / 234.5** |

### Per-Step Diagnostic Notes
- **`r6_full_bs32`**: Flat steady-state across steps 3–15 (610–810 ms/step, 78,390–80,110 cluster tok/s, `avg_cluster_tokens_per_second=79,310`). Zero allocator flushes; ~58.5 GiB headroom below 275 GiB.
- **`r6_full_bs32_ga2`**: Steady steps run at **79,700–81,740 cluster tok/s** (median **80,790 tok/s** because `fsdp_defer_grad_sync=True` halves FSDP grad-sync and optimizer overhead). Peak alloc stays at **221.8 GiB** (~46.9 GiB reserved headroom).
- **`r6_full_bs36`**: No steady-state throughput advantage over `bs=32` (79,800 med tok/s), while step 15 spiked to **263.7 GiB / 275 GiB (95.9% VRAM)** and triggered a 2.19s CUDA caching-allocator flush (reserved dropped 234.5 → 53.46 GiB).

## 3. Full-FT (Unfrozen Experts + Router) vs Frozen-Experts R6 Comparison

Full-FT runs use the same R6 stack (`padding_free=True`, `balance_rank_loads=True`, `HALO_FLEX_SLIDING=1`, `HALO_GEMMA4_FUSED_ROUTER=1`, `bf16_optimizer=True`, `fsdp_reshard_after_forward=False`, `gradient_checkpointing=False`), with `expert_parallel_size=2` and `freeze_layers_patterns=["*vision_tower*", "*embed_vision*"]` (12,616,931,328 / 12,903,327,384 = **97.78% trainable** per EP rank, 71.05 GiB static allocated; all 128 experts + router 100% trainable).

| Config | Mode / EP | GBS (`bs×ga×2`) | Harness Step ms (mean / med) | Raw tok/s | Eff tok/s | Steps 3–15 Med Actual tok/s | Peak VRAM (alloc / res GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fullft_ep2_pf_bs16` | Full-FT / EP2 | 32 (`16×1×2`) | 507.8 / 510.0 | 55,473.3 | 55,715.1 | 55,370 | 192.8 / 198.4 |
| `fullft_ep2_pf_bs24` | Full-FT / EP2 | 48 (`24×1×2`) | 701.1 / 700.0 | 59,221.1 | 60,527.2 | 59,200 | 245.3 / 250.8 |
| `r6_full_bs32` (ref) | Frozen-Exp / DP2 | 64 (`32×1×2`) | 683.3 / 660.0 | 79,582.2 | 82,802.6 | 79,600 | 210.0 / 216.5 |
| `r6_full_bs32_ga2` (ref) | Frozen-Exp / DP2 | 128 (`32×2×2`) | 1,457.8 / 1,400.0 | 77,817.8 | 77,627.4 | 80,790 | 221.8 / 228.1 |

### Key Takeaways
- **Throughput**: Best Frozen-Experts (`r6_full_bs32`) is **1.37× faster** than best Full-FT (`fullft_ep2_pf_bs24`) on harness eff tok/s (**82,802.6 vs 60,527.2 tok/s**) and uses **35.3 GiB less peak alloc VRAM** (**210.0 vs 245.3 GiB**).
- **Production Full-FT Operating Point**: `fullft_ep2_pf_bs16` with `gradient_accumulation_steps=4` (`GBS=128`) leaves ~77 GiB VRAM headroom with zero OOMs or allocator flushes (`bs=24` leaves only ~24 GiB headroom).
- **Avoid `bs=36`**: `bs=32` already saturates B300 compute (~80k cluster tok/s) without allocator-flush risk.
