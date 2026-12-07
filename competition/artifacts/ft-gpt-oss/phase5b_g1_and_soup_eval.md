# Phase 5b: `G1_direct_165k` + Cross-Stage Weight Soup & `T=1.0` Calibration Evaluation

- Generated UTC: `2026-12-06T20:37:29.388900+00:00`
- Seeds: `[42, 43, 44]` (`max_length=4096`, `batch_size=16`, `flash_attention_4`)
- **Undisputed Overall Winner**: `G1_x_S2_50_50` (Composite Score: `3.1532`)
- Final Temperatures: `{"global": 1.0, "choice": 1.0, "noul": 1.0, "score": 1.0}`
- Local Winner Checkpoint: `/tmp/halo-scratch/runs/final_submission_winner`
- Persistent Winner Checkpoint: `/workspace/checkpoints/ft-gpt-oss/final_submission_winner`

## 1. OpenDecisions (OOD Generalist Benchmark — 2,352 slots)

| Model | Composite | Acc | CC-Acc | Macro-F1 | NLL ↓ | Brier ↓ | ECE-15 ↓ | AURC ↓ | Cov@5%Err ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stage0_base | 1.9454 | 65.26% | 49.25% | 0.6023 | 1.0226 | 0.4969 | 0.1505 | 0.1628 | 23.85% |
| phase2_A1_1seed | 2.9520 | 74.15% | 62.72% | 0.6680 | 0.6759 | 0.3573 | 0.0754 | 0.0909 | 43.37% |
| stage1_swa | 2.8836 | 73.81% | 62.48% | 0.6173 | 0.6821 | 0.3709 | 0.0284 | 0.1287 | 19.64% |
| stage2_b2_raw | 2.9640 | 73.60% | 61.90% | 0.6324 | 0.6594 | 0.3645 | 0.0441 | 0.1109 | 35.25% |
| stage2_soup_raw | 2.9480 | 73.47% | 61.83% | 0.6275 | 0.6668 | 0.3665 | 0.0468 | 0.1124 | 32.10% |
| G1_direct_165k | 2.8616 | 72.92% | 60.84% | 0.6188 | 0.6866 | 0.3750 | 0.0520 | 0.1128 | 35.84% |
| **G1_x_S2_50_50 (WINNER)** | 3.1532 | 75.64% | 64.88% | 0.6632 | 0.6064 | 0.3365 | 0.0365 | 0.0920 | 43.49% |
| G1_x_B2_70_30 | 3.1048 | 75.38% | 64.53% | 0.6585 | 0.6190 | 0.3430 | 0.0468 | 0.0929 | 43.03% |
| G1_x_S2_30_70 | 3.0962 | 74.83% | 63.68% | 0.6481 | 0.6274 | 0.3476 | 0.0376 | 0.0994 | 41.20% |

## 2. JevBench (Multi-Type & Perturbation Robustness — 1,938 slots, 3 seeds)

| Model | Acc | CC-Acc | Macro-F1 | NLL ↓ | Brier ↓ | ECE-15 ↓ | Flip Rate ↓ | State-Shuffle ↑ | `score` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stage0_base | 86.27% | 79.60% | 0.8038 | 0.4006 | 0.1967 | 0.0645 | 5.66% | 97.14% | 41.60% |
| phase2_A1_1seed | 89.32% | 85.32% | 0.6795 | 0.2569 | 0.1384 | 0.0248 | 4.01% | 97.94% | 43.28% |
| stage1_swa | 89.01% | 84.68% | 0.8553 | 0.2982 | 0.1509 | 0.0470 | 1.52% | 98.52% | 44.96% |
| stage2_b2_raw | 89.11% | 84.65% | 0.8168 | 0.2931 | 0.1488 | 0.0360 | 1.95% | 98.45% | 47.48% |
| stage2_soup_raw | 89.16% | 84.73% | 0.8176 | 0.2936 | 0.1496 | 0.0285 | 1.70% | 98.71% | 47.90% |
| G1_direct_165k | 88.44% | 83.89% | 0.8350 | 0.3075 | 0.1573 | 0.0311 | 3.89% | 98.45% | 43.70% |
| **G1_x_S2_50_50 (WINNER)** | 89.27% | 84.99% | 0.8404 | 0.2799 | 0.1435 | 0.0289 | 2.68% | 98.43% | 46.22% |
| G1_x_B2_70_30 | 88.96% | 84.52% | 0.8267 | 0.2813 | 0.1462 | 0.0272 | 2.86% | 98.69% | 45.38% |
| G1_x_S2_30_70 | 89.63% | 85.47% | 0.8320 | 0.2820 | 0.1438 | 0.0337 | 2.49% | 98.59% | 46.64% |

## 3. Per-Type Accuracy Breakdown (OpenDecisions & JevBench)

| Model | OD `choice` | OD `noul` | OD `score` | JB `choice` | JB `noul` | JB `score` | JB `score` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stage0_base | 68.34% | 70.31% | 54.08% | 88.14% | 94.62% | 41.60% | 0.4564 |
| phase2_A1_1seed | 75.72% | 80.38% | 64.80% | 89.42% | 98.78% | 43.28% | 0.3549 |
| stage1_swa | 74.70% | 81.74% | 64.12% | 88.69% | 98.26% | 44.96% | 0.5227 |
| stage2_b2_raw | 75.13% | 79.86% | 64.29% | 88.87% | 97.83% | 47.48% | 0.5079 |
| stage2_soup_raw | 74.62% | 80.38% | 64.29% | 88.87% | 97.83% | 47.90% | 0.5069 |
| G1_direct_165k | 74.45% | 79.01% | 63.78% | 87.41% | 98.18% | 43.70% | 0.4963 |
| **G1_x_S2_50_50** | 76.49% | 81.74% | 67.86% | 89.23% | 98.18% | 46.22% | 0.5182 |
| G1_x_B2_70_30 | 76.40% | 81.57% | 67.18% | 88.87% | 98.00% | 45.38% | 0.5022 |
| G1_x_S2_30_70 | 75.81% | 80.89% | 66.84% | 90.33% | 98.18% | 46.64% | 0.5098 |

## 4. Capped Held-Out `OR2` Calibration Check (`max_temp=1.35`)

- Candidate checked: `G1_x_S2_50_50` (`1649` held-out OR2 rows)
- Fitted capped temperatures: `{"global": 1.181733, "choice": 1.0, "noul": 1.109241, "score": 1.35}`
- Raw (`T=1.0`) OR2: NLL=`0.5940`, Brier=`0.3095`, ECE-15=`0.0485`
- Capped (`max_temp=1.35`) OR2: NLL=`0.5744`, Brier=`0.3093`, ECE-15=`0.0490`
- OR2 strict gate (improves NLL AND Brier AND ECE): `False`
- Final decision: **Kept clean T=1.0 (OR2 capped calibration did not strictly improve all of NLL, Brier, and ECE on OR2).**

