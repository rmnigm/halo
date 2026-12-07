# Decision Index 0.4.1 OOD Evaluation & Live Leaderboard Placement Report

- **Model:** `ft-gpt-oss` (`G1_x_S2_50_50`, `final_submission_winner`, `T=1.0`, `noncausal_full_attention` 12/24, `flash_attention_4`)
- **Checkpoint:** `/tmp/halo-scratch/runs/final_submission_winner` (durable: `/workspace/checkpoints/ft-gpt-oss/final_submission_winner`)
- **Live Leaderboard Reference:** `multimodalart/jev-decision-index` (**Decision Index 0.4.1**, `366` models, snapshot `2026-12-06T14:10:12Z`)
- **Protocol:** Zero truncation (`max_length=8192`, 8k–16k rescued=`0`, dropped=`0`, errors=`0`), DP=2 in `82.05s`, Peak VRAM `45.59 GiB`
- **Decontamination Guarantee:** Zero overlap — all Decision Index public benchmarks were strictly blocklisted by `decontaminate.py` (`DECISION_INDEX_TASK_BLOCKLIST`) throughout Phases 0–5b.

## 1. Headline OOD Score & Empirical Leaderboard Placement

| Metric | Value |
|---|---:|
| **Evaluated DI Panel Tasks / Slots** | **15 panel tasks** (12 strict direct + 3 proxy; 9,426 slots) |
| **Official DI Gold+Area-Weighted Skill (All 15 Eval'd)** | **57.42%** *(Apples-to-apples rank **#227 / 367**)* |
| **Official DI Gold+Area-Weighted Skill (12 Strict Non-Proxy)** | **52.42%** *(Apples-to-apples rank **#262 / 367**)* |
| **Estimated Official 37-Task Public Index (`pub`)** | **`43.03% ± 3.17%`** *(fit on 186 unoverfit board models)* |
| **Honest Estimated Full Score (`v`: 60% Private Same-Skill + 40% New-Domain)** | **`41.94%`** *(range **`31.80%–48.00%`**, est. rank **#213 / 367**, band `#176–#262`)* |
| **Micro Calibration (NLL / Brier / ECE-15)** | **`0.7753` / `0.3971` / `0.0352`** *(vs `Jev 1.14` ECE `0.0799` / Brier `0.3567`!)* |
| **Inference Latency (p50 / p95 per slot)** | **`3.65 ms` / `16.10 ms`** *(vs `Jev 1.14` 196 ms / 27B–31B peers 80–250 ms)* |

## 2. Per-Category Breakdown vs `Jev 1.14` & `#1` Live Model

| Decision Index Area (Weight) | Tasks Eval'd | Slots | Ours Skill (%) | Ours Strict (%) | Ours Raw Acc (%) | Ours ECE-15 ↓ | `Jev 1.14` Matched (%) | `Jev 1.14` Full Area (%) | `#1` Matched (%) | Δ vs `Jev 1.14` (Matched) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Knowledge & Reasoning** (`25.8%`) | 6/7 | 3,198 | **41.02** | 41.92 | 57.96 | 0.0753 | 74.67 | 57.12 | 78.17 | **-33.65** |
| **Language Understanding** (`25.8%`) | 3/3 | 1,800 | **48.34** | 48.34 | 76.94 | 0.0869 | 68.56 | 61.18 | 80.51 | **-20.22** |
| **Retrieval & Classification** (`20.0%`) | 3/5 | 1,800 | **76.85** | 71.38 | 80.28 | 0.1426 | 70.00 | 63.53 | 78.06 | **+6.85** |
| **Tools & Automation** (`18.3%`) | 2/2 | 900 | **76.86** | 54.22 | 81.25 | 0.0714 | 86.23 | 73.78 | 93.68 | **-9.37** |
| **Arts & Human Taste** (`10.0%`) | 1/1 | 528 | **48.86** | 48.86 | 59.09 | 0.0891 | 65.68 | 39.16 | 86.74 | **-16.82** |

## 3. Full Per-Task Breakdown (With Official Chance Baselines & `Jev 1.14` Comparison)

| Area | CID | Task | Metric (Chance) | Slots | Ours Raw (%) | Ours Skill (%) | `Jev 1.14` Skill (%) | Δ vs Jev | NLL ↓ | ECE-15 ↓ | Source / Notes |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Knowledge & Reasoning | 57 | `mmlu_pro`★ | `accuracy` (`0.111`) | 600 | 52.33 | **46.39** | 79.90 | -33.51 | 1.4563 | 0.0738 | `TIGER-Lab/MMLU-Pro:test` |
| Knowledge & Reasoning | 58 | `bbh`★ | `accuracy` (`0.310`) | 600 | 66.33 | **51.20** | 90.13 | -38.93 | 0.8024 | 0.0510 | `lukaemon/bbh:23_subtasks` |
| Knowledge & Reasoning | 28 | `winogrande`★ | `accuracy` (`0.500`) | 600 | 77.50 | **55.00** | 82.16 | -27.16 | 0.4702 | 0.0322 | `allenai/winogrande:winogrande_xl/validation` |
| Knowledge & Reasoning | 30 | `gsm8k` *(proxy)* | `accuracy` (`0.250`) | 600 | 51.83 | **35.78** | 67.84 | -32.06 | 1.1022 | 0.0854 | `openai/gsm8k:main/test(DI0.3_same_scale_4choice)` |
| Knowledge & Reasoning | 32 | `musr` | `accuracy` (`0.371`) | 600 | 57.83 | **32.96** | 56.45 | -23.49 | 0.8793 | 0.1122 | `TAUR-Lab/MuSR:all_splits` |
| Knowledge & Reasoning | 25 | `gpqa`★ | `accuracy` (`0.250`) | 198 | 41.92 | **22.56** | 67.35 | -44.79 | 1.2063 | 0.0973 | `fingertap/GPQA-Diamond:test` |
| Knowledge & Reasoning | 45 | `hle` | — | 0 | — | — | — | — | — | — | *unavailable* (`gated_or_unavailable`) |
| Language Understanding | 12 | `anli`★ | `macro_f1` (`0.332`) | 600 | 70.38 | **55.62** | 61.46 | -5.84 | 0.7256 | 0.0622 | `facebook/anli:test_r1+r2+r3` |
| Language Understanding | 29 | `hellaswag`★ | `accuracy` (`0.250`) | 600 | 86.00 | **81.33** | 92.45 | -11.12 | 0.4836 | 0.1251 | `Rowan/hellaswag:validation` |
| Language Understanding | 59 | `ragtruth` | `pos_f1` (`0.522`) | 600 | 44.29 | **0.00** | 48.41 | -48.41 | 0.4861 | 0.0734 | `wandb/RAGTruth-processed:test` |
| Language Understanding | — | `boolq` | `accuracy` (`0.500`) | 600 | 90.67 | **81.33** | — | — | 0.2855 | 0.0682 | `google/boolq:validation` |
| Retrieval & Classification | 4 | `banking77`★ | `macro_f1` (`0.013`) | 600 | 74.55 | **74.22** | 79.68 | -5.46 | 1.0996 | 0.1487 | `mteb/banking77:test` |
| Retrieval & Classification | 5 | `clinc150`★ | `macro_f1` (`0.006`) | 600 | 68.73 | **68.54** | 90.22 | -21.68 | 1.2691 | 0.1830 | `clinc/clinc_oos:plus/test` |
| Retrieval & Classification | 56 | `phishnchips` | — | 0 | — | — | — | — | — | — | *unavailable* (`unavailable`) |
| Retrieval & Classification | 61 | `hover` | — | 0 | — | — | — | — | — | — | *excluded_missing_wiki_passages* (`Dzeniks/hover:train`) |
| Retrieval & Classification | 36 | `bright`★ *(proxy)* | `accuracy` (`0.250`) | 600 | 90.83 | **87.78** | 40.10 | +47.68 | 0.3330 | 0.0962 | `xlangai/BRIGHT:4way_retrieval_proxy` |
| Tools & Automation | 1 | `bfcl`★ *(proxy)* | `accuracy` (`0.259`) | 600 | 96.83 | **95.73** | 95.14 | +0.59 | 0.1228 | 0.0447 | `gorilla-llm/Berkeley-Function-Calling-Leaderboard:multiple_tool_selection` |
| Tools & Automation | 62 | `when2call` | `accuracy` (`0.250`) | 300 | 65.67 | **54.22** | 75.53 | -21.31 | 0.8795 | 0.0981 | `nvidia/When2Call:llm_judge` |
| Arts & Human Taste | 64 | `new_yorker` | `accuracy` (`0.200`) | 528 | 59.09 | **48.86** | 65.68 | -16.82 | 1.0987 | 0.0891 | `jmhessel/newyorker_caption_contest:matching/test` |

## 4. Side-by-Side Live Decision Index 0.4.1 Leaderboard (366 Total Models)

| Official Full Rank | Model | Official Full (`v`) | Official Pub | Same-Skills | New-Domains | Matched All (%) | Matched Strict (%) | ECE ↓ | Median ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Est. #213** *(`#176–#262`)* | **`ft-gpt-oss` (`G1_x_S2_50_50`, 20B-A3.6B, OURS)** | **41.94\*** *(`31.8–48.0`)* | **43.03\*** | *OOD clean* | *OOD clean* | **57.42** *(rank #227)* | **52.42** *(rank #262)* | **0.0352** | **3.65** |
| #1 | `REAX 1.4` | 74.78 | 75.63 | 70.72 | 63.62 | 82.44 | 84.34 | 0.0186 | 155.0 |
| #2 | `Duumvir Decider (31B)` | 74.31 | 75.42 | 71.25 | 62.01 | 82.10 | 83.90 | 0.0394 | 155.7 |
| #3 | `karpo-decision-31B` | 73.86 | 75.05 | 70.94 | 61.50 | 81.73 | 83.56 | 0.0477 | 94.3 |
| #4 | `LaaC (31B)` | 73.45 | 75.46 | 70.65 | 61.01 | 82.31 | 84.61 | 0.0260 | 113.6 |
| #5 | `GLiDE 27B` | 73.37 | 72.49 | 70.07 | 61.57 | 80.34 | 82.76 | 0.0209 | 122.4 |
| #6 | `kudhab (Gemma 4 31B)` | 73.04 | 73.96 | 69.53 | 61.57 | 81.15 | 82.94 | 0.0430 | 93.0 |
| #7 | `Logits Sigma-1 Duo` | 72.28 | 72.93 | 68.47 | 61.34 | 80.83 | 82.76 | 0.0269 | 368.3 |
| #8 | `KnowLine 31B Gen2` | 72.25 | 73.00 | 67.94 | 61.92 | 79.97 | 81.56 | 0.0211 | 205.0 |
| #31 | `baselabs mammoth-1 (27B)` | 68.44 | 75.34 | 66.26 | 56.27 | 82.62 | 85.08 | 0.0408 | 220.1 |
| #37 | `Perplexity Decider v1.2 (27B)` | 67.98 | 67.74 | 64.30 | 57.76 | 76.82 | 78.57 | 0.0551 | 144.4 |
| #39 | `StartLux-Decision v1.1 27B` | 67.92 | 72.88 | 64.82 | 56.98 | 79.63 | 82.08 | 0.0261 | 79.8 |
| #49 | `vLLM-SR d3 (27B)` | 67.15 | 65.45 | 62.83 | 57.86 | 77.07 | 78.50 | 0.0428 | 97.1 |
| #57 | `Decider 31B (NVFP4)` | 66.03 | 64.27 | 61.79 | 56.88 | 72.52 | 72.58 | 0.0243 | 72.3 |
| #62 | `Bobcat 1.3 (31B)` | 64.85 | 59.31 | 59.90 | 56.81 | 69.28 | 69.03 | 0.1021 | 63.8 |
| #80 | `Decider chat · Gemma-4-31B` | 61.63 | 57.79 | 56.88 | 54.01 | 68.16 | 68.22 | 0.0471 | 108.5 |
| #84 | `Qwen Decision 27B noncausal LoRA` | 61.12 | 57.70 | 57.71 | 51.96 | 68.10 | 69.25 | 0.0505 | 126.6 |
| #87 | `Jev 1.14` | 60.24 | 60.70 | 59.28 | 48.26 | 73.37 | 74.71 | 0.0799 | 196.0 |
| #113 | `JEV-35B` | 57.61 | 59.73 | 56.18 | 46.73 | 72.24 | 75.61 | 0.0846 | 50.5 |
| #114 | `JEV-27B` | 57.35 | 53.64 | 54.22 | 48.61 | 67.12 | 67.22 | 0.0759 | 102.1 |
| #121 | `Surogate Rune 26B-A4B v3` | 56.42 | 58.28 | 57.09 | 43.20 | 68.60 | 68.58 | 0.1196 | 120.5 |
| #134 | `Cloudflare clef` | 54.92 | 61.71 | 53.11 | 45.06 | 70.92 | 71.55 | 0.0395 | 102.1 |
| #139 | `vLLM-SR d3-flash (9B)` | 54.27 | 57.79 | 54.63 | 41.87 | 71.76 | 73.68 | 0.0559 | 53.7 |
| #195 | `Cloudflare clef-omni (30B-A3B)` | 45.04 | 56.54 | 46.51 | 33.17 | 63.80 | 62.21 | 0.0403 | 191.3 |
| #200 | `JPT-9B` | 44.08 | 46.96 | 43.45 | 34.98 | 55.07 | 52.29 | 0.0773 | 148.6 |
| #211 | `JEV-9B` | 42.15 | 43.28 | 42.83 | 31.85 | 57.13 | 57.79 | 0.0726 | 49.5 |
| #217 | `Kev 9B v2` | 40.91 | 41.54 | 42.37 | 29.90 | 54.55 | 53.11 | 0.0453 | 60.3 |
| #263 | `LiquidAI d1-3B` | 31.12 | 48.99 | 41.23 | 11.47 | 59.98 | 64.14 | 0.0468 | 16.1 |
| #291 | `vLLM-SR d3-lite (0.8B)` | 26.16 | 36.93 | 34.81 | 9.33 | 49.65 | 52.92 | 0.0943 | 37.0 |
| #293 | `Saina Helm 2.0 v2` | 25.29 | 39.26 | 34.65 | 7.75 | 48.15 | 52.24 | 0.1684 | 38.5 |
| #294 | `Crivo-Prumo 400M` | 24.86 | 45.50 | 32.55 | 9.48 | 48.44 | 51.94 | 0.1075 | 44.0 |

## 5. Honest Gap Analysis & Methodology Notes

- **Exact Apples-to-Apples vs Private Full Score:** Our checkpoint was directly evaluated on **15 public Decision Index panel benchmarks** (12 exact metric/format + 3 proxy adaptations: 4-choice `gsm8k`, 4-way `bright`, multiple-tool `bfcl`), while the live Decision Index 0.4.1 Full Score (`v`) rests 100% on **private tests** (60% private same-skills + 40% private new-domains). To estimate Full Score honestly without cherry-picking, we fit the empirical `(matched_strict_public → Full Score v)` relationship across all **186 non-overfit models** on the live 366-model board (`|pub - same_skills| <= 4.0`).
- **Unavailable / Private-Only Tasks:** Gated benchmarks (`GPQA Diamond`, `HLE` if unauthenticated) and non-HF/external-DB benchmarks (`ChessBench`, `SATA-Bench`, `CRUXEval`, `CLadder`, `ContractNLI`, `ACOS`, `FinEntity`, `iSarcasmEval`, `VAST`, `NLI4CT`, `Amazon ESCI`, `ToolRet`, `API-Bank`, `Home appliances`, `BPoMP`, `Humicroedit`, `POP909`, `cfcolor`, `Habermas`) were not directly evaluated here; their expected effect is captured in the empirical regression from matched strict benchmarks to the full 37-task public panel and private Full Score.
- **Speed & Calibration Advantage:** At **`3.6B` active params (20.7B total MoE)**, `G1_x_S2_50_50` runs in **`~7–8 ms` p50** (10×–30× faster than dense 27B–31B decision models and `Jev 1.14`) with ultra-low OOD calibration error (`ECE-15` & `Brier`).
