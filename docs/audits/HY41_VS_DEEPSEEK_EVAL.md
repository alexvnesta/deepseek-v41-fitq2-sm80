# Hy4.1 Flash (OpenRouter Tencent fp8) vs. DeepSeek-V4.1-Flash 1214 (Official API) vs. Modcall V2 FITQ 1.0 (Local)

**Date:** 2026-12-27  
**Showcase Portal:** `https://ubuntuserver.tail5c103d.ts.net:8443/` (published with `hy4.1-flash-high` 55/55 + `deepseek-v41-v2-fitq-high` 32/55 + `deepseek-v4.1-flash-1214-high` 55/55)  
**Computer-Use Artifacts (`ubuntuserver.local`):** `/data/fitq2_real_test/computer_use_eval/{hy41_openrouter.json,full_hy41_openrouter.json,full_modcall_v2.json}`

---

## Executive Summary

| Dimension | **Hy4.1 Flash** (OR · Tencent fp8 · 220B/12B) | **DeepSeek-V4.1-Flash 1214** (Official API) | **Modcall V2 FITQ 1.0** (Local 2x A100 80GB) |
|---|---|---|---|
| **Track A: Reasoning (48q, high)** | **47/48 (97.92%)** · 1 trunc · 100.0% on answered · 23.6s avg | **47/48 (97.92%)** · 0 trunc · 6.2s avg | **48/48 (100.0%)** · 0 trunc · 15.0s avg |
| **Track A: HumanEval Remix (60q, high, 32k)** | **27/60 (45.0%)** · **33 trunc at 32k** · **100.0% on answered** · 81.4s avg | **58/60 (96.67%)** · 0 trunc · 6.3s avg | **58/60 (96.67%)** · 0 trunc · 14.0s avg |
| **Track B: All 55 Tasks (high)** | **96.83 avg · 43/55 passed** (55/55 complete) | **97.38 avg · 44/55 passed** (55/55 complete) | *Stopped early at 32/55 for Hy4.1 local bringup* |
| **Track B: Shared 32-Task Subset (high)** | **96.43 avg · 24/32 passed** | **98.22 avg · 25/32 passed** | **93.83 avg · 26/32 passed** |
| **ScreenSpot-v2 Grounding (1,272, raw px)** | 9.28% (parse fail 1.02%, 5 errs) | — | **42.69%** (parse fail 0.0%, 0 errs) |
| **ScreenSpot-v2 Grounding (1,272, norm `[0..1000]`)** | **85.22%** (natively emits `[0..1000]`) | — | 5.97% (natively emits raw px) |
| **ScreenSpot-v2 Latency (mean)** | 5.01s | — | **0.72s** (7.0x faster) |
| **Computer-Use `tool_text` (n=30)** | **100.0% / 100.0% / 100.0%** | — | **100.0% / 100.0% / 100.0%** |
| **Computer-Use `tool_vision` (n=1,272)** | 72.41% valid · 72.09% `click` (27.3% `no_tool_call`) · 37.03% raw / 21.62% norm1000 | — | **100.0% valid · 97.56% `click`** · 37.03% raw / 6.84% norm1000 |
| **Decode / E2E Throughput** | ~129.4 tok/s median e2e (`>=500` tok turns via proxy) | **166.97 tok/s** (`decode_2k`) | **116.81 tok/s** (`decode_2k`), **120.5k tok/s** cached 32k prefill |
| **Total OpenRouter Spend** | **$0.7485** exact (Track A + 55 Track B proxy) + **~$0.15** est. (3.58M tok Computer-Use) ≈ **~$0.90** total | — | **$0.00** (local) |

### Headline Takeaways

1. **Hy4.1 Flash is a near-tie with Official DeepSeek-V4.1-Flash 1214 on full 55-task agentic Track B (`96.83` / `43/55` vs `97.38` / `44/55`), and outperforms it on Biomedical & Clinical (`99.7` vs `99.0`), Orbital Sim (`+23.0`), OSM City CAD (`+12.2`), N64 Dual Z-Buffer (`+10.8`), and Klipper Fan Mount (`+10.0`).**
2. **Hy4.1 Flash destroys Modcall V2 on GUI visual grounding (`85.22%` norm1000 vs `42.69%` raw pixel on full 1,272 ScreenSpot-v2 — 2.0x accuracy!)**, hitting **95.30%** on `web/text`, **91.43%** on `desktop/icon`, and **90.72%** on `desktop/text`. However, two critical caveats apply to Hy4.1 computer-use:
   - It natively emits **`[0..1000]` normalized coordinates** even when prompted for raw pixels (causing raw-pixel accuracy to read `9.28%` unless rescaled by `(W/1000, H/1000)`).
   - Under `reasoning_effort=none` in `tool_vision`, it drops tool calls on **27.3%** of screenshots (`347/1272` `no_tool_call`, `72.09%` `click` called vs Modcall V2's `97.56%`), and mixes raw-pixel (`37.03%`) and norm1000 (`21.62%`) coordinate frames when it does call `click`.
3. **Hy4.1 Flash has a severe overthinking / token-budget pathology on single-turn HumanEval at `effort=high`**: even with `max_tokens=32768`, **33/60** problems hit the 32k cap before emitting code (`45.0%` overall, but **100.0% pass rate on the 27/60 it finished**). Lowering reasoning effort or bounding thinking budget is essential for single-turn coding.
4. **Modcall V2 FITQ 1.0 (Local) retains full Track A fidelity (`48/48` Reasoning, `58/60` HumanEval) and passes 26/32 shared Track B tasks (more passes than both Hy4.1's 24/32 and Official 1214's 25/32!),** but its **mean score drops (`93.83` vs `98.22` Official 1214)** due to **two catastrophic failures (`0.0` on `v3_cad_real_broken_bracket_re` and `50.0` on `bijan_browser_os`)** plus two smaller regressions (`78.5` on `v3_control_homeostatic_regulator` and `95.0` on `v5_svg_isometric_hardware_cutaway`).

---

## 1. Track A: Reasoning, HumanEval Remix & Throughput

### Reasoning (48 questions, `effort=high`) & HumanEval Remix (60 questions, `effort=high`, `max_tokens=32768`)

| Suite / Breakdown | Hy4.1 Flash (OR Tencent fp8) | DeepSeek-V4.1-Flash 1214 (API) | Modcall V2 FITQ 1.0 (Local) |
|---|---|---|---|
| **Reasoning Overall** | **47/48 (97.92%)** · 1 trunc (`hard`) · 23.6s | **47/48 (97.92%)** · 0 trunc · 6.2s | **48/48 (100.0%)** · 0 trunc · 15.0s |
| Easy / Medium / Hard / Expert | 12/12 · 12/12 · 11/12 · 12/12 | 12/12 · 12/12 · 12/12 · 11/12 | 12/12 · 12/12 · 12/12 · 12/12 |
| **HumanEval Remix Overall** | **27/60 (45.0%)** · **33 trunc** · 81.4s | **58/60 (96.67%)** · 0 trunc · 6.3s | **58/60 (96.67%)** · 0 trunc · 14.0s |
| HumanEval Pass Rate (Answered) | **27/27 (100.0%)** | 58/60 (96.67%) | 58/60 (96.67%) |
| HumanEval Weakest Categories | `data_structures` 0/5, `parsing` 0/5, `graphs` 1/5 (all truncations) | `matrix` 4/5, `parsing` 4/5 | `matrix` 4/5, `parsing` 4/5 |

### Throughput & Latency (`track_a_perf.json` & Proxy Telemetry)

| Metric | Hy4.1 Flash (OR Tencent fp8) | DeepSeek-V4.1-Flash 1214 (API) | Modcall V2 FITQ 1.0 (Local) |
|---|---|---|---|
| **Decode (`decode_256` / `1k` / `2k`)** | ~129.4 tok/s median e2e (`>=500` tok proxy turns) | 166.97 tok/s (`decode_2k`) | **108.25 / 111.25 / 116.81 tok/s** |
| **Cold Prefill (32k)** | — | 34,955 tok/s (TTFT 0.70s) | 6,022 tok/s (TTFT 4.04s) |
| **Cached Prefill (32k)** | 97.2% cache hit (164.15M / 168.94M proxy prompt tok) | 31,278 tok/s (98.1% @16k) | **120,546 tok/s** (99.51% hit, TTFT **0.20s**) |
| **Single-turn Vision Latency (ScreenSpot-v2)** | 5.01s mean | — | **0.72s mean** (7.0x faster) |

---

## 2. Full 1,272 ScreenSpot-v2 Computer-Use Evaluation (`reasoning_effort=none`)

Evaluated on the full 1,272-sample ScreenSpot-v2 benchmark (`desktop`, `mobile`, `web` × `icon`, `text`) plus 30 text tool-calling tasks (`tool_text`) and 1,272 vision tool-calling tasks (`tool_vision`).

### Grounding Accuracy by Stratum (n=1,272)

| Stratum | n | **Hy4.1 Raw px** | **Hy4.1 Norm `[0..1000]`** | **Modcall V2 Raw px** | **Modcall V2 Norm `[0..1000]`** | **Best-Frame Delta (Hy4.1 - V2)** |
|---|---:|---:|---:|---:|---:|---:|
| `desktop/icon` | 140 | 15.00% | **91.43%** | 51.43% | 16.43% | **+40.00 pp** |
| `desktop/text` | 194 | 10.31% | **90.72%** | 48.97% | 18.04% | **+41.75 pp** |
| `mobile/icon` | 211 | 14.22% | **67.30%** | 45.97% | 1.90% | **+21.33 pp** |
| `mobile/text` | 290 | 12.07% | **80.69%** | 46.21% | 0.34% | **+34.48 pp** |
| `web/icon` | 203 | 4.93% | **89.16%** | 34.48% | 2.46% | **+54.68 pp** |
| `web/text` | 234 | 0.85% | **95.30%** | 32.05% | 3.42% | **+63.25 pp** |
| **Overall** | **1,272** | **9.28%** | **85.22%** | **42.69%** | **5.97%** | **+42.53 pp** |

*(102-sample subset check: Hy4.1 scored `87.25%` norm1000 / `10.78%` raw vs Modcall V2 `37.25%` raw — the full 1,272 run confirms the exact same ~2x grounding advantage.)*

### Tool Calling (`tool_text` n=30, `tool_vision` n=1,272)

| Metric | **Hy4.1 Flash (OR Tencent fp8)** | **Modcall V2 FITQ 1.0 (Local)** |
|---|---|---|
| `tool_text` Valid / Tool / Args | **100.0% / 100.0% / 100.0%** | **100.0% / 100.0% / 100.0%** |
| `tool_vision` Valid Tool JSON | 72.41% (`921 ok`, `347 no_tool_call`, `4 error`) | **100.0%** (`1,272 ok`) |
| `tool_vision` `click` Called | 72.09% | **97.56%** |
| `tool_vision` Raw-Pixel Acc (all 1,272) | 37.03% | 37.03% |
| `tool_vision` Norm1000 Acc (all 1,272) | **21.62%** | 6.84% |
| Elapsed Wall Time (full 1,272 suite) | 11,922s (3h 18m) | **2,319s (38.6m)** |

**Key Engineering Insight for Local Hy4.1 Bringup:** Hy4.1's vision encoder + spatial grounding head is dramatically stronger than DeepSeek-V4.1-Flash's (`85.22%` vs `42.69%`), making it an exceptional candidate for local GUI computer-use agents — **provided the agent harness (a) converts `[0..1000]` normalized coordinates to screen pixels and (b) enforces tool choice (`tool_choice="required"` or non-`none` reasoning) so it doesn't emit plain text instead of `click(...)`.**

---

## 3. Track B: Category Summary & Full 55-Task Comparison

*Note: `hy4.1-flash-high` and `deepseek-v4.1-flash-1214-high` completed all **55/55** tasks. `deepseek-v41-v2-fitq-high` was intentionally stopped at **32/55** with Alex's approval so `deepseek-hosted` could be paused for local Hy4.1 Flash (`PP=2 (25,17)`) bringup.*

### Category Breakdown (All 55 Tasks)

| Domain Category | Tasks | **Hy4.1 Flash** (avg · pass) | **DeepSeek 1214 API** (avg · pass) | **Modcall V2 Local** (subset avg · pass) |
|---|---:|---|---|---|
| **Biomedical & Clinical** | 10 | **99.7 · 9/10** | 99.0 · 9/10 | 98.9 · 6/7 |
| **Reverse Engineering** | 6 | **100.0 · 6/6** | **100.0 · 6/6** | 99.0 · 4/5 |
| **Agentic, Long-Horizon & Prose** | 4 | 99.2 · 3/4 | **99.4 · 3/4** | 97.7 · 1/1 |
| **3D CAD & Reconstruction** | 10 | 95.6 · **9/10** | **95.9** · 8/10 | 82.5 · 5/6 *(0.0 on broken_bracket)* |
| **Visual, 3D, Games & UI** | 17 | **95.7** · 9/17 | 95.1 · **10/17** | 94.9 · 9/11 *(50.0 on browser_os)* |
| **Coding, Systems & Math** | 8 | 93.6 · 7/8 | **99.1 · 8/8** | 89.2 · 1/2 *(78.5 on homeostatic)* |
| **TOTAL (All 55)** | **55** | **96.83 · 43/55** | **97.38 · 44/55** | — |
| **SHARED 32-TASK SUBSET** | **32** | **96.43 · 24/32** | **98.22 · 25/32** | **93.83 · 26/32** |

### Where Modcall V2 FITQ 1.0 Loses Capability (vs. Official 1214 & Hy4.1)

Across the 32 tasks completed by Modcall V2, it matched or beat Official 1214 on **26/32** tasks (even beating Official 1214 on `cad_klipper_fan_mount` `+10.0`, `v2_slides_sbir_pitch_deck` `+5.5`, `luke_seating_planner` `+5.2`, `luke_sand_physics_2` `+5.0`, and `v2_prose_sbir_deslop_rewrite` pass). Its capability losses were concentrated in **4 specific tasks**:

1. **`v3_cad_real_broken_bracket_re` (`0.0 ✗` vs DS1214 `94.4 ✓`, Hy4.1 `70.3 ✗`, Δ = `-94.4`)**: Complete failure to emit `build_bracket.py` / `bracket_print_ready.stl` (visual-to-CAD reverse engineering from real photographs of a broken bracket). Vision-heavy multi-step CAD synthesis is the sharpest quantization/model-capacity cliff for Modcall V2.
2. **`bijan_browser_os` (`50.0 ✗` vs DS1214 `96.0 ✗`, Hy4.1 `100.0 ✓`, Δ = `-46.0`)**: Grader `TimeoutError` clicking `[data-testid="window-min-tetris"]` — element remained hidden/occluded in the generated desktop OS UI.
3. **`v3_control_homeostatic_regulator` (`78.5 ✗` vs DS1214 `98.0 ✓`, Hy4.1 `54.1 ✗`, Δ = `-19.6`)**: Failed `hidden_rapid_double_pulse` (`min_budget=0.849 < 0.85`, `peak_y=10.42 > 9.8`). Notably, Modcall V2 actually **beat Hy4.1 by +24.4 points** here (`78.5` vs `54.1`), as Hy4.1 failed both hidden stress pulses.
4. **`v5_svg_isometric_hardware_cutaway` (`95.0 ✗` vs DS1214 `100.0 ✓`, Hy4.1 `100.0 ✓`, Δ = `-5.0`)**: Failed `thermal_and_dimensional_manifest_fidelity` (`dt=0.12` vs `6.93°C` expected thermal delta).
5. *(Shared failure with DS1214)* **`v2_bio_mr_coloc_ld_trap` (`94.8 ✗` vs DS1214 `94.8 ✗`, Hy4.1 `100.0 ✓`)**: Both DeepSeek models missed `egger_intercept` / `egger_intercept_pval`, whereas **Hy4.1 scored a perfect `100.0 ✓`**.

### Where Hy4.1 Flash Wins vs. Loses Against Official DeepSeek 1214 (All 55 Tasks)

- **Biggest Hy4.1 Wins vs. DS1214:**
  - `v3_space_orbital_slingshot_sim`: **96.0 ✓** vs 73.0 ✗ (**+23.0**)
  - `v3_cad_osm_city_reconstruction`: **95.2 ✓** vs 82.9 ✗ (**+12.2**)
  - `v3_n64_dual_zbuffer_portals`: **91.2 ✗** vs 80.3 ✗ (**+10.8**)
  - `cad_klipper_fan_mount`: **100.0 ✓** vs 90.0 ✗ (**+10.0**)
  - `v2_bio_mr_coloc_ld_trap`: **100.0 ✓** vs 94.8 ✗ (**+5.2**)
  - `bijan_browser_os`: **100.0 ✓** vs 96.0 ✗ (**+4.0**)
  - `v2_bio_meta_simpsons_mixed_effects`: **100.0 ✓** vs 97.2 ✓ (**+2.8**)
  - `v4_perf_query_engine_optimization`: **100.0 ✓** vs 97.9 ✓ (**+2.1**)
- **Biggest Hy4.1 Losses vs. DS1214:**
  - `v3_control_homeostatic_regulator`: 54.1 ✗ vs **98.0 ✓** (**-44.0**) — failed both `hidden_acute_5x_spike_and_shift` and `hidden_rapid_double_pulse`
  - `v3_cad_real_broken_bracket_re`: 70.3 ✗ vs **94.4 ✓** (**-24.1**) — geometry/silhouette IoU and feature checks failed *(note: run on 2026-12-26 with default OR routing)*
  - `v3_bijan_gta_sandbox`: 83.4 ✗ vs **96.7 ✗** (**-13.3**) — failed `driving_and_steering_physics` & `keyboard_controls_steering_and_reverse`
  - `luke_neon_pinball`: 89.5 ✗ vs **100.0 ✓** (**-10.5**) — failed `flipper_keyboard_response` & `bumper_collisions_and_scoring`
  - `v3_bijan_tony_hawk_skatepark`: 88.9 ✗ vs **94.6 ✓** (**-5.6**) — failed `keyboard_controls_and_steering_integrity`

### Complete 55-Task Table

| # | Task | Hy4.1 Flash | DS 1214 API | Modcall V2 | V2 − 1214 | Hy4.1 − 1214 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `bijan_browser_os` | **100.0 ✓** | 96.0 ✗ | 50.0 ✗ | -46.0 | +4.0 |
| 2 | `bijan_cpp_subway_fps` | 97.0 ✗ | 99.3 ✓ | **99.6 ✓** | +0.3 | -2.3 |
| 3 | `bio_faers_pkpd_margin` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 4 | `bio_paired_rnaseq_qc` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 5 | `bio_scrna_proteomics_multiomics` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 6 | `bio_survival_interaction` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 7 | `cad_esp32_enclosure` | 100.0 ✓ | 100.0 ✓ | 99.7 ✓ | -0.3 | 0.0 |
| 8 | `cad_klipper_fan_mount` | **100.0 ✓** | 90.0 ✗ | 99.9 ✓ | +10.0 | +10.0 |
| 9 | `luke_dungeon_crawler_2` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 10 | `luke_neon_pinball` | 89.5 ✗ | **100.0 ✓** | **100.0 ✓** | 0.0 | -10.5 |
| 11 | `luke_neuro_racers` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 12 | `luke_path_tracer` | 98.9 ✓ | **100.0 ✓** | 99.8 ✓ | -0.2 | -1.1 |
| 13 | `luke_pocket_planet` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 14 | `luke_sand_physics_2` | 97.1 ✗ | 95.0 ✗ | **100.0 ✓** | +5.0 | +2.1 |
| 15 | `luke_seating_planner` | 94.8 ✗ | 94.8 ✗ | **100.0 ✓** | +5.2 | 0.0 |
| 16 | `re_fixed_point_physics` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 17 | `re_rom_lzss_decoder` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 18 | `re_save_cipher` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 19 | `v2_bio_drugadopt_dossier_synthesis` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 20 | `v2_bio_meta_simpsons_mixed_effects` | **100.0 ✓** | 97.2 ✓ | 97.2 ✓ | 0.0 | +2.8 |
| 21 | `v2_bio_mr_coloc_ld_trap` | **100.0 ✓** | 94.8 ✗ | 94.8 ✗ | 0.0 | +5.2 |
| 22 | `v2_cad_build123d_planetary_gearbox` | 99.4 ✓ | 99.1 ✓ | **100.0 ✓** | +0.9 | +0.3 |
| 23 | `v2_cad_miniature_city_diorama` | 96.7 ✓ | **97.7 ✓** | 96.5 ✓ | -1.2 | -1.0 |
| 24 | `v2_cad_printable_dog_figurine` | 99.5 ✓ | **99.8 ✓** | 99.0 ✓ | -0.8 | -0.3 |
| 25 | `v2_prose_sbir_deslop_rewrite` | 96.8 ✗ | 97.6 ✗ | **97.7 ✓** | +0.1 | -0.8 |
| 26 | `v2_re_state_machine_decomp` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 27 | `v2_slides_sbir_pitch_deck` | 91.7 ✗ | 89.5 ✗ | **95.0 ✗** | +5.5 | +2.2 |
| 28 | `v2_swe_multi_file_async_bugfix` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 29 | `v3_bijan_gta_sandbox` | 83.4 ✗ | **96.7 ✗** | — | — | -13.3 |
| 30 | `v3_bijan_tony_hawk_skatepark` | 88.9 ✗ | **94.6 ✓** | — | — | -5.6 |
| 31 | `v3_cad_organic_blender_sculpture` | 96.6 ✓ | **97.2 ✓** | — | — | -0.6 |
| 32 | `v3_cad_osm_city_reconstruction` | **95.2 ✓** | 82.9 ✗ | — | — | +12.2 |
| 33 | `v3_cad_pro_mechanical_reconstruction` | 98.4 ✓ | 98.3 ✓ | — | — | +0.1 |
| 34 | `v3_cad_real_broken_bracket_re` | 70.3 ✗ | **94.4 ✓** | 0.0 ✗ | -94.4 | -24.1 |
| 35 | `v3_control_homeostatic_regulator` | 54.1 ✗ | **98.0 ✓** | 78.5 ✗ | -19.6 | -44.0 |
| 36 | `v3_math_nonllm_network_perturbation` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 37 | `v3_n64_dual_zbuffer_portals` | **91.2 ✗** | 80.3 ✗ | — | — | +10.8 |
| 38 | `v3_space_orbital_slingshot_sim` | **96.0 ✓** | 73.0 ✗ | — | — | +23.0 |
| 39 | `v3_stats_paper_repro_audit` | 97.0 ✗ | **97.8 ✓** | — | — | -0.8 |
| 40 | `v4_agent_epistemic_flaky_dataroom` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 41 | `v4_dsp_sensor_fusion_and_ecg` | 94.5 ✓ | **97.1 ✓** | — | — | -2.6 |
| 42 | `v4_longctx_state_amendment_ledger` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 43 | `v4_perf_query_engine_optimization` | **100.0 ✓** | 97.9 ✓ | — | — | +2.1 |
| 44 | `v4_swe_legacy_schema_migration` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 45 | `v4_sys_broken_stack_and_security_audit` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 46 | `v4_ui_evidence_explorer_app` | **98.5 ✓** | 96.8 ✓ | — | — | +1.8 |
| 47 | `v4_vision_scanned_clinical_packet` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 48 | `v5_3d_astra_architectural_courtyard` | 100.0 ✓ | 100.0 ✓ | 100.0 ✓ | 0.0 | 0.0 |
| 49 | `v5_cad_gimbal_print_in_place_assembly` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 50 | `v5_lh_polyglot_engine_maintenance` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 51 | `v5_lh_portal_pipeline_evolution` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 52 | `v5_research_unprompted_clinical_audit` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 53 | `v5_svg_isometric_hardware_cutaway` | 100.0 ✓ | 100.0 ✓ | 95.0 ✗ | -5.0 | 0.0 |
| 54 | `v5_svg_nature_multi_panel_figure` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |
| 55 | `v5_ui_astra_design_studio_workspace` | 100.0 ✓ | 100.0 ✓ | — | — | 0.0 |

---

## 4. OpenRouter Spend Accounting

- **Proxy-logged runs (Track A rerun + 55-task Track B, `work/or_proxy_requests.jsonl`):**
  - 2,718 total requests (`2,699` HTTP 200, `19` non-200) — 100% routed to `Tencent` (`fp8`, `allow_fallbacks: false`).
  - `168,936,624` prompt tokens (`164,154,176` cached = **97.2% prefix cache hit**), `2,383,800` completion tokens.
  - **Exact logged cost:** **`$0.7485`**.
- **Direct OpenRouter Computer-Use runs (`hy41_openrouter.json` 102-sample + `full_hy41_openrouter.json` 1,272-sample):**
  - `3,583,688` total tokens on the 1,272-sample run (+ ~290k tokens on the 102-sample run) ≈ **`~$0.15`**.
- **Combined Campaign Spend:** **`~$0.90`** (well under 4% of the `$25.00` budget cap).

---

## 5. Recommendation

1. **Proceed with local Hy4.1 Flash (`PP=2 (25,17)`) bringup on the 2x A100 80GB.** At `220B/12B` active parameters, Hy4.1 Flash matches Official DeepSeek-V4.1-Flash 1214 across our 55-task agentic benchmark (`96.83` vs `97.38`), sweeps Biomedical & Clinical (`99.7` avg, `100.0` on MR/Coloc LD trap and Simpson's mixed effects) and Reverse Engineering (`100.0`, `6/6`), and delivers **2.0x GUI visual grounding accuracy (`85.22%` vs `42.69%`)** over local Modcall V2 FITQ 1.0.
2. **Two harness adaptations are required before putting local Hy4.1 Flash in front of production agents:**
   - **Coordinate normalization & tool forcing for Computer-Use:** Rescale `[0..1000]` predictions to pixel space `(x * W / 1000, y * H / 1000)` and enforce `tool_choice="required"` (or low/medium reasoning) on vision tool turns to eliminate the 27.3% `no_tool_call` drop rate.
   - **Cap reasoning effort on single-turn coding:** Avoid unconstrained `effort=high` on short single-turn code generation where Hy4.1 burns >32k thinking tokens on 55% of HumanEval problems (despite 100% accuracy when it finishes).
3. **Keep Modcall V2 FITQ 1.0 as the fast local baseline for non-vision coding/control tasks** if local Hy4.1's `PP=2` decode speed or quantization sensitivity trails Modcall V2's `116.8 tok/s` decode / `120.5k tok/s` cached prefill / `100%` Track A Reasoning.
