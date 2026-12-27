# Computer-use preservation audit: personalized FITQ 2.0 conversion of DeepSeek-V4.1-Flash-1214

Date: 2026-12-27. fitq source read-only at `ubuntuserver.local:/home/alex/work/fitq` (branch `fitq-2.0.1-dsv41-opt`, HEAD `c36cae3`).
Scope: decide whether the planned personalized conversion (`personalize/run_dsv41_fitq2_convert.sh`) can hurt computer-use
(screenshot in, click coordinates / tool calls out), and add protection plus a ship gate.
Constraints I kept to: no GPU kernels, no service stop or restart, no conversion. The only GPU-side work was 162 inference requests
at concurrency 1 to the live endpoint, plus CPU-only `fitq plan` / `fitq convert --dry-run` and header-only safetensors reads.

## Bottom line

| Question | Answer |
|---|---|
| Can fitq calibrate on images? | **No.** Calibration is `int64` token ids only, images are scrubbed out of sessions, and the DSV4.1 calibration router uses `ffn.gate.bias` only. `bias_vl` is loaded but never used. |
| Can fitq protect specific (vision) experts during a personalized build? | **No per-expert mechanism is exposed.** `--width-map` (per-expert) is rejected together with `--personalize` and with `--bpw`. `--protect` skips routed experts. The per-expert floor hook `_floor_expert_widths` is internal only. |
| What protection *is* available? | A **global routed-expert floor** through `--role-widths experts=fq1p5,...,fq6`. It works with `--personalize --bpw 1.95` in plan and dry-run, and it is **budget-neutral** (text GPU VRAM 128.297 GiB with or without it). Now the default in the script (`--expert-floor fq1p5`). |
| Can personalization strength be reduced from the CLI? | **No.** gamma/beta/blend have no flags. The defaults are reserve-floor personalization (general damage ≤ +15%), personal weight 1.0 above the floor, and a 25% personal H_in/H_out blend. Only source edits change them. |
| Is `--heal`'s general guard text-only? | **Yes.** Heal trains `s_row` on 100% personal text and guards with general-text KL (≤ +0.5%). Nothing checks vision. |
| Baseline (production Modcall V2) | ScreenSpot-v2 grounding **37.25%** (38/102), tool-call validity **100%** (30/30), tool+args correct **96.67%**, vision click-tool hit **40.0%** (12/30). |

## 1. fitq source findings (file:line in `/home/alex/work/fitq/fitq/`)

### 1a. Multimodal calibration: none

- `text/ingest.py:18` calibration output is `tokens.pt` (`int64 [rows, seq_len]`) plus a manifest. There is no pixel or embedding input path.
- `text/session_hygiene.py:141` lists `_IMAGE_BLOCK_TYPES = {"image","image_url","input_image"}`, and `:214` `scrub_base64_and_images()` swaps
  images for text placeholders. `text/session_parsers.py:604,642,723,1241,1329` drop image blocks in every session parser
  (`omitted_images` counters).
- `convert/families/deepseek_v41.py:604-618`: the DSV4.1 router used during sensitivity and H_out capture selects experts with
  `topk(scores + self.bias)`. `:633` declares `bias_vl`, and `:808,1113,1126,1185` only load it (`optional_zeros`) and pass it through.
  **Every calibration token is routed the text way.** Fisher, frequency and H_in/H_out statistics for routed experts
  therefore describe text routing only.
- Bundled general pack (`text/default_calib.jsonl.gz`, domain weights equal per `text/schema.py:142`) holds agentic 491, chat 472, code 550,
  multilingual 802, structured 612, stem 161, raw_anchor 123 records. About 1,265 records contain tool-call-like JSON, so **text-side
  tool-call formatting is represented in the general pack**. Visual grounding is not.

### 1b. Floors and protection

| Mechanism | Where | Usable for vision experts in a personalized build? |
|---|---|---|
| `--protect auto/on/off` | `convert/cli_args.py:386-392`, `budget/automap.py:1219-1238` | No. It promotes tiny every-token tensors to exact and puts a 4-bit floor on every-token dense tensors. Routed experts are skipped (`if u.is_expert ... continue`, `automap.py:1238`). |
| `--width-map FILE` (`qf-widthmap/1`, per-expert keys `...experts.17.down`) + `--allow-split-groups` | `convert/widthmap.py:1-35`, `convert/cli_args.py:380-385`, `quantize.py:1272-1286` | **Rejected**: `budget/solver.py:334` ("--width-map cannot be combined with --size or --bpw") and `:356` ("--personalize ... cannot be combined with fixed --bits or --width-map"). I confirmed both on a CPU dry-run. It only works for a *non-personalized* build with a hand-made full map. |
| `--role-widths experts=W1,W2,...` | `quantize.py` advanced flags; flows into the `plan_map` stage config | **Yes, but global only.** It restricts the widths allowed for every routed expert. I ran a dry-run with `--bpw 1.95 --personalize ... --role-widths experts=fq1p5..fq6`: stages are `ingest, sensitivity, ingest_personal, sensitivity_personal, plan_map, blend_personal_calib, blend_hout, convert, verify, heal`, and `plan_map.config.role_widths` carries the restriction. `fitq plan` says PASS, predicted 1.951 bpw, `text_gpu_vram_gib` 128.297 (identical to the run without it). |
| `_floor_dense_widths` / `_floor_expert_widths` | `budget/automap.py:968-970,1457,1527,1761-1762` | No CLI. Used internally by reserve-floor personalization (`budget/modes.py:369-376`) to keep each unit at or above the general-only allocation. This is the right hook for a per-expert vision floor, but it needs a fitq source patch. |
| `--sensitivity DIR`, `--hout DIR` (precomputed) | `quantize.py` advanced flags | Could feed doctored sensitivity tables (for example, inflating Fisher for chosen experts). That is a source-level hack, not a supported mechanism, so I don't recommend it. |
| `expert_safe_floor` | `budget/modes.py:448-460,485-488` | Turned on automatically for `--max-expert-codes 2/3` (it shows as `expert_safe_floor: true` in the dry-run). It is a generic cold-expert guard, not modality-aware. |

### 1c. Personalization strength

- `budget/modes.py:9-11,38-45`: Unified Convex objective `(1-γ)·F_gen + γ·F_pers`, default `γ = 0.85`
  (`DEFAULT_PERSONAL_LAYER_WEIGHT`), per-expert `β = 0.25`, reserve tolerance 15%, Hessian blend 0.25, reliability shrinkage
  thresholds of 32 rows / 32,768 tokens (`effective_personal_gamma`, `:49-125`). The pack has 289 rows, so γ is **not** shrunk.
- In the default `fitq convert --personalize` path, `quantize.py:1607-1608` sets `personal_reserve_tol_pct` (15%) whenever
  `personal_layer_weight` is unset, which is always the case because no CLI flag sets it. That sends `automap.generate` to
  `generate_with_reserve_floor` (`budget/modes.py:304-384`). It bisects a *general-only* allocation at a lower bpw whose
  general-text damage proxy is ≤ 1.15× the full general allocation, then floors every unit at that allocation and spends the
  remaining "reserve" bits with `personal_layer_weight = 1.0` (`:372`). So general text is protected (within +15% proxy damage),
  and *within* the reserve, allocation is 100% personal.
- H_in/H_out: `quantize.py:1096-1113` adds `blend_personal_calib` (`text/personal_blend.py:28`, `DEFAULT_PERSONAL_BLEND_FRAC = 0.25`) and
  `blend_hout`. `build_personal_blend_stage(blend_frac=...)` (`budget/modes.py:705-725`) takes a parameter, but `quantize.py` calls it
  with the default and there is no CLI flag.
- **No CLI flag reduces γ, the reserve tolerance or the blend fraction.** Reducing them takes a fitq patch, for example threading
  `personal_reserve_tol_pct` and `blend_frac` from new flags. In the reserve-floor design the main lever is the reserve tolerance:
  lower it from 15% toward 5% and personal data gets fewer bits to move.

### 1d. `--heal` guard

- `heal/engine.py:3-8`: heal trains only FP32 `s_row` row scales (+0 B) by forward-KL distillation against the BF16 teacher. That
  includes routed-expert scales (`ex.delta_gu/delta_dn`, `:761-765`).
- With `--personalize`, `quantize.py:1361-1363` trains heal on `personal_text_dir` only and sets
  `guard_text_dir = effective_text_dir` (the general text pack). `heal/engine.py:100-101,1241-1245,1338-1342` rejects steps whose
  guard KL rises more than +0.5%. **Both training and guard are text-only.** Row scales of experts that image tokens use can drift
  freely as long as text KL holds. Mitigation already in the pipeline: `pre_personal_heal_rollback.safetensors` is written next to
  the output, so a failed computer-use gate can be answered by rolling back the heal instead of reconverting.

## 2. Router-bias analysis (BF16 base, CPU, header + router tensors only)

Script: [`personalize/analyze_vision_router_bias.py`](../../personalize/analyze_vision_router_bias.py). Results:
`/data/fitq2_real_test/computer_use_eval/router_bias_analysis_top{8,16,24,48}.json`, plus floor overlays
`vision_floor_overlay_top*_fq2.json` (qf-widthmap-style; only usable in non-personalized builds, see 1b).

Model: 40 MoE layers × 384 routed experts, top-6, `sqrtsoftplus`, `noaux_tc`. Every layer has both `bias` and `bias_vl`.

| Statistic (per layer, min / mean / max) | Value |
|---|---|
| corr(`bias`, `bias_vl`) | −0.45 / **−0.05** / +0.76 |
| std(`bias_vl − bias`) / std(`bias`) | 0.70 / 1.69 / 3.22 (text bias std ≈ 0.035, vision ≈ 0.045–0.10) |
| overlap of top-48 by `bias` vs top-48 by `bias_vl` | 0 / **1.2** / 6 of 48 |
| experts with z(`bias_vl − bias`) > 2 | 3 / 11.9 / 20 |
| experts with z > 3 | 0 / 4.4 / 11 |
| share of positive Δ-mass in top-8 / top-24 / top-48 | 20% / **42%** / 64% (mean) |

Joined with the real text-calibrated 2.60 bpw manifest (`/data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json`):

| Expert set (24/layer = 960 experts) | Mean expert bpw in 2.60 build | Experts below fq2 |
|---|---|---|
| all experts | 2.555 | 1,875 of 15,360 (12.2%) |
| top-24 by `bias_vl − bias` | 2.741 | 90 |
| top-24 by `bias − bias_vl` | 2.559 | 120 |
| top-24 by `bias_vl` | 2.644 | 104 |
| top-24 by text `bias` | 2.518 | 123 |

corr(width, text `bias`) = −0.25 and corr(width, `bias_vl − bias`) = +0.22 (layer means).

**How to read this.** Under DeepSeek's aux-loss-free balancing (`noaux_tc`), each bias is a load-balancing compensator. It is raised for
experts whose raw gate scores under-select them in that modality. So `bias_vl − bias` large means vision tokens' raw affinity for
the expert is *low* and the vision bias boosts it. It does **not** mean "vision expert". The data fits this: the Δ-ranked set got
*more* bits than average in the text build because it overlaps text-popular experts (low text bias). The two modalities do push
nearly disjoint expert sets to the top-k boundary (1.2/48 overlap). Bias tensors alone cannot rank experts by vision importance:
that needs image-token route counts.

### Proposed protection set and VRAM cost

GiB per expert per +1 bpw = 63.3 GiB / (40 × 384) = **0.00412 GiB** (all 3 matrices, 35.4 M params).

| Option | How in fitq | Cost |
|---|---|---|
| **A (implemented, default): global routed-expert floor fq1p5** | `--role-widths experts=fq1p5,...,fq6` (`--expert-floor fq1p5`) | **0 GiB/GPU extra.** Budget-neutral: fitq re-balances within 1.95 bpw (dry-run text VRAM 128.297 GiB unchanged). The quality cost is bits moved from other units. For reference, applying this floor to the 2.60 manifest would have needed 1.61 GiB total (0.80 GiB/GPU) of re-allocated bits. |
| A′: global floor fq1p75 | `--expert-floor fq1p75` | Also budget-neutral. It squeezes the remaining allocation harder at 1.95 bpw. Run `--dry-run` first and check that `[plan] PASS` holds. |
| A″: global floor fq2 | `--expert-floor fq2` | Probably infeasible or near-uniform at 1.95 bpw: the average expert width would have to be ≥ 2.0 while dense parts also take bits. 2.37 GiB/GPU of re-allocation even at 2.60. Not recommended for dspark-1p95. |
| B: targeted top-24/layer (both tails of z(Δ), 12 + 12) at ≥ fq2 | Needs a fitq patch (expose `_floor_expert_widths`) or a non-personalized `--width-map` build | Expected 0.11 GiB/GPU (2.60-manifest deficit, top-24 by Δ: 0.213 GiB total). Worst case 1.98 GiB/GPU if all 960 experts sat at fq1. Not budget-neutral via width-map: it comes out of the 3.2–4.2 GiB/GPU KV headroom. |
| C (best, needs a maintenance window): measured vision set | Serve with vLLM's routed-expert return (the response schema already carries `"routed_experts": null`, so it is off in prod) and run the ScreenSpot images through. Rank experts by image-token load ÷ text-calibration load, then floor the top set via a fitq patch. | Same as B, but the set is evidence-based instead of a bias proxy. Needs a service restart, so it waits for Alex. |

My recommendation is A now, then C before any targeted floor. B on bias proxies alone is not well-founded (see "How to read this").

## 3. Eval harness

[`tests/eval_computer_use.py`](../../tests/eval_computer_use.py), standard library only. It talks to any OpenAI-compatible `/v1/chat/completions`
at concurrency 1, temperature 0, seed 0, and a configurable `reasoning_effort` (default `none`; keep it identical across runs).

- **Data**: OS-Copilot/ScreenSpot-v2 (Apache-2.0), 102 samples, 17 per stratum (desktop, mobile, web × text, icon), seed 20261226.
  Fetched by HTTP range reads from the 1.33 GB image zip (95 MB of images on disk):
  `/data/fitq2_real_test/computer_use_eval/screenspot_v2_subset/{samples.jsonl,images/,SOURCE.txt}`. bbox is converted
  `[x,y,w,h]→[x1,y1,x2,y2]`; all 102 fall inside their image. No private screenshots are used.
- **grounding**: screenshot plus instruction, reply as JSON `{"x","y"}` in pixels. A hit means the point is inside the bbox. Parse-fail rate is recorded,
  and so is a diagnostic hit rate under the 0–1000-normalized convention. Pixel is the model's convention here:
  median pred/center ratio 0.99 (x), 0.94 (y).
- **tool_text**: 30 synthetic prompts against a `click / type_text / scroll / key / screenshot` schema. Scored on valid tool-call JSON,
  correct tool, and correct key args (coordinates within ±3 px, text substring, direction, key combo).
- **tool_vision**: 30 screenshots from the subset with "Click on: …" and the same tools. A hit means the `click` tool was called with (x, y) inside the bbox.
- `gate` subcommand: compares candidate to baseline JSON (thresholds below).

## 4. Baseline: production Modcall V2 (FITQ 1.0), 2026-12-27

Endpoint: `http://127.0.0.1:8012/v1` (switcher in front of `deepseek-hosted`, vLLM 0.35.0 TP=2), model `deepseek-v4.1-flash`, no auth header.
Results: `/data/fitq2_real_test/computer_use_eval/baseline_modcall_v2.json` (+ `.log`). 162 requests, about 1.7 min, 0 errors.

| Metric | Value |
|---|---|
| Grounding accuracy (n=102) | **37.25%** (parse fail 0%) |
| by stratum | desktop/icon 52.9, desktop/text 41.2, mobile/icon 41.2, mobile/text 35.3, web/text 41.2, **web/icon 11.8** |
| Tool-call valid JSON (text, n=30) | **100%** |
| Correct tool / correct args (text) | 96.67% / 96.67% (one miss: "copy selected text" → `screenshot` instead of `key ctrl+c`) |
| Vision click-tool: valid / click called / hit (n=30) | 100% / 100% / **40.0%** |
| Mean grounding latency | 0.68 s |

Caveat: n=102 gives a binomial SE of about 4.8 points, so a 3-point gate on this subset alone is within noise. Decoding is deterministic
(temp 0), so baseline vs candidate is a paired comparison. For the final ship decision, refetch with `--n 1272` (full ScreenSpot-v2,
SE ≈ 1.4 points, about 15 min at concurrency 1) and rerun the baseline the same way.

## 5. Recommendations

### Implemented in `personalize/run_dsv41_fitq2_convert.sh`

1. **`--expert-floor CODE` (default `fq1p5`)** → `--role-widths experts=CODE,...,fq6`, passed identically to `fitq plan` and
   `fitq convert`. `--expert-floor none` restores the old behavior. Dry-run PASS: predicted 1.951 bpw, text VRAM 128.297 GiB,
   live estimate 74.60–75.58 GiB/GPU (unchanged).
2. **Computer-use gate wiring**: the preflight checks for the baseline JSON (and prints the capture command if it is missing), and notes that heal is
   text-only with the rollback file as fallback. On completion it writes `$OUT_DIR/CU_GATE_PENDING.txt` with the exact serve → eval → gate steps,
   and the final log line says "CU gate pending". This adds no GPU work and changes no services.

The deployed copy at `ubuntuserver.local:/home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh` was **not** overwritten. I tested a copy at
`/home/alex/work/fitq_cu_audit/run_dsv41_fitq2_convert.sh`. Sync the worktree version before the live run.

### Documented only (fitq doesn't support them without source changes)

3. **Computer-use text slice in the personal pack.** Add about 40–60 synthetic, public computer-use agent transcripts (tool schemas like the harness's,
   multi-turn click/type/scroll/screenshot with observations as text) under a `computer_use` category. That makes personal Fisher count
   tool-call tokens. It needs a `build_personal_pack.py` source and a rebuilt pack and receipt. Low priority: the general pack already has 491 agentic
   records and the reserve floor protects general damage within 15%.
4. **Reduce personalization strength** (fitq patch): expose `--personal-reserve-tol` (default 15 → try 7.5) and `--personal-blend-frac` (0.25 → 0.15).
5. **Per-expert vision floor** (fitq patch): accept a user floor map in `generate_with_reserve_floor` and merge it with `max()` into
   `_floor_expert_widths`. Feed it the *measured* vision set (option C), not bias proxies.
6. **Image-aware calibration** (fitq patch, larger): route calibration image tokens with `bias_vl` through the ViT path. This is out of scope for this build.

### Ship gate (`python3 tests/eval_computer_use.py gate --baseline … --candidate …`)

The new build, served with the same vLLM image and flags, `reasoning_effort=none`, same subset, must meet all of:

| Check | Threshold |
|---|---|
| Grounding accuracy | ≥ baseline − **3.0** pts (use the full 1,272-sample set for the final decision) |
| Grounding parse-fail | ≤ baseline + 2.0 pts |
| Vision click-tool hit | ≥ baseline − **5.0** pts |
| Text tool-call valid JSON | **100%** (absolute) |
| Text tool + args correct | ≥ baseline − 3.4 pts (≤ 1 extra miss of 30) |

If it fails: (1) roll back the heal (`pre_personal_heal_rollback.safetensors`) and re-gate; (2) rebuild with `--expert-floor fq1p75`
or `--profile nodspark-2p10` (more bits); (3) build without `--personalize`.

## Artifacts

- `/data/fitq2_real_test/computer_use_eval/baseline_modcall_v2.json`, `.log`, `baseline_run.stdout`
- `/data/fitq2_real_test/computer_use_eval/router_bias_analysis_top{8,16,24,48}.json`, `vision_floor_overlay_top{8,16,24,48}_fq2.json`
- `/data/fitq2_real_test/computer_use_eval/screenspot_v2_subset/`
- Worktree: `tests/eval_computer_use.py`, `personalize/analyze_vision_router_bias.py`, `personalize/run_dsv41_fitq2_convert.sh` (modified)
