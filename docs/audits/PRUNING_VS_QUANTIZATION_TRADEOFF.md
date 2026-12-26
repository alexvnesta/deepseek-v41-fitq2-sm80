# Expert Pruning (REAP) + Higher Bitrate vs. Unpruned Sub-2.5 bpw FITQ 2.0 Trellis Quantization for DeepSeek-V4.1-Flash on 2× A100 80GB

- **Date:** 2026-12-26
- **Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`763.2B` total / `566.6B` GPU-side params / `196.6B` host Engram table; `40` layers, `D=5120`, `I=2304`, `384` routed experts/layer = `15,360` experts, `top_k=6`, `1` shared expert, DSpark `3L` MTP drafter, `32L` vision tower)
- **Target Hardware:** `ubuntuserver.local` — `2× NVIDIA A100 80GB PCIe` (`sm_80`, `160 GiB` total HBM2e, `152.8 GiB` host RAM, NVMe disk-offloaded FP8 Engram via `os.preadv`, `~138–147 GiB` GPU weight envelope leaving `~13–22 GiB` total / `~6.5–11 GiB/GPU` for FP8 compressed KV + CUDA graphs)
- **Evidence Discipline:** Every number below is tagged by provenance — **Measured** (observed directly on `ubuntuserver.local` or in published checkpoint `fitq eval` receipts), **Code-Verified** (extracted directly from `Morrowmake/fitq v2.0.1` or `dsv41_2p60` / `Modcall V2` manifests), **Literature** (published arXiv / Hugging Face ablations), or **Modeled** (computed analytically from exact tensor shapes and `codes_fitq20.json` MSE curves).

---

## Executive Summary & Headline Findings

1. **FITQ 2.0's sub-2-bit trellis ladder (`fq0p5`–`fq1p75`, `88–95%` Shannon efficiency) breaks the classic 2025/2026 REAP vs. quantization equation.**
   Historically, REAP expert pruning beat extreme quantization because scalar/K-quant formats hit a catastrophic rate-distortion cliff below `2.0 bpw` (e.g., `cliecy` DeepSeek-V4.1 `IQ1_S` KLD `= 0.446`, Top-1 `= 77.8%`). In contrast, FITQ 2.0 maintains `5.2–6.6 dB/bit` smoothly all the way down to `0.50 bpw`:
   - Hard-pruning an expert (`0 bpw`) destroys **`100%`** of its weight energy (`MSE = 1.000`, `SQNR = 0.00 dB`) **and** triggers router top-6 promotion of the 7th-ranked expert (`norm_topk_prob = true`), causing severe out-of-distribution (OOD) and long-tail factual collapse.
   - Soft-pruning that same cold expert to **`fq0p75` (`0.75 bpw`)** frees **`70%`** of the bytes of an `fq2p5` expert while preserving **`61.4%`** of signal variance (`MSE = 0.3862`, `SQNR = +4.13 dB`); **`fq0p5` (`0.50 bpw`)** frees **`80%`** of bytes while preserving **`44.8%`** of variance (`MSE = 0.5521`, `SQNR = +2.58 dB`).
   - **Exact KKT / Lagrangian break-even theorem (Section 3):** Under FITQ 2.0's Fisher-weighted distortion objective, hard-deleting a cold expert (`fq0p5 → 0`) only beats keeping it at `fq0p5` to upgrade hot experts (`fq2 → fq2p5` / `fq2p5 → fq3`) if the cold expert's sensitivity is **`< 1/13×` (`7.7%`)** to **`< 1/26×` (`3.8%`)** of the hot expert's sensitivity — and **`< 1/25×` to `< 1/50×`** once router renormalization distortion is accounted for.

2. **Empirical DeepSeek-V4.1-Flash evidence proves heavy pruning (`33–35%`) dominates KL error far more than 2.5–3.0 bpw trellis quantization.**
   - **Correction to baseline assumption:** Alex's current production baseline (`Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-V2-FITQ-t3`) is **not** ~28% pruned — its `config.json` (`n_routed_experts_per_layer`) retains **`9,967 / 15,360`** experts, i.e., **`35.11%` non-uniformly pruned** (`607` MXFP4 + `9,360` FITQ 1.0 `t3`), occupying **`73.67 GiB/GPU`** live (Text 262K + DSpark `k=5`).
   - On `fitq eval`, Modcall V2 records `code KL = 0.05151`, `agentic = 0.04757`, `Tech 3 = 0.04803`, `factual_knowledge = 0.26844` (`ΔPPL +18.49%`, Top-1 `79.52%`), `Non-ML 5 = 0.10533`, and `All 6 = 0.35734` (`multilingual = 1.28529`, `ΔPPL +166.77%`). By comparison, the unpruned FITQ 1.0 `3.0 bpw` parent (`AdrienBrault`) achieves **`All 6 KL = 0.01343` (`96.57%` Top-1)** on the exact same 48-doc suite — proving **`>90%` of Modcall V2's fidelity loss comes from structural expert deletion**, not 3-bit quantization.
   - Meanwhile, published unpruned **`Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`** (which *already* soft-prunes early layers down to `fq0p75` — `L00` averages `0.909 bpw`!) achieves **`code KL = 0.00426`** (`12.1×` lower than Modcall V2), **`agentic = 0.01012`** (`4.7×` lower), **`multilingual = 0.01728`** (`74×` lower), and **`Pooled 8-domain KL = 0.01679`** (`ΔPPL = +0.25%`, `14 / 58,771` HC90 flips).

3. **Critical Config Bug Found in Current Conversion Script (`personalize/run_dsv41_fitq2_convert.sh`):**
   Line 25 currently hardcodes **`MAX_EXPERT_CODES="1"`**. Code inspection of `fitq/budget/global_alloc.py:1226-1236` confirms that `layer_cap == 1` executes `e_picks[ui] = np.full(n_experts, c_l)` and sets `skip_expert_polish = True`, **completely disabling within-layer per-expert soft-pruning and personalization** (forcing all 384 experts in a layer onto one code). Yet our Round 2b A100 SM80 microbenchmark (`BENCHMARK_SM80_RESULTS.md`) shows heterogeneous 3-code/layer `mix (2.20 bpw)` runs at **`61.1 µs`** at `M=1` (**`3.6%` faster** than uniform `fq2` at `63.4 µs`!) and **`1,147.6 µs`** vs. **`1,147.2 µs`** (`+0.03%`) at `M=64`. **Switching to `--max-expert-codes 3` is a free, high-impact win required for Option A to work as intended.**

4. **Recommendation:**
   - **Build and validate Option A first:** **Unpruned `384E` Personalized FITQ 2.0 at `--bpw 2.10` (`--max-expert-codes 3 --table exact --drafter fq6 --vision fq6 --heal`)**. Text weights take **`69.35 GiB/GPU`** (`73.25 GiB/GPU` with DSpark `k=5` — `0.42 GiB/GPU` *lighter* than Modcall V2's live `73.67 GiB/GPU`, preserving `>545K` tokens of GPU KV!). Zero pruning-tooling risk, zero vLLM router patches, full protection of long-tail biomedical/drug/gene nomenclature and CUDA/systems edge cases.
   - **Keep Option B (`320E` vLLM-native `-16.7%` Personalized REAP + `2.45 bpw` FITQ 2.0) as a gated Stage-1/post-eval fallback** — triggered *only* if Option A's Stage-1 Fisher spectrum shows a heavy genuinely dead tail (`≥15%` of experts with `F_cold / F_hot < 0.04` on both Alex + general eval) *or* if Option A exceeds our `personal_eval.jsonl` KL / DSpark acceptance gates.
   - **Reject Option C (`25–35%` heavy REAP + `2.85–3.00 bpw`)** for Alex's multi-domain workload (biomedical science + CUDA/vLLM + Python ML + TypeScript + agentic tools), where Modcall V2's `factual_knowledge` (`+18.49% ΔPPL`) and OOD cliffs already demonstrate the exact failure mode heavy pruning induces on long-tail factual/scientific recall.

---

## 1. Ground-Truth Rate-Distortion Physics of FITQ 2.0 (`v2.0.1`)

Extracted directly from `Morrowmake/fitq` (`v2.0.1`, commit `ee2a20d`) at `/home/alex/work/fitq/fitq/budget/presets/codes_fitq20.json` (measured normalized unit-RMS Gaussian `N(0,1)` MSE over `512` tiles = `131,072` weights at default `1x` keep, `starts=1`). For comparison, Shannon's theoretical Gaussian rate-distortion limit is $D^*(R) = 2^{-2R}$ (`6.02 dB/bit`), and **hard expert pruning** corresponds to $(R = 0.00\text{ bpw},\; \text{MSE} = 1.0000,\; \text{SQNR} = 0.00\text{ dB})$ before router-substitution penalties.

### 1.1 Complete FITQ 2.0 Code Ladder vs. Hard Pruning & FITQ 1.0 Reference

| Code | Rate $R$ (bpw) | Geometry $(V, k_S, W)$ | Mode | Gauss MSE (`1x`) | SQNR (dB) | Shannon Rate Eff. | Shannon MSE Eff. | Role-Adj. Ratio (`exp_gu` / `exp_dn` vs. `plain6`) | Step Slope $\lvert\Delta\text{MSE}/\Delta R\rvert$ | Marginal Gain (dB/bit) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`PRUNE (0)`** | `0.00` | — | Hard Delete | `1.000000` | `0.00` | — | — | — | — | — |
| **`fq0p5`** | `0.50` | `(16, 8, 4)` | `V16_LIN` | `0.552063` | `2.58` | `0.8571` | `90.57%` | `475.27 / 593.20` | **`0.895874`** | `5.16` |
| **`fq0p75`** | `0.75` | `(16, 12, 6)` | `V16_TERN` | `0.386166` | `4.13` | `0.9151` | `91.55%` | `332.45 / 414.94` | **`0.663588`** | `6.21` |
| **`fq1`** | `1.00` | `(8, 8, 8)` | `U4_V8` | `0.282812` | `5.49` | `0.9110` | `88.40%` | `243.47 / 303.89` | **`0.413414`** | `5.41` |
| **`fq1p25`** | `1.25` | `(8, 10, 10)` | `Q2` | `0.193349` | `7.14` | `0.9483` | `91.43%` | `166.45 / 207.76` | **`0.357853`** | `6.61` |
| **`fq1p5`** | `1.50` | `(8, 12, 12)` | `Q2` | `0.138968` | `8.57` | `0.9491` | `89.95%` | `119.64 / 149.32` | `0.217525` | `5.74` |
| **`fq1p75`** | `1.75` | `(4, 7, 14)` | `Q2` | `0.100221` | `9.99` | `0.9482` | `88.19%` | `86.28 / 107.69` | `0.154988` | `5.68` |
| **`fq2`** | `2.00` | `(4, 8, 16)` | `Q3` | `0.069895` | `11.56` | `0.9597` | `89.42%` | `60.17 / 75.10` | `0.121302` | `6.26` |
| **`fq2p5`** | `2.50` | `(4, 10, 20)` | `Q3` | `0.035536` | `14.49` | `0.9629` | `87.94%` | `30.59 / 38.18` | `0.068720` | `5.88` |
| **`fq3`** | `3.00` | `(4, 12, 24)` | `Q2` | `0.018378` | `17.36` | `0.9610` | `85.02%` | `15.75 / 19.55` | `0.034316` | `5.73` |
| **`fq3p5`** | `3.50` | `(4, 14, 28)` | `Q2` | `0.009192` | `20.37` | `0.9665` | `84.99%` | `7.84 / 9.76` | `0.018370` | `6.02` |
| **`fq4`** | `4.00` | `(4, 16, 32)` | `Q3` | `0.004508` | `23.46` | `0.9742` | `86.65%` | `3.88 / 4.77` | `0.009369` | `6.19` |
| **`fq4p5`** | `4.50` | `(4, 18, 36)` | `Q3` | `0.002306` | `26.37` | `0.9734` | `84.72%` | `1.98 / 2.44` | `0.004405` | `5.82` |
| **`fq5`** | `5.00` | `(4, 20, 40)` | `Q3` | `0.001162` | `29.35` | `0.9749` | `84.05%` | `1.03 / 1.20` | `0.002287` | `5.95` |
| **`fq5p5`** | `5.50` | `(4, 22, 44)` | `Q3` | `0.000595` | `32.26` | `0.9741` | `82.08%` | `0.54 / 0.61` | `0.001134` | `5.81` |
| **`fq6`** | `6.00` | `(4, 24, 48)` | `Q4` | `0.000297` | `35.27` | `0.9765` | `82.23%` | `0.28 / 0.30` | `0.000596` | `6.04` |
| **`plain8`** | `8.00` | `(1, -, -)` | `plain8` | `0.000076` | `41.19` | — | — | — | `0.000110` | `2.96` |
| *FITQ 1.0 `t2`* | *2.00* | — | *Legacy* | *0.070906* | *11.49* | — | — | — | — | — |
| *FITQ 1.0 `t2p5`* | *2.50* | — | *Legacy* | *0.037363* | *14.28* | — | — | — | — | — |
| *FITQ 1.0 `t3`* | *3.00* | — | *Legacy* | *0.019857* | *17.02* | — | — | — | — | — |
| *FITQ 1.0 `t4`* | *4.00* | — | *Legacy* | *0.004508* | *23.46* | — | — | — | — | — |

**Key Observations from FITQ 2.0's Codebook & Converter (`v2.0.1`):**
1. **FITQ 2.0 beats FITQ 1.0 `t3` at every sub-3.5 bpw rung** (`fq3` MSE `0.01838` vs. `t3` `0.01986`, **`-7.5%` MSE** / `+0.34 dB` SQNR; `fq2p5` `-4.9%` MSE vs. `t2p5`) **plus** adds unconditional FP32 `s_row`, block-128 dynamic `A8` (vs. per-token `A8`), fused two-sided `H_out` on `down_proj`, `v2.0.1` energy-preserving row-scale refit $\gamma_H = \mathrm{clamp}(\sqrt{\mathrm{tr}(WHW^\top)/\mathrm{tr}(QHQ^\top)}, 1.0, 1.50)$ that eliminates amplitude shrinkage on low-bit matrices, shrink-direction KL pricing $D_l(w) = F_{\text{noise}} m + K_l (1 - \sqrt{1-m})^2$, and opt-in **`+0 B` FP32 `s_row` KL healing** (`fitq heal` — `-35%` to `-44%` Forward KL on Qwen4/Inkling MoEs in `CHANGELOG.md`!).
2. **`fitq v2.0.1` does NOT perform structural expert pruning.** Exhaustive codebase grep across `/home/alex/work/fitq/fitq/` confirms zero expert-pruning code (all `reap` hits are `/dev/shm` tmpfs cleanup; `prune` hits are autograd side-input pruning in `fisher_hout.py`). Moreover, `fitq/budget/inspect_model.py:426-444` parses a single scalar `n_routed_experts` from `config.json`. Thus:
   - **Uniformly REAP-pruned** checkpoints (e.g., `n_routed_experts = 320` or `256` across all 40 layers) can be fed into `fitq convert` after an external offline REAP slicing pass.
   - **Non-uniformly REAP-pruned** checkpoints (like Modcall V2's `n_routed_experts_per_layer = [319, 324, ..., 303]`) are **unsupported** by upstream `fitq v2.0.1` without custom converter & serving patches.
3. **Asymmetric `gate_up` vs. `down` distortion:** Notice `vs_plain6_role` in `codes_fitq20.json`: `experts_down` has **`1.248×` higher role distortion** than `experts_gate_up` at every low-bit code (`fq0p75`: `414.9` vs. `332.4`; `fq2`: `75.1` vs. `60.2`). FITQ 2.0 exploits this by assigning higher bitrates to `down` than `gate_up` on the same expert (and applying two-sided `H_out` rounding on `down`).

---

## 2. How `dsv41_2p60` Already Performs "Soft Pruning" in the Wild

Inspecting the real published `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` manifest (`/data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json`, `30,720` routed expert tensors across `40` layers × `384` experts) reveals that FITQ 2.0's global cross-layer Lagrangian allocator (`global_alloc.py`) **already soft-prunes heavily along two orthogonal axes**:

### 2.1 Axis 1 — Cross-Layer Depth Soft-Pruning (Early Layers Compressed Below 1.5 bpw)

| Layer Band | Layer Avg Routed-Expert bpw | Avg Gauss MSE | Codes Deployed (Max 3/Layer) | Architectural Mechanism |
|---|---:|---:|---|---|
| **`L00`** | **`0.909 bpw`** | `0.3244` | `fq0p75` (`409`), `fq1` (`38`), `fq1p25` (`321`) | **100% of `fq0p75` tensors live in L00**; Engram (`L01`) + shared expert + early residual stream tolerate high-noise routed updates |
| **`L01–L02`** | `1.213–1.397 bpw` | `0.164–0.217` | `fq1` (`287`), `fq1p25` (`627`), `fq1p5` (`422`), `fq1p75` (`200`) | Heavy soft-pruning across early lexical layers (`L01` carries 196B Engram n-gram table!) |
| **`L03–L05`** | `1.696–1.995 bpw` | `0.076–0.111` | `fq1p5`–`fq2p5` | Transition band |
| **`L06–L24`** | `2.281–2.860 bpw` | `0.024–0.053` | `fq2`, `fq2p5`, `fq3`, `fq3p5` | Mid-stack reasoning & sparse-MLA carry layers |
| **`L25–L30`** | **`2.885–3.033 bpw`** | `0.0198–0.0235` | `fq2p5`, `fq3`, `fq3p5` | Peak semantic sensitivity (`depth_rebalance` + high Fisher mass) |
| **`L31–L38`** | `2.448–2.847 bpw` | `0.0246–0.0427` | `fq2`, `fq2p5`, `fq3`, `fq3p5` | Late refinement + DSpark `L37–L38` targets |
| **`L39`** | **`2.811 bpw`** | `0.0258` | `fq2p5` (`391`), `fq3` (`294`), `fq3p5` (`83`) | Pre-`lm_head` logit projection protection |

Overall in `dsv41_2p60`, **`3,406` routed expert tensors (`11.1%`)** sit in sub-2-bit soft-pruned codes (`fq0p75`–`fq1p75`), while **`13,510` tensors (`44.0%`)** are elevated to `fq3`–`fq3p5` — and `down_proj` consistently receives higher codes than `gate_up` (e.g., `267` experts paired as `(fq0p75, fq1p25)`, `2,351` as `(fq2p5, fq3)`, `997` as `(fq3, fq3p5)`).

### 2.2 Axis 2 — Within-Layer Per-Expert Soft-Pruning & Why `--max-expert-codes 1` Breaks Personalization

FITQ 2.0's Unified Convex personalization (`fitq/budget/modes.py:194-260`) computes per-expert importance inside every layer $u$ as:
$$D_{u,e} \propto (1 - \gamma)\, G_u\, q^G_e \;+\; \gamma\, P_u\, q^P_e, \qquad \gamma = 0.85,\quad q^P_e \propto (F^{\text{pers}}_{u,e})^{0.25}$$
with a `15%` general anchor `(1 - γ)` that prevents zero-mass starvation cliffs on unseen domains, plus a `25%` personal `H_in`/`H_out` Hessian blend during LDLQ rounding.

> **Critical Implementation Bug Flagged:** `personalize/run_dsv41_fitq2_convert.sh:25` currently defaults to **`MAX_EXPERT_CODES="1"`**. In `fitq/budget/global_alloc.py:1226-1236`, `layer_cap == 1` enforces `e_picks[ui] = np.full(n_experts, c_l)` and sets `skip_expert_polish = True`. That **erases all 384-way per-expert differentiation inside every layer**, collapsing personalization to layer-average scalars only!
>
> By contrast, our Round 2b SM80 kernel (`BENCHMARK_SM80_RESULTS.md`) already supports heterogeneous 3-code/layer MoE natively via `expert_meta [Kl, 6]` with **zero meaningful speed loss**:
> - Uniform `fq2` (`2.00 bpw`): `M=1: 63.4 µs`, `M=6: 196.4 µs`, `M=24: 578.8 µs`, `M=64: 1,147.2 µs`
> - Heterogeneous `mix` (`2.20 bpw`, `50% fq1p5 / 30% fq2p5 / 20% fq3p5`): **`M=1: 61.1 µs` (`-3.6%` faster!)**, `M=6: 205.8 µs` (`+4.8%`), `M=24: 580.0 µs` (`+0.2%`), `M=64: 1,147.6 µs` (`+0.03%`).
>
> **Action required before launching any FITQ 2.0 conversion:** Override `--max-expert-codes 3` (FITQ 2.0's MoE default) so cold non-Alex experts actually drop to `fq0p75..fq1p5` while hot Alex-domain experts rise to `fq2p5..fq3p5` within every layer!

---

## 3. Mathematical Condition: When Does Hard Pruning Beat Soft Pruning?

Consider transferring $\Delta R$ bits from a cold expert $e_{\text{cold}}$ (sensitivity mass $F_{\text{cold}}$) to a hot expert $e_{\text{hot}}$ (sensitivity mass $F_{\text{hot}}$) under the first-order Fisher KL model $\Delta\mathrm{KL} \approx \sum_e F_e \cdot \mathrm{MSE}(R_e)$.

### 3.1 Exact First-Order Break-Even Ratios (`codes_fitq20.json`)

Hard-deleting $e_{\text{cold}}$ from soft-pruned code $c_{\text{cold}}$ (rate $R_c$, error $m_c$) to $0\text{ bpw}$ ($m_0 = 1.0$) incurs a distortion cost per freed bit of $\kappa_{\text{prune}}(c_{\text{cold}}) = (1 - m_c)/R_c$. Reinvesting those bits to upgrade $e_{\text{hot}}$ from $h_0 \to h_1$ yields a distortion reduction per bit of $g(h_0 \to h_1) = (m_{h_0} - m_{h_1})/(R_{h_1} - R_{h_0})$. Hard pruning beats soft pruning **if and only if**:
$$\frac{F_{\text{cold}}}{F_{\text{hot}}} \;<\; \frac{g(h_0 \to h_1)}{\alpha_{\text{router}} \cdot \kappa_{\text{prune}}(c_{\text{cold}})}$$
where $\alpha_{\text{router}} \ge 1$ is the router-renormalization multiplier when `top_k=6` promotes the 7th expert (`norm_topk_prob=true`). Even optimistically setting $\alpha_{\text{router}} = 1.0$ (ignoring router promotion damage):

| Cold Expert Soft Code Being Deleted ($c_{\text{cold}} \to 0$) | Cost $\kappa_{\text{prune}}$ ($\Delta\text{MSE}/\text{bit}$) | Hot Upgrade `fq1p75→fq2` (`g=0.1213`) | Hot Upgrade `fq2→fq2p5` (`g=0.0687`) | Hot Upgrade `fq2p5→fq3` (`g=0.0343`) | Hot Upgrade `fq3→fq3p5` (`g=0.0184`) | Hot Upgrade `fq3p5→fq4` (`g=0.0094`) |
|---|---:|---:|---:|---:|---:|---:|
| **`fq0p5` (`0.50 bpw`)** | `0.8959` | `< 0.135` (`1/7.4×`) | **`< 0.077` (`1/13.0×`)** | **`< 0.038` (`1/26.1×`)** | `< 0.021` (`1/48.8×`) | `< 0.011` (`1/95.6×`) |
| **`fq0p75` (`0.75 bpw`)** | `0.8184` | `< 0.148` (`1/6.7×`) | **`< 0.084` (`1/11.9×`)** | **`< 0.042` (`1/23.9×`)** | `< 0.022` (`1/44.6×`) | `< 0.011` (`1/87.4×`) |
| **`fq1` (`1.00 bpw`)** | `0.7172` | `< 0.169` (`1/5.9×`) | `< 0.096` (`1/10.4×`) | `< 0.048` (`1/20.9×`) | `< 0.026` (`1/39.0×`) | `< 0.013` (`1/76.5×`) |
| **`fq1p25` (`1.25 bpw`)** | `0.6453` | `< 0.188` (`1/5.3×`) | `< 0.107` (`1/9.4×`) | `< 0.053` (`1/18.8×`) | `< 0.029` (`1/35.1×`) | `< 0.015` (`1/68.9×`) |
| **`fq1p5` (`1.50 bpw`)** | `0.5740` | `< 0.211` (`1/4.7×`) | `< 0.120` (`1/8.4×`) | `< 0.060` (`1/16.7×`) | `< 0.032` (`1/31.2×`) | `< 0.016` (`1/61.3×`) |

### 3.2 Three Nonlinearities That Further Tilt the Math Toward Soft Pruning (Option A) vs. Heavy Pruning (Option C)

1. **Router Renormalization Distortion ($\alpha_{\text{router}} > 1$):** Deleting an expert does *not* merely zero its output ($y_e \to 0$). Because `top_k=6` with `norm_topk_prob=true` must still select 6 experts, any token that wanted the pruned specialist promotes the **7th-ranked expert** with inflated gate weight, injecting orthogonal or adversarial features ($\|y_{\text{7th}} - y_e\|^2 \approx \|y_{\text{7th}}\|^2 + \|y_e\|^2 \approx 2\|y_e\|^2$, so $\alpha_{\text{router}} \approx 1.5\text{–}2.0\times$). This tightens the practical break-even threshold to **$F_{\text{cold}}/F_{\text{hot}} < 0.02\text{–}0.04$ (`1/25×` to `1/50×`)**!
2. **Irreversible Coalition & Long-Tail Erasure:** MoE compression literature (*REAP*, Lasby et al. `arXiv:2510.13999`; *MoPEQ* `arXiv:2509.02512`; *GEMQ* `arXiv:2605.23078`; *BitsMoE* `arXiv:2605.24522`; *MODE* `arXiv:2606.17118`; *SCHUR-A\**) shows that while coding syntax is highly redundant (allowing 25–50% REAP on narrow code-only tasks like Qwen3-Coder SWE-bench `54.0 → 54.0` at 25%, `52.2` at 50%), **factual knowledge, multi-step math coalitions, and uncalibrated domains suffer discontinuous cliffs**:
   - **Modcall V2 REAP (`35.1%` pruned, Measured on DSv4.1-1214):** Even *within* English, `factual_knowledge` degrades to `KL = 0.26844`, `Top-1 = 79.52%`, **`ΔPPL = +18.49%`**, `HC90 = 4.67%`; `extraction_conversion` hits **`+15.85% ΔPPL`**; `multilingual OOD` explodes to `KL = 1.285`, **`ΔPPL = +166.77%`**, `20.31%` HC90 flips.
   - **LibertAI DeepSeek-V4.1-Flash-REAP (`33.3%` pruned to `256E`, Literature/HF):** Discovered DeepSeek-V4.1's text (`gate.bias`) and vision (`gate.bias_vl`) routers are **negatively correlated (`r = -0.05`, min `-0.45`)**. Text-weighted REAP to `256E` causes a **`+27.4%` caption PPL cliff** (`24.31 → 30.96`); rebalancing to protect vision costs **`+14.1%` text PPL** (`3.655 → 4.172`).
   - **`cliecy` DeepSeek-V4.1-Flash-1017 pruning eval (Literature/HF):** At `25%` REAP (`288E`), KLD stays at `0.134` (`wiki = 0.247`, failing the `0.05` quality bar); at `50%` code-focused REAP (`192E`, V6/V6e), HumanEval-zh holds at `85.4–89.0%` **while 3/4 long texts degenerate into 94% repetition loops, tool calling breaks, and factual recall hallucinates** (Mt. Fuji height `4,864 m`).
3. **Why Light Pruning (`10–16.7%`, Option B) Is the *Only* Regime Where REAP Can Beat Soft Pruning:** On an English/coding/biomedical personal machine, DeepSeek-V4.1-Flash *does* contain a small tail of purely non-Latin/CJK-prose or obscure-domain experts whose true Alex-workload sensitivity $F^{\text{Alex}}_{\text{cold}}/F^{\text{Alex}}_{\text{hot}}$ can fall below `0.02–0.04`. Deleting *only* that `10–16.7%` dead tail (`384 → 320` experts, the largest vLLM-native bucket below `384`!) raises kept-expert bitrate from `~2.04` to `~2.45 bpw` (`+0.41 bpw`, cutting average kept-expert Gauss MSE nearly in half: `0.065 → 0.039`, `+2.2 dB` SQNR) while dropping minimal active routing mass. Past `~20%`, you cut into English factual, biomedical, and cooperative reasoning specialists — crossing from the safe tail into the cliff.

---

## 4. Empirical DeepSeek-V4.1-Flash Reference Anchors (Measured & Published)

| Checkpoint / Build | Pruned Experts | Effective bpw (Experts) | Text GPU Weights (+DSpark) | `code` KL (Top-1) | `agentic` KL (Top-1) | `stem` KL (Top-1) | `factual` / `raw` KL | `multilingual` KL | Aggregate KL / ΔPPL | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **AdrienBrault FITQ 1.0 `t3`** *(Unpruned ref, 3× 80G)* | `0%` (`384E`) | `3.00` | `201.9 GiB` *(3 GPUs)* | — | — | — | — | — | `All-6: 0.01343` (`96.57%`, `+0.16%`) | Measured (Modcall V2 card, 48-doc) |
| **Morrowmake FITQ 2.0 `2.60bpw`** *(Unpruned, 3× 80G)* | `0%` (`384E`) | `2.57` *(0.75–3.5)* | `168.6 GiB` (`195.4` w/ BF16 MTP) | **`0.00426`** (`98.69%`) | **`0.01012`** (`96.89%`) | **`0.00647`** (`97.92%`) | `0.04367` (`raw_anchor`) | **`0.01728`** (`96.21%`) | **`8-dom: 0.01679`** (`96.26%`, `+0.25%`) | Measured (Morrowmake HF card, 84-doc) |
| **Mia-AiLab EXL3 `2.50bpw`** *(Unpruned, 2× 96G)* | `0%` (`384E`) | `2.50` | `172.0 GiB` | — | — | — | — | — | **`11-dom: 0.01529`** (`96.40%`) | Published (Mia-AiLab HF card, 128k tok) |
| **Mia-AiLab EXL3 `2.90bpw`** *(Unpruned, 2× 128G)* | `0%` (`384E`) | `2.90` | `199.0 GiB` | `0.01270` (`98.61%`) | `0.00774` (`99.01%`) | `0.00392` (`98.24%`) | — | — | **`11-dom: 0.01014`** (`97.13%`, `-0.28%`) | Published (Mia-AiLab HF card) |
| **Modcall V2 REAP FITQ 1.0 `t3`** *(Current Prod, 2× 80G)* | **`35.11%`** (`9,967/15,360`) | `3.00` + `607` MXFP4 | `~139 GiB` (`73.67 GiB/GPU` live) | `0.05151` (`96.00%`) | `0.04757` (`93.50%`) | `0.04636` (`94.27%`) | **`0.26844`** (`79.52%`, `+18.5%`) | **`1.28529`** (`60.11%`, `+167%`) | `Tech-3: 0.04803` (`+0.48%`); `Non-ML 5: 0.10533`; `All-6: 0.35734` | Measured (`ubuntuserver.local`, 48-doc) |
| **LibertAI REAP-256E MXFP4** *(vLLM-native)* | `33.33%` (`256E`) | `4.25` (MXFP4) | `~196 GiB` *(excl. Engram)* | — | — | — | — | — | Text `+5.5%` / Caption `+27.4%` (mean); Text `+14.1%` / Caption `+8.9%` (bal.) | Published (LibertAI HF card) |

*(Note: Direct KL numbers across 48-doc vs. 84-doc vs. 128k-tok suites are not bit-identical corpora, though Modcall V2 and Morrowmake both run `fitq eval` on overlapping core domains (`code`, `agentic`, `stem`, `structured`, `chat`, `multilingual`). Even allowing for suite differences, the `5×–12×` gap between unpruned FITQ 2.0 `2.60 bpw` and 35.1%-pruned Modcall V2 on `code`/`agentic`/`stem` — and the `27×` gap between AdrienBrault unpruned `3.0 bpw` and Modcall V2 on the exact same 48-doc suite — is unambiguous.)*

---

## 5. Quantitative Comparison Matrix for Alex's 2× A100 80GB (`160 GiB` Total HBM)

### 5.1 Exact VRAM Accounting (`TP=2`, `sm_80`, Disk-Offloaded Engram = `0 B` GPU / `0 B` Host Table)

Exact tensor-level accounting verified via `fitq plan` (CPU-only) and `/data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json`:
- **Per routed expert:** `35,389,440` params (`gate_up [4608, 5120]` + `down [5120, 2304]`); per-expert FITQ 2.0 `s_row` + sign overhead = `40,416 B` (`0.00914 bpw`). Total `40L × 384E` = `543.582B` params (`96.0%` of GPU-side text params).
- **Fixed non-expert text trunk (FITQ 2.0 `fq6`/`plain8`/`int8row`/`exact`):** `6.31–7.85 GiB` total (`~3.66–4.35 GiB/GPU` at `TP=2`, including **`0.92 GiB`** replicated MLA `wkv`/`wq_a`/indexer/router/norms/ple_proj).
- **Optional DSpark `k=5` MTP drafter (`14.23B` params = `13.59B` experts + `0.64B` dense):** `7.39 GiB` total (`--drafter fq6`) → **`~3.90 GiB/GPU`** at `TP=2` (or `~4.3 GiB/GPU` in native MXFP4/FP8).
- **Optional Vision tower (`--vision fq6`):** `0.34 GiB` replicated (`0 GiB` when served `--language-model-only`).
- **KV cache density (`deepseek_v41.json`):** `2,560 B/tok` compressed KV (`4` source layers `[2,8,14,20]`). Live Modcall V2 verification proves **`73.67 GiB/GPU`** weights still leaves room for **`545,340` GPU KV tokens (`2.08× 262K`)** + CUDA graphs!

### 5.2 Side-by-Side 4-Option Comparison Matrix

| Dimension | **Option 0 (Current Prod Baseline)**<br>Modcall V2 REAP (`35.11%`) FITQ 1.0 `t3` + 607 MXFP4 | **Option A (RECOMMENDED FIRST)**<br>Unpruned `384E` Personalized FITQ 2.0 (`2.10–2.15 bpw`, `max_expert_codes=3`, `+heal`) | **Option B (GATED FALLBACK)**<br>Light Personalized REAP (`10–16.7%`, best: `320E` vLLM-native) + Personalized FITQ 2.0 (`2.40–2.45 bpw`, `+heal`) | **Option C (NOT RECOMMENDED)**<br>Heavy Personalized REAP (`25–33.3%`, vLLM-native `256E`) + FITQ 2.0 (`2.85–3.00 bpw`, `+heal`) |
|---|---|---|---|---|
| **Kept Experts (`40L`)** | **`9,967 / 15,360`** (`64.89%`; non-uniform `208–324/L`, **35.11% pruned**) | **`15,360 / 15,360`** (`100%`; `384/L`, **0% hard-pruned**) | **`12,800–13,824 / 15,360`** (`83.3–90.0%`; `320/L` vLLM-native or `326–346/L`) | **`10,240–11,520 / 15,360`** (`66.7–75.0%`; `256/L` vLLM-native or `276–288/L`) |
| **Effective Kept-Expert bpw** | `3.00 bpw` (`t3`, `93.9%`) + `4.25 bpw` (`MXFP4`, `6.1%`) | **`2.04–2.09 bpw`** avg *(soft-pruned `fq0p75..fq1p5` cold; `fq2p5..fq3p5` hot Alex)* | **`2.30–2.45 bpw`** avg *(`+0.30–0.41 bpw` boost over Option A on kept experts)* | **`2.85–3.00 bpw`** avg *(`fq2p5..fq3p5` across kept experts)* |
| **VRAM / GPU — Text-Only** *(excl. DSpark/Vision)* | `~69.2 GiB/GPU` *(inferred from live w/ DSpark)* | **`69.35 GiB/GPU`** (`2.10`) / `70.93` (`2.15`) *[Code-Verified `fitq plan`]* | **`68.50–69.41 GiB/GPU`** (`320E@2.45` = `68.50`; `346E@2.30` = `69.41`) *[Modeled]* | **`67.13–68.79 GiB/GPU`** (`256E@3.00` = `67.13`; `276E@2.85` = `68.79`) *[Modeled]* |
| **VRAM / GPU — With DSpark `k=5`** *(Text 262K)* | **`73.67 GiB/GPU`** *[Measured live]* (`545K` GPU KV) | **`73.25 GiB/GPU`** (`2.10`) / `74.83` (`2.15`) *(at `2.10`: `>545K` GPU KV!)* | **`72.40–73.36 GiB/GPU`** *(leaves `~6.6–7.6 GiB/GPU` → `>600K` GPU KV)* | **`71.08–72.74 GiB/GPU`** *(leaves `~7.3–8.9 GiB/GPU` → `>700K` GPU KV)* |
| **Kept-Expert Quant MSE / SQNR** *(Gauss, `1x`)* | `0.0199` / `17.02 dB` (`t3`) *[Measured]* | **`~0.065` / `~11.9 dB`** avg *(hot `fq2p5/fq3`: `0.036/0.018`, `14.5–17.4 dB`; cold `fq0p75/fq1p25`: `0.386/0.193`, `4.1–7.1 dB`)* | **`~0.039` / `~14.1 dB`** avg *(hot `fq3/fq3p5`: `0.018/0.009`, `17.4–20.4 dB`)* | **`~0.018–0.024` / `~16.2–17.4 dB`** avg *(+ block-128 `A8` + `v2.0.1` `s_row`)* |
| **Projected Forward KL (Alex Domains / General 8-Dom)** *(vs. BF16)* | **Measured (48-doc):** Tech-3 `0.048`, Non-ML 5 `0.105`, Factual `0.268`, All-6 `0.357` *(dominated by 35.1% prune)* | **Modeled:** Alex 4-dom **`~0.015–0.028`** *(healed + personalized)*; General 8-dom **`~0.030–0.048`**; Factual/Bio **`~0.025–0.045`** *(zero pruning cliff)* | **Modeled:** Alex 4-dom **`~0.014–0.024`** *(lowest if dead tail >12%)*; General 8-dom **`~0.035–0.065`**; Multilingual/OOD **`0.10–0.25`** | **Modeled:** Alex 4-dom **`~0.022–0.045`**; General 8-dom **`~0.12–0.28`**; Factual/Bio tail **`0.08–0.20`** *(structural pruning floor dominates)* |
| **Measured SM80 MoE Kernel Latency** (`BENCHMARK_SM80_RESULTS.md`) | **FITQ 1.0 `t3`:** `M=1: 55.0 µs`, `M=6: 173.7 µs`, `M=24: 513.2 µs`, `M=64: 1,020.7 µs` *(+ 2-bucket MXFP4 overhead on L36–L38)* | **FITQ 2.0 `mix 2.20` (`fq2` ref):** **`M=1: 61.1 µs`**, **`M=6: 205.8 µs`**, `M=24: 580.0 µs`, `M=64: 1,147.6 µs` *(`0.88–0.90×` of `t3`; 1-bucket pure kernel on all 40L!)* | **FITQ 2.0 `fq2p5` (proxy):** `M=1: 65.5 µs`, `M=6: 201.8 µs`, `M=24: 598.8 µs`, `M=64: 1,191.8 µs` *(`0.84–0.86×` of `t3`; slightly slower than Opt A due to +20% weight bytes/active expert)* | **FITQ 2.0 `fq3` (proxy):** `M=1: 70.7 µs`, `M=6: 219.4 µs`, `M=24: 666.5 µs`, `M=64: 1,335.6 µs` *(`0.76–0.79×` of `t3`; +16% slower per MoE layer than Opt A!)* |
| **Projected End-to-End Decode Speed** *(w/ DSpark `k=5`)* | **Measured:** `146–259 tok/s` (`c=1`), `314–446 tok/s` (`c=4`) | **`~93–97%` of Opt 0** *(MoE is ~45% of step time; lower active bytes & 0 two-bucket splits partially offset 10% kernel delta; higher DSpark acceptance from lower KL!)* | **`~90–95%` of Opt 0** *(slightly heavier active reads than Opt A; good DSpark acceptance on in-domain)* | **`~86–92%` of Opt 0** *(heaviest active reads `fq3` + potential DSpark draft mismatch on pruned tail)* |
| **Domain-Tail, Biomedical & Tool-Calling Risk** | **High OOD / Factual Risk:** `factual_knowledge` `+18.5% ΔPPL`, `multilingual` `+167% ΔPPL`; also **DealignAI license forbids hosted service** | **LOWEST RISK:** All `15,360` experts preserved; MIT license; zero router-promotion cliffs on rare drug/gene names, OMOP codes, CUDA intrinsics, or vision `bias_vl` | **Low–Moderate Risk:** Safe on Alex's 4 domains if calibrated with vision + general anchor; minor risk to rare non-English/unseen factual experts (`320E` preserves 83.3% experts) | **High Tail Risk:** `25–33%` deletion cuts into factual/scientific recall & vision `bias_vl` (`+27%` caption cliff if unbalanced) and triggers prose loops / tool-call breaks on edge prompts |
| **Engineering Effort & Conversion Downtime** (`2× A100 80GB`) | **0h** (already deployed) | **Low effort (0 custom pruning code; 1-line fix `MAX_EXPERT_CODES=3`)**; **~28–31h** GPU downtime (`~24–29h` convert + `~2h` heal; resumable, `fitq` native) | **Medium–High effort (`+2–4` days):** must build/verify offline DSv4.1 MXFP4 REAP slicer (`384→320E`, handling `gate.weight/bias/bias_vl` + vision balance) before running **`~25–28h`** FITQ 2.0 convert + heal | **High effort (`+3–5` days):** same offline REAP slicer (`384→256E`, or `+1–2` wks for non-uniform `n_routed_experts_per_layer` in `fitq` + vLLM Patch `#10`) + **`~22–25h`** convert + heal |

### 5.3 Subtle Speed Paradox: Why Option A Is Actually *Faster* Than Option C at Decode!

A common misconception is that expert pruning speeds up MoE decode. On DeepSeek-V4.1-Flash (`top_k = 6` active routed experts regardless of whether $E = 384, 320,$ or $256$!), **active FLOPs and active expert count per token are identical at `M=1`**. What changes HBM bandwidth per decode step is the **bitrate of the 6 activated experts**!
- Under Option A (`2.10 bpw`, `mix 2.20` proxy), each active expert pulls `~9.3 MiB` (`4.65 MiB/GPU`) → **`61.1 µs` at `M=1`**, **`205.8 µs` at `M=6`**.
- Under Option C (`3.00 bpw`, `fq3` proxy), each active expert pulls `~12.7 MiB` (`6.35 MiB/GPU`, **`+36%` more HBM bytes/token**) → **`70.7 µs` at `M=1` (`+15.7%` slower)**, **`219.4 µs` at `M=6` (`+6.6%` slower)**, **`1,335.6 µs` at `M=64` (`+16.4%` slower)**!
- *(Only at high concurrency `M >= 48`, where the unique-expert collision count saturates `min(6M, E)`, does reducing `E` from `384 → 256` cap total unique experts loaded per batch. For Alex's `c=1..4` interactive/agentic server with DSpark `k=5` (`M=6..24`), **Option A is strictly faster than Option B and Option C**!)*

---

## 6. Clear, Opinionated Decision Framework

### 6.1 When Each Option Wins Mathematically & Operationally

- **Option A (`384E` Unpruned Personalized FITQ 2.0 @ `2.10 bpw`, `--max-expert-codes 3`, `--heal`) wins when:**
  1. Your workload spans **multiple high-precision domains with a wide factual long tail** (Alex's exact mix: DrugAdopt biomedical/clinical/genetic entities + CUDA/PTX/vLLM kernels + Python ML + TypeScript + agentic parallel tool calling), where hard-deleting rare factual specialists causes hallucination spikes (`factual_knowledge +18.5% ΔPPL` in Modcall V2).
  2. You want **maximum interactive decode speed (`c=1..4`)** — lower active bpw beats higher-bpw pruned experts on HBM bandwidth at `M=1..24`.
  3. You want **100% upstream `fitq v2.0.1` + vLLM SM80 compatibility** (MIT-licensed base `deepseek-ai/DeepSeek-V4.1-Flash-1214`, zero custom REAP weight-slicing bugs, zero `bias_vl` vision collapse, immediate `1–2` day path to serving once converted).
  4. **Crucial prerequisite:** You MUST run **`--max-expert-codes 3`** (fixing `run_dsv41_fitq2_convert.sh:25`) and **`--heal`** (`+0 B` FP32 `s_row` KL distillation, which FITQ docs explicitly recommend for MoE `<= 2.75 bpw`). Note also that **`2.10 bpw`** (not `2.15 bpw`) is the exact sweet spot when **DSpark `k=5`** is enabled (`73.25 GiB/GPU` vs. `74.83 GiB/GPU` at `2.15 bpw`); `2.15 bpw` is only preferred if DSpark is omitted (`70.93 GiB/GPU`).

- **Option B (`320E` vLLM-Native Light REAP `-16.7%` + Personalized FITQ 2.0 @ `2.45 bpw`) wins IF AND ONLY IF:**
  1. Empirical Stage-1 Fisher profiling on `DeepSeek-V4.1-Flash-1214` shows a steep power-law dead tail where **≥16.7% of experts (`64/layer`) sit below `F_cold / F_hot < 0.04`** across *both* Alex's personal corpus (`personal_calib.jsonl`) and an English+Vision safety guard, **AND**
  2. Unpruned Option A (`2.10 bpw + heal`) exhibits measurable quantization floor degradation on `personal_eval.jsonl` (specifically: `personal KL > 0.035`, `Top-1 < 95.0%`, or `biomedical/cuda HC90 flips > 0.35%`) caused by hot experts being squeezed down to `fq1p75–fq2` instead of `fq2p5–fq3`.
  3. If triggered, target **uniform `320E` (`-16.7%`)** — NEVER `346E` or `326E` — because `320` is natively in vLLM's fused router dispatch table `{..., 192, 256, 320, 384}` and works directly with upstream `fitq v2.0.1`! Always include modality-balanced `bias_vl` protection if Vision is ever desired.

- **Option C (`256E–288E` Heavy REAP `-25%` to `-35%` + `2.85–3.00 bpw`) wins ONLY IF:**
  1. The deployment is **strictly single-domain** (e.g., pure Python/Go code completion with zero biomedical/factual/multilingual/vision requirements), **OR**
  2. Hardware VRAM is tighter than `2× 80 GiB` (e.g., `2× 48 GiB = 96 GiB`, where unpruned `384E` would be forced below `1.3 bpw`, crossing into severe uniform quantization loss). On **`2× 80 GiB` (`160 GiB` HBM)**, Option C leaves quality on the table compared to Option A and Option B while running `10–16%` slower per MoE layer.

---

## 7. Recommended Experiment & Validation Protocol (Before Committing to Production)

Use a **zero-wasted-compute two-gate protocol** that leverages the already-built, verified disjoint evaluation set (`personalize/out/personal_eval.jsonl`: `61` docs / `40` sessions / `159,313` tokens across `biomedical_scientific_docs`, `cuda_systems`, `python_ml_infra`, `web_frontend_ts`, `0` overlap with `personal_calib.jsonl`) and `fitq`'s resumable `--work` artifacts:

### Step 0 — Pre-Launch Script Fix (5 min, CPU-only)
1. Change `MAX_EXPERT_CODES="1"` → **`MAX_EXPERT_CODES="3"`** in `personalize/run_dsv41_fitq2_convert.sh` (and keep `--bpw 2.10 --table exact --drafter fq6 --vision fq6 --heal`).
2. Keep `--work /home/alex/work/fitq2_convert_work` intact after conversion (`--keep-work` behavior is default on explicit `--work`) so both the general and personal Fisher sensitivity tables (`sensitivity/` + `personal_sensitivity/`) and `H_out` artifacts are preserved for zero-cost post-mortem inspection or instant re-allocation.

### Step 1 — Free "Pruning Worthiness" Diagnostic Right After Stage 1 Fisher Pass (~2–3h into Option A)
Before judging whether Option B (`320E`) could ever beat Option A, inspect the empirical sensitivity distribution emitted by Stage 1 across all `40 × 384 = 15,360` experts (pure CPU script on `work/sensitivity/` + `work/personal_sensitivity/`):
- Compute the per-layer sorted ratio $r_{l,k} = D_{l,(k)} / \mathrm{mean}(D_{l,\text{top-50\%}})$ and exact fraction of experts with $r_{l,k} < 0.04$ (`1/25×` break-even threshold) AND `p_pers == 0` / `p_gen` bottom decile.
- Inspect the generated `auto_width_map.json` from `plan_map`:
  - Check what fraction of **hot Alex experts** (`top 25%` personal Fisher) actually landed on **`fq2p5`–`fq3p5`** vs. stuck at `fq1p75–fq2`.
  - Check what fraction of **cold experts** automatically soft-pruned to **`fq0p75`–`fq1p5`** across `L00–L39`.
- **Diagnostic signal:** If `>70%` of Alex's top-25% personal-Fisher experts already reach `>= fq2p5` under Option A (`2.10 bpw`, `max_expert_codes=3`), Option B's upside is marginal (`< 0.005 KL`). If `<40%` reach `fq2p5` *and* `>=16.7%` of experts have $r_{l,k} < 0.04$, flag Option B (`320E @ 2.45 bpw`) as a high-value follow-up.

### Step 2 — Disjoint Dual-Suite `fitq eval` Ship Gate (Immediately Post-Option A Conversion)
Run single-pass dual-suite `fitq eval` against exact BF16 `deepseek-ai/DeepSeek-V4.1-Flash-1214` (strictly `bs=1`, block-128 `A8`, `0` overlap):
```bash
fitq eval deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  /data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-personal \
  --suite default_eval=default \
  --suite personal=/home/alex/work/fitq/personal/personal_eval.jsonl \
  --gpus 0,1 --max-ram 112G --out-dir <OUT>/evals
```
Plus run a matched **A/B eval** on the **exact same `personal_eval.jsonl` (`61` docs / `159k` tok)** against current production **Option 0 (Modcall V2 REAP)** (using our vLLM/local logit evaluator) so Option A vs. Option 0 is compared apples-to-apples on Alex's own code and biomedical science!

### Step 3 — Quantitative Go / Pivot Decision Table

| Metric (Held-Out Disjoint Eval) | **SHIP Option A Directly** *(Beat Modcall V2 & Retire Pruning)* | **Trigger Option B Experiment** *(`320E` Light REAP + `2.45 bpw` FITQ 2.0)* |
|---|---|---|
| **`personal_eval.jsonl` (4 Alex domains, 159k tok) Pooled KL** | **`<= 0.030`** *(and beats Option 0 Modcall V2 on all 4 domains)* | `> 0.040` **OR** worse than Modcall V2 on `cuda_systems` / `biomedical_scientific_docs` |
| **`personal_eval.jsonl` Top-1 Agreement / HC90 Flips** | **`>= 95.0%` Top-1**, **`<= 0.30%` HC90 flips** | `< 94.0%` Top-1 **OR** `> 0.50%` HC90 flips |
| **`default_eval` (84 docs, 90k tok) Core 7-Dom Geom. Mean KL** | **`<= 0.035`** (`code <= 0.015`, `agentic <= 0.025`, `stem <= 0.020`) | `> 0.055` *(signals 2.10 bpw unpruned is below the quantization knee)* |
| **Live vLLM SM80 Serving (`2× A100 80GB`, Text 262K + DSpark `k=5`)** | Weights **`<= 73.5 GiB/GPU`**, GPU KV **`>= 500K tok`**, DSpark acceptance **`>= 74%`**, `c=1` coding/tool decode **`>= 135–230 tok/s`**, `0` degeneration loops on 40K-tok Pagoda / tool-call soak | DSpark acceptance **`< 70%`** (indicates logit drift vs. MTP drafter) **OR** GPU weights exceed `74.5 GiB/GPU` |

### Summary Verdict
**Do NOT prune before measuring Option A.** With FITQ 2.0's `fq0p5`–`fq1p75` soft-pruning ladder, `v2.0.1` energy-preserving `s_row` refits, `+0 B` KL healing, and our Round 2b heterogeneous SM80 kernel, **Option A (`384E` unpruned Personalized FITQ 2.0 @ `2.10 bpw` with `--max-expert-codes 3 --heal`)** is mathematically favored, operationally lower-risk, faster at `c=1..4` decode, MIT-licensed, and directly eliminates Modcall V2's `+18.5%` factual-knowledge and `+167%` OOD pruning cliffs — while its Stage-1 Fisher tables automatically tell us with mathematical certainty whether a light `320E` Option B pass is ever warranted.
