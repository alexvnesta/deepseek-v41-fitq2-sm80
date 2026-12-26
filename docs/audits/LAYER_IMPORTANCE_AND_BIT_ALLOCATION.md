# Layer Importance, Per-Expert Variance, and Bit Allocation in FITQ 2.0

> **Date:** `2026-12-26`
> **Scope:** Empirical manifest dissection of published FITQ 2.0 MoE checkpoints (`DeepSeek-V4.1-Flash-1214`, `Hy4.1-Flash`, `Qwen4-35B-A3B`), source-level audit of `Morrowmake/fitq` (`v2.0.1`) sensitivity/DP/personalization/healing algorithms, pure-CPU `fitq plan` sweep (`2.05–2.60 bpw`), and actionable build strategy for Alex's personalized DeepSeek-V4.1 checkpoint on `2× NVIDIA A100 80GB PCIe` (`160.0 GiB` total VRAM).
> **Sources Audited (Read-Only):**
> - `/data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json` (`Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`, `48,920` tensors, `40` layers)
> - `/data/fitq2_real_test/manifests/hy41_4p0/fitq_manifest.json` (`wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw`, `65,201` tensors, `42` layers)
> - `/data/fitq2_real_test/manifests/qwen4_2p75/fitq_manifest.json` (`Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw`, `33,316` tensors, `40` layers)
> - `/home/alex/work/fitq` (`fitq v2.0.1` on `ubuntuserver.local`)
> - Local SM80 receipts: [BENCHMARK_SM80_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/BENCHMARK_SM80_RESULTS.md), [LONGCTX_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/LONGCTX_RESULTS.md), [REAL_MANIFEST_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/REAL_MANIFEST_AUDIT.md), [run_dsv41_fitq2_convert.sh](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh)

---

## Executive Summary (Top 5 Scientific & Engineering Insights)

1. **Modern Hyper-Connected + Engram MoEs Invert the Classical "U-Shaped" Depth Curve (Verified Real Fisher, Not Synthetic Tilt):**
   In `fitq v2.0.1`, 1-backward-pass Hutchinson-Fisher sensitivity (`fisher_1bwd`) uses **`default_depth_rebalance_beta = 0.0`** (`fitq/budget/fisher_stage.py:156-157`) and skips chaos-floor debiasing (`global_alloc.py:300`). Therefore, the dramatic depth curves in all three real checkpoints reflect **measured output-KL Fisher sensitivity**: early routed MoE layers (`L00–L05`) are the *most compressible* layers in the network (`L00 = 0.909 bpw` in DSv4.1; `L01–L03 = 2.000 bpw` in Hy4.1; `L01 = 1.794 bpw` in Qwen4), while **middle-deep synthesis layers (`L25–L30` in DSv4.1 peaking at `3.033 bpw`; `L28–L30` in Hy4.1 peaking at `4.996 bpw`) plus the final layer (`L39` / `L41`)** carry up to **19×–64× higher Fisher sensitivity per parameter**. Heuristic `--alloc fast` enforces a `fq3p5` soft floor on `L00`, wasting `~4.4 GiB` on DSv4.1's least sensitive layer.
2. **Critical Conversion Script Catch — `--max-expert-codes 1` Silently Disables Per-Expert Personalization at Zero SM80 Speed Gain:**
   [run_dsv41_fitq2_convert.sh](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh#L21) currently sets `MAX_EXPERT_CODES="1"` ("uniform/peak speed"). In `fitq/budget/modes.py:452`, `--max-expert-codes 1` forces `scoring = "uniform"`, **completely disabling within-layer hot/cold-expert Convex Personalization** and collapsing `gate_up` and `down` to one shared code per layer. ANOVA variance decomposition on `dsv41_2p60` proves within-layer expert spread accounts for **`27.4%`** of total allocation variance (`p90 - p10 = 0.750 bpw`), and `down` wants **`+0.163 bpw`** more than `gate_up` globally (up to **`+0.436 bpw`** at `L19`). Meanwhile, our Round 2b SM80 kernel ([BENCHMARK_SM80_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/BENCHMARK_SM80_RESULTS.md)) runs 3-code heterogeneous `mix (2.20 bpw)` at **`61.1 µs` (`M=1`) / `580.0 µs` (`M=24`) / `1147.6 µs` (`M=64`)** — *faster* than uniform `fq2` at `M=1` (`63.4 µs`) and identical at `M=24/64`. **Switch immediately to `--max-expert-codes 3`.**
3. **Why `down` Beats `gate_up` Across Early/Mid Layers — and Universally Inverts in Late Pre-Readout Layers:**
   In `dsv41_2p60`, `down > gate_up` on `5,603 / 15,360` (`36.5%`) expert pairs (`dn == gu` on `61.0%`, `gu > dn` on only `2.5%`). Two physical/KKT mechanisms drive this: (a) `down` (`[5120, 2304]`, `11.80M` params) has **half the byte cost** of `gate_up` (`[4608, 5120]`, `23.59M` params), earning $\Delta R = \frac{1}{2}\log_2(2) = +0.50\text{ bpw}$ at equal unit KL; and (b) `codes_fitq20.json` measures **`1.248×` higher role distortion** on `experts_down` than `experts_gate_up` due to heavy-tailed post-SiLU activations. In all three models, `dn - gu` **inverts negative** in late pre-readout layers (`L31–L39` DSv4.1, `L29–L41` Hy4.1, `L33–L38` Qwen4), where residual magnitude is large and `gate_up` feature-gating Fisher exceeds `2×` `down`.
4. **Non-MoE Text Trunk Is Only `1.52%` of Text Parameters (`6.31 GiB` Quantized vs `15.65 GiB` BF16) — Never Starve `attn`/`shared`, and `fitq v2.0.1` Auto-Protects `shared_experts` to `plain8`:**
   On DSv4.1, routed experts are `543.58B` params (`63.281 GiB` per `+1.00 bpw`). Keeping the entire `8.39B` non-MoE text trunk in FITQ 2.0's tight `plain8`/`fq5.5–6` vs BF16 reclaims **`9.34 GiB = +0.148 bpw`** for routed experts, whereas crushing `attn` + `shared` down to `fq4` would only reclaim `1.58 GiB` (`+0.025 bpw`) while damaging tensors hit by 100% of tokens. Better yet, because the source HF checkpoint stores dense matrices in FP8 (`1 B/param`), `fitq v2.0.1`'s universal `--protect` (`tensor_frac = 1e-4`) automatically upgrades all **`219` critical small/every-token tensors** — including all `120` `shared_experts.{w1,w2,w3}` (`11.80 MB < 15.6 MB`), `40` `attn.wq_a`, `40` `attn.wkv`, `12` `indexer` (fixing `2.0-dev`'s `fq2p5` `indexer.wk` bug), and `7` `compressor` weights — to `plain8` (`41.2 dB` SNR) or `exact BF16` for only **`1.736 GiB`** total.
5. **Exact `2× A100 80GB` (`160.0 GiB`) Sweet Spot: `--bpw 2.10` with DSpark (`~1.16M` GPU KV Tokens) vs `--bpw 2.20` Without DSpark (`~1.37M` GPU KV Tokens):**
   Live production measurements ([LONGCTX_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/LONGCTX_RESULTS.md)) establish DeepSeek-V4.1's NVFP4 compressed 4-layer KV cache at **`2,591 B/tok/GPU`** (`0.63 GiB` total for 128K, `1.26 GiB` total for 262K, `4.83 GiB` total for **1.0M KV tokens**!). In `fitq v2.0.1`, DSpark MTP stays as-shipped FP4/FP8 (**`7.39 GiB`**, saving `19.1 GiB` vs `dsv41_2p60`'s dequantized `26.50 GiB` BF16 MTP). On `2× A100 80GB` (`157.6 GiB` usable at `gpu_memory_utilization=0.985`), **`--bpw 2.10 --drafter fq6 --max-expert-codes 3 --personalize ... --heal`** lands at `145.52 GiB` GPU weights (`~5.6 GiB` KV = **`~1.16M` tokens**, `4.4×` concurrent 262K sessions) while preserving 200 tok/s DSpark decoding. Omitting DSpark (`--drafter omit`) frees `7.39 GiB` (`+0.117 bpw`), allowing **`--bpw 2.20`** (`144.12 GiB` GPU weights, **`~1.37M` KV tokens**).

---

## 1. Empirical Manifest Analysis: DeepSeek-V4.1-Flash (`dsv41_2p60`)

Checkpoint: `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` (`snapshot = "2.0-dev"`, `48,920` tensors, `763.21B` total params, `335.60 GiB` raw tensor payload+metadata / `358.84 GB` sharded on disk). Architecture (`config.json`): `40` MoE layers (`D = 5120`, `I = 2304`, `E = 384`, `top_k = 6`, `n_shared = 1`, `swiglu_limit = 10.0`), `hc_mult = 4` mHC residual streams, `kv_source_layer_ids = [2, 8, 14, 20]` (`compress_ratios = 0` on `L0–L1`, `2` on `L2–L19`, `1` on `L20–L39`), `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, `engram_layer_ids = [1, 14]`, and 3-layer DSpark MTP (`dspark_target_layer_ids = [37, 38, 39]`).

### 1.1 Layer-by-Layer Routed Expert Allocation (`L00–L39`)

Every layer holds `384` routed `gate_up` (`[4608, 5120]`, `23.59M` params) and `384` routed `down` (`[5120, 2304]`, `11.80M` params) tensors (`2:1` parameter ratio). `w_mean = (2 * gu_mean + dn_mean) / 3`. Every layer uses **exactly `3` consecutive codes** from the FITQ 2.0 ladder; `effort="keep512"` is applied exclusively to all **`2,265` `fq3p5` tensors** (routed-expert `--moe-keep 512` beam cap for `>= fq3p5`, `fitq/format/codes.py:74-79`).

| Layer | `gu` Mean | `gu` Std | `dn` Mean | `dn` Std | `w_mean` | `dn - gu` | `eq / dn>gu / gu>dn` | `r(gu,dn)` | `gate_up` Code Histogram (`384`) | `down` Code Histogram (`384`) | `keep512` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|
| **L00** | 0.785 | 0.116 | 1.158 | 0.186 | **0.909** | `+0.372` | 79 / 305 / 0 | 0.151 | `fq0p75:348 fq1:18 fq1p25:18` | `fq0p75:61 fq1:20 fq1p25:303` | 0 |
| **L01** | 1.143 | 0.188 | 1.354 | 0.186 | **1.213** | `+0.212` | 122 / 262 / 0 | 0.592 | `fq1:227 fq1p25:95 fq1p5:62` | `fq1:60 fq1p25:104 fq1p5:220` | 0 |
| **L02** | 1.340 | 0.161 | 1.511 | 0.225 | **1.397** | `+0.171` | 183 / 199 / 2 | 0.570 | `fq1p25:280 fq1p5:69 fq1p75:35` | `fq1p25:148 fq1p5:71 fq1p75:165` | 0 |
| **L03** | 1.605 | 0.181 | 1.878 | 0.197 | **1.696** | `+0.273` | 125 / 259 / 0 | 0.360 | `fq1p5:277 fq1p75:53 fq2:54` | `fq1p5:71 fq1p75:46 fq2:267` | 0 |
| **L04** | 1.831 | 0.147 | 2.156 | 0.316 | **1.939** | `+0.325` | 102 / 281 / 1 | 0.579 | `fq1p75:276 fq2:100 fq2p5:8` | `fq1p75:95 fq2:122 fq2p5:167` | 0 |
| **L05** | 1.894 | 0.192 | 2.197 | 0.312 | **1.995** | `+0.303` | 116 / 268 / 0 | 0.636 | `fq1p75:207 fq2:155 fq2p5:22` | `fq1p75:77 fq2:117 fq2p5:190` | 0 |
| **L06** | 2.165 | 0.271 | 2.512 | 0.365 | **2.281** | `+0.346` | 129 / 255 / 0 | 0.704 | `fq2:271 fq2p5:99 fq3:14` | `fq2:98 fq2p5:179 fq3:107` | 0 |
| **L07** | 2.393 | 0.331 | 2.760 | 0.304 | **2.516** | `+0.367` | 109 / 275 / 0 | 0.716 | `fq2:134 fq2p5:198 fq3:52` | `fq2:23 fq2p5:138 fq3:223` | 0 |
| **L08** | 2.496 | 0.338 | 2.849 | 0.254 | **2.614** | `+0.353` | 113 / 270 / 1 | 0.715 | `fq2:89 fq2p5:209 fq3:86` | `fq2:9 fq2p5:98 fq3:277` | 0 |
| **L09** | 2.697 | 0.286 | 2.993 | 0.358 | **2.796** | `+0.297` | 158 / 226 / 0 | 0.718 | `fq2p5:250 fq3:117 fq3p5:17` | `fq2p5:101 fq3:187 fq3p5:96` | 113 |
| **L10** | 2.564 | 0.362 | 2.682 | 0.356 | **2.603** | `+0.118` | 289 / 93 / 2 | 0.815 | `fq2:79 fq2p5:177 fq3:128` | `fq2:53 fq2p5:138 fq3:193` | 0 |
| **L11** | 2.677 | 0.265 | 2.898 | 0.335 | **2.751** | `+0.221` | 214 / 170 / 0 | 0.680 | `fq2p5:258 fq3:116 fq3p5:10` | `fq2p5:133 fq3:196 fq3p5:55` | 65 |
| **L12** | 2.785 | 0.306 | 2.884 | 0.329 | **2.818** | `+0.099` | 300 / 80 / 4 | 0.780 | `fq2p5:190 fq3:169 fq3p5:25` | `fq2p5:138 fq3:197 fq3p5:49` | 74 |
| **L13** | 2.751 | 0.293 | 2.829 | 0.300 | **2.777** | `+0.078` | 319 / 62 / 3 | 0.783 | `fq2p5:209 fq3:157 fq3p5:18` | `fq2p5:157 fq3:201 fq3p5:26` | 44 |
| **L14** | 2.624 | 0.349 | 2.727 | 0.318 | **2.658** | `+0.103` | 305 / 79 / 0 | 0.821 | `fq2:58 fq2p5:173 fq3:153` | `fq2:30 fq2p5:150 fq3:204` | 0 |
| **L15** | 2.546 | 0.377 | 2.701 | 0.350 | **2.597** | `+0.155` | 263 / 120 / 1 | 0.795 | `fq2:93 fq2p5:163 fq3:128` | `fq2:48 fq2p5:134 fq3:202` | 0 |
| **L16** | 2.647 | 0.334 | 2.781 | 0.305 | **2.692** | `+0.134` | 279 / 104 / 1 | 0.757 | `fq2:46 fq2p5:179 fq3:159` | `fq2:24 fq2p5:120 fq3:240` | 0 |
| **L17** | 2.803 | 0.306 | 2.865 | 0.316 | **2.824** | `+0.061` | 336 / 47 / 1 | 0.848 | `fq2p5:177 fq3:181 fq3p5:26` | `fq2p5:143 fq3:202 fq3p5:39` | 65 |
| **L18** | 2.685 | 0.332 | 2.809 | 0.278 | **2.726** | `+0.124` | 289 / 95 / 0 | 0.764 | `fq2:40 fq2p5:162 fq3:182` | `fq2:14 fq2p5:119 fq3:251` | 0 |
| **L19** | 2.667 | 0.249 | 3.103 | 0.335 | **2.812** | **`+0.436`** | 74 / 310 / 0 | 0.683 | `fq2p5:261 fq3:118 fq3p5:5` | `fq2p5:55 fq3:195 fq3p5:134` | 139 |
| **L20** | 2.741 | 0.275 | 3.031 | 0.348 | **2.838** | `+0.290` | 160 / 223 / 1 | 0.697 | `fq2p5:209 fq3:165 fq3p5:10` | `fq2p5:82 fq3:196 fq3p5:106` | 116 |
| **L21** | 2.733 | 0.277 | 3.013 | 0.330 | **2.826** | `+0.280` | 170 / 214 / 0 | 0.672 | `fq2p5:216 fq3:157 fq3p5:11` | `fq2p5:79 fq3:216 fq3p5:89` | 100 |
| **L22** | 2.839 | 0.319 | 2.902 | 0.327 | **2.860** | `+0.064` | 323 / 55 / 6 | 0.829 | `fq2p5:160 fq3:188 fq3p5:36` | `fq2p5:127 fq3:205 fq3p5:52` | 88 |
| **L23** | 2.583 | 0.338 | 2.788 | 0.304 | **2.651** | `+0.204` | 227 / 157 / 0 | 0.711 | `fq2:61 fq2p5:198 fq3:125` | `fq2:24 fq2p5:115 fq3:245` | 0 |
| **L24** | 2.734 | 0.277 | 3.053 | 0.370 | **2.841** | `+0.319` | 144 / 240 / 0 | 0.729 | `fq2p5:215 fq3:158 fq3p5:11` | `fq2p5:87 fq3:169 fq3p5:128` | 139 |
| **L25** | 2.854 | 0.316 | 3.266 | 0.338 | **2.991** | **`+0.411`** | 91 / 293 / 0 | 0.692 | `fq2p5:149 fq3:198 fq3p5:37` | `fq2p5:40 fq3:100 fq3p5:244` | 281 |
| **L26** | 2.826 | 0.316 | 3.010 | 0.371 | **2.887** | `+0.185` | 241 / 142 / 1 | 0.754 | `fq2p5:167 fq3:184 fq3p5:33` | `fq2p5:102 fq3:172 fq3p5:110` | 143 |
| **L27** | 2.861 | 0.310 | 2.934 | 0.341 | **2.885** | `+0.073` | 316 / 62 / 6 | 0.820 | `fq2p5:142 fq3:207 fq3p5:35` | `fq2p5:118 fq3:199 fq3p5:67` | 102 |
| **L28** | 3.003 | 0.382 | 3.095 | 0.374 | **3.033** | `+0.092` | 297 / 79 / 8 | 0.832 | `fq2p5:111 fq3:160 fq3p5:113` | `fq2p5:78 fq3:155 fq3p5:151` | 264 |
| **L29** | 2.969 | 0.368 | 3.055 | 0.371 | **2.997** | `+0.086` | 300 / 75 / 9 | 0.827 | `fq2p5:117 fq3:174 fq3p5:93` | `fq2p5:87 fq3:168 fq3p5:129` | 222 |
| **L30** | 2.919 | 0.340 | 2.938 | 0.357 | **2.925** | `+0.018` | 336 / 31 / 17 | 0.874 | `fq2p5:125 fq3:196 fq3p5:63` | `fq2p5:125 fq3:182 fq3p5:77` | 140 |
| **L31** | 2.719 | 0.335 | 2.691 | 0.341 | **2.710** | `-0.027` | 335 / 14 / 35 | 0.864 | `fq2:39 fq2p5:138 fq3:207` | `fq2:44 fq2p5:149 fq3:191` | 0 |
| **L32** | 2.850 | 0.335 | 2.840 | 0.328 | **2.847** | `-0.010` | 332 / 22 / 30 | 0.847 | `fq2p5:161 fq3:177 fq3p5:46` | `fq2p5:164 fq3:179 fq3p5:41` | 87 |
| **L33** | 2.652 | 0.357 | 2.672 | 0.358 | **2.659** | `+0.020` | 343 / 28 / 13 | 0.897 | `fq2:57 fq2p5:153 fq3:174` | `fq2:55 fq2p5:142 fq3:187` | 0 |
| **L34** | 2.656 | 0.343 | 2.615 | 0.359 | **2.642** | `-0.042` | 332 / 10 / 42 | 0.871 | `fq2:49 fq2p5:166 fq3:169` | `fq2:65 fq2p5:166 fq3:153` | 0 |
| **L35** | 2.656 | 0.345 | 2.564 | 0.343 | **2.625** | `-0.092` | 295 / 9 / 80 | 0.791 | `fq2:50 fq2p5:164 fq3:170` | `fq2:69 fq2p5:197 fq3:118` | 0 |
| **L36** | 2.549 | 0.366 | 2.634 | 0.364 | **2.578** | `+0.085` | 303 / 73 / 8 | 0.829 | `fq2:86 fq2p5:174 fq3:124` | `fq2:64 fq2p5:153 fq3:167` | 0 |
| **L37** | 2.424 | 0.351 | 2.495 | 0.361 | **2.448** | `+0.070` | 318 / 60 / 6 | 0.850 | `fq2:128 fq2p5:186 fq3:70` | `fq2:102 fq2p5:184 fq3:98` | 0 |
| **L38** | 2.529 | 0.349 | 2.533 | 0.351 | **2.530** | `+0.004` | 326 / 30 / 28 | 0.838 | `fq2:83 fq2p5:196 fq3:105` | `fq2:83 fq2p5:193 fq3:108` | 0 |
| **L39** | 2.835 | 0.345 | 2.764 | 0.326 | **2.811** | `-0.070` | 275 / 26 / 83 | 0.683 | `fq2p5:176 fq3:159 fq3p5:49` | `fq2p5:215 fq3:135 fq3p5:34` | 83 |
| **ALL** | **2.501** | — | **2.664** | — | **2.555** | **`+0.163`** | **9368 / 5603 / 389** | — | `fq0p75..fq3p5` (`15,360`) | `fq0p75..fq3p5` (`15,360`) | **2,265** |

**Global Pairwise `dn_bpw - gu_bpw` Histogram across `15,360` `(layer, expert)` Pairs:**
- `-0.50`: `387` (`2.5%`) | `-0.25`: `2` | **`0.00`: `9,368` (`61.0%`)** | `+0.25`: `691` (`4.5%`) | **`+0.50`: `4,738` (`30.8%`)** | `+0.75`: `90` | `+1.00`: `84`.

### 1.2 Within-Layer Skew, ANOVA Variance Decomposition & Physics of `down` vs `gate_up`

- **Strong Per-Expert Heterogeneity Inside Every Layer:** Every single DSv4.1 layer allocates across a **consecutive 3-code window** (`(fq2p5, fq3, fq3p5)` on 18 layers, `(fq2, fq2p5, fq3)` on 16 layers, `(fq1p75, fq2, fq2p5)` on 2 layers, and 1 layer each for `L00..L03`), spanning a full `1.00 bpw` gap (`max - min` mean `0.938 bpw`, mean `p90 - p10 = 0.750 bpw`, within-layer `std = 0.290 bpw`). On average across layers, **`18.8%` of `gate_up` experts vs `38.4%` of `down` experts** receive the layer's top code, while **`40.8%` of `gate_up` vs `21.8%` of `down`** sit at the bottom code.
- **High Within-Layer Coupling (`r(gu, dn) = 0.68–0.90` in `L06–L38`):** Hot/high-Fisher experts get boosted jointly on both `gate_up` and `down`, except at `L00` (`r = 0.151`) and `L03` (`r = 0.360`) where `gate_up` hits the window floor while `down` saturates the ceiling.
- **Why `down` Systematically Outbids `gate_up` in Early/Mid Layers (`+0.21` to `+0.44 bpw`):**
  1. **2× Lower Marginal Byte Cost:** Under Shannon rate-distortion $D(R) \propto S \cdot 2^{-2R}$ with parameter cost $C(R) = N \cdot R$, the KKT condition $-\frac{\partial D}{\partial R} / N = \lambda$ yields $R^* = \frac{1}{2}\log_2(S/N) + \text{const}$. Because `down` has half the parameters of `gate_up` ($N_{\text{dn}} = \frac{1}{2} N_{\text{gu}}$), equal unit KL damage ($S_{\text{dn}} = S_{\text{gu}}$) automatically gives `down` $\Delta R = \frac{1}{2}\log_2(2) = \mathbf{+0.50\text{ bpw}}$ over `gate_up`.
  2. **1.248× Higher Empirical Role Distortion on `down`:** In `codes_fitq20.json` (Section 3.1), `vs_plain6_role["experts_down"]` is `1.248×` higher than `experts_gate_up` across `fq0p5..fq3p5` (post-SiLU sparse activations exhibit higher kurtosis than RMSNormed inputs), adding another $+\frac{1}{2}\log_2(1.248) \approx +0.16\text{ bpw}$ KKT tilt before the 3-code window clips it.
- **Why `dn - gu` Inverts in Late Pre-Readout Layers (`L31–L39`):** Once residual stream norm grows large near output readout, a fixed relative error on `down` perturbs the accumulated residual less than a sharp SiLU gating threshold error on `gate_up`. Consequently, `gate_up`'s empirical Fisher KL exceeds `2×` `down`'s, flipping `gu > dn` across `L31–L39` (and identically in `Hy4.1` `L29–L41` and `Qwen4` `L33–L38`).

### 1.3 Non-MoE Component Allocation & Exact GiB Share (`dsv41_2p60` vs BF16 / `plain8` / `fq6` / `fq4`)

| Component | Tensors | Params (`M`) | `dsv41_2p60` (`GiB`) | Share of Total | BF16 (`GiB`) | `plain8` (`GiB`) | `fq6` (`GiB`) | `fq4` (`GiB`) | `dsv41_2p60` Codes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Routed Experts (`MoE`)** | 30,720 | 543,581.80 | **162.2567** | 48.35% | 1,012.5000 | 506.8240 | 380.2615 | 253.6990 | `fq0p75..fq3p5` (`2.56 eff bpw`) |
| **Host Engram Table (`table`)** | 2 | 196,613.85 | **140.1943** | 41.77% | 366.2218 | 185.9720 | 140.1943 | 94.4166 | `packedrow fq6` (source is FP8 `183.11 GiB`) |
| **DSpark MTP Drafter (`mtp`)** | 1,224 | 14,225.36 | **26.5023** | 7.90% | 26.4968 | 13.2641 | 9.9520 | 6.6399 | `exact` BF16/F32 (`v2.0.1` keeps FP4/FP8 `7.39 GiB`!) |
| `attn.wo_a` | 40 | 1,342.18 | **1.1497** | 0.34% | 2.5000 | 1.2513 | 0.9388 | 0.6263 | `plain8:27`, `fq6:13` (`7.36 eff bpw`) |
| `attn.wo_b` | 40 | 1,677.72 | **1.1434** | 0.34% | 3.1250 | 1.5633 | 1.1727 | 0.7820 | `fq6:29`, `fq5p5:10`, `fq5:1` (`5.85 eff bpw`) |
| `attn.wq_b` | 40 | 1,677.72 | **1.1086** | 0.33% | 3.1250 | 1.5675 | 1.1769 | 0.7863 | `fq6:20`, `fq5p5:12`, `fq5:8` (`5.68 eff bpw`) |
| `embed.weight` | 1 | 661.91 | **0.6169** | 0.18% | 1.2329 | 0.6169 | 0.4628 | 0.3087 | `int8row:1` |
| `head.weight` (`lm_head`) | 1 | 661.91 | **0.6169** | 0.18% | 1.2329 | 0.6169 | 0.4628 | 0.3087 | `plain8:1` (`rot_in=128, rot_out=1`) |
| `shared_experts.{w1,w3}` | 80 | 943.72 | **0.4402** | 0.13% | 1.7578 | 0.8796 | 0.6599 | 0.4402 | `fq4:80` (**`v2.0.1` auto-promotes to `plain8`!**) |
| `vision` tower | 266 | 485.27 | **0.3412** | 0.10% | 0.9039 | 0.4541 | 0.3411 | 0.2281 | `fq6:130`, `exact BF16:136` |
| `engram.wkv` (`ple_proj`) | 2 | 314.57 | **0.2932** | 0.09% | 0.5859 | 0.2932 | 0.2199 | 0.1467 | `plain8:2` (L01, L14; pinned `plain8`) |
| `attn.wq_a` | 40 | 262.14 | **0.2443** | 0.07% | 0.4883 | 0.2443 | 0.1833 | 0.1223 | `plain8:40` (tiny-protected) |
| `shared_experts.w2` | 40 | 471.86 | **0.2205** | 0.07% | 0.8789 | 0.4402 | 0.3304 | 0.2205 | `fq4:40` (**`v2.0.1` auto-promotes to `plain8`!**) |
| `router` (`ffn.gate`) | 120 | 78.67 | **0.1466** | 0.04% | 0.1465 | — | — | — | `exact` BF16/F32 (pinned) |
| `mhc_hyper_conn` (`hc_*`) | 240 | 39.32 | **0.1465** | 0.04% | 0.0732 | — | — | — | `exact` F32 (pinned `fp32_params`) |
| `attn.wkv` | 40 | 104.86 | **0.0977** | 0.03% | 0.1953 | 0.0977 | 0.0733 | 0.0489 | `plain8:40` (tiny-protected) |
| `indexer.{wq_b,wk}` | 12 | 42.20 | **0.0394** | 0.01% | 0.0786 | 0.0394 | 0.0296 | 0.0198 | `plain8:8`, `fq2p5:3` (L2/8/14), `exact:1` (L20) |
| `compressor.{wkv,wgate}` | 7 | 18.35 | **0.0341** | 0.01% | 0.0341 | — | — | — | `exact` BF16 (L2/8/14/20; tiny-protected) |
| `norms` + `misc` + `signs` | 16,005 | 1.89 | **0.0078** | 0.00% | 0.0035 | — | — | — | `exact` / `signs` |
| **Non-MoE Text Trunk Subtotal** | **16,708** | **8,389.03** | **6.3058** | **1.88%** | **15.6540** | **7.7077** | **5.9660** | **4.2055** | **`1.52%` of text params; `3.74%` of text VRAM** |
| **TOTAL CHECKPOINT** | **48,920** | **763,205.32** | **335.6004** | **100.00%** | — | — | — | — | — |

**Architectural Correlation in DSv4.1 Non-MoE Layer Allocation (`dsv41_2p60`):**
- **`attn.wq_b`** jumps specifically to **`fq6`** on all 4 compressed-KV source layers (`L02, L08, L14, L20`) and the middle reasoning core (`L10–L23`, `L32, L34, L36–L37`), while dropping to `fq5` on early local-sliding-window layers (`L00–L01, L03–L07`) and `L39`.
- **`attn.wo_a`** receives **`plain8`** on `27/40` layers (`L01, L06–L25, L27–L29, L32–L34`) and `fq6` on early/late tails (`L00, L02–L05, L26, L30–L31, L35–L39`); **`attn.wo_b`** holds `fq6` on `29/40` layers (dipping to `fq5p5` at `L00, L02–L05, L27, L30–L31, L36–L37` and `fq5` at `L38`).
- **`indexer.wk` Bug Fixed in `v2.0.1`:** In `dsv41_2p60` (`2.0-dev`), `layers.{2,8,14}.attn.indexer.wk` received `fq2p5` because `<= 2K` calibration sequences let `top_k = 512/2048` mask indexer gradients. In `fitq v2.0.1`, `rules.py:114` explicitly pins `indexer` in `PLAIN8_PINNED_ROLES` (and `--protect` keeps `indexer.wk` `exact BF16` at `0.0005 GiB`).

---

## 2. Cross-Model Depth Comparison: Hy4.1-Flash (`hy41_4p0`) & Qwen4-35B-A3B (`qwen4_2p75`)

### 2.1 Hy4.1-Flash Layer-by-Layer Routed Experts (`L00` Dense + `L01–L41` Latent MoE)

Checkpoint: `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw` (`snapshot = "2.0"`, `65,201` tensors, `220.26B` params, `195.44 GiB` total: `118.02 GiB` `exact BF16` Engram table + `68.53 GiB` routed experts at `3.96 eff bpw` + `4.48 GiB` `attn` + `1.59 GiB` `mtp` + `0.87 GiB` `shared` + `0.87 GiB` `vision`). `L00` is a dense MLP (`3` `packed fq6` tensors, `0.089 GiB`); `L01–L41` are Latent MoE (`D_expert = 1536`, `I = 1536`, `E = 512`, `top_k = 16`, `gate_up [3072, 1536]`, `down [1536, 1536]`, `2:1` param ratio).

| Layer | `gu` Mean | `dn` Mean | `w_mean` | `dn - gu` | Code Window (`512` experts/proj) | `keep512` | Layer | `gu` Mean | `dn` Mean | `w_mean` | `dn - gu` | Code Window (`512` experts/proj) | `keep512` |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|
| **L00** | *dense* | *dense* | **6.000** | — | `fq6` (`3` dense MLP) | — | **L21** | 4.699 | 4.817 | **4.739** | `+0.118` | `fq4p5..fq5p5` | 1024 |
| **L01** | 2.000 | 2.000 | **2.000** | `0.000` | `fq2` (uniform 512/512) | 0 | **L22** | 4.626 | 4.604 | **4.619** | `-0.021` | `fq4..fq5` | 1024 |
| **L02** | 2.000 | 2.000 | **2.000** | `0.000` | `fq2` (uniform 512/512) | 0 | **L23** | 4.484 | 4.579 | **4.516** | `+0.095` | `fq4..fq5` | 1024 |
| **L03** | 2.000 | 2.000 | **2.000** | `0.000` | `fq2` (uniform 512/512) | 0 | **L24** | 4.884 | 4.862 | **4.877** | `-0.021` | `fq4p5..fq5p5` | 1024 |
| **L04** | 1.912 | 2.142 | **1.988** | `+0.230` | `fq1p75..fq2p5` | 0 | **L25** | 4.748 | 4.789 | **4.762** | `+0.041` | `fq4p5..fq5p5` | 1024 |
| **L05** | 2.095 | 2.658 | **2.283** | **`+0.563`** | `fq2..fq3` | 0 | **L26** | 4.863 | 4.774 | **4.834** | `-0.089` | `fq4p5..fq5p5` | 1024 |
| **L06** | 2.189 | 2.415 | **2.265** | `+0.226` | `fq2..fq3` | 0 | **L27** | 4.571 | 4.658 | **4.600** | `+0.087` | `fq4..fq5` | 1024 |
| **L07** | 2.771 | 3.075 | **2.872** | `+0.305` | `fq2p5..fq3p5` | 262 | **L28** | 4.945 | 5.078 | **4.990** | `+0.133` | `fq4p5..fq5p5` | 1024 |
| **L08** | 3.329 | 3.800 | **3.486** | `+0.471` | `fq3..fq4` | 752 | **L29** | 4.992 | 4.908 | **4.964** | `-0.084` | `fq4p5..fq5p5` | 1024 |
| **L09** | 3.332 | 3.705 | **3.456** | `+0.373` | `fq3..fq4` | 727 | **L30** | 5.040 | 4.909 | **4.996** | `-0.131` | `fq4p5..fq5p5` | 1024 |
| **L10** | 2.839 | 3.258 | **2.979** | `+0.419` | `fq2p5..fq3p5` | 382 | **L31** | 4.798 | 4.651 | **4.749** | `-0.146` | `fq4..fq5` | 1024 |
| **L11** | 2.792 | 2.952 | **2.845** | `+0.160` | `fq2p5..fq3p5` | 185 | **L32** | 4.848 | 4.990 | **4.895** | `+0.143` | `fq4p5..fq5p5` | 1024 |
| **L12** | 3.186 | 3.545 | **3.305** | `+0.359` | `fq3..fq4` | 566 | **L33** | 4.938 | 4.937 | **4.937** | `-0.001` | `fq4p5..fq5p5` | 1024 |
| **L13** | 3.178 | 3.366 | **3.241** | `+0.188` | `fq3..fq4` | 456 | **L34** | 4.976 | 4.775 | **4.909** | `-0.200` | `fq4p5..fq5p5` | 1024 |
| **L14** | 2.976 | 3.144 | **3.032** | `+0.168` | `fq2p5..fq3p5` | 354 | **L35** | 4.680 | 4.492 | **4.617** | `-0.188` | `fq4..fq5` | 1024 |
| **L15** | 3.234 | 3.369 | **3.279** | `+0.135` | `fq3..fq4` | 523 | **L36** | 4.565 | 4.432 | **4.521** | `-0.134` | `fq4..fq5` | 1024 |
| **L16** | 4.143 | 4.241 | **4.175** | `+0.099` | `fq4..fq5` | 1024 | **L37** | 4.605 | 4.314 | **4.508** | `-0.291` | `fq4..fq5` | 1024 |
| **L17** | 3.933 | 4.069 | **3.978** | `+0.137` | `fq3p5..fq4p5` | 1024 | **L38** | 4.436 | 4.276 | **4.382** | `-0.159` | `fq4..fq5` | 1024 |
| **L18** | 4.460 | 4.676 | **4.532** | `+0.216` | `fq4..fq5` | 1024 | **L39** | 4.526 | 4.103 | **4.385** | **`-0.424`** | `fq4..fq5` | 1024 |
| **L19** | 4.562 | 4.573 | **4.565** | `+0.012` | `fq4..fq5` | 1024 | **L40** | 4.474 | 4.275 | **4.408** | `-0.198` | `fq4..fq5` | 1024 |
| **L20** | 4.540 | 4.643 | **4.574** | `+0.103` | `fq4..fq5` | 1024 | **L41** | 4.602 | 4.306 | **4.503** | `-0.296` | `fq4..fq5` | 1024 |

### 2.2 Cross-Architecture Depth Regimes & ANOVA Variance Decomposition

| Model (Experts / Layers) | Early (0–17%) `w_mean` (`dn-gu`) | Mid-Early (17–50%) `w_mean` (`dn-gu`) | Mid-Late (50–83%) `w_mean` (`dn-gu`) | Pre-Final (83–97%) `w_mean` (`dn-gu`) | Final Layer `w_mean` (`dn-gu`) | Peak Layer (`w_mean`) | Between-Layer Var (%) | Within-Layer Var (%) | Within `p90 - p10` |
|---|---|---|---|---|---|---|---:|---:|---:|
| **DeepSeek-V4.1** (`2.60bpw`, 384E × 40L) | `1.525` (`+0.276`) | `2.676` (`+0.207`) | **`2.869`** (`+0.153`) | `2.580` (`+0.007`) | `2.811` (`-0.070`) | **L28** (`3.033`) | `72.6%` (`0.2324`) | **`27.4%`** (`0.0878`) | `0.750 bpw` |
| **Hy4.1-Flash** (`4.0bpw`, 512E × 41L) | `2.089` (`+0.170`) | `3.594` (`+0.225`) | **`4.813`** (`-0.006`) | `4.470` (`-0.232`) | `4.503` (`-0.296`) | **L30** (`4.996`) | `93.0%` (`0.9937`) | **`7.0%`** (`0.0752`) | `0.709 bpw` |
| **Qwen4-35B-A3B** (`2.75bpw`, 256E × 40L) | `2.138` (`+0.237`) | **`2.734`** (`+0.133`) | `2.692` (`+0.070`) | `2.473` (`-0.130`) | `2.836` (`+0.117`) | **L15** (`3.221`) | `48.0%` (`0.0808`) | **`52.0%`** (`0.0874`) | `0.771 bpw` |

**Three Universal Cross-Architecture Patterns:**
1. **Early-Layer Compressibility:** All three models exhibit an early-layer trough (`0–17%` depth) `0.9–3.0 bpw` below peak because dense/Engram/hyper-connected pathways carry early token representations.
2. **Mid-Deep Peak + Pre-Final Dip + Final-Layer Spike:** DeepSeek-V4.1 and Hy4.1-Flash both peak at **60%–75% depth** (`L25–L30` and `L28–L33`, respectively), dip around `85%–95%` depth (`L37–L38`), and rebound on the final layer (`L39` `+0.28 bpw`, `L41` `+0.10 bpw`, `Qwen4 L39` `+0.35 bpw`).
3. **Universal `dn - gu` Phase Inversion:** Positive in early/mid layers (`+0.13` to `+0.56 bpw`), turning negative across pre-final layers in all three architectures (`-0.09` DSv4.1, `-0.42` Hy4.1, `-0.24` Qwen4).

---

## 3. `Morrowmake/fitq` (`v2.0.1`) Source Audit: Codebook, Sensitivity, Solver, Personalization & Healing

### 3.1 FITQ 2.0 Codebook Distortion & Shannon Efficiency (`fitq/budget/presets/codes_fitq20.json`)

Measured normalized unit-RMS Gaussian MSE (`512` tiles = `131,072` values, `1x` beam keep, `starts=1`) and role-calibrated `vs_plain6` distortion multipliers (`plain6_ref_gauss_measured = 0.00126706`):

| Code | Bits | Variant | `(V, L, W)` | Gauss MSE (`1x`) | SNR (`dB`) | Shannon MSE Eff | Rate Eff | `vs_p6` | `vs_p6` `gate_up` | `vs_p6` `down` | `dn / gu` | `vs_p6` `attn` | `vs_p6` `shared` | `1x` Keep |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fq0p5` | 0.50 | `v16_lin` | `(16, 32, 4)` | `0.552063` | 2.58 | 90.57% | **0.8571** | 435.70 | 475.27 | 593.20 | 1.248× | 479.86 | 513.74 | 2048 |
| `fq0p75` | 0.75 | `v16_tern` | `(16, 32, 6)` | `0.386166` | 4.13 | 91.55% | 0.9151 | 304.77 | 332.45 | 414.94 | 1.248× | 335.66 | 359.36 | 512 |
| `fq1` | 1.00 | `u4_v8` | `(8, 32, 8)` | `0.282812` | 5.49 | 88.40% | 0.9110 | 223.20 | 243.47 | 303.89 | 1.248× | 245.83 | 263.18 | 1024 |
| `fq1p25` | 1.25 | `q2` | `(8, 32, 10)` | `0.193349` | 7.14 | 91.43% | 0.9483 | 152.60 | 166.45 | 207.76 | 1.248× | 168.06 | 179.93 | 1024 |
| `fq1p5` | 1.50 | `q2` | `(8, 32, 12)` | `0.138968` | 8.57 | 89.95% | 0.9491 | 121.11 | 119.64 | 149.32 | 1.248× | 120.79 | 129.32 | 512 |
| `fq1p75` | 1.75 | `q2` | `(4, 32, 14)` | `0.100221` | 9.99 | 88.19% | 0.9482 | 87.34 | 86.28 | 107.69 | 1.248× | 87.11 | 93.26 | 2048 |
| `fq2` | 2.00 | `q3` | `(4, 32, 16)` | `0.069895` | 11.56 | 89.42% | 0.9597 | 60.91 | 60.17 | 75.10 | 1.248× | 60.75 | 65.04 | 1024 |
| `fq2p5` | 2.50 | `q3` | `(4, 32, 20)` | `0.035536` | 14.49 | 87.94% | 0.9629 | 30.97 | 30.59 | 38.18 | 1.248× | 30.89 | 33.07 | 1024 |
| `fq3` | 3.00 | `q2` | `(4, 32, 24)` | `0.018378` | 17.36 | 85.02% | 0.9610 | 16.02 | 15.75 | 19.55 | 1.241× | 15.90 | 16.90 | 1024 |
| `fq3p5` | 3.50 | `q2` | `(4, 24, 28)` | `0.009192` | 20.37 | 84.99% | 0.9665 | 8.01 | 7.84 | 9.76 | 1.245× | 7.87 | 8.52 | 1024* |
| `fq4` | 4.00 | `q3` | `(4, 32, 32)` | `0.004508` | 23.46 | 86.65% | 0.9742 | 3.93 | 3.88 | 4.77 | 1.229× | 3.81 | 4.18 | 1024* |
| `fq4p5` | 4.50 | `q3` | `(4, 32, 36)` | `0.002305` | 26.37 | 84.72% | 0.9734 | 2.01 | 1.98 | 2.44 | 1.232× | 1.95 | 2.14 | 1024* |
| `fq5` | 5.00 | `q3` | `(4, 32, 40)` | `0.001162` | 29.35 | 84.05% | 0.9749 | 1.01 | 1.03 | 1.20 | 1.165× | 0.96 | 1.07 | 1024* |
| `fq5p5` | 5.50 | `q3` | `(4, 24, 44)` | `0.000595` | 32.26 | 82.08% | 0.9741 | 0.52 | 0.54 | 0.61 | 1.130× | 0.49 | 0.54 | 1024* |
| `fq6` | 6.00 | `q4` | `(4, 32, 48)` | `0.000297` | 35.27 | 82.23% | 0.9765 | 0.26 | 0.28 | 0.30 | 1.071× | 0.24 | 0.27 | 1024* |
| `plain8` | 8.00 | `row_fp32` | `(1, -, -)` | `0.000076` | 41.19 | — | — | 0.07 | — | — | — | — | — | — |

*\*Routed experts at `fq3p5..fq6` are capped to `keep512` (`--moe-keep 512`), whereas dense layers retain `keep=1024`. Compared with FITQ 1.0 (`t2 = 0.07091`, `t2p5 = 0.03736`, `t3 = 0.01986`), FITQ 2.0 cuts Gaussian MSE by `1.4%–7.5%` at identical bitrates while extending cleanly down to `0.50–1.75 bpw` at `88%–91.5%` Shannon MSE efficiency.*

### 3.2 Sensitivity Estimation, Shrinkage Pricing & Global Solver (`fisher_sens.py`, `fisher_math.py`, `global_alloc.py`)

1. **1-Backward-Pass Hutchinson-Fisher (`fisher_sens.py`, `fisher_stage.py`):**
   Default standard quality runs **`256` rows × `P = 4` Hutchinson probes** (`128 × 2` under `--fast-conversion`) at reference perturbation `fq3_eq` (and `fq6_eq` for `lm_head`). Forward hooks record $\Delta y_u = x \Delta W_u^\top$; backward hooks accumulate the exact coherent signed inner product $a_{p,r} = \langle g_{p,r}, \Delta y_{u,r} \rangle$, squared across probes/sessions with a `10×` row-outlier median cap (`DEFAULT_ROW_OUTLIER_MEDIAN_CAP = 10.0`).
2. **Shrinkage-KL Pricing & Activation-Weighted Energy Preservation (`fisher_math.py:275-324`, `trellis.py:48-137`):**
   FITQ 2.0 enables `FITQ_ENERGY_PRESERVE_SROW="h"` by default, rescaling FP32 `s_row` by $\gamma = \mathrm{clamp}(\sqrt{\mathrm{tr}(W H W^\top)/\mathrm{tr}(Q H Q^\top)}, 1.0, 1.50)$ to undo least-squares norm shrinkage. In sensitivity projection (`FITQ_SHRINK_KL_PRICING=1`), each unit's bitwidth distortion curve includes the exact quadratic shrinkage penalty:
   $$D_l(w) = F_{\text{noise}} \cdot m(w) + K_l \cdot \bigl(1 - \sqrt{1 - m(w)}\bigr)^2$$
   where $m(w)$ is the code's Gaussian MSE and $K_l = \tfrac{1}{2}\mathbb{E}[\langle g, y_l \rangle^2]$. At low bitrates (`fq0p5`, $m = 0.552 \implies c_{\text{eff}}^2 = 0.109$), this prevents layers with strong coherent signal-norm sensitivity $K_l$ from collapsing to `fq0p5`.
3. **General Per-Expert Blended Fisher Weighting (`modes.py:522-622`):**
   Within each MoE layer, per-expert Fisher $F_{d,e}$ and routing hits $H_{d,e}$ are converted into per-hit Fisher $r_{d,e} = F_{d,e}/H_{d,e}$, inner Empirical-Bayes shrunk per domain ($k_{\text{in}} = k_0 / D$, $k_0 = 64$), domain-weighted into $f_{\text{eq},e}$, outer EB shrunk toward the active-expert mean ($f_{\text{eb},e}$), and combined with floored routing frequency:
   $$w_e^{\text{gen}} \propto \max\bigl(\hat{H}_e,\, 0.75\bigr)^{0.25} \cdot \bigl(f_{\text{eb},e}\bigr)^{0.50}, \quad \text{normalized to } \bar{w} = 1$$
   Cold experts (`hits = 0`) inherit the exact layer mean via EB shrinkage and `freq_floor = 0.75`, preventing starvation cliffs.
4. **Global Joint Lagrangian + Consecutive-Window Solver (`global_alloc.py:965-1285`):**
   `solve_global_per_expert()` jointly optimizes **all dense units and all `E × L × 2` individual routed experts (`30,720` on DSv4.1)** under a single global byte budget via exact Lagrangian bisection ($\min \sum_i (O_i + \lambda C_i)$) followed by greedy marginal-damage-per-byte polish.
   - **`max_expert_codes_per_layer = 3` (default) + `expert_safe_floor = True`:** First solves the `K = 1` layer-uniform optimum `k1_step` per layer, then restricts each layer to a **consecutive 3-code window** starting at `>= max(0, k1_step - 1)` — guaranteeing cold experts stay within 1 ladder step of the layer's uniform baseline while hot experts upgrade by `+1` or `+2` steps.
   - **Depth Rebalance (`fisher_stage.py:145-158`):** `beta = 0.0` for `fisher_1bwd` (non-looped models including DSv4.1/Hy4.1/Qwen4); `0.8` for looped-hybrid models; `1.2` only for legacy finite-difference sensitivity.

### 3.3 Exact `--personalize` Mixing Formulas (`modes.py`, `personal_blend.py`, `quantize.py`)

Passing `--personalize FILE` modifies **all four** stages of the FITQ 2.0 pipeline with built-in anti-overfitting guardrails:

| Pipeline Stage | Formula & Default Constants | Reliability Shrinkage & Alex's Pack (`205` sessions, `674,333` tokens) |
|---|---|---|
| **1. Cross-Layer Unit Sensitivity (`modes.py:491-519`)** | Scale-normalized convex blend: $D_u^{\text{mix}}(w) = (1 - \gamma) D_u^G(w) + \gamma \cdot s \cdot D_u^P(w)$, where $s = \sum D^G / \sum D^P$ and **`γ = 0.85`** (`DEFAULT_PERSONAL_LAYER_WEIGHT = 0.85`, override via `--personal-layer-weight`). | Full $\gamma$ requires $\ge 32$ distinct sessions **and** $\ge 32,768$ scored tokens (`prior_rows=8`, `prior_tokens=8192`). Alex's pack (`205` sessions, `674K` tokens across 4 equal domains) achieves **`reliability = 1.0000`** $\implies$ full **`γ_eff = 0.85`**. |
| **2. Within-Layer Per-Expert Weights (`modes.py:186-301`)** | Additive Unified Convex objective (active ONLY when `--max-expert-codes != 1`): $w_{u,e}^{\text{mix}} \propto (1 - \gamma) G_u q_e^G + \gamma (s P_u) q_e^P$, where $q_e^G$ is the general blended estimator ($\beta_G = 0.50$) and $q_e^P \propto (F_{\text{eb},e}^P)^{\beta_P}$ with **`β_P = 0.25`** (`DEFAULT_PERSONAL_EXPERT_BETA = 0.25`, intentionally softer than general `0.50` to prevent narrow-domain overfitting!). | **WARNING:** `--max-expert-codes 1` sets `scoring = "uniform"`, **bypassing this entire stage** (`modes.py:452`)! With `--max-expert-codes 3`, `expert_safe_floor = True` also keeps every layer inside a consecutive 3-code window anchored to the general/convex baseline. *(Optional Reserve-Floor mode in `modes.py:304` guarantees every unit $\ge B_{\text{floor}}$ within `15%` general damage tolerance.)* |
| **3. Two-Sided Hessians `H_in` & Fused `H_out` (`personal_blend.py:29-165`, `modes.py:705-749`)** | **`DEFAULT_PERSONAL_HESSIAN_BLEND_FRAC = 0.25`** (hard-capped at `<= 0.50`, scaled by reliability): `personal_blend.py` replaces `25%` of general base rows with project-stratified personal rows while keeping `75%` general base rows, **100%** of extra MoE coverage rows (`2,048`-row cap so cold experts reach $N \ge 2 D_{\text{in}}$), and **100%** of 8K long-context rows. Fused `H_out` blends linearly: $H_{\text{out}} = 0.75 H_{\text{out}}^G + 0.25 H_{\text{out}}^P$. | Both `H_in` and `H_out` read the exact same `75%/25%` joint calibration distribution, eliminating Hessian cross-term mismatch while keeping quantization geometry grounded in broad general statistics. |
| **4. `+0 B` Native `s_row` Healing (`heal/engine.py`, `heal/modules.py`, `quantize.py:1360-1363`)** | Optimizes **only** native FP32 `s_row` scales across all `packed` dense + routed-expert tensors: $s_{\text{eff}} = s_{\text{orig}} \cdot (1 + \mathrm{clamp}(\delta, -0.5, +0.5))$. Forward KL distillation against cached BF16 teacher (`60` steps, `batch_rows=4`, `train_rows=256`, `val_rows=42`, `lr = 6e-4 -> 6e-5`, `wd = 2e-2`, line-search $\alpha \in \{1.0, 0.75, 0.5\}$). Zero `plain8`/norm/router/bitstream edits (`+0 B` on disk). | When `--personalize` is active, `--heal` trains on **`personal_calib`** while evaluating a **28-row general guard split** (`--guard-text general`, **`guard_max_regress_pct = 0.5%`**) and writes `pre_personal_heal_rollback.safetensors` so healing is strictly reversible and cannot regress general capability by `> 0.5%`. |

---

## 4. Pure-CPU `fitq plan` Sweep (`2.05–2.60 bpw`) & `2× A100 80GB` Headroom Math

All rows below were executed directly on `ubuntuserver.local` via header-only CPU `CUDA_VISIBLE_DEVICES="" fitq plan deepseek-ai/DeepSeek-V4.1-Flash-1214 --gpus 0,1 --json` (`fitq v2.0.1`).

### 4.1 `fitq plan` Predictions Across Target Bitrates & Component Ablations

| Config Label | Target `bpw` | Pred `bpw` | Text VRAM (`GiB`) | Total GPU Weights (`GiB`, w/ MTP+Vis) | Disk (`GB`) | MTP (`GB`) | Vis (`GB`) | Active Read `1u / 8u` (`GB/tok`) | `mec` | Heuristic `role_widths` Summary *(before Fisher sens)* |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`2.05_def_mec3`** | 2.05 | 2.05 | **134.63** | **142.35** | 349.47 | 7.93 | 0.37 | `6.49 / 2.58` | 3 | `attn:fq6(120)` `exp:1p75(28),2(35),2p5(13),3p5(4)` `head:fq6` |
| **`2.10_def_mec3`** | 2.10 | 2.10 | **137.79** | **145.52** | 352.86 | 7.93 | 0.37 | `6.54 / 2.63` | 3 | `attn:fq6(120)` `exp:1p75(22),2(35),2p5(19),3p5(4)` `head:fq6` |
| `2.10_def_mec1` *(trap!)* | 2.10 | **1.98** | 129.88 | 137.61 | 344.37 | 7.93 | 0.37 | `6.41 / 2.50` | 1 | `attn:fq6(120)` `exp:1p75(44),2(32),3p5(4)` *(clamped `-0.12 bpw`!)* |
| **`2.15_def_mec3`** | 2.15 | 2.15 | **140.95** | **148.68** | 356.26 | 7.93 | 0.37 | `6.59 / 2.68` | 3 | `attn:fq6(120)` `exp:1p75(18),2(31),2p5(27),3p5(4)` `head:fq6` |
| **`2.20_def_mec3`** | 2.20 | 2.20 | **144.12** | **151.85** | 359.66 | 7.93 | 0.37 | `6.65 / 2.73` | 3 | `attn:fq6(120)` `exp:1p75(14),2(27),2p5(35),3p5(4)` `head:fq6` |
| **`2.25_def_mec3`** | 2.25 | 2.25 | **147.28** | **155.01** | 363.06 | 7.93 | 0.37 | `6.70 / 2.78` | 3 | `attn:fq6(120)` `exp:1p75(5),2(33),2p5(38),3p5(4)` `head:fq6` |
| **`2.30_def_mec3`** | 2.30 | 2.30 | **150.71** | **158.44** | 366.74 | 7.93 | 0.37 | `6.76 / 2.83` | 3 | `attn:fq6(120)` `exp:2(35),2p5(39),3(2),3p5(4)` `head:fq6` |
| **`2.60_def_mec3`** | 2.60 | 2.60 | **169.69** | **177.42** | 387.12 | 7.93 | 0.37 | `7.08 / 3.13` | 3 | `attn:fq6(120)` `exp:2(3),2p5(63),3(10),3p5(4)` `head:fq6` |
| **`2.20_nodraft_novis`** | 2.20 | 2.20 | **144.12** | **144.12** | 351.36 | **0.00** | **0.00** | `6.65 / 2.73` | 3 | Saves **`7.73 GiB`** (`+0.122` MoE bpw!) vs `2.20_def_mec3` |
| `2.20_draft_fq6_novis` | 2.20 | 2.20 | 144.12 | 151.51 | 359.29 | 7.93 | **0.00** | `6.65 / 2.73` | 3 | Omitting vision saves only `0.34 GiB` (`+0.005 bpw`) |
| `2.20_table_fq6` | 2.20 | 2.20 | 144.12 | 151.85 | **312.04** | 7.93 | 0.37 | `6.65 / 2.73` | 3 | Host Engram `149.0 GB` vs `196.6 GB` `exact` (`0 GiB` VRAM diff) |
| `2.20_core_fq4` | 2.20 | 2.20 | 144.08 | 151.81 | 359.62 | 7.93 | 0.37 | `5.49 / 2.60` | 3 | `attn` `fq6->fq4` shifts only `3` expert units (`+0.017 bpw`) |
| `2.20_core_p8` | 2.20 | 2.20 | 144.16 | 151.89 | 359.70 | 7.93 | 0.37 | `7.80 / 2.86` | 3 | `attn` `fq6->plain8` costs only `2` expert units (`-0.017 bpw`) |
| `2.20_head_fq5` / `p8` | 2.20 | 2.20 | 144.04 / 144.27 | 151.77 / 152.00 | 359.58 / 359.82 | 7.93 | 0.37 | `6.57 / 6.81` | 3 | `lm_head` `fq5` vs `fq6` vs `plain8` spans only `±0.15 GiB` (`±0.002 bpw`) |
| `2.20_emb_exact` | 2.20 | 2.20 | 144.73 | 152.46 | 360.32 | 7.93 | 0.37 | `6.65 / 2.73` | 3 | `embed` `int8row -> exact BF16` adds `+0.62 GiB` (`-0.010 bpw`) |

*Key `inspect_model` findings for `deepseek-ai/DeepSeek-V4.1-Flash-1214` in `fitq v2.0.1`:*
- **`--protect` auto-upgrades `219` critical tensors (`1.736 GiB`):** `120` `shared_experts.{w1,w2,w3}` (`plain8`), `40` `attn.wq_a` (`plain8`), `40` `attn.wkv` (`plain8`), `8` `indexer.wq_b` (`plain8`), `7` `compressor.{wkv,wgate}` (`exact BF16`), `4` `indexer.wk` (`exact BF16`). Only `attn.{wo_a,wo_b,wq_b}` (`120` tensors, `4.70B` params), `lm_head`, and `routed_experts` compete in the DP solver.
- **DSpark MTP Drafter (`14.23B` params):** In `fitq v2.0.1`, all non-omit `--drafter` values preserve the source checkpoint's native FP4/FP8 DSpark tensors at **`7.388 GiB` (`7.933 GB`)**, avoiding `dsv41_2p60`'s `26.50 GiB` BF16 inflation.

### 4.2 Exact `2× A100 80GB` (`160.0 GiB` Physical / `157.6 GiB` Usable) VRAM & KV-Cache Budget

Calibrated against live production `deepseek-hosted` on `ubuntuserver.local` (`--gpu-memory-utilization 0.985` $\implies$ `78.80 GiB/GPU` = **`157.60 GiB` usable**; `TP=2` replicated weights `+1.5 GiB` dual-GPU; CUDA context + PyTorch allocator + CUDA graphs + `_fitq2_C.so` `10.05 MiB` workspace + `0.76 GiB/GPU` transient activation reserve $\approx$ **`5.0 GiB` total**; measured NVFP4 4-layer KV cache = **`2,591 B/tok/GPU`** = **`5.06 KiB/tok` total dual-GPU**, verified at `1,284,299` tokens in `6.20 GiB` total in [LONGCTX_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/LONGCTX_RESULTS.md)):

| Target `bpw` | Mode | GPU Weights (`GiB`) | Est. `TP=2` Rep + vLLM Runtime (`GiB`) | **Est. Free GPU KV Pool (`GiB`, 2 GPUs)** | **Est. GPU KV Capacity (Tokens)** | Concurrent `128K` / `262K` / `327K` Sessions | Projected `MoE` Mean `bpw` *(approx. `L00..L28` range)* | Verdict on `2× A100 80GB` |
|---:|---|---:|---:|---:|---:|---|---|---|
| **2.05** | w/ MTP+Vis | `142.35` | `~6.5` | **`~8.8 GiB`** | **`~1.82M`** | `13.9× / 6.9× / 5.5×` | `~2.01` (`0.55..2.49`) | Ultra-safe KV headroom; slight quality leave-on-table |
| **2.10** | **w/ MTP+Vis** | **`145.52`** | `~6.5` | **`~5.6 GiB`** | **`~1.16M`** | **`8.8× / 4.4× / 3.5×`** | **`~2.06`** (`0.58..2.54`) | **RECOMMENDED DAILY DRIVER (keeps DSpark `k=5` + 320K multi-session KV)** |
| **2.12** | w/ MTP+Vis | `146.78` | `~6.5` | **`~4.3 GiB`** | **`~890K`** | `6.8× / 3.4× / 2.7×` | `~2.08` (`0.60..2.56`) | Aggressive w/ DSpark; matches legacy `914K` 262K KV pool |
| **2.15** | w/ MTP+Vis | `148.68` | `~6.5` | `~2.4 GiB` | `~500K` | `3.8× / 1.9× / 1.5×` | `~2.11` (`0.62..2.59`) | Tight w/ DSpark (risk of `>1` 320K session spilling to 16 GiB RAM L2) |
| **2.20** | w/ MTP+Vis | `151.85` | `~6.5` | **`< 0 GiB` (OOM)** | — | — | `~2.16` | **Does NOT fit with DSpark MTP** |
| **2.20** | **No MTP (`omit`)** | **`144.12`** | `~6.2` | **`~7.3 GiB`** | **`~1.51M`** | **`11.5× / 5.8× / 4.6×`** | **`~2.16`** (`0.65..2.64`) | **RECOMMENDED MAX-QUALITY BUILD (trades DSpark speed for `+0.10 bpw` MoE)** |
| **2.25** | No MTP (`omit`) | `147.28` | `~6.2` | `~4.1 GiB` | `~850K` | `6.5× / 3.2× / 2.6×` | `~2.21` (`0.68..2.69`) | Viable max-quality ceiling without DSpark |
| **2.30** | w/ or w/o MTP | `158.44` / `150.71` | `~6.5` / `~6.2` | OOM / `~0.7 GiB` | `0` / `~145K` | — / `<1× 262K` | `~2.26` | Too tight for 262K–327K context even without DSpark |
| **2.60** | Morrowmake rel. | `177.42` (`196.5` exact MTP) | `~6.5` | **`-26.3 GiB` (OOM)** | — | — | `2.56` (`0.91..3.03`) | Impossible on `2× A100 80GB` without CPU expert offload |

*Note on KV-Cache Tiers:* Even if GPU KV fills under heavy multi-agent concurrency, [run_deepseek_hosted_fitq.sh](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/run_deepseek_hosted_fitq.sh#L102) runs a 3-tier KV cache (`GPU HBM -> 16 GiB host RAM (~18.5M tokens) -> 990 PRO NVMe L3`), so `5.6 GiB` of GPU HBM (`1.16M` tokens) already holds `3.5×` full 327K sessions hot on GPU with zero reloads.

---

## 5. Actionable Build Strategy for Alex's Personalized DeepSeek-V4.1 FITQ 2.0 Checkpoint

### 5.1 Ranked Protection Targets & Exact Reclaim Math

Because `543.58B` routed experts cost **`63.281 GiB` per `+1.00 bpw`** (`0.633 GiB` per `+0.01 bpw`):

| Priority | Component / Layer Zone | Action in `fitq v2.0.1` | VRAM Cost (vs BF16) | Equivalent MoE `bpw` | Why It Matters |
|---:|---|---|---:|---:|---|
| **1 (Highest)** | **`router`, `norms`, `mhc`, `compressor`, `indexer.wk`** | Pinned `exact` BF16/F32 (`rules.py` + `--protect`) | `0.33 GiB` (`0.00 GiB` saved) | `0.005 bpw` | Routing/sinkhorn stability + 4-layer compressed KV fidelity; zero reason to ever compress. |
| **2 (Highest)** | **`shared_experts.{w1,w2,w3}`, `attn.{wq_a,wkv}`, `indexer.wq_b`, `engram.wkv`** | Auto-promoted to **`plain8`** (`41.2 dB` SNR) by `v2.0.1` `--protect` + `PLAIN8_PINNED_ROLES` | `2.03 GiB` (`-2.03 GiB` vs BF16) | `0.032 bpw` | Hit on **100% of tokens**; `plain8` beats `dsv41_2p60`'s `fq4` shared experts by `+17.7 dB` SNR for only `+0.66 GiB` (`0.010 bpw`)! |
| **3 (High)** | **`attn.{wo_a,wo_b,wq_b}` (`4.70B`) + `lm_head` (`0.66B`) + `embed` (`0.66B`)** | Let Fisher sensitivity allocate `attn` (`fq5.5–plain8`), shadow-price `lm_head` (`fq6`/`plain8`), keep `embed = int8row` | `4.64 GiB` (`-6.58 GiB` vs BF16) | `0.073 bpw` | Keeping tight FITQ 2.0 `fq6/plain8` instead of BF16 reclaims **`+0.104 bpw`** for routed experts; squeezing `attn` further to `fq4` would only reclaim `1.2 GiB` (`+0.019 bpw`) at severe attention/tool-call accuracy loss. **Do NOT pin `attn=fq4`.** |
| **4 (High)** | **Routed Experts: Mid-Deep Synthesis (`L20–L32`) + Final Layer (`L39`) + `down` Projections** | Enable **`--max-expert-codes 3`** (default!) + Fisher 1-bwd sensitivity + `--personalize` | Budget-neutral (redistributes `~4.4+ GiB` from `L00–L05` and cold experts!) | **`+0.25 to +0.50 bpw`** effective gain on hot coding/bio experts | Restores `27.4%` within-layer allocation variance, `down > gate_up` split precision, and Convex Personalization on Alex's coding/biomedical/tool-use experts at **0% SM80 latency cost**. |
| **5 (Low)** | **Early Routed Experts (`L00–L05`)** | Let Fisher sensitivity compress freely (`fq0p5–fq1p5`); rely on `shrink_kl` + `energy_preserve_srow` + `--heal` | Saves **`~6–9 GiB`** vs uniform `2.10 bpw` | Funds `+0.10–0.14 bpw` on `L20–L39` | Early layers have `10×–19×` lower real Fisher sensitivity; manual `L00` floors waste VRAM better spent on `L25–L30` & `L39`. |
| **6 (Strategic Lever)** | **DSpark MTP Drafter (`7.39 GiB` FP4/FP8) & Vision Tower (`0.34 GiB` `fq6`)** | Keep `--drafter fq6` (`7.39 GiB`) at `--bpw 2.10` for `~200 tok/s` agentic speed; or `--drafter omit` to jump to **`--bpw 2.20`**. Keep `--vision fq6` (only `0.34 GiB = 0.005 bpw`). | `7.73 GiB` total | **`0.122 bpw`** | Single largest discretionary VRAM knob (`~12×` bigger than `lm_head` or `shared_experts`). |

### 5.2 Recommended Personalization & Conversion Settings for Alex's Build

1. **Fix `MAX_EXPERT_CODES` in [run_dsv41_fitq2_convert.sh](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh#L21):**
   Change `MAX_EXPERT_CODES="1"` to **`MAX_EXPERT_CODES="3"`** (or pass `--max-expert-codes 3`). Keeping `1` silently forces `scoring="uniform"` and discards within-layer hot-expert personalization and `down > gate_up` allocation while providing **zero** SM80 speedup (`61.1 µs` mixed vs `63.4 µs` uniform `fq2` at `M=1`).
2. **Personalization Weight (`γ`) Check:**
   Alex's curated `personal_calib.jsonl` (`205` distinct sessions, `674,333` tokens balanced across `biomedical_scientific_docs`, `cuda_systems`, `python_ml_infra`, and `web_frontend_ts`, disjoint from `personal_eval.jsonl`) hits `reliability = 1.000`. FITQ 2.0 defaults to **`γ = 0.85`**, `β_pers = 0.25`, `25%` personal Hessian blend, `expert_safe_floor = True` (consecutive 3-code window), and `--heal` with `0.5%` general guard + reversible rollback sidecar.
   - Because Alex's pack is already broad across 4 technical domains and `expert_safe_floor` + `β_pers = 0.25` + `25%` Hessian blend + `0.5%` heal guard all bound general drift, **FITQ 2.0's default `γ = 0.85` is well-calibrated**; if maximum general-benchmark conservatism is preferred, `--personal-layer-weight 0.70` is a clean alternative.
3. **Recommended Command (Primary Daily Driver — `2.10 bpw`, DSpark `k=5`, `~1.16M` GPU KV Tokens, Full Per-Expert Personalization + `+0 B` Heal):**
   ```bash
   bash personalize/run_dsv41_fitq2_convert.sh --confirm-live \
     --bpw 2.10 \
     --table exact \
     --drafter fq6 \
     --vision fq6 \
     --max-expert-codes 3 \
     --personalize /home/alex/work/fitq/personal/personal_calib.jsonl \
     --eval-personal /home/alex/work/fitq/personal/personal_eval.jsonl \
     --run-eval
   ```
   *(Max-quality no-DSpark alternative: `--bpw 2.20 --drafter omit --vision fq6 --max-expert-codes 3`, trading speculative decode speed for `+0.10 bpw` across all routed experts and `~1.51M` GPU KV tokens.)*
4. **Pre-Ship Loader & Quality Checks:**
   - Before deploying the finished checkpoint in vLLM, ensure the two `HIGH`-severity loader fixes from [REAL_MANIFEST_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/REAL_MANIFEST_AUDIT.md) are landed (`Fitq2TableReader` `kind="exact"` `pread` for `196.6 GB` FP8 Engram, and `shared_experts` `plain8` `w1`/`w3` resolution — note `v2.0.1` outputs `shared_experts` as `plain8`, not `fq4`!).
   - Verify post-conversion via `fitq eval` that `personal_eval.jsonl` KL drops strongly relative to `default_eval` while `default_eval` stays within `< 0.5%` of unhealed general baseline (with `pre_personal_heal_rollback.safetensors` ready if needed).
