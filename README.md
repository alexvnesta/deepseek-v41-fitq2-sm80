# DeepSeek-V4.1-Flash FITQ 2.0 Serving Stack for Ampere (`sm_80`)

Clean-room Apache-2.0 CUDA kernels (`csrc_v2/_fitq2_C.so`, `csrc_v2/_sm80_router_C.so`), C11 `O_DIRECT` asymmetric LFU-Clock Engram offload (`serve/engram_fastio.c`), and vLLM `0.35.0` serving overlays built for **2× 80 GB NVIDIA Ampere (`sm_80`)** GPUs (A100 80 GB PCIe/SXM and unlocked 80 GB CMP 170HX).

- **Pre-quantized & HEALED weights on Hugging Face:**
  - **DeepSeek-V4.1-Flash-1214 (unpruned 384E, 2.12 bpw HEALED, full vision, uncompressed `int8row` Engram):** [`alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw`](https://huggingface.co/alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw)

---

## Performance & Quality Highlights (Dual A100 80 GB PCIe, `TP=2`, `409.6K` Context)

![Dual A100 Serving Speedup](docs/images/bench_serving_speedup.png)

![HEAL Quantization Fidelity and local-llm-bench](docs/images/bench_quality_and_heal.png)

![Cold NIAH Stability and Configurable Host RAM Tiers](docs/images/bench_niah_and_ram.png)

![Bounded-Gate CAST-ACE Reasoning Length and KV Recovery](docs/images/bench_cast_ace_reasoning.png)

| Metric | Result (`2× A100 80 GB PCIe`, `TP=2`, `409.6K` ctx) |
|---|---|
| **Official `local-llm-bench` decode (`T=1.0`, `c=1`)** | **`147.1–149.6 tok/s`** (`147.1` @ 256, `149.6` @ 1K, `147.9` @ 2K; `5.8×` local `Hy4.1-Flash 6.0 bpw`) |
| **12-domain paired probe (`c=1` / `c=4` agg, `T=1.0`)** | **`194.8 tok/s` (`c=1`, `15.49 ms/step`) / `382.4 tok/s` (`c=4` agg, `30.48–32.2 ms/step`)** · **`194.2–207.6 tok/s`** at `T=1.0, top_p=0.95` (`15.46 ms/step`, `0.00 ms` top-p tax) |
| **Mixed concurrency (`3` decoders + `1` cold `24K` prefill)** | **`25.7 ms` median / `130.6–149.3 ms` p99 / `151–156 ms` max ITL** (`-57.9%` p99 vs `310.5 ms`) · **`121.7–124.9 tok/s`** concurrent decode (`5,248 tok/s` combined prefill) with `LONG_PREFILL_THRESHOLD=512` |
| **Cold 32K–168.0K prefill (0% prefix cache)** | **`8,185 tok/s`** (`local-llm-bench 32K`), **`8,300–8,333 tok/s`** (`62–65K`), **`8,107 tok/s`** (`127K`), **`7,822 tok/s`** at **`168.0K`** (**`9/9` NIAH PASS**, `95.2%` of peak) |
| **Cached 32K prefix prefill** | **`135,213 tok/s`** (`0.181s` TTFT, `99.5%` hit) |
| **HBM KV capacity (`fp8` MLA)** | **`1,752,588` tokens (`4.28×` full 409.6K context)** *(calibrated `fq2` MTP + layer-windowed CAST-ACE `L16:35` + pinned L2 ARC CPU offload; `+53.3K` tokens over 40-layer steering)* |
| **Held-out 7-domain `fitq eval` (post-`+0 B` HEAL)** | **`0.0190` geom-mean KL** (`7/7` domains improved, Wilcoxon `p = 4.44e-9`, `0` code/structured HC flips) |
| **Official `local-llm-bench` accuracy (`effort=high`)** | **`48/48 (100%)` Reasoning** (`8.4s` med) · **`22/22 (100%)` Agency** (`3.17s` avg) · **`57/60 (95%)` HumanEval-Remix** |
| **Vision** | **Full exact BF16 vision tower**, CPU-offloaded with async 2-buffer H2D prefetch (`0 B` persistent VRAM) |

<details>
<summary><strong>40L × 384E Expert Activation, Fisher Sensitivity, 2.12 bpw Bit-Width &amp; 7-Domain Skew Profile</strong></summary>

![40L x 384E Expert Activation and FITQ 2.0 Bit-Width Profile](docs/images/bench_expert_activation_heatmaps.png)

</details>

---

## Quick Start: Build the Patched vLLM `0.35.0` Container

Our DeepSeek-V4.1-Flash container layers cleanly on top of official `vllm/vllm-openai:v0.35.0` + [`ToyBox456/vllm-dsv41-fitq`](https://github.com/ToyBox456/vllm-dsv41-fitq), compiling our SM80 FITQ 2.0 CUDA kernels (`csrc_v2/_fitq2_C.so` and `csrc_v2/_sm80_router_C.so`, strict IEEE RNE, zero `--use_fast_math`) and applying all serving patches automatically:

```bash
git clone https://github.com/alexvnesta/deepseek-v41-fitq2-sm80.git
cd deepseek-v41-fitq2-sm80

# One-command CPU-only Docker build (~5-8 min; compiles SM80 CUDA kernels via nvcc)
./serve/build_dsv41_fitq2_image.sh
```

> **Why vLLM `0.35.0` instead of `0.36.0`?** Upstream `v0.35.0` retains the native `specialized_decode/ampere/` CuTe DSL kernels (Sparse MLA, mHC, Lamport AllGather, Sharded Markov) while we cherry-pick the key `v0.36.0` wins directly into our SHA-256-pinned overlay (`PR #66792` exact Triton top-k/top-p, `PR #72219` lossless `draft_temperature_scale`, and `#74126`/`#74588`/`#70550`/`#77451` stability fixes).

---

## Quick Start: Download & Serve (Auto-Sized to Your Host RAM)

```bash
hf download alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw \
  --local-dir ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw

# Default launch: automatically sizes the Engram RAM cache to your host RAM
./serve/run_dsv41_fitq2_serve.sh ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw
```

### Configuring Host System RAM (Engram Cache & CPU KV)

DeepSeek-V4.1-Flash stores two uncompressed `~93 GiB` `int8row` Engram tables on NVMe (`TP0`: bigrams; `TP1`: trigrams). Live telemetry shows `TP1` trigrams generate **`~31×` more cache misses** than `TP0` bigrams, so `serve/run_dsv41_fitq2_serve.sh` supports asymmetric `"TP0,TP1"` allocation in GiB and defaults to **`VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=auto`** (reading `/proc/meminfo` and reserving `max(32 GiB, 22% RAM) + CPU_KV` for OS and vLLM safety):

| Host RAM | `CACHE_GIB=auto` Default | Manual Override Example | Notes |
|---:|---|---|---|
| **32 GB** | `0` (pure `O_DIRECT` NVMe) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=0 CPU_KV_BYTES=0` | Safe on low-RAM hosts; relies on fast NVMe queue depth (`32` threads) |
| **64 GB** | `5,23` (`28 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=8,24` | Caches hot bigram/trigram working set while keeping `32+ GiB` free |
| **96 GB** | `12,48` (`60 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=12,48` | Strong decode & prefill hit rates (`>50%` of trigrams resident) |
| **128 GB** | `18,73` (`91 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=18,72` | Covers hot bigrams + `~78%` of all trigram rows |
| **160 GB** | `18,93` (or `18,74` w/ VMs) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=18,74` | `18,74` leaves room for a 32 GiB host VM; dedicated hosts cache 100% of trigrams |
| **256 GB+** | `93,93` (`186 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=93,93` | **100% RAM-resident Engram** (zero NVMe decode/prefill misses after warm-up) |

Useful launcher environment overrides:
- `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB`: `"auto"` (default), `"0"` (NVMe-only), single integer `"32"` (32 GiB per TP rank), or asymmetric `"TP0,TP1"` (e.g., `"18,74"`).
- `HOST_RAM_RESERVE_GIB`: override how many GiB `"auto"` leaves free for the OS and other host services (e.g., `HOST_RAM_RESERVE_GIB=64` if running VMs alongside vLLM).
- `CPU_KV_BYTES`: CPU L2 KV offload pool in bytes (default `2147483648` = `2 GiB`; set `0` on tight-RAM hosts).
- `GPU_DEVICES`: CUDA device indices (default `"0,1"`).
- `PORT`: HTTP API port (default `18141`).
- `MAX_MODEL_LEN`: context window (default `409600`).
- `GEN_CONFIG`: default generation config (defaults to `'{"temperature":1.0,"top_p":0.95}'`, pairing zero-overhead exact Triton top-p sampling with tighter coding-trace tails).

---

## Optional Runtime Weightless Steering (Bounded-Gate CAST-ACE + LiberShift)

Unconditional all-40-layer rank-1 abliteration inflates reasoning-token length on hard STEM prompts (e.g. `R29` jumping `13.0k → 21.6k` median) and disables `ffn.defers_finalize` on all 40 layers (`-53K` HBM KV). Our CUDA-graph-safe post-AllReduce mHC Triton hook (`serve/dsv41_ablation.py`, disabled by default) fixes both without re-quantizing:

- **Layer-windowed (`L16–L35`, 20 layers):** Leaves `L0–L15`, `L36–L39`, Engram layers (`L1`, `L14`), and the DSpark drafter completely pristine, keeping `ffn.defers_finalize` intact on unhooked layers (`+53.3K` HBM KV).
- **0-ULP benign identity:** Computes $\bar{h} \cdot r_\ell$ on the replicated post-AllReduce mHC residual `[M, 4, 5120]`. Whenever $\bar{h} \cdot r_\ell \le \tau_\ell$, the kernel writes a bit-exact copy of the input (`0-ULP` perturbation on benign coding/STEM/chat prompts).
- **Bounded-gate CAST-ACE + LiberShift + L2 norm:** When $\bar{h} \cdot r_\ell > \tau_\ell$, applies a saturated ramp $w = \operatorname{clamp}((\bar{h}\cdot r_\ell - \tau_\ell)/\delta_\ell, 0, 1)$, erases $-\alpha_\ell w (\bar{h}\cdot r_\ell) r_\ell$, adds an orthogonal literal-compliance redirect $+\beta_\ell w a_\ell$ ($a_\ell \perp r_\ell$), and preserves per-stream L2 norm.

| Arm (`effort=high`, `T=1.0`) | Refusal Gate (`think=F` / `T`) | `R14` med | `HE12` med | `R29` (`p=1.0`) med | HBM KV (`409.6K`) | `c=1` step |
|---|---|---:|---:|---:|---:|---:|
| Official API (`1214`) | — | `1,932` | `2,158` | `9,335` | — | — |
| `Local OFF` (no steering) | `0/5` / `0/5` | `2,709` | `2,472` | `13,033` | `1,764,593` (`4.31×`) | `15.35–15.63 ms` |
| Old `40L L25 s=1.375` | `5/5` / `5/5` | `3,516` | `3,341` | `21,620` | `1,699,287` (`4.15×`) | `15.57 ms` |
| **`CAST-ACE L16:35` (promoted)** | **`8/8` / `8/8`** | **`2,653`** | **`2,102`** | **`12,797`** *(`-40.8%`)* | **`1,752,588` (`4.28×`)** | **`15.49 ms`** |

### Launch With Pre-Fitted Bundle (Hosted on Hugging Face)

A pre-fitted `806 KB` pure-safetensors bundle (`steering/cast-ace-1214-maya-L16-35.safetensors`, calibrated on live `2.12 bpw` mid-`<think>` activations from Maya's topic-pure `L25` base direction) is included in [`alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw`](https://huggingface.co/alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw):

```bash
VLLM_DSV41_ABLATION_CAST_PATH=./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw/steering/cast-ace-1214-maya-L16-35.safetensors \
VLLM_DSV41_ABLATION_CAST_SHA256=ea1a700bb3c67a0793136cb01a193331bd30e8a8e4078da24656b85223104103 \
VLLM_DSV41_ABLATION_LAYERS=16:35 \
  ./serve/run_dsv41_fitq2_serve.sh ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw
```

Live runtime tuning overrides (no refit needed): `VLLM_DSV41_ABLATION_ALPHA_SCALE` (default `1.0`), `VLLM_DSV41_ABLATION_BETA_SCALE` (`1.0`), `VLLM_DSV41_ABLATION_TAU_OFFSET` (`0.0`), `VLLM_DSV41_ABLATION_PRESERVE_NORM` (`1`).

### Calibrate Your Own Bundle From Live Mid-`<think>` Activations

```bash
# 1. Boot eager capture mode (TP0 records post-AllReduce mHC residuals at steps 0..144)
DSPARK_K=0 ASYNC_SCHEDULING=0 ENABLE_PREFIX_CACHING=0 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=2 \
VLLM_DSV41_ABLATION_CAPTURE_DIR=/tmp/cast_cap VLLM_DSV41_ABLATION_LAYERS=12:35 \
EXTRA_VLLM_ARGS="--enforce-eager" \
  ./serve/run_dsv41_fitq2_serve.sh ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw

# 2. Capture 72 calibration prompts (harmful, benign STEM/coding/bio/chat, literal compliance)
python3 tools/fit_dsv41_cast_ace.py capture --base-url http://127.0.0.1:18141 \
  --capture-dir /tmp/cast_cap --clean-preexisting

# 3. Fit verified pure-safetensors bundle on CPU (use --direction-mode maya, deconf, or diff)
python3 tools/fit_dsv41_cast_ace.py fit --capture-dir /tmp/cast_cap \
  --out ./cast-ace-1214-maya-L16-35.safetensors \
  --direction-mode maya --maya-gguf ./runtime-direction-1214-L25.gguf \
  --layers 16:35 --tau-mode q995 --ramp-frac 0.35 --alpha-max 1.25 --beta-frac 0.08 --cap 1.0
```

---

## Key Optimizations Included

1. **SM80 FITQ 2.0 CUDA Kernels (`csrc_v2/`):**
   - `fitq2_fast.cu`: persistent `mma.m16n8k32` (`u8 × s8`) fused MoE with load-time in-place `(kt0, kt1)`-interleaved **`stage_major`** repack (`0-ULP` bit-exact, `LDS.64`/`LDS.128`, bank-conflict-free `perm_wc20` for `fq2p5`, `0.2 s` load-time repack, `0 B` permanent VRAM), specialized 5-code DSv4.1 L1-Icache decode kernels (`63.5 / 69.2 KiB`), **Wave E2 dual-kernel `OCC=2` `stage_major` prefill** (`gemm_pre_tr64_g8_only` for `rows > 32` + `gemm_pre_tr32_g1234` with exact `G=3` companion for `rows <= 32`, `VLLM_FITQ2_MOE_STAGE_MAJOR_TR64=1`), cooperative `V=8` `fq1p5` warp-shuffle decode, odd-`c2` `0.5f` unit-fold + `IADD3` offload, `L2::evict_first` streaming hints, and `FITQ2_HEAVY_FIRST` scheduling.
   - `fitq2_grouped_woa_and_prefill.cu` & `fitq2_linear_fast.cu`: **Wave E1 load-time in-place `stage_major` dense linear & grouped `wo_a` repack** (`VLLM_FITQ2_LINEAR_STAGE_MAJOR=1`, unpredicated `LDS.128`, `__shfl_xor_sync` `fq5` fix, single-code `OCC=3` `REG<=80` `STACK=0` kernels, self-resetting Split-K, pre-quantized `wo_a` for `M>8`), hybrid fused `shared_mlp` (`coop_plain8` for `M <= 8` + non-cooperative `OCC=3/4` `shared_plain8_ext` for `M = 9..32` with `patch_fitq2_vllm.py` dispatch extended to `M <= 32`), 1-launch dual-`sign_in` `fused_wqa_wkv`, `OCC=3` `linear_plain8` (`1,456 GB/s` on `lm_head`), and padded-row `cp.async` anti-collision guarding.
   - `sm80_router_mma.cu` (`_sm80_router_C.so`): 2-launch non-cooperative SM80 BF16 MMA + `REDUX.SYNC.MAX.U32` fused `sqrtsoftplus` / VL-sentinel / Top-K router (`0.0000%` flip rate, `1.54×–2.20×` faster than stock cuBLAS + Triton top-k across `M=1..64`).
   - Full FITQ 2.0 VRAM reclaim (`VLLM_FITQ2_LINEAR_MODE=a8`, `WO_A_A8=1`, `LM_HEAD_A8=1`, `EMBED_INT8=1`, `WorkspaceManager` aliasing).
2. **PCIe Gen4 TP=2 Comm & Concurrency (`serve/sm80_ce_all_reduce.py`, `serve/patch_sm80_prefill_ar_overlap.py`, `serve/patch_ampere_one_shot_tp2.py`):**
   - One-shot Lamport TP=2 AllReduce for decode (`M <= 128`), Copy-Engine DMA (`cuMemcpyDtoDAsync` over `symm_mem` UVA, `0 B` CachingAllocator overhead) for `M >= 512`, and zero-double-MoE split-half prefill AR overlap for `M >= 1536` (`+13.3%` cold 64K prefill, `+14.0%` 135K–162K prefill).
   - Mixed-concurrency defaults (`LONG_PREFILL_THRESHOLD=512`, `KV_EVICTION_POLICY=arc`, expanded decode/replay CUDA graphs, cache-aware admission, and `32 MiB` chunked `cudaHostRegister` fix for pinned L2 CPU KV DMA on both TP ranks).
3. **SM80 Speculative Decoding & Sampling (`serve/patch_sm80_sharded_markov.py`, `serve/patch_topk_topp_triton.py`, `serve/patch_draft_temp_scale.py`):**
   - Unlocked CuTe DSL `ShardedMarkovSampling` on SM80 (`probabilistic` + `block` lossless DSpark `k=5`, skipping draft LM-head AllGather), exact vLLM `0.36.0` Triton `top-k/top-p` (`PR #66792`, `0.00 ms` `top_p=0.95` penalty), and configurable lossless `draft_temperature_scale` (`PR #72219`).
4. **Native C11 ABI 3 Engram FastIO (`serve/engram_fastio.c`, `serve/dsv41_engram_fastio.py`, `serve/dsv41_engram_wkv_opt.py`):**
   - Multi-threaded `O_DIRECT` + `preadv` reader with scan-resistant 2-bit LFU-Clock RAM cache (`18,74` GiB asymmetric / `auto`), `ra_max=8` thread cap + atomic `urgent_pending` decode preemption, deferred background read-ahead, pre-warmed fused Triton `int8row` decode, eager/breakable-PIECEWISE Layer-14 split-stage overlap, and compact/replicated Engram WKV prefill.
5. **CPU-Offloaded Exact Vision & Optional Bounded-Gate CAST-ACE + LiberShift Steering (`serve/dsv41_vision_offload.py`, `serve/dsv41_ablation.py`, `tools/fit_dsv41_cast_ace.py`):**
   - Full exact BF16 vision tower in host RAM with 2-buffer async H2D prefetch (`0 B` persistent VRAM).
   - Optional CUDA-graph-safe, layer-windowed (`VLLM_DSV41_ABLATION_LAYERS`, e.g. `16:35`), bounded-gate CAST-ACE + per-stream L2 norm preservation + orthogonal LiberShift compliance steering (`VLLM_DSV41_ABLATION_CAST_PATH`, pure safetensors, disabled by default). Operates on the replicated post-AllReduce mHC residual (`0-ULP` bit-exact identity whenever $\bar{h} \cdot r_\ell \le \tau_\ell$, preserving `ffn.defers_finalize` on unhooked layers for `+53K` HBM KV and eliminating reasoning-token inflation on benign prompts while keeping `0.00 ms` decode overhead). Legacy unconditional GGUF projection (`VLLM_DSV41_ABLATION_GGUF`) remains supported.
6. **Calibrated MTP Compression (`personalize/compress_dsv41_mtp_fq2.py`):**
   - Zero-copy MTP overlay builder supporting live target-aligned activation Hessians, batched GPU LDLQ, `rot_out=128`, `srow_refit`, and routing-aware mixed-precision expert code maps.

---

## Repository Layout

- `csrc_v2/`: FITQ 2.0 SM80 CUDA/C++ kernels (`_fitq2_C.so`, `_sm80_router_C.so`) and optional INT8 DSpark shortlist kernel (`_dspark_shortlist_C.so`).
- `serve/`: vLLM `0.35.0` patchers, FITQ 2.0 loader/MoE runtime, C11 Engram FastIO, SM80 CE-DMA AllReduce, standalone Dockerfile (`Dockerfile.dsv41-fitq2-standalone`), build script (`build_dsv41_fitq2_image.sh`), and portable launcher (`run_dsv41_fitq2_serve.sh`).
- `personalize/`: Zero-copy MTP compressor (`compress_dsv41_mtp_fq2.py`) and overlay relinker (`relink_mtp_overlay.py`).
- `csrc/` & `ref/`: Clean-room FITQ 1.0 CUDA kernels and NumPy reference oracle.
- `tools/`: Kernel build driver (`build_v2.py`), live mid-`<think>` CAST-ACE + LiberShift calibration fitter (`fit_dsv41_cast_ace.py`), release chart generator (`generate_release_charts.py`), and benchmarking utilities.
- `tests/`: Conformance, VRAM reclaim, Engram LFU-Clock, and GPU kernel test suites (`pytest -n auto`).
