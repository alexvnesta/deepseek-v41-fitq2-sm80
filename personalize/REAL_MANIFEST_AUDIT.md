# Real Published FITQ 2.0 Manifest & Shard Audit (`personalize/REAL_MANIFEST_AUDIT.md`)

> **Date:** `2026-12-26` | **Host:** `ubuntuserver.local`
> **Audited Checkpoints (downloaded JSON manifests in `/data/fitq2_real_test/manifests/`):**
> 1. `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` (`358.84 GB`, 54 shards, `48,920` tensors)
> 2. `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw` (`209.88 GB`, 27 shards, `65,201` tensors)
> 3. `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw` (`54.68 GB`, 17 shards, `33,316` tensors)
>
> **Real Weight Shard Verified on CPU:** `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` shard 3 (`model-00004-of-00054.safetensors`, `4,294,688,768` bytes) staged at `/data/fitq2_real_test/dsv41_sample/`.

---

## 1. Executive Summary & Normative Schema Verification

All **3** real published FITQ 2.0 checkpoints (**`147,437` total tensor records**) pass **100%** of `FORMAT.md` normative invariants and `serve/fitq2_loader.py`'s strict structural validator:

| Checkpoint | `format` / `version` / `tile_order` | `meta.snapshot` | `a8_block_size` | `meta.signature` | Float-Free `weights_sha256` | `index.json` Parity | Exact v2 Record Keys (`0` mismatches) | 256B / 16KiB Align |
|---|---|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** (`2.60bpw`) | `FITQ` / `2` / `input_major` | `2.0-dev` | `128` | **PASS** | **PASS** | **PASS** | **PASS** (`48,920` tensors) | **PASS** |
| **Hy4.1-flash** (`4.0bpw`) | `FITQ` / `2` / `input_major` | `2.0` | `128` | **PASS** | **PASS** | **PASS** | **PASS** (`65,201` tensors) | **PASS** |
| **Qwen4-35B-A3B** (`2.75bpw`) | `FITQ` / `2` / `input_major` | `2.0-dev` | `128` | **PASS** | **PASS** | **PASS** | **PASS** (`33,316` tensors) | **PASS** |

### Confirmed Exact Matches with `serve/fitq2_loader.py`, `serve/dsv41_fitq2_moe.py`, and `csrc_v2/`
- **Rotations (`rot_in`, `rot_out`) on MoE Routed Experts:** **100% `(128, 128)`** across every routed expert tensor in all 3 models (`30,720` in DSv4.1, `41,984` in Hy4.1, `20,480` in Qwen4) — directly hits `csrc_v2/fitq2_fast.cu` (`fast2_supported == true`)!
- **DeepSeek-V4.1 TP=2 Geometry:** `D = 5120` (`20 × 256`, `nb_d = 40` — explicitly tuned in `fitq2_fast.cu` `prep_warps`), `I_full = 2304`, **`I_loc = 1152`** (`9 × 128`), `Kl = 384`, `top_k = 6`, `swiglu_limit = 10.0`. Both `validate_tp_linear()` and `fast2_supported()` pass for all 40 layers at `TP = 2`.
- **Hy4.1-flash TP=2 Geometry (Layers 1–41):** Routed experts use bottleneck `D_expert = 1536` (`6 × 256`), `I_full = 1536`, **`I_loc = 768`** (`6 × 128`), `Kl = 512`. Passes `fast2_supported()` at `TP = 2` (and `TP = 4`, `I_loc = 384`).
- **Sign-Vector Sharing & Keys:**
  - Routed `gate_up`: **`1` shared `sign_in` per layer** (`L{l}.in.ffn.experts.gate_up` on DSv4.1, `L{l}.in.mlp.experts.gate_up` on Hy4.1/Qwen4) -> matches `PackedMoELayer.gu_sign_in_i32 [ceil(D/32)]`.
  - Routed `down`: **per-expert `sign_in`** (`384/layer` on DSv4.1, `512/layer` on Hy4.1, `256/layer` on Qwen4: `L{l}.in.ffn.experts.{e}.down`) -> matches `PackedMoELayer.dn_sign_in_i32 [Kl, ceil(I_loc/32)]` and `CallV2.dn_sign_per_expert = true`.
  - `out_signs`: Present on **100%** of routed experts (`<name>.out_signs`, `U32`), absent when `rot_out == 1` (e.g., `head.weight`, `vision`).
- **Heterogeneous Per-Expert Codes:** Real layers use up to **`3` distinct `fq*` codes per layer**, and `gate_up` vs `down` of the same expert frequently carry different codes (e.g. DSv4.1 L0 `experts.0.gate_up = fq0p75`, `experts.0.down = fq1p25`). Supported natively by `expert_meta [Kl, 6]`.
- **`s_row` Dtype & `unit` Values:**
  - `s_row` is unconditionally **FP32 (`F32`)** across every `packed` and `plain8` tensor (`0` BF16 `s_row`).
  - **100%** of `unit` values across all 3 models are bit-exact equal to `FORMAT.md`'s canonical default FP32 hex constants in `csrc_v2/fitq2_codec.h` (`non_uniform = {}`).

---

## 2. Actionable Discrepancies & Gaps Flagged for `serve/` and `csrc_v2/`

| Severity | Component | Real Manifest Reality | Gap in Current `serve/` or `csrc_v2/` | Recommended Fix |
|---|---|---|---|---|
| **HIGH** | `serve/fitq2_loader.py` (`Fitq2TableReader`, `open_table`) | Our planned DSv4.1 `--table exact` (`196.6 GB` FP8 Engram) and published `hy41_4p0` (`126.7 GB` `exact` `BF16` Engram) store tables as **`kind="exact"`** (while `dsv41_2p60` used `--table fq6` `packedrow`, `149 GB`). | `Fitq2Checkpoint.open_table()` explicitly **refuses `kind == "exact"`** (`line 2171`), and `load_exact()` reads the full tensor into RAM (`98–196 GB` -> OOM on 152 GiB host!). | Extend `Fitq2TableReader` to support `kind == "exact"` (`F8_E4M3`, `BF16`, `F16`, `F32`) via on-demand `os.pread` row lookup. |
| **HIGH** | `serve/dsv41_fitq2_moe.py` (`resolve_manifest_tensor_name`) | In `dsv41_2p60`, `shared_experts` stores **`layers.{l}.ffn.shared_experts.w1.weight`** `[2304, 5120]` and **`w3.weight`** `[2304, 5120]` as **two separate `packed` (`fq4`) tensors** sharing `sign_in = L{l}.in.ffn.experts.gate_up` (plus `w2.weight` `[5120, 2304]`). Attention uses `wkv`, `wq_a`, `wq_b`, `wo_a`, `wo_b`. | If vLLM fuses `shared_experts` into a single `MergedColumnParallelLinear` (`shared_experts.gate_up_proj`), `resolve_manifest_tensor_name()` returns `None` because no fused `gate_up` key exists in the manifest for `shared_experts`. | Map fused `shared_experts` `gate_up_proj` to `(w1.weight, w3.weight)` in `Fitq2LinearMethod` (or load unfused `w1`/`w3` sharing the rotated A8 input `x_rot` from `L{l}.in.ffn.experts.gate_up`). |
| **MEDIUM** | `serve/fitq2_loader.py` + `csrc_v2/fitq2_fast.cu` & `fitq2_ref_ops.cu` | All 3 published checkpoints use canonical `FORMAT.md` `unit` values today, **but** `FORMAT.md §2` makes per-tensor manifest `unit` normative. | `PackedMoELayer` stores raw `s_row` and records `gu_units_f32`/`dn_units_f32`, while `fitq2_moe_fused` ignores per-tensor `unit` and multiplies by hardcoded `code_unit(code_id)`. | In `pack_moe_layer()`, assert `rec_unit == spec.default_unit` OR pre-scale `s_row *= float32(rec_unit / spec.default_unit)` when they differ so silent wrong-unit decoding is impossible. |
| **MEDIUM** | `serve/dsv41_fitq2_moe.py` + `csrc_v2/fitq2_ref_ops.cu` (`fitq2_linear_a8`) | In `dsv41_2p60`, `attn.wkv`, `attn.wq_a`, `indexer.wq_b`, `engram.wkv` are **`plain8` with `rot_in=128, rot_out=128`**, `head.weight` is **`plain8` with `rot_in=128, rot_out=1`**, and `attn.{wo_a,wo_b,wq_b}` are **`packed` (`fq5..fq6`)**. Also 7 compressor weights (`layers.{2,8,14,20}.attn.compressor.{wgate,wkv}`) + 1 indexer weight (`layers.20.attn.indexer.wk`) are `exact` `BF16`. | `fitq2_linear_a8` supports `plain8` (`uint8 [N, K]`) + `rot_in=128, rot_out=128/1` correctly, **but** executes via the reference `linear_gemm_a8_kernel` (not SM80 tensor cores) and calls `at::empty` internally per launch. | Benchmark `fitq2_linear_a8` latency on `attn`/`shared`/`head`; consider dequantizing small `plain8`/`packed` attn projections to BF16/FP8 at load time (or using SM80 `mma` for `fitq2_linear_a8`) and ensure mixed `exact`/`plain8`/`packed` layers dispatch cleanly. |
| **LOW** | `serve/dsv41_fitq2_moe.py` (`maybe_fitq2_moe_method`) | `hy41_4p0` has a **dense MLP** at Layer 0 (`role='mlp'`, no routed experts) and routed experts only on Layers 1–41 with bottleneck `D_expert = 1536` (vs `hidden_size = 3072`). | `maybe_fitq2_moe_method` returns `None` cleanly for Layer 0 (since `discover_layer_experts(0)` is empty ✅), and `pack_moe_layer` validates `packed.hidden_size == self.hidden_size` — for Hy4.1, ensure vLLM passes `D_expert = 1536` (not `3072`) to `Fitq2TP2MoEMethod`. | No code change needed for DeepSeek-V4.1; keep in mind when onboarding Hy4.1. |
| **LOW** | `serve/fitq2_loader.py` (`effort`, `mtp`, `vision`) | `dsv41_2p60` has `effort="keep512"` on `2,265` experts (`30,831` in `hy41_4p0`), `mtp` as `1,224` `exact` `BF16`/`F32` tensors (`27.3 GB` across 7 shards), and `vision` with `rot_out=1` (`rot_in=16` on `K=4304` in `qwen4_2p75`). | All handled cleanly by `fitq2_loader.py` and `fitq2_ref_ops.cu` (`effective_a8_block(4304, 128) = 16`). | No code change required; note `--drafter fq6` in our own DSv4.1 conversion shrinks `mtp` from `27.3 GB` (`exact`) to `7.93 GB`. |

---

## 3. Detailed Manifest Breakdown Across All 3 Real Checkpoints

### A. `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`
- **Meta:** `names = {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."}`, `a8_block_size = 128`, `num_experts = 384`, `experts_per_token = 6`, `partial = null`, `snapshot = "2.0-dev"`.
- **Shards (`54` total, `358.84 GB`):**
  - `native` (`1` shard, `1.018 GB`), `core` (`2` shards, `5.75 GB`), `experts` (`41` shards, `2.57–4.30 GB` each), `mtp` (`7` shards, `2.71–4.29 GB` each, `exact` BF16/F32), `vision` (`1` shard, `0.366 GB`), `tables` (`2` shards, `74.50 GB` each, `packedrow` `fq6`).
- **Role / Kind / Code Distribution (`48,920` tensors):**
  - `experts` (`30,720` `packed`, `40` layers × `384` experts × `{gate_up [4608, 5120], down [5120, 2304]}`):
    - Codes: `fq0p75` (`409`), `fq1` (`325`), `fq1p25` (`948`), `fq1p5` (`770`), `fq1p75` (`954`), `fq2` (`2,983`), `fq2p5` (`10,821`), `fq3` (`11,245`), `fq3p5` (`2,265`). Max `3` distinct codes per layer (`gu` and `dn`).
    - All `rot_in = 128`, `rot_out = 128`, `out_signs` present. `gate_up` shares `L{l}.in.ffn.experts.gate_up`; `down` has per-expert `L{l}.in.ffn.experts.{e}.down`.
  - `shared` (`120` `packed`, `fq4`, `rot_in=128, rot_out=128`): `layers.{l}.ffn.shared_experts.{w1,w3}.weight` (`[2304, 5120]`, sharing `L{l}.in.ffn.experts.gate_up`) and `w2.weight` (`[5120, 2304]`).
  - `attn` (`207`): `93` `packed` (`fq6`: 62, `fq5p5`: 22, `fq5`: 9 — `wo_a`, `wo_b`, `wq_b`), `107` `plain8` (`wkv`, `wq_a`, `rot_in=128, rot_out=128`), `7` `exact` `BF16` (`compressor.{wgate,wkv}`).
  - `indexer` (`12`): `3` `packed` (`fq2p5`), `8` `plain8` (`rot_in=128, rot_out=128`), `1` `exact` `BF16` (`layers.20.attn.indexer.wk.weight`).
  - `ple_proj` (`2` `plain8`, `rot_in=128, rot_out=128`): `layers.{1,14}.engram.wkv.weight` `[25600, 6144]`.
  - `table` (`2` `packedrow`, `fq6`): `layers.1.engram.embed.weight` `[384006168, 256]`, `layers.14.engram.embed.weight` `[384016682, 256]`.
  - `embedding` (`1` `int8row`): `embed.weight` `[129280, 5120]`.
  - `head` (`1` `plain8`, `rot_in=128, rot_out=1`): `head.weight` `[129280, 5120]`.
  - `router` (`120` `exact`), `norms` (`169` `exact`), `exact_misc` (`292` `exact`), `mtp` (`1,224` `exact`), `vision` (`130` `packed` `fq6` `rot_in=128, rot_out=1` + `136` `exact`), `signs` (`15,784` `signs`).

### B. `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw`
- **Meta:** `names = {"embedding": "model.embed_tokens.weight", "experts": "mlp.experts", "head": "lm_head.weight", "layers": "model.layers."}`, `a8_block_size = 128`, `snapshot = "2.0"`, `27` shards (`209.88 GB`).
- **Key features:** Layer 0 dense MLP (`3` `packed` `fq6`), Layers 1–41 MoE (`41 × 512 × 2 = 41,984` `packed` experts, `[3072, 1536]` & `[1536, 1536]`, codes `fq1p75..fq5p5`, `rot_in=128, rot_out=128`, max 3 codes/layer), `table` (`4` `exact` `BF16` `[~165M, 96]`), `ple_proj` (`20` `plain8`, `rot=128/128`), `head` (`plain8`, `rot=128/1`), `mtp` (`91` `exact`), `vision` (`441` `exact`).

### C. `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw`
- **Meta:** `names = {"embedding": "model.language_model.embed_tokens.weight", "experts": "mlp.experts", "head": "lm_head.weight", "layers": "model.language_model.layers."}`, `a8_block_size = 128`, `snapshot = "2.0-dev"`, `17` shards (`54.68 GB`).
- **Key features:** `40` layers × `256` experts (`20,480` `packed` experts, `[1024, 2048]` & `[2048, 512]`, codes `fq1p5..fq4`, `rot_in=128, rot_out=128`), `head` (`packed` `fq5`, `rot_in=128, rot_out=1`), `vision` (`111` `packed` `fq6`, `rot_in=128` on 84 & `rot_in=16` on 27 `K=4304` weights, `rot_out=1`), `table` (`128` `exact` `BF16` `[1250028, 128]`).

---

## 4. Real DeepSeek-V4.1 FITQ 2.0 Shard Download Speed, Header Inspection & CPU Decode Verification

### Download Benchmark (`ubuntuserver.local`, IPv4 `curl -4`)
- **Downloaded Shard:** `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` -> `model-00004-of-00054.safetensors` (`shard[3]`, self-contained: holds all 384 experts of Layer 0, all 384 experts of Layer 1, 211 tensors of Layer 2, plus all 1,155 referenced `sign_in` tensors).
- **Exact Size:** `4,294,688,768` bytes (`4.295 GB` / `4.000 GiB`, 16 KiB-aligned).
- **Measured Transfer:** **`71.34 s`** -> **`60.20 MB/s`** (`57.41 MiB/s`, `481.6 Mbps`, single-stream IPv4).
- **Projected ETA for `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`510.31 GB`, 85 files / 48 safetensors):**
  - Single-stream @ `60.2 MB/s`: **`~2h 21m`**.
  - Multi-worker (`--workers 6` with `huggingface_hub 2.8.0` + `hf-xet 1.8.2` in `prefetch_dsv41_orig.sh`): **`~1.5–2.3 hours`** (bound by WAN link).

### Safetensors Header & Integrity Inspection (`model-00004-of-00054.safetensors`)
- **Full SHA-256:** `49abe2ef338602a2...` -> **EXACT MATCH** to `meta.shards[3].sha256` (`28.44 s` on `/data`).
- **`data_offset`:** `956,160` bytes (`256`-byte aligned, matches manifest).
- **`__metadata__`:** `{"format": "fitq", "manifest": "fitq_manifest.json", "tile_order": "input_major", "version": "2.0-dev"}`.
- **Tensor Inventory:** `6,396` non-pad tensors (`4,649` `U32`, `1,747` `F32`) + `2,902` zero-pad tensors; **`0`** 256-byte misalignments.
- **Exact Real Safetensors Keys & Shapes (Layer 0, Expert 0):**
  - `layers.0.ffn.experts.0.gate_up.streams`: `U32`, `[320, 288, 6]` (`K/16=320, N/16=288, W=6` for `fq0p75`), `align256=True`
  - `layers.0.ffn.experts.0.gate_up.s_row`: `F32`, `[4608]`, `align256=True`
  - `layers.0.ffn.experts.0.gate_up.out_signs`: `U32`, `[144]`, `align256=True`
  - `layers.0.ffn.experts.0.down.streams`: `U32`, `[144, 320, 10]` (`K/16=144, N/16=320, W=10` for `fq1p25`), `align256=True`
  - `layers.0.ffn.experts.0.down.s_row`: `F32`, `[5120]`, `align256=True`
  - `layers.0.ffn.experts.0.down.out_signs`: `U32`, `[160]`, `align256=True`
  - `L0.in.ffn.experts.gate_up.signs`: `U32`, `[160]`, `align256=True`
  - `L0.in.ffn.experts.0.down.signs`: `U32`, `[72]`, `align256=True`

### CPU Decode (`reader2/fitq_codec.py` vs `serve/fitq2_loader.py`) & Real TP=2 Packing Results
Verified across **all 5 codes** present in shard 3 (`fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`):

| Code | Real Tensor Tested | Shape | `tensor_sha256` | Ring Pad Bits | `reader2 == fitq2_loader` | Decoded `W` Mean | Decoded `W` RMS | Decoded `W` Max |
|---|---|---|---|---|---|---:|---:|---:|
| `fq0p75` | `layers.0.ffn.experts.0.gate_up` | `[4608, 5120]` | PASS | PASS | **BIT-EXACT** | `+5.17e-06` | `0.02024` | `0.1228` |
| `fq1` | `layers.0.ffn.experts.1.down` | `[5120, 2304]` | PASS | PASS | **BIT-EXACT** | `-8.08e-06` | `0.02025` | `0.1143` |
| `fq1p25` | `layers.0.ffn.experts.0.down` | `[5120, 2304]` | PASS | PASS | **BIT-EXACT** | `-2.97e-06` | `0.02021` | `0.1054` |
| `fq1p5` | `layers.1.ffn.experts.0.down` | `[5120, 2304]` | PASS | PASS | **BIT-EXACT** | `+1.21e-05` | `0.01980` | `0.1083` |
| `fq1p75` | `layers.2.ffn.experts.10.down` | `[5120, 2304]` | PASS | PASS | **BIT-EXACT** | `-2.58e-06` | `0.02134` | `0.1185` |

- **`Fitq2Checkpoint.pack_moe_layer(..., tp_size=2)` on REAL Layer 0 & Layer 1 (`384` experts/layer):**
  - **PASS** (`39.28 s` total for 3 TP-rank packs from `/data` HDD):
    - Layer 0 rank 0: `D=5120`, `I_full=2304`, `I_loc=1152`, `Kl=384`, `gu_codes=(1,2,3)`, `dn_codes=(1,2,3)`, `747.81 MiB`/rank.
    - Layer 1 rank 0: `D=5120`, `I_full=2304`, `I_loc=1152`, `Kl=384`, `gu_codes=(2,3,4)`, `dn_codes=(2,3,4)`, `993.90 MiB`/rank.
  - **TP=2 `gate_up` stream reassembly parity** (`rank0 + rank1` gate/up halves reassembled vs raw safetensors): **BIT-EXACT PASS**.

---

## 5. Ready-to-Launch Scripts Verified (`bash -n` + Live `--dry-run`)

Both scripts live in `personalize/` and are also staged under `/home/alex/work/fitq/personal/` on `ubuntuserver.local`:
1. **`personalize/prefetch_dsv41_orig.sh`:**
   - `bash -n`: **PASS**
   - `--dry-run` on `ubuntuserver.local`: **PASS** (`HF_HOME=/data/hf_cache`, `/data` avail `1,680 GB >= 580 GB`, IPv4 HF API verified, `deepseek-ai/DeepSeek-V4.1-Flash-1214` rev `1589ebaad349c28fa53ee02584ff0b48c1728522`, `85` files / `48` safetensors / `510.31 GB`, 0 bytes downloaded).
2. **`personalize/run_dsv41_fitq2_convert.sh`:**
   - `bash -n`: **PASS**
   - `--dry-run` on `ubuntuserver.local`: **PASS** (3-drive disk checks PASS: `/` `1,070 GB`, `/data2` `620 GB`, `/data` `1,680 GB`; `a100-fan-control.service` active; ECC pre-check PASS `0/0` volatile corrected/uncorrected across both A100s with baseline historical remapped rows `0:0,2 1:0,2` recorded for post-run delta check; `fitq probe` confirms **`torch_cuda=True`**; `fitq plan --bpw 2.10 --table exact --personalize ...` PASS with `text_gpu_vram_gib=137.79`, `disk_gb=352.86`, `scratch_gb=539.0`, `fused_hout=True`, `native_tp=[1, 2]`, `warnings=[]`).
   - Requires explicit `--confirm-live` latch before touching any service or GPU.
