# FITQ 2.0 SM80 (`_fitq2_C.so`) Microarchitecture & Roofline Audit

- **Date:** 2026-12-26
- **Target Hardware:** NVIDIA A100 80GB PCIe (`sm_80`, `124` SMs reported in benchmark receipts, `1.41 GHz` boost, HBM `2133 MHz`, tuned peak reference `2,367 GB/s` → `13.54 B/clk/SM`)
- **Audited Artifacts:**
  - Source: [fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu), [fitq2_codec.h](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_codec.h), [fitq2_common.h](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_common.h), [fitq2_ref_ops.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu)
  - Baseline: [fitq_fast.cu](file:///Users/alex/development/fitq-c-dsv41/csrc/fitq_fast.cu) (`_fitq_C_best.so`, FITQ 1.0 `t3` @ `1,594.3 GB/s`)
  - Binaries (CPU-only `cuobjdump` / `nvdisasm -hex -g` on `ubuntuserver.local`): `/home/alex/work/fitq2-build/_fitq2_C.so` (CUDA 13.2, `-O3 -std=c++20 -lineinfo`, strict IEEE RNE, no `--use_fast_math`) vs `/home/alex/dsv41-a100-qual-20261125/work/modcall-fitq-20261218/build/_fitq_C_best.so`
  - Benchmark Receipts: [BENCHMARK_SM80_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/BENCHMARK_SM80_RESULTS.md), `bench_sm80{,_baseline,_round1,_round2}.json`

---

## Executive Summary — Top 5 Architectural Bottlenecks

1. **FITQ 2.0 `fq0p5..fq3` Are Issue-, Pipe-, and SMEM-Bound — NOT HBM-Bound:**
   Disassembly of every inner block-128 K-loop (`8 IMMAs = 32 quads = 16 tiles/warp`) proves that FITQ 1.0 `t3` executes only **280 SASS insns** (`560` issue cyc, `680` SMEM cyc, `280` FMA cyc) under a `908`-cycle HBM envelope (`38%` compute slack → `1,594 GB/s`, `67.4%` peak). In contrast, FITQ 2.0 `fq2` burns **430 insns** (`860` issue cyc vs `605` HBM cyc — **`1.42×` compute-over-HBM**, capping bandwidth at `947 GB/s`), and `fq3` (`3.00 bpw`, identical `12 KiB/blk` to `t3`) burns **468 insns** (+188 insns: `+128` fine-plane `LDS/SHF/LOP3/IMAD.IADD`, `+32` `Q2`-vs-`syav`, `+30` block-128 flush), pushing both **Issue (`936` cyc)** and **SMEM crossbar (`936` cyc)** *above* HBM (`908` cyc) and driving `+71%` more scoreboard waits (`48` vs `28`).
2. **Catastrophic `M=1` / Small-Batch SM Starvation from Persistent `blockIdx.x` Packing + Obsolete Stage 3 (`quant_kernel`):**
   Launching a fixed persistent grid `3 × 124 = 372` CTAs with `for (int u = blockIdx.x; u < U; u += gridDim.x)` ([fitq2_fast.cu:1105](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1105)) causes Ampere's GigaThread scheduler to pack active CTAs `0..U-1` at `3` CTAs/SM onto only `ceil(U/3)` SMs, leaving **`52/124` SMs (42%) completely idle** on DSv4.1 `M=1` `GU` (`U=216`), **`44/124` SMs (35%) idle** on `DN` (`U=240`), and **`60/124` SMs (48%) idle** on Hy4.1 `M=1` (`U=192`) — directly verified by the `+18.5–26.2 µs` (`+30–39%`) `c3_g2_d1` vs `c2_g2_d1` cliff in `tune_sweep`. Simultaneously, FITQ 2.0 inherited FITQ 1.0's 5-launch pipeline (`quant_kernel` Stage 3) even though FITQ 2.0's block-128 A8 is **100% local to each `gemm_gu` Phase-B warp** when `dn_rot_in <= 128` ([fitq2_fast.cu:1029](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1029)); fusing `warp_quant_block128` into `gemm_gu` deletes an entire kernel launch, its sync barrier (`~3.5–6.5 µs`), and 100% of FP32 `ar` HBM traffic.
3. **`input_major` Striding (`36–240 KiB` `w_adv`) + Split-Warp `cp.async` + Fixed `50.05 KiB` Worst-Case SMEM Carveout Account for the Remaining `8.8–10.5%` HBM-Bound Gap (`fq4` `1,346` / `fq4p5` `1,388` vs `t3` `1,594 GB/s`):**
   Every `LDS` in all 15 codes is **1-way (zero bank conflicts)**, clearing SMEM bank conflicts completely. However: (a) `input_major` forces `36–160 KiB` stage-to-stage jumps (`w_adv`) vs FITQ 1.0's contiguous `384 B` `output_major` stream and splits **`33–100%` of warps** across disjoint strips on non-power-of-two `W` (`fq0p75/fq1/fq1p5/fq2p5/fq3/fq3p5/fq4p5/fq5`), plus drops 128B L2 line efficiency to `70.6%` (`fq0p75`) / `80.0%` (`fq1p75`); (b) [GemmSmem](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L460-L470) hardcodes worst-case `fq6` (`W=48`, `50.05 KiB/CTA` → `150.1 KiB` at `OCC=3`), forcing the `164 KiB` SMEM / **`28 KiB` L1** carveout (`3.3×` less L1 than FITQ 1.0's `92 KiB` L1) even on layers with `max_W <= 24..36`; and (c) the 15-code switch bloats decode binaries to `160.8 KiB` (`> 128 KiB` SM80 L1 I-cache).
4. **Code-Specific Pathologies in `fq5`, `fq0p75` (`V=16`), and `fq1..fq1p5` (`V=8`):**
   - **`fq5` (`fb=3`) is slower than `fq6`:** **735 insns**, **128 `LDS`** (`2×` `fq2`), **94 scoreboard waits**, **42 `MOV`** (`32` zero-inits for predicated `@P0 LDS` on `sub=6,7`), explaining 100% of Hy4.1 `mix_fq4_fq4p5_fq5`'s `-37.5 µs` (`-119 GB/s`) regression vs `fq4p5`. A 0-bit-exact **`__shfl_xor_sync(0xffffffffu, fa, 4)`** (assigning `u2` to `sub=7`) eliminates all `32 @P0 LDS`, `32 IMAD.MOV 0`, and `~36` waits.
   - **`V=16` (`fq0p75`, DSv4.1 Layer 0–1) burns 397 insns** (92% as heavy as `fq2` despite 2.67× smaller weights!) doing **4× redundant `LDS/SHF.L/IMAD/V16Tern`** across 4 identical lanes; **`V=8` (`fq1..fq1p5`, 50% of DSv4.1 `mix`)** does **2× redundant `LDS/SHF.L`**. Cooperative multi-tile decode + warp shuffle cuts `fq0p75` `LDS` by `2×–4×` (`64 → 16/32`) and total insns `397 → ~269` (`-32%`), and cuts `fq1..fq1p5` `LDS` `64 → 32` (`-50%` on conflict-free layouts).
5. **Prefill `TR=32` Has ZERO Inner-Loop Spills, But Double Accumulators (`iacc + facc`) Block `TR=64` (`+32–46%` Gain Left on Table):**
   `nvdisasm -g` confirms all `TR=32` spills (`GU: 4 STL/13 LDL`, `DN: 3 STL/7 LDL`, `STACK:32/24`) sit strictly **outside** the inner K-loop (unit metadata only). The real prefill bottleneck is capping `TR=32` (`G=4`, only `33.8–39.3%` TC utilization) because simultaneous `iacc[2][G][4] + facc[2][G][4]` hits `128` regs at `G=8`, compounded by missing `G=3` (`25%` waste for `17..24` row tiles) and a `586 KiB` (`4.6×` L1 I-cache) binary. Scheduling **`j=0`-then-`j=1`** across two resident stages of the `NST=3` ring halves `iacc` to `32` regs (`96` acc regs total), unlocking `TR=64` (`G=8`, `OCC=2`, `STACK=0` in K-loop) with inline SwiGLU intact (`+32–46%` prefill throughput), while splitting `DN` to `128`-output `by_block` reaches `~2×` `DN` prefill gain.

---

## 1. Exact Cycle & Roofline Decomposition (`fq2 / fq3 / fq4 / Hy4.1 fq4p5` vs FITQ 1.0 `t3`)

### 1.1 Exact Per-Block-128 SASS Instruction & Pipe Counts (`nvdisasm -hex -g`)

All counts below are normalized to **1 CTA-block-128** (`128` K-elements × `256` output rows = `2` stages × `4` MMAs/stage = **`8 IMMA.16832.U8.S8`**, `16` tiles = `32` decoded quads per warp, `128` total tiles = `512 × W` weight bytes per CTA). FITQ 1.0 `t3` (`_fitq_C_best.so`, `KS=12`, `OCC=2`, `REG:96`, `STACK:0`, `31.1 KiB` binary) executes 1 stage (`140` insns, `271` static stall cycles, `14` scoreboard waits) per loop trip, multiplied by `2×` for apples-to-apples comparison against FITQ 2.0 `gemm_kernel<true, 8, 4, 3>` (`OCC=3`, `REG:80`, `STACK:0`, `160.8 KiB` binary).

| Code (`W`) | TOT | `STL` (cyc) | `WT` | `IMMA` | `LDS` | `LDSM` | `CP16` | `LDG` | `IMAD` (`I_AD`/`I_ML`) | `IADD3` | `LOP3` | `SHF` | `FP32` | `UNIF` | `MOV` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FITQ 1.0 `t3` (`24`)** | **280** | **542** | **28** | 8 | **64** | 2 | 4 | **0** | **70** (`0`/`70`) | 18 | **38** | **32** | **0** | 16 | 0 |
| `00:fq0p5` (`4`) | 305 | 648 | 29 | 8 | 64 | 2 | 4 | 4 | 46 (`0`/`46`) | 10 | 32 | 64 | 18 | 15 | 10 |
| `01:fq0p75` (`6`) | **397** | 711 | 32 | 8 | 64 | 2 | 4 | 4 | 76 (`40`/`36`) | 12 | 64 | 96 | 16 | 15 | 9 |
| `02:fq1` (`8`) | 305 | 648 | 29 | 8 | 64 | 2 | 4 | 4 | 46 (`0`/`46`) | 10 | 32 | 64 | 18 | 15 | 10 |
| `03:fq1p25` (`10`) | 335 | 664 | 30 | 8 | 64 | 2 | 4 | 4 | 78 (`8`/`70`) | 10 | 32 | 64 | 16 | 15 | 10 |
| `04:fq1p5` (`12`) | 335 | 664 | 30 | 8 | 64 | 2 | 4 | 4 | 78 (`8`/`70`) | 10 | 32 | 64 | 16 | 15 | 10 |
| `05:fq1p75` (`14`) | 335 | 664 | 30 | 8 | 64 | 2 | 4 | 4 | 78 (`8`/`70`) | 10 | 32 | 64 | 16 | 15 | 10 |
| **`06:fq2` (`16`)** | **430** | **761** | 29 | 8 | 64 | 2 | 4 | 4 | **142 (`32`/`110`)** | 10 | **64** | **64** | 18 | 15 | 10 |
| **`07:fq2p5` (`20`)** | **438** | **773** | 34 | 8 | 64 | 2 | 6 | 4 | **144 (`32`/`112`)** | 12 | **64** | **64** | 18 | 15 | 10 |
| **`08:fq3` (`24`)** | **468** | **821** | **48** | 8 | **96** | 2 | 6 | 4 | **112 (`40`/`72`)** | 12 | **64** | **96** | 16 | 15 | 10 |
| `09:fq3p5` (`28`) | 500 | 875 | 49 | 8 | 96 | 2 | 6 | 4 | 112 (`40`/`72`) | 12 | 96 | 96 | 16 | 15 | 10 |
| **`10:fq4` (`32`)** | **532** | **943** | **50** | 8 | **96** | 2 | 6 | 4 | 112 (`0`/`112`) | **44** | **96** | **96** | 18 | 15 | 10 |
| **`11:fq4p5` (`36`)** | **540** | **974** | **61** | 8 | **96** | 2 | 8 | 4 | 114 (`0`/`114`) | **46** | **96** | **96** | 18 | 15 | 10 |
| **`12:fq5` (`40`)** | **735** | **1288** | **94** | 8 | **128** | 2 | 8 | 4 | **211 (`32`/`179`)** | 14 | **128** | **128** | 18 | 15 | **42** |
| `13:fq5p5` (`44`) | 604 | 1035 | 62 | 8 | 96 | 2 | 8 | 4 | 178 (`32`/`146`) | 14 | 128 | 96 | 18 | 15 | 10 |
| `14:fq6` (`48`) | 638 | 1089 | 66 | 8 | 96 | 2 | 8 | 4 | 211 (`41`/`170`) | 14 | 96 | 128 | 16 | 15 | 14 |

*(Note: `DN TR=8 OCC=3` has identical instruction mix ±1 insn; `I_AD` = `IMAD.IADD` integer adds routed to the FMA pipe, `I_ML` = true multiplying `IMAD`s. Zero `I2F` instructions remain in Round 2b across all 15 codes.)*

### 1.2 Exact SM80 Throughput Cycle Floors vs Measured Cycles (`M=24` Saturated Regime)

On GA100 (`sm_80`), each SM has 4 SMSPs (1 warp issue/clk/SMSP, 16-wide FP32/FMA+`IMAD` pipe/SMSP = `2` clk/warp, 16-wide INT/ALU pipe/SMSP = `2` clk/warp, 512 INT8 MACs/clk/SMSP → `8` clk/`IMMA.16832`) sharing one 32-bank SMEM crossbar (`128 B/clk/SM` = `1` warp `LDS.32`/clk/SM). For one CTA (`8` warps = `2` warps/SMSP) executing 1 block-128:
- `HBM_c = (512 × W) / 13.54` (tuned peak `2,367 GB/s` / `124` SMs / `1.41 GHz`)
- `Iss_c = 2 × TOT` (dual-warp issue floor per SMSP)
- `FMA_c = 4 × (IMAD + FP32)` (`IMAD` + `FFMA/FADD/FMUL` on the FMA/MUL pipe)
- `ALU_c = 4 × (IADD3 + LOP3 + SHF + MOV + ISETP + BRA)` (INT/ALU pipe)
- `SMEM_c = 8 × LDS + 64 (2×LDSM.x4) + (512×W + 1024)/128 (LDGSTS writes)`
- `TC_c = 128` (`8 warps × 8 IMMA × 8 clk / 4 SMSPs`)

DeepSeek-V4.1 `M=24` (`123` unique experts) executes `123 × (9×40 + 20×9) = 66,420` CTA-block-128s (`535.65` blocks/SM). Hy4.1-Flash `M=24` (`~275` unique experts) executes `275 × (6×12 + 6×6) = 29,700` CTA-block-128s (`239.5` blocks/SM).

| Config / Regime | `W` (`KiB/blk`) | `HBM_c` | `Iss_c` | `FMA_c` | `ALU_c` | `SMEM_c` | `TC_c` | **Limiting Floor** | **Measured `cyc/blk`** | **Floor/Meas** | **Measured `GB/s` (%pk)** |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **FITQ 1.0 `t3` (DSv4.1)** | 24 (`12.0`) | **908** | 560 | 280 | 388 | 680 | 128 | **HBM** (`1.34×` > SMEM) | **1,351** (`513.2 µs`) | 67.2% | **1,594.3 (67.4%)** |
| **FITQ 2.0 `fq0p5`** | 4 (`2.0`) | 151 | **610** | 256 | 500 | 600 | 128 | **Issue** (`4.04×` > HBM) | — | — | *(compute-capped)* |
| **FITQ 2.0 `fq0p75`** | 6 (`3.0`) | 227 | **794** | 368 | 760 | 608 | 128 | **Issue** (`3.50×` > HBM) | — | — | *(compute-capped)* |
| **FITQ 2.0 `fq1p5`** | 12 (`6.0`) | 454 | **670** | 376 | 500 | 632 | 128 | **Issue** (`1.48×` > HBM) | — | — | *(compute-capped)* |
| **FITQ 2.0 `fq2` (DSv4.1)** | 16 (`8.0`) | 605 | **860** | **640** | **628** | **648** | 128 | **Issue + FMA/SMEM/ALU** | **1,524** (`578.8 µs`) | 56.4% | **946.6 (40.0%)** |
| **FITQ 2.0 `fq2p5` (DSv4.1)** | 20 (`10.0`) | 756 | **876** | 648 | 636 | 664 | 128 | **Issue** (`1.16×` > HBM) | **1,576** (`598.8 µs`) | 55.6% | **1,142.1 (48.2%)** |
| **FITQ 2.0 `fq3` (DSv4.1)** | 24 (`12.0`) | 908 | **936** | 512 | 764 | **936** | 128 | **Issue + SMEM** (> HBM) | **1,754** (`666.5 µs`) | 53.3% | **1,230.3 (52.0%)** |
| **FITQ 2.0 `fq4` (DSv4.1)** | 32 (`16.0`) | **1,210** | 1,064 | 520 | 1,020 | 968 | 128 | **HBM** (`1.14×` > Iss) | **2,136** (`811.4 µs`) | 56.7% | **1,345.8 (56.9%)** |
| **FITQ 2.0 `fq4` (Hy4.1)** | 32 (`16.0`) | **1,210** | 1,064 | 520 | 1,020 | 968 | 128 | **HBM** (`1.14×` > Iss) | **2,284** (`387.9 µs`) | 53.0% | **1,259.0 (53.2%)** |
| **FITQ 2.0 `fq4p5` (Hy4.1)** | 36 (`18.0`) | **1,361** | 1,080 | 528 | 1,028 | 984 | 128 | **HBM** (`1.26×` > Iss) | **2,328** (`395.5 µs`) | 58.5% | **1,388.0 (58.6%)** |
| **FITQ 2.0 `mix45` (Hy4.1)** | ~36 (`18.0`) | **1,361** | **1,204** | 653 | 1,113 | 1,072 | 128 | **HBM + `fq5` straggler** | **2,549** (`433.0 µs`) | 53.4% | **1,268.7 (53.6%)** |
| **FITQ 2.0 `fq5`** | 40 (`20.0`) | **1,513** | **1,470** | 916 | 1,284 | 1,256 | 128 | **HBM ≈ Issue** (`1.03×`) | — | — | *(~1,150–1,200 est)* |
| **FITQ 2.0 `fq6`** | 48 (`24.0`) | **1,815** | 1,276 | 908 | 1,044 | 1,032 | 128 | **HBM** (`1.42×` > Iss) | — | — | *(~1,450+ est)* |

#### Quantitative Proof of Each Bandwidth Ceiling:
1. **Why `fq2` sits at `947 GB/s` (40.0% peak) and runs `65.6 µs` SLOWER than FITQ 1.0 `t3` despite reading 33% LESS HBM:**
   - Going from `fq2` (`547.9 MB`, `578.8 µs`) to `fq2p5` (`683.9 MB`, `598.8 µs`) adds `+136.0 MB` (`+25%` HBM) for only `+20.0 µs` (`6,800 GB/s` marginal BW!). This empirically proves `fq2` is **completely compute-bound**.
   - Every single compute/SMEM floor in `fq2` (`Iss_c=860`, `SMEM_c=648`, `FMA_c=640`, `ALU_c=628`) exceeds its `605`-cycle HBM floor. `fq2`'s `Q3` decode needs **8 ALU/FMA ops/quad** (`SHF.L + 2×IMAD + 2×LOP3 + SHF.R + IMAD(-15) + IMAD.IADD`) vs FITQ 1.0 `syav`'s **4 ops/quad** (`SHF.L + IMAD + LOP3 + IMAD`), PLUS `30` block-128 flush insns (`4 LDG + 10 IMAD + 18 FP32`).
   - **Subtle `ptxas` FMA overload:** In [fitq2_fast.cu:496-498](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L496-L498), `nvcc` compiled `(A - 15*hiA) + loB` as `IMAD.IADD R31, R28, 0x1, R29` (`32` `IMAD.IADD`s) plus `8` `IMAD(u, 2, mb)` in the odd-`c2` flush (`0cdd0..0ce60`) and `2` `FMUL 0.5` (`0ce20, 0ceb0`), pushing `FMA_c` to `640` cyc (`160` FMA ops vs `148` INT ops). Meanwhile, Round 2's `LOP3+IADD3` replacement swung `fq2` to `82` FMA vs `212` INT (`ALU_c = 848` cyc), explaining why Round 2b restoring `IMAD(-15)` gained `+3.5–6.5%`.
2. **Why `fq3` sits at `1,230 GB/s` (`666.5 µs`) — `+153.3 µs` (`+29.9%`) slower than FITQ 1.0 `t3` at the EXACT same `3.00 bpw` (`820 MB`):**
   - Exact `+188` instruction decomposition per block-128 (`468` vs `280`):
     - **`+128` insns (68%)** from the `fb=1` fine plane: `+32 LDS.32` (`SMEM_c: 680 → 936` cyc!), `+32 SHF.L` (`ROTL`), `+32 LOP3` (`& 0x08080808`), `+32 IMAD.IADD` (`A + f_sc`).
     - **`+32` insns (17%)** from `Q2` (`A - 15*hiA`, 4 ops/quad) vs FITQ 1.0 `syav` (3 ops/quad).
     - **`+30` insns (16%)** from block-128 A8 flush (`4 LDG + 2 IMAD + 8 IMAD.IADD + 8 FADD + 8 FFMA`; zero `LDG` latency stalls since all 4 `LDG.E.CONSTANT` issue at stage-1 start `[222..228]`, ~170 insns before consumption at `[398]`, but they add `26` FMA-pipe + `4` LSU ops).
     - **`-2` insns** net savings from unconditional `cp16_full` vs FITQ 1.0's predicated `ZFILL` `cp16`.
   - Because `Iss_c = 936` and `SMEM_c = 936` BOTH exceed `HBM_c = 908`, `fq3` loses all `348` cycles of compute-under-HBM slack that `t3` enjoys, and `WT` jumps from `28 → 48` (`+71%`).
3. **Why HBM-bound `fq4` (`1,346 GB/s`, `56.9%`) and `Hy4.1 fq4p5` (`1,388 GB/s`, `58.6%`) STILL trail FITQ 1.0 `t3` (`1,594 GB/s`, `67.4%`) by `8.8–10.5` percentage points:**
   - **Tight Issue/SMEM overlap margin:** `fq4` has `Iss_c/HBM_c = 0.88` (`1,064/1,210`) and `fq4p5` has `0.79` (`1,080/1,361`) vs `t3`'s `0.62` (`560/908`), leaving minimal slack to hide `BAR.SYNC`, `DEPBAR`, and `REG:80` scoreboard waits (`OCC=3` adds `+12` waits on `fq4` [`50` vs `38`] and `+24` waits on `fq4p5` [`61` vs `37`] relative to `OCC=2` `REG:96`!).
   - **`input_major` DRAM stride & split-warp `cp.async` penalty** (§1.4) + **`28 KiB` L1 carveout starvation** (§1.5).
   - *(Benchmark note: on DSv4.1 `M=24`, CUDA-graph replay was `53.8 µs` slower than eager on `fq4` [`811.4` vs `757.6 µs`] and `16.3 µs` slower on `fq3` [`666.5` vs `650.2 µs`]; eager `fq4` actually reached `1,441 GB/s` / `60.9%` peak, likely reflecting graph vs eager L2/clock state.)*

### 1.3 Exhaustive SMEM Bank Conflict Audit (All 15 Codes + `ldmatrix` + Epilogue `zs`)

Exact 32-bank (`4 B/bank`, broadcast-aware) verification across all `15` codes (`0..14`), all `8` warps, both `GU=true/false`, and every `LDS`/`LDSM`/`STS` access:

| Access Site | Scope Checked | Max Conflict Degree | Proof |
|---|---|---:|---|
| Coarse `q00, q01, q10, q11` ([fitq2_fast.cu:866-869](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L866-L869)) | All 15 codes (`0..14`), GU & DN | **1-way (0 conflicts)** | All 32 lanes read from one tile (`wb+OFF` is warp-uniform) and `Wc ≤ 20 < 32`; distinct words map to distinct banks, identical words hardware-broadcast. |
| Fine `fa0, fa1, fb0, fb1` ([fitq2_fast.cu:871-899](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L871-L899)) | Codes `8..14` (`fb ∈ {1,2,3,4}`), GU & DN | **1-way (0 conflicts)** | Half-tile fine span is `4/8/12/16` words (`≤ 16 < 32`) per `LDS.32` across all `fb`. |
| `cp.async.cg` SMEM stores (`w_dst0`, `a_dst`) | All 15 codes, `TR ∈ {8,32}` | **1-way (0 conflicts)** | Contiguous `16 B`/lane writes (`8` lanes = `128 B` = `32` distinct banks); `a_dst` XOR swizzle preserves permutation across banks. |
| `ldmatrix.x4 / x2` (`b1`, `b`) | `G ∈ {1,2,4}` | **1-way (0 conflicts)** | `((c ^ ((r >> 1) & 3)) * 16)` swizzle guarantees 8 unique 16B rows map conflict-free. |
| Epilogue `zs` Phase-A stores & Phase-B `float4` loads ([fitq2_fast.cu:986-1042](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L986-L1042)) | `kZsTok = 260`, GU & DN, `j ∈ {0,1}` | **1-way (0 conflicts)** | `+4` float skew separates the 4 `c2_lane` groups by `2 × 260 ≡ 8 (mod 32)` banks; Phase-B `LDS.128` splits into 8-lane sub-waves covering 32 contiguous banks. |

**Verdict:** SMEM **bank conflicts are ZERO** across the entire kernel. The SMEM bottleneck on `fq3..fq6` is purely **SMEM crossbar port saturation (`96–128` `LDS.32` instructions per 128-K block × `8` warps = `768–1,024` SMEM cycles/CTA)**, not bank conflicts.

### 1.4 `input_major` (`w_adv` Stride & Split-Warp `cp.async`) vs FITQ 1.0 `output_major`

In FITQ 1.0 `t3` (`output_major [N/16, K/16, W]`, [fitq_fast.cu:468](file:///Users/alex/development/fitq-c-dsv41/csrc/fitq_fast.cu#L468)), each tile-row streams `KSTEP × 96 = 384 B` sequentially with **`adv = 384 B`** (adjacent DRAM row-buffer hits and clean L2 hardware prefetching). In FITQ 2.0 (`input_major [K/16, N/16, W]`, [fitq2_fast.cu:828-845](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L828-L845)), `st.w_adv = 4 × NT_mat × W × 4` strides across the entire `N` matrix every stage, AND whenever `2*W` (GU) or `4*W` (DN) is not a multiple of `32`, warps straddle `4.6–40 KiB` jumps inside a single `LDGSTS.E.BYPASS.128`:

| Code (`W`) | DSv4.1 GU `strip` / `w_adv` | DSv4.1 GU Split Warps | DSv4.1 GU `128B` L2 Eff | DSv4.1 DN `strip` / `w_adv` | DSv4.1 DN Split Warps | Hy4.1 GU `w_adv` / Split |
|---|---:|---:|---:|---:|---:|---:|
| `fq0p75` (`6`) | `192 B` / `13.5 KiB` | **12 / 12 (100%)** | **70.6%** | `384 B` / `30.0 KiB` | **12 / 12 (100%)** | `9.0 KiB` / 100% |
| `fq1` (`8`) | `256 B` / `18.0 KiB` | **16 / 16 (100%)** | 100.0% | `512 B` / `40.0 KiB` | 0 / 16 (0%) | `12.0 KiB` / 100% |
| `fq1p5` (`12`) | `384 B` / `27.0 KiB` | **24 / 24 (100%)** | 100.0% | `768 B` / `60.0 KiB` | **8 / 24 (33%)** | `18.0 KiB` / 100% |
| `fq1p75` (`14`) | `448 B` / `31.5 KiB` | **28 / 28 (100%)** | **80.0%** | `896 B` / `70.0 KiB` | **12 / 28 (43%)** | `21.0 KiB` / 100% |
| `fq2` (`16`) | `512 B` / `36.0 KiB` | 0 / 32 (0%) | 100.0% | `1024 B` / `80.0 KiB` | 0 / 32 (0%) | `24.0 KiB` / 0% |
| `fq2p5` (`20`) | `640 B` / `45.0 KiB` | **24 / 40 (60%)** | 100.0% | `1280 B` / `100.0 KiB` | **8 / 40 (20%)** | `30.0 KiB` / 60% |
| `fq3` (`24`) | `768 B` / `54.0 KiB` | **16 / 48 (33%)** | 100.0% | `1536 B` / `120.0 KiB` | 0 / 48 (0%) | `36.0 KiB` / 33% |
| `fq3p5` (`28`) | `896 B` / `63.0 KiB` | **24 / 56 (43%)** | 100.0% | `1792 B` / `140.0 KiB` | **8 / 56 (14%)** | `42.0 KiB` / 43% |
| `fq4` (`32`) | `1024 B` / `72.0 KiB` | 0 / 64 (0%) | 100.0% | `2048 B` / `160.0 KiB` | 0 / 64 (0%) | `48.0 KiB` / 0% |
| `fq4p5` (`36`) | `1152 B` / `81.0 KiB` | **24 / 72 (33%)** | 100.0% | `2304 B` / `180.0 KiB` | **8 / 72 (11%)** | `54.0 KiB` / 33% |
| `fq5` (`40`) | `1280 B` / `90.0 KiB` | **16 / 80 (20%)** | 100.0% | `2560 B` / `200.0 KiB` | 0 / 80 (0%) | `60.0 KiB` / 20% |

*(32B HBM sector efficiency stays 100% because all tiles are ≥ 16B aligned, so no wasted HBM bytes, **but** split warps double memory-coalescer wavefronts/tag lookups, `fq0p75`/`fq1p75` waste `20–29%` of 128B L2 cache line capacity, and `36–180 KiB` stage strides defeat DRAM open-row locality and L2 streaming prefetch — directly penalizing HBM-bound `fq4`/`fq4p5` vs FITQ 1.0 `output_major` by an estimated `~5–8%`.)*

### 1.5 SMEM Carveout (`28 KiB` L1 Starvation) & L1 I-Cache Overflow

- **Fixed Worst-Case SMEM (`50.05 KiB/CTA`):** [GemmSmem<8, 4>](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L460-L470) sizes `WMAX_BYTES = 48 * 256 = 12,288 B` (`fq6`) for **every** launch, requesting `51,248 B` (`50.05 KiB`) per CTA. At `OCC=3`, `3 × 50.05 = 150.14 KiB > 132 KiB`, forcing Ampere's **`164 KiB` SMEM / `28 KiB` L1** carveout (`3.3×` less L1 than FITQ 1.0 `t3`'s `34.2 KiB × 2 = 68.4 KiB` → `100 KiB` SMEM / **`92 KiB` L1**). Even though `cp.async.cg` bypasses L1, `24` resident warps contend on `28 KiB` L1 for `160` scalar `__ldg` scale/sum loads per GU unit, `srow_e`, `osign/dsign`, `sorted`, `tiles`, and `expert_meta`.
- **Trivial Fix (Zero Algorithm Change):** Move `row_idx[TR]` + `flag[4]` from `smraw + UNION_BYTES` ([fitq2_fast.cu:795](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L795)) to `smraw + 0` (128B-aligned header) and launch dynamic SMEM sized to the layer's actual `max_W` (`NST * (AST + 256 * max_W) + 128`):
  - `max_W = 16` (`fq2`): `18.1 KiB/CTA` → `54.4 KiB/SM` → **`64 KiB` SMEM / `128 KiB` L1** (`4.6×` L1!)
  - `max_W = 24` (`fq3` / DSv4.1): `26.1 KiB/CTA` → `78.4 KiB/SM` → **`100 KiB` SMEM / `92 KiB` L1** (`3.3×` L1!)
  - `max_W = 32..40` (`fq4..fq5`): `34.1–42.1 KiB/CTA` → `102–126 KiB/SM` → **`132 KiB` SMEM / `60 KiB` L1** (`2.1×` L1!)
- **L1 I-Cache Pressure:** `gemm_kernel<true, 8, 4, 3>` compiles to `10,288` insns = **`160.8 KiB`** (`> 128 KiB` SM80 L1 I-cache; `5.2×` FITQ 1.0's `31.1 KiB`), and `TR=32` compiles to **`586 KiB` (`4.6×` L1 I-cache!)**. Uniform runs stay inside one `~7–11 KiB` loop (fitting L0 I-cache), but heterogeneous `mix` runs (`3–10` codes active simultaneously across 3 CTAs/SM) suffer L1 I-cache misses across code boundaries.

### 1.6 `M=1` Wave-Fill Catastrophe, Split-K Latency, and Obsolete Stage 3

#### A. GigaThread SM-Packing Starvation (Proven Directly in `tune_sweep`!)
Look at `bench_sm80_round1.json::tune_sweep` at `M=1` (`NT = 6`, `NB_gu = 9 → 54`, `NB_dn = 20 → 120`):
- With `c2_g2_d1` (`OCC=2, grid=248, U_gu=108`): `fq2 = 62.24 µs`, `fq3 = 75.16 µs`, `mix = 66.68 µs`.
- With `c3_g2_d1` (`OCC=3, grid=372, U_gu=108`): **`fq2 = 80.78 µs (+18.54 µs / +29.8%)`, `fq3 = 94.77 µs (+19.61 µs / +26.1%)`, `mix = 92.88 µs (+26.20 µs / +39.3%)`**!

**Why does adding a 3rd CTA/SM slow `M=1` down by `+30–39%`?!**
Because `gemm_kernel` launches `grid = ctas * 124` persistent CTAs and maps work linearly as `for (int u = blockIdx.x; u < U; u += gridDim.x)` ([fitq2_fast.cu:1105](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1105)). On SM80, GigaThread packs consecutive `blockIdx.x` values `ctas` per SM before advancing to the next SM. When `U < grid`:
- `c3_g2_d1` (`U_gu = 108`): CTAs `0..107` pack onto **`36/124` SMs (`3` CTAs/SM)** while **`88` SMs get only empty CTAs (`108..371`) and sit idle** (vs `54` active SMs at `c2_g2_d1` → `1.5×` worse!).
- **Even in shipped `c3_g4_d2` at `M=1`:**
  - DSv4.1 `GU` (`S=4, U=216`): packs onto **`72/124` SMs (`3` CTAs/SM)** — **`52` SMs (42%) sit completely idle**, giving the bottleneck SM `3 × 10 = 30` blocks instead of `2 × 10 = 20` blocks (`1.5×` slowdown!).
  - DSv4.1 `DN` (`S=2, U=240`): packs onto **`80/124` SMs (`3` CTAs/SM)** — **`44` SMs (35%) idle**, bottleneck SM does `3 × 5 = 15` blocks instead of `2 × 5 = 10` (`1.5×` slowdown!).
  - Hy4.1-Flash `M=1` (`NT=16, NB=6 → 96`, `S=2 → U=192`): packs onto **`64/124` SMs** — **`60` SMs (48.4%) completely idle!**
  - DSv4.1 `M=6` `GU` (`U=324`): packs onto `108/124` SMs — `16` SMs (13%) idle!
- **Why Round 2 `S=6 / S=3` lost to `S=4 / S=2`:** Even with ideal SM spreading across `124` SMs, `S=6` on DSv4.1 `GU` (`U=324`, `nbK=40` split `6,7,7,6,7,7`) gives `ceil(324/124) × 7 = 3 × 7 = 21` blocks on the bottleneck SM vs `S=4`'s `2 × 10 = 20` blocks (strictly MORE work + `6×` atomic merge + `48 KiB` `parts` traffic!). On `DN` (`nbK=9`), `S=3` (`U=360`) gives `3 × 3 = 9` vs `S=2`'s `2 × 5 = 10` (only `-10%` blocks, eaten by `+50%` `parts` write/read + `__threadfence()` + `atomicAdd`).
- **Two Immediate `M=1` + `mix` Fixes:**
  1. **Dynamic 1-word atomic work queue (`atomicAdd(work_cursor, 1)`)** (or `u0 = (blockIdx.x % ctas) * sms + (blockIdx.x / ctas)` for static SM scatter; dynamic work-stealing is strictly superior because it **also eliminates heterogeneous `mix` straggler tails** — e.g., DSv4.1 `mix` `2.20 bpw` currently runs `21 µs` SLOWER than `fq2p5` `2.50 bpw` at `M=12` [`343.0` vs `322.1 µs`], and Hy4.1 `mix` `4.50 bpw` runs `37.5 µs` slower than `fq4p5`!).
  2. **Add `S=3` + raise `kSplitUnits` from `256` → `384`** specifically for **Hy4.1-Flash `M=1`** (`96 × 3 = 288 ≤ 372`, cleanly dividing `nbK_gu = 12 → 4+4+4` and `nbK_dn = 6 → 2+2+2`, currently blocked by `kSplitUnits = 256` at [fitq2_common.h:16](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_common.h#L16) and `S ∈ {2,4}` at [fitq2_fast.cu:1100-1102](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1100-L1102)).

#### B. Eliminating Stage 3 (`quant_kernel`) Completely When `dn_rot_in <= 128`
From Round 1 `stages_profile` (`M=1..6`, DSv4.1): `prep = 4.0–4.5 µs`, `quant = 1.9–2.4 µs`, `combine = 2.7–3.3 µs`, plus `residual = +4.4..+13.2 µs` (inter-stage CUDA graph barriers & tail sync).
In FITQ 1.0, `quant_kernel` was mandatory because whole-vector A8 required reducing `amax` across all `I/128` `gemm_gu` CTAs. In **FITQ 2.0**, A8 is **block-128** (`a8_block_size = 128`), and every `gemm_gu` Phase-B warp ([fitq2_fast.cu:1028-1030](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1028-L1030)) **already holds all 128 exact rotated floats (`av[0..3] * rsi`) of block `blk` in registers across its 32 lanes!**
Calling `warp_quant_block128(av_scaled, lane, aq_row + 128*blk, as_row + blk, asum_row + blk)` directly in `gemm_gu` epilogue (writing `int8 aq` into `r2` instead of FP32 `ar`, and placing `y` at `r2 + al4(A*I)` or `r1`) is **0-bit identical**, collapses the 5-kernel pipeline to **4 kernels**, saves **`~3.5–6.5 µs`** on every call (`6–10%` of `M=1` latency!), and deletes `100%` of FP32 `ar` HBM traffic (`3.5 MB` at `M=64`, `28.3 MB` at `M=512`).

---

## 2. Code-Specific Decode Bottlenecks (`V=16`, `V=8`, `V=4`, `fq5`)

*(Note on `V` classification: per [fitq2_codec.h:51-67](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_codec.h#L51-L67) and [fitq2_fast.cu:97](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L97), `V=16` is `fq0p5, fq0p75` (`0..1`), `V=8` is `fq1, fq1p25, fq1p5` (`2..4`), and **`fq1p75` (`5`, `W=14, kSc=7`) is `V=4`**, NOT `V=8`.)*

### 2.1 `V=16` (`fq0p5` CODE=0, `fq0p75` CODE=1 — Real DSv4.1 Layer 0–1)
- **Current pathology:** `fq0p75` (`W=6`, `0.75 bpw`) burns **`397` SASS insns** (`794` issue cyc vs `227` HBM cyc = **`3.50×` compute-bound!**) — nearly as expensive as `fq2` (`430` insns) despite `2.67×` fewer bytes! Every group of 4 lanes (`qi = lane & 3 ∈ {0,1,2,3}`) shares identical `(t0, w0, w1, w0h, w1h, sh, K0_lane)` and redundantly computes the **exact same `4 LDS.32`, `2 SHF.L`, `2 IMAD (s*K0)`, and `2× (SHF.R(>>1) + LOP3(&0x55555555) + IMAD.IADD)`** (`4×` redundant work!).
- **Optimization — Cooperative Multi-Tile Decode + `__shfl_sync`:**
  In `compute_stage`, each half-stage decodes 4 tiles `{0, KT, J, J+KT}` (`2` tiles per `j`, `2` `j`-halves).
  - **2-tile pairing `(0, J)` (`qi & 1` selects tile `j ∈ {0,1}`):** Verified **1-way (0 bank conflicts!)** on `fq0p75` for BOTH `GU` (`J=48w ≡ 16 mod 32`, `Wc=6`) and `DN` (`J=6w`, `Wc=6`), and `1-way` on `fq0p5` `DN` (`2-way` on `fq0p5` `GU`). Cuts `LDS` **`64 → 32`** (`-50%`), `SHF.L` `32 → 16`, `IMAD` `32 → 16`, and `V16Tern` `S` ops `96 → 48` at the cost of only `16 SHFL.BFLY(1)` (`fq0p75`: `397 → ~305` insns, **`-23%` decode cycles**, **`-50%` SMEM cycles**).
  - **4-tile pairing `{0, KT, J, J+KT}` (`qi = lane & 3` selects tile `0..3`):** Cuts `LDS` **`64 → 16`** (`-75%`, `2-way` conflict on `KT=96w ≡ 0 mod 32` still gives `32` SMEM cycles = `2×` less SMEM!), cuts `SHF.L/IMAD/V16Tern` by `4×` (`-120` ops) for `32 SHFL.IDX` (`fq0p75`: **`397 → ~269` insns, `-32%`**, `fq0p5`: `305 → ~241` insns, `-21%`).
  - *(Note: `LDS.64` on raw coarse words does **not** work cleanly across all 32 lanes for any code because `16/32` lanes have odd `w0`; `LDS.128` broadcast of all `4` words of `fq0p5` works in 1 instruction but adds dynamic lane-indexed `SEL` muxing that negates the instruction savings vs cooperative 2/4-tile decode.)*

### 2.2 `V=8` (`fq1` CODE=2, `fq1p25` CODE=3, `fq1p5` CODE=4 — DSv4.1 Layer 0–1 & 50% of `mix`)
- **Current pathology:** All three `V=8` codes burn **`64 LDS.32`** and **`305–335` insns** (`Iss_c = 610–670` vs `HBM_c = 303–454` — **`1.48×–2.01×` compute-bound!**). Every pair of lanes `(2*t0, 2*t0 + 1)` (`qi = lane & 1`) reads the **exact same 4 `LDS.32`** and computes the **exact same `s`** (`2×` redundant!). For `fq1` (`U4V8`), both lanes even compute the exact same `A = s * K0`!
- **Optimization — Cooperative 2-Tile `(0, J)` Pair-Lane Decode + `SHFL.BFLY(1)`:**
  - Lane `qi=0` loads tile `j=0` and computes `s_j0` (and `A_j0` for `fq1`); lane `qi=1` loads tile `j=1` and computes `s_j1` (and `A_j1` for `fq1`). One `__shfl_xor_sync(0xffffffffu, s, 1)` exchanges `s_j0 ↔ s_j1` (`16` `SHFL` per block-128).
  - **Exact bank-conflict verification:** **1-way (0 conflicts!)** on `fq1p25` (`GU` & `DN`), `fq1` (`DN`), and `fq1p5` (`DN`). On `fq1` (`GU`, `J=64w ≡ 0`) and `fq1p5` (`GU`, `J=96w ≡ 0`), tile `0` and tile `J` alias (`2-way` conflict, break-even on SMEM crossbar cycles while still cutting `-32` `LDS` issue slots, `-16` `SHF.L`, and `-16` `IMAD` on `fq1`). Adding a `16 B` (`4`-word) SMEM skew between gate and up halves during `cp.async` makes `fq1` and `fq1p5` `GU` **1-way conflict-free** too (`-50%` SMEM cycles!).
  - **Net gain:** `fq1`: `305 → ~257` insns (`-16%`); `fq1p25`/`fq1p5`: `335 → ~303` insns (`-10%` issue, `-50%` SMEM cycles on 1-way layouts).

### 2.3 `V=4` (`fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5p5`, `fq6`)
- **Why `LDS.64` fails on unmodified coarse words:** Across all 15 codes, exactly `14–16` of `32` lanes have even `w0` (`w0 % 2 == 0 && w1 == w0 + 1`); the remaining `16–18` lanes have odd `w0` and would trap on misaligned `LDS.64`. Replacing `4 × LDS.32` with `1 × LDS.32 + 4 × SHFL.IDX` for `kSc=8` (`Wc=16`) is net negative (`5 > 4` MIO-queue instructions on SM80).
- **Why `fq2`/`fq2p5` `IMAD(-15)` is near-optimal in native layout, plus 2 exact micro-wins:**
  1. **Fold `0.5f` into `kUnitBits` for all 8 odd-`c2` codes** (`fq0p5, fq1, fq2, fq2p5, fq4, fq4p5, fq5, fq5p5`): eliminates `2 × FMUL 0.5` (`0ce20, 0ceb0`) per block-128 (0-bit exact IEEE exponent decrement).
  2. **Route odd-`c2` `2*u + mb` and even-`c2` `u + mb` off the FMA pipe onto `LEA`/`IADD3`** (inline PTX `add.u32` / `shl+add`): currently `fq2` emits `8 × IMAD(u, 2, mb)` + `32 × IMAD.IADD(A, 1, loB)` on the overloaded FMA pipe (`FMA_c = 640`). Moving the `8` flush ops + `2 FMUL` off FMA cuts `fq2` `FMA_c` from `640 → 600` (`-6.3%` FMA load) with zero increase in total instructions.
  3. **Optional Prepack Layout (`output_major` + Fine-Plane Pair Interleave `(wf[i], wf[i + Wf/2])`):** Because `fitq2_loader.py` owns the prepack cache (`VLLM_FITQ2_PREPACK_CACHE_DIR`), adding an optional prepacked layout mode delivers **two transformative wins without changing the `FORMAT.md` wire spec**:
     - `output_major [N/16, K/16, W]` kills 100% of `split_warps` and shrinks `w_adv` `36–240 KiB → 384–768 B` (`+5–9%` HBM efficiency on `fq3..fq6`).
     - Interleaving `(wf[i], wf[i + Wf/2])` into 8B-aligned pairs for `fb ∈ {1,2,4}` replaces `2 × LDS.32` (`fa_0, fa_1`) with **1 × `LDS.64` (verified 1-way, 0 bank conflicts on all `fb ∈ {1,2,4}`!)**, cutting `fq3..fq6` `LDS` from **`96 → 64`** (`SMEM_c: 936 → 680` cyc, matching FITQ 1.0 `t3`!) and dropping `fq3` `Iss_c` from `936 → 872` (`< 908` HBM), **flipping `fq3` from compute/SMEM-bound back to HBM-bound**!
  4. **Factored center removal (opt-in if `~1e-5` FP32 / identical BF16 tolerance accepted):** Eliminating per-block `osum` loads and `c2 * sum_b` multiplies cuts `2 LDG + 2 IMAD + 8 IMAD(2)` per block-128 (`~-3%` on `fq2/fq2p5`), but must be gated behind conformance sign-off since `FORMAT.md §4` defines exact per-block centering.

### 2.4 `fq5` (`CODE=12`, `fb=3`) — The `735`-Instruction Outlier (100% Bit-Exact Fix)
- **Root cause ([fitq2_fast.cu:518-524](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L518-L524) & [881-897](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L881-L897)):** For `fb=3`, `sub ∈ {6, 7}` (25% of lanes) execute `if (st.fmaskB) { fb_0 = lds32_imm<OFF+4>(pfa); fb_1 = ...; }`. SASS (`201a0..20590`) confirms this generates **`32 × IMAD.MOV 0`**, **`32 × @P0 LDS.32`** (`128` total `LDS`!), **`94` scoreboard waits**, and **`735` total insns** (`97` insns MORE than `fq6`!), directly degrading Hy4.1 `mix_fq4_fq4p5_fq5` by `-37.5 µs` (`1,388 → 1,269 GB/s`).
- **Bit-exact fix (`0` extra `LDS`, `0` predication, `0` `IMAD.MOV 0`):**
  In `KLoopSetup` for `fb == 3`: change `sub == 7` to load **`u2`** (`g0 + 2`) as `fa` (with `fshA = 5, fmaskA = 0x06060606u`) and take **`u1`** as `fb` (`fshB = 7, fmaskB = 0x01010101u`). Keep `sub == 6` loading `u0` as `fa` (`fshA = 6, fmaskA = 0x03030303u`) and `u1` as `fb` (`fshB = 4, fmaskB = 0x04040404u`). Because `sub == 2` and `sub == 3` **already hold `u1` in `fa`**, BOTH `sub == 6` (`6 ^ 4 = 2`) and `sub == 7` (`7 ^ 4 = 3`) obtain `fb` in **one unpredicated `__shfl_xor_sync(0xffffffffu, fa, 4)`**!
  - Verified **100% bit-exact** across all 64 steps (`t = 0..63`).
  - Eliminates `32 @P0 LDS.32` (`128 → 96`, `-25%` SMEM crossbar load), `32 IMAD.MOV 0`, `~36` scoreboard waits (`94 → ~58`), and `ISETP`; drops `fq5` from **`735 → ~671` insns** and **`STL: 1288 → ~1050`**, recovering **`~20–30 µs`** (`+60–90 GB/s`) on Hy4.1 `mix_fq4_fq4p5_fq5`!

---

## 3. Prefill (`TR=32, G=1..4`) & `by_block` Scheduling Audit

### 3.1 Exact Spill & SASS Dissection of `TR=32` (`REG:128, STACK:24/32`)

`nvdisasm -hex -g` on `gemm_kernel<true, 32, 3, 2>` (`37,512` insns = **`586.1 KiB`**) and `gemm_kernel<false, 32, 3, 2>` (`37,064` insns = **`579.1 KiB`**) reveals a critical surprise:

- **Inner K-loop spills = ZERO across all 45 (`G ∈ {1,2,4} × 15` codes) inner loops!**
- **Where all spills actually occur (`OUTSIDE_KLOOP` only):**
  - `GU TR=32` (`STACK:32`): `4 STL` (`L779, L812, L831, L1107` — spilling `tile` fields, `streams_e`, `srow_e`, `blk` ONCE before `switch(code)`) and `13 LDL` (`L69, L670, L779, L816, L1002, L1003, L1082` — reloading ONCE in `run_unit` setup/epilogue).
  - `DN TR=32` (`STACK:24`): `3 STL` (`L816, L831, L1107`) and `7 LDL` (`L69, L670, L779, L1082`).
  - **Runtime impact of these spills:** Negligible (`< 0.5%`, ~15 cycles once per 9–40 block-128 work unit).
- **Three REAL prefill bottlenecks exposed by SASS:**
  1. **Register wall capping `TR=32` (`G=4`) instead of `TR=64` (`G=8`):** FITQ 1.0 `fitq_fast.cu` fits `TR=64` (`G=8`) in `REG:128, STACK:0` because whole-token A8 needs only `int acc[2][8][4]` = **64 regs**. FITQ 2.0 holds **both `int iacc[2][G][4]` AND `float facc[2][G][4]` live simultaneously**, burning `64` regs at `G=4` and **`128` regs at `G=8`** (leaving `0` regs for `a[4]`, `b[4]`, pointers, and decode!).
  2. **Missing `G=3` in [fitq2_fast.cu:1114-1116](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1114-L1116):** `if (g_req <= 1) G=1; else if (g_req <= 2) G=2; else G=4;` executes `G=4` (`32` rows) whenever a tile has `17..24` rows, wasting `25%` of `IMMA`/`LDSM`/`LDG`/flush work.
  3. **`586 KiB` binary bloat (`4.6×` SM80 L1 I-cache):** Instantiating `3 × 15 = 45` full inner loops per kernel causes severe I-cache thrashing on heterogeneous prefill batches.

### 3.2 Exact Prefill Roofline: `TR=32 (G=4)` vs `TR=64 (G=8, j=0-then-j=1)` vs FITQ 1.0 `TR=64`

Measured SASS for `GU TR=32 G=4` (`32 IMMA/warp`) vs FITQ 1.0 `t3 TR=64 G=8` (`64 IMMA/warp`, `2×192 = 384` insns) vs projected FITQ 2.0 `TR=64 G=8` (`64 IMMA/warp`):

| Kernel (per CTA-block-128) | `TR` (`G`) | `TOT` | `HBM_c` | `Iss_c` | `FMA_c` | `SMEM_c` | `TC_c` | **Limiting** | **`cyc/row`** | **TC Util** | **Gain vs `TR=32`** |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| FITQ 1.0 `t3` (`W=24`) | 64 (`8`) | 384 | **1,513** | 768 | 304 | 1,184 | 1,024 | HBM | **23.6** | **67.7%** | *(ref)* |
| FITQ 2.0 `fq2` (`W=16`) | 32 (`4`) | 651 | 908 | **1,302** | 1,100 | 944 | 512 | **Issue** | **40.7** | 39.3% | `1.00×` |
| FITQ 2.0 `fq3` (`W=24`) | 32 (`4`) | 681 | 1,210 | **1,362** | 948 | 1,232 | 512 | **Issue** | **42.6** | 37.6% | `1.00×` |
| FITQ 2.0 `fq4` (`W=32`) | 32 (`4`) | 753 | **1,513** | 1,506 | 996 | 1,264 | 512 | **HBM≈Iss** | **47.3** | 33.8% | `1.00×` |
| **FITQ 2.0 `fq2` `TR=64` (`j0→j1`)** | 64 (`8`) | ~840 | 1,210 | 1,680 | 1,556 | **1,776** | 1,024 | SMEM (`LDSM`) | **27.8** | **57.7%** | **`+46%` (`1.46×`)** |
| **FITQ 2.0 `fq3` `TR=64` (`j0→j1`)** | 64 (`8`) | ~870 | 1,513 | 1,740 | 1,372 | **2,064** | 1,024 | SMEM (`LDSM`) | **32.2** | **49.6%** | **`+32%` (`1.32×`)** |
| **FITQ 2.0 `fq4` `TR=64` (`j0→j1`)** | 64 (`8`) | ~945 | 1,815 | 1,890 | 1,456 | **2,096** | 1,024 | SMEM (`LDSM`) | **32.8** | **48.9%** | **`+44%` (`1.44×`)** |
| **FITQ 2.0 `DN` `TR=64` (`128`-out `by_block`)** | 64 (`8`) | ~680 | **1,059–1,664** | 1,360 | 1,100 | 1,280 | 1,024 | HBM/Iss | **21.3–26.0** | **62–75%** | **`+64–82%` (`1.6–1.8×`)** |

#### How to Unlock `TR=64` (`G=8`) Cleanly at `REG <= 128` (`OCC=2`):
1. **`GU` (`256` outputs = `128` gate + `128` up, inline SwiGLU + `rot_out=128` preserved): `j=0`-then-`j=1` over `NST=3` stages:**
   - Keep `facc[2][8][4]` (`64` regs) + **`iacc[1][8][4]` (`32` regs)** = **`96` acc regs** (fits `128` regs at `OCC=2`!).
   - With `NST=3` (`36.0 KiB/CTA` at `max_W=32`, `48.0 KiB/CTA` at `max_W=48` — **both fit `100 KiB` SMEM / `92 KiB` L1 at `OCC=2`!**), both stages `(s0=2b, s1=2b+1)` of block `b` remain resident while `s2` prefetches `2b+2`: compute `j=0` on `s0` then `s1` (flush `iacc → facc[0]`), compute `j=1` on `s0` (immediately `__syncthreads()` + `load(2b+3)` into `s0`!), compute `j=1` on `s1` (flush `iacc → facc[1]`).
   - **Zero weight re-decode**, **2× weight HBM reduction**, **`+32–46%` prefill throughput** (`~20–30%` end-to-end MoE prefill after `G<8` partial tiles and epilogue).
2. **`DN` (`256` outputs = two independent `128`-row blocks): `128`-output `by_block` (`TR=64`, `j` eliminated!):**
   - `DN` has no gate/up coupling (`dn_rot_out <= 128`), so halving CTA output width from `256 → 128` eliminates the `j` dimension completely: `iacc[1][8][4]` (`32` regs) + `facc[1][8][4]` (`32` regs) = **`64` acc regs**, **NO `2× LDSM` reload** (`LDSM = 16` instead of `32`), **`SMEM = 3 × (4096 + 4096) = 24 KiB` (`fq4`)**, pushing `DN` prefill to **`62–75%` INT8 TC utilization (`+64–82%` faster than `TR=32`)** — and even unlocks `TR=128` (`G=16` via `g0..7`-then-`g8..15`) for massive prompt batches!
3. **Shrink prefill binary by `~2.5×`:** Replace the `G ∈ {1,2,4}` template explosion with runtime `g < g_cnt` inside `j0→j1` (or dispatch small `rows <= 8` prefill tail tiles to `TR=8`, keeping only `G=4` and `G=8` specialized).

---

## 4. Ranked Round 3 Optimization Backlog

| Rank | Optimization | Target Codes / Regime | Expected Gain (µs or GB/s) | Effort | Risk |
|---:|---|---|---|---|---|
| **1** | **Dynamic atomic work queue** (`atomicAdd` persistent scheduler + `S=3` & `kSplitUnits=384` for Hy4.1 `M=1`) | **All codes**, `M=1` (all models), `M=6` GU, and heterogeneous `mix` (`M=1..24`) | **`-12 to -19 µs` (`+25–35%`) at `M=1`** (eliminates 35–48% idle SMs!); **`-15 to -30 µs` (`+5–9%`)** on `mix` `M=6..24` | Small (~30 LOC) | Low (100% CUDA-graph safe via `prep` zeroing; deterministic split-K unchanged) |
| **2** | **Fuse Stage 3 (`quant_kernel`) into `gemm_gu` Phase-B epilogue** when `dn_rot_in <= 128` | **All codes**, `M=1..64` + prefill (100% of DSv4.1 & Hy4.1) | **`-3.5 to -6.5 µs` across all `M`** (`+6–10%` at `M=1`, deletes 3.5–28 MB FP32 `ar` HBM traffic) | Small (~40 LOC) | Low (0-bit exact: calls identical `warp_quant_block128` on exact same 128 floats) |
| **3** | **Dynamic `max_W`-sized SMEM** (move `row_idx/flag` to SMEM offset 0, size `RING` to layer `max_W` instead of worst-case `fq6` `W=48`) | **All codes `fq0p5..fq5`** (`OCC=3` decode, `M=1..64`) | **`+2–5%` (`+30–65 GB/s`)** from restoring `60–128 KiB` L1 cache (`2.1–4.6×` more L1 vs `28 KiB`) | Small (~25 LOC) | Very Low (pure launch/offset layout; 0-bit exact) |
| **4** | **Optional prepacked `output_major` + fine-pair `(wf[i], wf[i+Wf/2])` `LDS.64` layout** (via `fitq2_loader.py` prepack cache, keeping native `input_major` default for conformance) | **Decode `fq2p5..fq6`** (peak win on **`fq3, fq3p5, fq4, fq4p5`** at `M=6..64`) | **`fq3`: `+180–260 GB/s` (`1,230 → ~1,450 GB/s`)**; **`fq4/fq4p5`: `+120–180 GB/s` (`1,346–1,388 → ~1,500–1,550 GB/s`)** | Medium (~200 LOC C++ & loader) | Medium (requires prepack layout enum + conformance test for both layouts) |
| **5** | **`fq5` (`fb=3`) `__shfl_xor_sync(fa, 4)` fine-word fix** (assign `u2` to `sub=7`, delete `32 @P0 LDS` + `32 IMAD.MOV 0` + `~36` waits) | **`fq5` (`CODE=12`)** & Hy4.1 `mix_fq4_fq4p5_fq5` | **`-20 to -30 µs` (`+60–90 GB/s`)** on Hy4.1 `mix` `M=24`; **`+18–22%`** on pure `fq5` | Small (~20 LOC) | Very Low (verified 0-bit exact across all 64 steps) |
| **6** | **Prefill `TR=64` (`G=8`) via `j=0`-then-`j=1` (`GU`) + `128`-output `by_block` (`DN`)** + add `G=3` & prune 45-loop I-cache bloat | **All 15 codes, prefill (`A > 384`)** | **`+32–46%` `GU` prefill**, **`+64–82%` `DN` prefill** (`~1.4–1.6×` end-to-end MoE prefill) | Medium-Large (~250 LOC) | Medium (careful `NST=3` stage-slot handoff & conformance across all `G`/edge rows) |
| **7** | **Cooperative 2-tile / 4-tile warp-shuffle decode for `V=16` (`fq0p5, fq0p75`) & `V=8` (`fq1, fq1p25, fq1p5`)** (+ `16 B` GU gate/up SMEM skew) | **DSv4.1 Layer 0–1 (`fq0p75..fq1p5`)** & `mix` (`50% fq1p5`) | **`fq0p75`: `-23 to -32%` latency**; **`fq1..fq1p5`: `-10 to -18%` latency** (`-15 to -30 µs` on DSv4.1 `mix` `M=24`) | Medium (~120 LOC) | Low-Medium (0-bit exact; verify GU/DN bank alignment on all 5 codes) |
| **8** | **Odd-`c2` `0.5f` unit-fold + `LEA`/`IADD3` flush pipe offload** (fold `0.5` into `kUnitBits` for 8 odd-`c2` codes; move `8` flush `IMAD(2)` off FMA pipe) | **`fq2, fq2p5`** (and all odd-`c2` codes) | **`+2–4%` (`+20–35 GB/s` on `fq2`/`fq2p5`)** | Tiny (~15 LOC) | Very Low (0-bit exact IEEE exponent shift) |
| **9** | **Fast SM80 dense / `plain8` linear kernel** (replace reference `fitq2_linear_a8` in [fitq2_ref_ops.cu:252](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu#L252) with `mma.m16n8k32` + `[n/16][k/64][16][64]` `plain8` for `lm_head`; unpack small shared experts to BF16) | Quantized dense / attention / `lm_head` layers | **`5–15×`** over reference `__dp4a` `linear_gemm_a8_kernel`; **`~15–20%`** on `lm_head` `plain8` | Medium-Large (~350 LOC) | Low (isolated new fast path; reference fallback stays intact) |
| **10** | **Adaptive `OCC=2` vs `OCC=3` dispatch** (or split decode kernel by code family to shrink binary `< 64 KiB` L1 I-cache) | `Hy4.1` `fq4/fq4p5/fq5` at `M=1..6` + heterogeneous `mix` | **`+2–4%`** (`-3 to -6 µs` at `M=1..6` where `REG:96` cuts `12–33` scoreboard waits/blk) | Small (~30 LOC) | Low (both `OCC=2` and `OCC=3` kernels already compiled in `_fitq2_C.so`) |

### Projected Combined Impact (Ranks 1–5 + 7–8, All 0-Bit Exact)
- **DeepSeek-V4.1 `M=1` (`fq2..fq4` / `mix`):** `61.1–78.3 µs` → **`~44–58 µs`** (`-17 to -20 µs`, beating FITQ 1.0 `t3`'s `55.0 µs` on `fq2`, `fq2p5`, and `mix`!).
- **DeepSeek-V4.1 `M=24`:** `fq2` `947 → ~1,050–1,100 GB/s`, `fq3` `1,230 → ~1,450 GB/s` (closing >60% of the gap to FITQ 1.0 `t3`'s `1,594 GB/s` despite FITQ 2.0's fine-plane + block-128 A8 math), `fq4` `1,346 → ~1,520 GB/s` (`64%` peak).
- **Hy4.1-Flash `M=24`:** `fq4p5` `1,388 → ~1,550 GB/s` (`65.5%` peak); `mix_fq4_fq4p5_fq5` `1,269 → ~1,480 GB/s` (`+210 GB/s`, eliminating the `fq5` cliff).
- **Prefill (`TR=32 → TR=64`, Rank 6):** **`+35–55%`** end-to-end MoE prefill throughput across all 15 codes.
