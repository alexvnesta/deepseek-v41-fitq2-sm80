# FITQ 2.0 SM80 (`_fitq2_C.so`) Conformance & A100 Microbenchmark Report

- **Date:** 2026-12-26
- **Host / GPU:** `ubuntuserver.local` — NVIDIA A100 80GB PCIe (`sm_80`, `124` SMs, active HBM verified `2133 MHz`, tuned peak ref `2367 GB/s`)
- **Build Toolchain:** `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2`, `-arch=sm_80`, strict IEEE RNE — **NO `--use_fast_math`**)
- **Hardware Safety:** `0/0` CE/UE volatile ECC verified across GPU 0 and GPU 1 before and after every run; `a100-idle-clock.service`, `deepseek-hosted`, and `llm-router.service` restored via `EXIT` trap.
- **Raw JSON Receipts (on `ubuntuserver.local`):**
  - Baseline (Round 0): `/home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80/results/bench_sm80_baseline.json`
  - Round 1 (15-code `constexpr` K-loops + `OCC=3`): `/home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80/results/bench_sm80_round1.json`
  - Round 2 (zero-`I2F` + `ROTL` + `LOP3/IADD3` + `S=6/3`): `/home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80/results/bench_sm80_round2.json`
  - **Final Shipped (Round 2b Best-of-Both):** `/home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80/results/bench_sm80.json`

---

## 1. Conformance Gates (`FITQ2_CONFORMANCE_RESULT: PASS`)

| Gate | Scope | Result |
|---|---|---|
| **Gate 0** | `check_spec_20.py` (`vectors_v2` single/sharded + `e2e_256x512` 15/15 codes) + C99 decoder vs `reader2` | **PASS (0-bit exact)** |
| **Gate 1** | GPU `fitq2_debug_decode` across `vectors_v2/single` (17 tensors) + `e2e_256x512` (7,680 tiles, all 15 codes `fq0p5..fq6`) | **PASS (0-bit exact)** |
| **Gate 2** | GPU `fitq2_linear_a8` vs `reader2/fitq_golden.py` (`256×512`, `rot=128/128`, `a8_block=128`, 15/15 codes) | **PASS** (`max_abs(fp32) = 9.5e-7..1.9e-6`, `cos(bf16) >= 0.9999986`) |
| **Gate 3** | GPU `fitq2_moe_fused` (fast vs general vs FP64 ref): DeepSeek-V4.1 & Hy4.1 uniform + heterogeneous `het3` + 10-code mixed-parity + `TP=2` (`I=2304` vs `2×1152`) + `OCC=3` + uneven `split_dn=2` (`nb_K=9`) + prefill `TR=32` (`A=480`) + CUDA Graph replay | **PASS** |
| **Loader & Overlay** | `tests/test_fitq2_loader_cpu.py` + real published `dsv41_2p60` (`48,920` tensors) & `hy41_4p0` (`65,201` tensors) manifest audits inside `vllm-dsv41-fitq2:0.35.0-sm80-dev` | **PASS (25/25 pytest, 0 unmapped quantized tensors)** |

---

## 2. Final Round 2b SM80 Microbenchmark (`c3_g4_d2`, `REG:80 STACK:0`, 10.05 MiB Workspace)

### DeepSeek-V4.1 (`D=5120, I_loc=1152, top_k=6, E_loc=384, rot=128/128, a8_block=128`)
**Overall DeepSeek-V4.1 geomean speedup vs Round 0:** **`1.570×`** (`0.803×` geomean vs FITQ 1.0 `t3` across all 25 points; up to **`0.90×`** on `mix 2.20 bpw`).

| Config (avg bpw) | `M=1` | `M=6` | `M=12` | `M=24` | `M=64` | vs Round 0 | vs FITQ 1.0 `t3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FITQ 1.0 `t3`** (`_fitq_C_best.so`, 3.00) | `55.0 µs` (`726 GB/s`) | `173.7 µs` (`1378`) | `275.1 µs` (`1499`) | `513.2 µs` (`1594`) | `1020.7 µs` (`1577`) | — | `1.00×` |
| **`fq2`** (2.00) | `63.4 µs` (`422 GB/s`) | `196.4 µs` (`816`) | `313.4 µs` (`881`) | `578.8 µs` (`947`) | `1147.2 µs` (`940`) | `1.27×–1.63×` | `0.87×–0.89×` |
| **`fq2p5`** (2.50) | `65.5 µs` (`509 GB/s`) | `201.8 µs` (`992`) | `322.1 µs` (`1070`) | `598.8 µs` (`1142`) | `1191.8 µs` (`1129`) | `1.26×–1.60×` | `0.84×–0.86×` |
| **`fq3`** (3.00) | `70.7 µs` (`566 GB/s`) | `219.4 µs` (`1094`) | `354.5 µs` (`1166`) | `666.5 µs` (`1230`, 52.0%) | `1335.6 µs` (`1208`) | **`1.41×–1.88×`** | `0.76×–0.79×` |
| **`fq4`** (4.00) | `78.3 µs` (`680 GB/s`) | `254.7 µs` (`1255`) | `408.8 µs` (`1347`, 56.9%) | `811.4 µs` (`1346`, 56.9%) | `1633.8 µs` (`1315`) | `1.28×–1.58×` | `0.62×–0.70×` |
| **`mix` (2.20 bpw)** (`50% fq1p5 / 30% fq2p5 / 20% fq3p5`) | **`61.1 µs`** (`401 GB/s`) | **`205.8 µs`** (`833`) | `343.0 µs` (`921`) | **`580.0 µs`** (`1030`) | `1147.6 µs` (`1043`) | **`1.53×–1.89×`** | **`0.88×–0.90×`** |

### Hy4.1-Flash (`D=1536, I_loc=768, top_k=16, E_loc=512, rot=128/128, a8_block=128`)
**Overall Hy4.1-Flash geomean speedup vs Round 0:** **`1.397×`** (peak **`1,388 GB/s` / `58.6%`** tuned HBM bandwidth).

| Config (avg bpw) | `M=1` | `M=6` | `M=16` | `M=24` | `M=64` | vs Round 0 |
|---|---:|---:|---:|---:|---:|---:|
| **`fq4`** (4.00) | `62.7 µs` (`455 GB/s`) | `154.4 µs` (`1004`) | `304.2 µs` (`1166`) | `387.9 µs` (`1259`, 53.2%) | `626.6 µs` (`1249`) | `1.22×–1.58×` |
| **`fq4p5`** (4.50) | `63.2 µs` (`507 GB/s`) | `157.2 µs` (`1109`) | `309.7 µs` (`1287`) | **`395.5 µs` (`1388`, 58.6%)** | `639.3 µs` (`1376`, 58.1%) | `1.22×–1.57×` |
| **`mix` (4.50 bpw)** (`fq4/fq4p5/fq5`) | `66.9 µs` (`479 GB/s`) | `182.2 µs` (`961`) | `346.6 µs` (`1144`) | `433.0 µs` (`1269`, 53.6%) | `687.5 µs` (`1280`, 54.1%) | `1.16×–1.44×` |

---

## 3. Key SM80 Optimization Takeaways

1. **Single-Copy `KLoopSetup` + 15-Code `constexpr` `run_kloop<CODE>`** cut inner 64-K stage SASS from ~953 instructions (`66 BRA`, `8 BRX`) down to 131–317 instructions (`0` decode branches) while eliminating `OCC=3` stack spills (`REG:80 STACK:0`, 3 CTAs/SM).
2. **SM80 Pipe Balance (`IMAD(-15)` vs `LOP3+IADD3`):** Empirical A/B testing (Round 1 vs Round 2 vs Round 2b) proved keeping `IMAD(-15)` (`A - 15u * hiA`) beats `LOP3+IADD3` by `+3.5%–6.5%` on `fq2`/`fq2p5`/`fq3` because `IMAD` offloads nibble folding onto the MUL pipe rather than saturating the shared INT-ALU pipe.
3. **Zero-`I2F` Magic Bias (`0x4B400000`) + Fused `ROTL` Vernier Scaling:** Eliminated all `8× I2F.F32.S32` per block-128 across all 15 codes (exact for `|v| < 2^22`, max `3.72M`) and fused `<< 2` / `<< 3` fine-bit scaling into `__funnelshift_l` + mask, stacking cleanly on top of `IMAD(-15)`.
4. **Shipping Defaults (`c3_g4_d2`):** `kKnobDecodeCtas=3`, `kKnobSplitMaxGu=4`, `kKnobSplitMaxDn=2` (with uneven `(4,5)` split-K on DeepSeek-V4.1 `I=1152` `nb_K=9`) beat all other knob combos including `S=6/S=3` across both DeepSeek-V4.1 and Hy4.1-Flash.
