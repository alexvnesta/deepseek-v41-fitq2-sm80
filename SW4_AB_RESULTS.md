# `-sw4` decode and vision kernels: build, parity, A/B windows (2026-12-20 UTC)

Wave 2B of the overnight campaign. DeepSeek-V4.1-Flash-1214 production stack on
`ubuntuserver.local` (dual A100 80GB PCIe, SM80, TP=2). Branch `sweep-20261219` (not pushed).
Raw files: `results/sweep-20261219/sw4-*` (and `q1-sw4-*` for the first, failed verification
boot). The `-sw3` baseline was measured from 06:50 UTC; the engine was restarted 11 times between
07:08 and 08:37 UTC, about 48 minutes of engine downtime in total.

## Outcome

**Production runs image `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (id `98c1a36182b5`) with E1 + V1 +
V2 switched on; the live overrides file is identical to `serve/sweep-envs/opt-sw4.env`.**
Checked at 08:43 UTC: unit active, `Restart=no`, `flock` `ExecStart` intact, autorecover timer
active, engine 200, router 200, GPU KV 1,563,032 tokens, 0 OOM / Traceback / CUDA error / ERROR
lines in the container log, volatile ECC counters 0 / 0 on both GPUs. Images `-sw3`
(`d34827e526ca`) and `-sw2` (`50eb21eefc0f`) are untouched.

Before (`-sw3` + `opt-sw3-all.env`, measured the same night with the same tools) and after
(production as it runs now):

| Metric | `-sw3` | `-sw4` production | Change |
| --- | ---: | ---: | ---: |
| Solo decode, T=0.7: ms per step | 17.32 | 16.49 | -4.8% |
| Solo decode, T=0.7: tok/s (pooled) | 183.8 | 194.4 | +5.8% |
| Solo decode, greedy: ms per step | 16.98 | 16.22 | -4.5% |
| Solo decode, greedy: tok/s (pooled) | 191.5 | 205.0 | +7.0% |
| c=4 greedy, aggregate tok/s (median of 4 x 800 tokens) | 464.75 | 503.0 | +8.2% |
| c=4 greedy, ms per draft row | 28.59 | 26.59 | -7.0% |
| Prefill 30K, cold / hot / hot again (tok/s) | 5,672 / 5,848 / 5,856 | 5,692 / 5,944 / 5,703 | +0.4% / +1.6% / -2.6% |
| Prefill 150K, cold / hot / hot again (tok/s) | 5,632 / 5,572 / 5,676 | 5,627 / 5,667 / 5,675 | -0.1% / +1.7% / 0.0% |
| Vision first token, 1 image (warm, mean of passes 2 and 3) | 0.269 s | 0.243 s | -9.7% |
| Vision first token, 4 images | 1.002 s | 0.883 s | -11.9% |
| Vision first token, 8 images | 1.949 s | 1.692 s | -13.2% |
| Vision accuracy (4 tasks, 12 fields per pass) | 11 of 12 fields (1 pass) | 71 of 72 fields (6 passes) | same within run noise |
| GPU KV cache | 1,563,032 tokens | 1,563,032 tokens | 0 |
| `sweep_stress.py` (175K cold prefill + 7 streams + image) | not rerun tonight | all ok, needle found, 0 log errors, 1,231 / 2,069 MiB free at the lowest | |

Tokens per step differ between runs (3.19 to 3.38 at T=0.7, 3.26 to 3.45 greedy) because the
stack is not deterministic run to run (Marlin atomic add), so **ms per step is the number to
compare**; tok/s moves with acceptance as well. Every decode figure has
`foreign_token_share` at or below 0.003.

| Toggle | Verdict | Measured on the live engine | Why |
| --- | --- | --- | --- |
| **E1** decode-path Engram staging | **kept** | -0.83 ms per step solo (T=0.7), -0.76 ms greedy, c=4 +8.2% | Bit-identical (0 mismatches over 500 verified steps per rank, twice); no cost elsewhere |
| **V1** vision prefetch | **kept** | First token -14 / -51 / -85 ms at 1 / 4 / 8 images | Bit-identical (0 mismatches); GPU KV unchanged |
| **V2** preprocessing pool | **kept** | First token about -8 / -63 to -90 / -134 to -144 ms at 1 / 4 / 8 images | No window isolates it alone; see section 2 |
| **S3** shared global top-k | rejected | -0.11 to -0.27 ms per step solo, c=4 +0.1% to +1.9% | Costs 22,526 GPU KV tokens (1.44%); bit-identical and ready behind its switch |
| **S4** one-shot all-reduce | rejected | -0.03 ms solo, -0.16 ms greedy, c=4 +0.3% | No clear live gain; bit-identical, 13 to 16% per call at 6 rows in the microbenchmark only |
| **S1** grouped FP8 `wo_a` (phase B) | rejected | GPU KV +689,254 tokens (2,229,760), but +1.01 ms per step solo, c=4 -4.7% | The BF16 `bmm` it replaces is twice as fast as the FP8 kernel on an A100 |
| **S2** FP8 GEMV hybrid (`fused_wqa_wkv`, `down_proj`) | rejected | -0.41 ms per step solo on top of S1 | Needs 618 MiB per GPU that only S1 frees, and S1 costs more than S2 gives |

Two decisions are Alex's to revisit, each a one-line change in the overrides file:

1. **S3** buys 0.1 to 0.3 ms per decode step for 22,526 KV tokens (1,540,506 left, above the
   1,500,000 floor). I applied "drop anything that regresses KV" literally. To switch it on: add
   `VLLM_DSV41_SHARE_GLOBAL_TOPK=1` (that set is `sweep-envs/sw4-final.env`, measured in full).
2. **S1** is a pure capacity trade on this hardware: GPU KV 2,229,760 tokens (+42.7% against
   `-sw3`) at `-sw3` decode speed (17.39 against 17.32 ms per step solo) instead of the 16.49 ms
   of production. With S2 on top: 1,661,031 tokens at 16.98 ms. Sets `sweep-envs/sw4-w2.env`
   and `sw4-w3.env`, both measured and stress-checked (W3).

## 1. Every window

All on the same night with `tools/sw4_measure.sh` (same prompts, corpus and repetition counts).
Image `b1b4` is the second `-sw4` build, `98c1` the final one; they differ in
`dsv41_shared_topk.py` (S3 holds one index source's tables at a time) and the default of
`VLLM_DSV41_WO_A_FP8_MAX_ROWS` (256 to 16). "old S3" is the `b1b4` version.

| Label | Switches on | Image | Solo ms/step (tok/s) | Greedy ms/step (tok/s) | c=4 tok/s (ms/row) | Hot prefill 30K / 150K | Vision 1 / 4 / 8 (s) | GPU KV tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sw4-base` | none (`-sw3`) | `d348` | 17.32 (183.8) | 16.98 (191.5) | 464.75 (28.59) | 5,848 / 5,572 | 0.269 / 1.002 / 1.949 | 1,563,032 |
| `sw4-w1` | E1, old S3, S4, V1, V2 | `b1b4` | 16.37 (205.7) | 15.93 (211.5) | 501.85 (26.84) | 5,970 / 5,715 | 0.241 / 0.856 / 1.682 | 1,538,611 |
| `sw4-w1b` | E1, old S3, V2 | `b1b4` | 16.40 (195.5) | 16.09 (208.6) | 500.5 (26.98) | 5,865 / 5,706 | 0.255 / 0.907 / 1.767 | 1,538,611 |
| `sw4-w1c` | S3, V1 | `98c1` | 17.05 (193.0) | 16.64 (205.1) | 473.75 (28.31) | not run | 0.251 / 0.946 / 1.826 | 1,540,506 |
| `sw4-w2` | E1, S3, V1, V2, **S1** | `98c1` | 17.39 (186.5) | 17.14 (195.9) | 479.85 (28.16) | 5,818 / 5,644 | not run | 2,229,760 |
| `sw4-w3` | E1, S3, V1, V2, S1, **S2** | `98c1` | 16.98 (196.2) | 16.72 (205.6) | 485.95 (27.92) | 5,848 / 5,667 | not run | 1,661,031 |
| `sw4-final` | E1, S3, V1, V2 | `98c1` | 16.38 (200.7) | 16.07 (206.4) | 503.7 (26.82) | 5,989 / 5,708 | 0.252 / 0.965 / 1.786 | 1,540,506 |
| `sw4-w1d` (**production**) | E1, V1, V2 | `98c1` | 16.49 (194.4) | 16.22 (205.0) | 503.0 (26.59) | 5,944 / 5,667 | 0.243 / 0.883 / 1.692 | 1,563,032 |

Cold prefill 30K / 150K (tok/s): base 5,672 / 5,632; W1 5,774 / 5,722; W1b 5,775 / 5,584; W2
5,733 / 5,625; W3 5,673 / 5,527; final 5,843 / 5,540; production 5,692 / 5,627. Vision figures
are the mean of passes 2 and 3 of three (the first image request after a boot pays 0.2 to
0.5 s once). `sw4-final`'s vision passes were noisy (4 images: 0.879, 1.070, 0.860 s; 8 images:
1.916, 1.881, 1.691 s) with no other request in flight; its third pass matches W1.
Vision accuracy: base 11/12, W1 12/12, final 11/12, production 11/12 then 12/12 five times;
the miss is a different field each time (`blue_circles`, `red_squares`, `batch`).
Stress (`sweep_stress.py`): W3, final and production all ok, needle found, 0 log errors.

The two verification boots (`sw4-w1-verify`, `sw4-final-verify`) carry no timing.

## 2. Attribution per toggle

| Toggle | Pair of windows | Solo ms/step | Greedy ms/step | c=4 tok/s | Other |
| --- | --- | ---: | ---: | ---: | --- |
| E1 | production against base (V1, V2 do not touch text decode) | -0.83 | -0.76 | +38.3 (+8.2%) | Logged host staging 0.86 to 1.06 ms per step under 64 tokens; `-sw3` spent 1.1 to 1.7 ms solo and about 3 ms at four streams (`OVERNIGHT_TRIAGE.md`) |
| S3 | W1c against base (V1 does not touch text decode) | -0.27 | -0.34 | +9.0 (+1.9%) | GPU KV -22,526 |
| S3 | final against production | -0.11 | -0.15 | +0.7 (+0.1%) | GPU KV -22,526 |
| S4 | W1 against W1b | -0.03 | -0.16 | +1.4 (+0.3%) | Vision differs by V1, see below |
| V1 | W1 against W1b (also differ by S4) | | | | First token 0.241 / 0.856 / 1.682 against 0.255 / 0.907 / 1.767 s: -14 / -51 / -85 ms. GPU KV equal |
| V2 | production against W1c (also differ by E1 and S3) | | | | First token 0.243 / 0.883 / 1.692 against 0.251 / 0.946 / 1.826 s: -8 / -63 / -134 ms |
| V2 | W1 against W1c (also differ by E1, S4) | | | | -10 / -90 / -144 ms |
| S1 | W2 against final | +1.01 | +1.07 | -23.9 (-4.7%) | GPU KV +689,254. Hot prefill 5,818 / 5,644 against `-sw3` 5,848 / 5,572: -0.5% / +1.3% (limit 3%) |
| S2 | W3 against W2 | -0.41 | -0.42 | +6.1 (+1.3%) | GPU KV -568,729 (two packed copies: 8.8 + 5.6 MiB per layer) |

Limits of this table, stated plainly:

- Each window is one boot and one clean run of `sweep_bench.py` plus four c=4 repetitions.
  Differences of about 0.1 ms per step between two boots (S4, and S3's smaller estimate) are
  not resolved by this design.
- V2 has no window of its own. Its figures come from pairs that also differ in E1 (which only
  changes steps under 64 tokens) and S3 or S4. The direction and size agree across both pairs.
- E1's prefill effect is nil by design (it changes steps under 64 tokens; prefill above
  already used the fast reader in `-sw3`).

## 3. Parity and verification

### Tests that ran

| Check | Where | Result |
| --- | --- | --- |
| CPU unit tests, final image `98c1` (`tools/sw4_cpu_tests.sh`, throwaway container, before any GPU restart on that image) | host CPU | **PASS**: 7 patches `--check` ok; E1 51 passed; S3 7; S1 12; S2 4; S4 27 + harness rehearsal; V1 85 + dry run; V2 28; `-sw3` `test_indexer_workspace.py` 27, `test_dsv41_toolcalls.py` 8 passed 13 skipped; import smoke with every switch unset (6 modules) and set (9 modules) |
| E1 bit-exact rows at 6, 24, 1024 tokens against the shipped reader | CPU tests | part of the 51 |
| E1 live `VLLM_DSV41_ENGRAM_FASTIO_VERIFY=500` | verify boots at 07:25 (`b1b4`) and 07:55 (`98c1`) | `verified steps=500 mismatches=0` on both ranks, both boots (633,599 / 512,377 rows and 659,193 / 541,662 rows); 468 to 469 of the steps under 64 tokens, all on the one-call path |
| S3 live `VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY=1` | same two boots | `mismatches=0` on both ranks; 73,020 tables compared per rank on `b1b4`, 75,450 on `98c1` (CUDA graph replays included) |
| V1 live `VLLM_DSV41_VISION_OFFLOAD_PREFETCH_VERIFY=2` | same two boots | `passes=2 stages=72 mismatches=0` on both ranks, both boots |
| V1 GPU test (`test_vision_offload_gpu.py`) | production stopped, 07:09 | **PASS**: outputs bit-identical with and without prefetch; saves 5.98 ms per pass (24%) at 576 patches, 15.47 ms (36%) at 5,472; peak 70.8 to 71.7 MiB beyond the activations, inside the two buffers (45 + 25 MiB, allocated per pass and dropped) |
| S4 two-GPU parity (`test_ampere_one_shot_tp2_gpu.py`) | production stopped, 07:09 | **PASS**: one-shot bit-identical to two-shot at 1, 5, 6, 24, 128 rows, special values, three kernel variants; 5,000 graph replays equal; rank-mismatch guard raises. Per call at 6 rows 6.60 to 5.54 us (-16.0%), 9.22 to 7.99 (-13.4%), 10.44 to 9.09 (-13.0%); at 24 rows -2.0%, +1.2%, +1.5% |
| S1 GPU parity and timing (`test_wo_a_fp8_gpu.py`) | production stopped, 07:55 (`98c1`) | **PASS**, 40 checks; details below |
| S2 microbenchmark (`tools/sm80_gemv_bench.py`) | production stopped, 07:09 | hybrid kernel takes the GEMV up to 24 rows and Marlin above; table below |

Not live-verified on the final image: nothing that is switched on. E1 and V1 were verified on
`98c1` with S3 also on; production runs the same E1 and V1 code with S3 off, which is the
shipped top-k path.

### First verification boot failed its S3 gate (07:09)

S3 never reused a table (`computed/reused=4995/0` by the end of that boot): its cache key held the addresses of
`token_to_req_indices` and `is_valid_token`, and every layer's sliding-window cache group fills
its own two buffers. The queue rolled back to `-sw3` (healthy at 07:19, GPU KV 1,563,032). The
key now leaves those two addresses out; their contents are equal in every group of a step, and
the verification mode compares every reuse with a fresh table (0 mismatches on both later
boots). That is an assumption about the metadata builders, not a structural guarantee.

### S1 against the FP64 reference

The requested bound, at most 1 BF16 ulp against an FP64 reference at every element, is **not
met by the kernel and not met by the shipped `torch.bmm` either**: near-cancelling outputs are
off by tens to hundreds of ulps of their own tiny value in both.

| Rows | Kernel: share within 1 ulp, worst case (ulps), normal / mixed inputs | Shipped `bmm`: same |
| ---: | --- | --- |
| 1 | 1.0000, 0.51 / 1.0000, 0.81 | 1.0000, 0.51 / 1.0000, 0.50 |
| 6 | 0.99992, 2.08 / 0.99988, 94.2 | 0.99992, 1.13 / 0.99992, 70.2 |
| 24 | 0.99992, 6.73 / 0.99994, 33.7 | 0.99995, 14.8 / 0.99997, 6.34 |
| 64 | 0.99994, 7.16 / 0.99996, 28.9 | 0.99997, 5.16 / 0.99995, 20.9 |
| 256 | 0.99994, 107 / 0.99996, 105 | 0.99994, 123 / 0.99996, 40.8 |
| 1024 | 0.99994, 181 / 0.99995, 742 | 0.99994, 199 / 0.99995, 742 |

What does hold, at every T in {1, 6, 12, 24, 48, 64, 65, 256, 1024} on the real shape (G=4,
R=1024, D=4096): no NaN or Inf, guard rows around the output untouched, deterministic, error at
most 0.38 of an FP32-accumulation bound (the same ratio as `bmm`), 99.93 to 99.99% of elements
equal to `bmm` bit for bit. The in-register decode equals `dequant_mxfp8_to_bf16` for all 256
codes at scale codes 10 to 246 (0 of 1,048,576 differ) and on the real `wo_a` of layers 0, 3,
20, 39 (0 differ; their scale codes are 114 to 117). Above the row cap the scratch path is the
shipped `bmm` bit for bit. Load hook: phase B allocates +0.00 MiB after load, phase A +32.0 MiB
per layer; a flipped BF16 bit or an out-of-range scale code keeps the layer on the shipped path.

## 4. Why S1 and S2 are not in production

Microseconds per call, CUDA graph replay of 43 calls over distinct weights
(`sw4-gpu-wo-a.json`):

| Rows | Shipped BF16 `bmm` | FP8 kernel | Dequantize into scratch, then `bmm` |
| ---: | ---: | ---: | ---: |
| 1 | 21.6 | 48.7 | 53.4 |
| 6 | 24.9 | 50.3 | 56.8 |
| 12 | 25.3 | 51.8 | 57.1 |
| 24 | 25.9 | 75.5 | 57.7 |
| 64 | 27.4 | 115.7 | 60.6 |
| 1024 | 218.1 | 876.8 | 251.1 |

The BF16 copy that phase B drops is the fastest path at every size. At 6 rows the kernel costs
25 us more per layer, 1.1 ms over 43 layers; the live window measured +1.01 ms. The row cap is
set to the measured crossover of the two FP8 paths (16 rows). Prefill passes its bound because
it runs on the scratch path (+33 us per layer at 1,024 rows, under 1%).

S2, microseconds per call, FP8 GEMV against Marlin (`sw4-gpu-gemv.json`):

| Suffix (per-rank shape) | Packed MiB per layer | 6 rows | 24 rows | 48 rows |
| --- | ---: | ---: | ---: | ---: |
| `fused_wqa_wkv` [1792, 5120] | 8.78 | 8.69 against 16.02 (0.54) | 11.36 against 18.30 (0.62) | 0.89 |
| `down_proj` [5120, 1152] | 5.65 | 5.26 against 10.97 (0.48) | 7.87 against 13.36 (0.59) | 0.90 |
| `gate_up_proj` [2304, 5120] | 11.29 | 0.73 | 0.81 | 1.16 |
| `wo_b` [5120, 4096] | 20.08 | 0.85 | 1.06 | 1.44 |
| `wq_b` [16384, 1280] | 20.08 | 0.98 | 1.05 | 1.19 |

`fused_wqa_wkv` and `down_proj` genuinely beat Marlin at 6 to 24 rows, and live they gave -0.41
ms per step. They need 618 MiB per GPU. Without S1 that would leave about 0.99M KV tokens, below
the 1,500,000 floor. Paying with S1 costs 25 us per layer per step to free 16 MiB, while S2
returns about 10 us per layer for 14.4 MiB: the pair is a net loss of about 0.5 ms per step
against production (16.98 against 16.49 ms) for 97,999 more KV tokens. `gate_up_proj` is a
smaller win (4 us at 6 rows for 484 MiB); `wq_b` and `wo_b` do not beat Marlin.

S2 becomes worth switching on if VRAM is found elsewhere; the code, tests and switch are in
the image.

## 5. GPU KV: what S3 costs

vLLM sizes the KV cache from the startup profile run: it keeps 0.75 x the growth of torch's
reservation during that run for transient activations. That growth depends on the allocation
pattern, not only on the peak (0.66 GiB allocated at peak in every boot below).

| Boot | S3 | Reservation growth | Kept | GPU KV tokens |
| --- | --- | ---: | ---: | ---: |
| `-sw3` (baseline and rollback boots) | not in image | 0.92 GiB | 0.69 GiB | 1,563,032 |
| First verify boot | every table cached, none reused | 1.02 GiB | 0.76 GiB | 1,487,770 |
| Second verify boot | all tables of a step held, verify recomputes | 0.97 GiB | 0.73 GiB | 1,514,085 |
| W1, W1b | all tables of a step held | 0.96 GiB | 0.72 GiB | 1,538,611 |
| Final-image verify boot | one index source at a time, verify recomputes | 0.94 GiB | 0.70 GiB | 1,544,190 |
| W1c, final | one index source at a time | 0.96 GiB | 0.72 GiB | 1,540,506 |
| W1d (production) | off | 0.92 GiB | 0.69 GiB | 1,563,032 |

With S3 off the `-sw4` image sizes exactly like `-sw3`, so the image, E1, V1 and V2 cost no
KV. Holding fewer tables recovered only 1,895 tokens, so the cost is not the tables' memory but
the changed allocation sequence when 30 of 38 table launches per step no longer allocate.
A cure would have to make KV sizing independent of that (for example a fixed
`--kv-cache-memory`), which changes the memory safety margin and was not in scope.

## 6. What was built

`serve/Dockerfile.sw4`: `FROM vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3`, 14 files pinned by
`serve/SHA256SUMS.sw4`, seven overlay patches applied and checked in the build, each pinned to
the sha256 of the `-sw3` file it edits (or of the file as the previous patch leaves it). Every
switch is off by default.

| Item | Switch | Files | Notes |
| --- | --- | --- | --- |
| E1 | `VLLM_DSV41_ENGRAM_FASTIO_DECODE=1` | `engram_fastio.c` (ABI 2), `dsv41_engram_fastio.py`, `patch_engram_fastio.py` | E1a pooled page-cache probe from 64 rows, E1b both tables in one call, E1c native unique-row plan under 64 tokens. **E1d was not implemented.** CPU microbenchmark at 6 tokens, median: 0.073 ms for the one-call path against 0.416 ms for the `-sw3` path (`sw4-e1-decode-bench.json`) |
| S3 | `VLLM_DSV41_SHARE_GLOBAL_TOPK=1` | `dsv41_shared_topk.py`, `patch_shared_topk.py` | 38 launches per decode step become 8; `..._VERIFY=1` for diagnostic boots |
| S1 | `VLLM_DSV41_WO_A_FP8_GEMM=1` | `dsv41_wo_a_fp8.py`, `patch_wo_a_fp8.py` | Kernel adapted from Morrowmake `sm80_wo_a_grouped.py` (Apache-2.0) with the MIT GNmac-lab attribution, in the file header and `NOTICE`. `..._KEEP_BF16=1` is phase A, `..._MAX_ROWS` the row cap (16) |
| S2 | `VLLM_DSV41_SM80_GEMV_LAYERS=<suffixes>`, `VLLM_DSV41_SM80_GEMV_MAX_ROWS=24` | `dsv41_gemv_hybrid.py`, `patch_sm80_gemv_hybrid.py` | Marlin above the row cap, `mxfp8_gemv` on a packed copy at or below it |
| S4 | `VLLM_DSV41_AMPERE_ONE_SHOT_TP2=1` | `patch_ampere_one_shot_tp2.py` | **With the switch off one thing still differs from `-sw3`:** the startup MIN all-reduce that agrees the protocol carries 3 int32 instead of 1. Kernels, cache keys and PTX are identical with the switch off |
| V1 | `VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1` | `dsv41_vision_offload.py`, `patch_vision_offload.py` | `..._PREFETCH_MAX_MB` (160), `..._PREFETCH_VERIFY=N` |
| V2 | `VLLM_DSV41_MM_PREPROCESS_POOL=1` | `patch_mm_preprocess_pool.py` | Port of upstream PR #74236; serial when `VLLM_MEDIA_LOADING_THREAD_COUNT=1` (default 8, not set here) |

Tools: `tools/sw4_cpu_tests.sh` + `serve/run_sw4_cpu_tests.sh`, `tools/sw4_gpu_tests.sh`
(refuses unless the unit is stopped and the GPUs are free), `tools/sw4_measure.sh`,
`tools/conc_decode_bench.py`, `tools/engram_decode_bench.py`, `tools/sm80_gemv_bench.py`,
`tools/sw4_table.py`. Queue scripts as run: `results/sweep-20261219/sw4-queue-{1,2,3,4}.sh`.

## 7. Production state, backup, rollback

Live overrides file `/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env`,
identical to `serve/sweep-envs/opt-sw4.env` (settings lines):

```
IMAGE=vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4
MAX_BATCHED=1024
MAX_MODEL_LEN=327680
KV_RESERVE_SCALE=0.75
EXTRA_ENV="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT=2 VLLM_DSV41_ENGRAM_FASTIO=1 VLLM_DSV41_ENGRAM_FASTIO_MODE=buffered VLLM_DSV41_ENGRAM_FASTIO_THREADS=32 VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM=1 VLLM_DSV41_ENGRAM_FASTIO_READAHEAD=1 VLLM_DSV41_ENGRAM_FASTIO_DECODE=1 VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1 VLLM_DSV41_MM_PREPROCESS_POOL=1"
EXTRA_VLLM_ARGS='--long-prefill-token-threshold 512 --prefill-schedule-interval 4 --override-generation-config {"temperature":0.7,"top_p":0.95}'
```

The engine booted at 08:32 UTC from `sweep-envs/sw4-w1d.env` (the same settings lines); the
commented production file was installed over it at 08:43 without a restart.

Backup of the `-sw3` overrides (identical to `opt-sw3-all.env`):
`/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env.bak-pre-sw4-20261220T070816Z`.

Rollback to `-sw3`, on the serving host (about 4 minutes of downtime; waits for an idle engine):

```
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
WAIT_IDLE_S=300 SKIP_BENCH=1 bash tools/sweep_window.sh sw4-rollback sweep-envs/opt-sw3-all.env
```

or by hand:

```
systemctl --user stop deepseek-hosted.service
install -m 0644 /home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env.bak-pre-sw4-20261220T070816Z \
  /home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env
systemctl --user reset-failed deepseek-hosted.service
systemctl --user start deepseek-hosted.service
```

Expected after rollback: GPU KV 1,563,032 tokens, image `-sw3`. This exact path ran once
tonight (07:15, healthy after 232 s).

To keep `-sw4` and switch a single toggle off, remove its variable from `EXTRA_ENV` and restart
with `sweep_window.sh` the same way.

Lifetime (aggregate) ECC counters read 6 uncorrected on GPU 0 and 901 on GPU 1. The volatile
counters are 0 since the host booted on 2026-12-07, so none of those are from tonight.

## 8. For Wave 2C

- Parity (8 seeds at 300K) and the 30-minute soak should run on the production set as it is:
  E1 + V1 + V2. A first boot on a new image id pays a cold JIT cache (272 to 303 s to healthy
  against 182 to 262 s after).
- S3 and S4 are bit-identical and verified; they are off for KV (S3) and for lack of a resolved
  gain (S4). An ABAB design with several boots per arm would settle S4's 0.1 ms.
- The FP8 `wo_a` kernel would need to beat 25 us per call at 6 rows to make S1 free; it is at
  50 us. That is the gate for S1, and through its VRAM for S2.
