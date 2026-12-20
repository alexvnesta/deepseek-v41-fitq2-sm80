# Overnight profile: where the decode step goes, vision baseline, open checks (2026-12-20 UTC)

DeepSeek-V4.1-Flash-1214 production stack on `ubuntuserver.local` (dual A100 80GB, TP=2), image
`vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3`. Branch `sweep-20261219` (not pushed). Raw files:
`results/sweep-20261219/overnight-p0-*`. Work ran from 04:35 to 05:20 UTC.

## Outcome

**Production is back on `-sw3` with `serve/sweep-envs/opt-sw3-all.env`, restored 05:07 UTC.**
Checked after the restore (`overnight-p0-restore-checks.txt`): engine 200, router 200, GPU KV
1,563,032 tokens, overrides file identical to `opt-sw3-all.env`, no diagnostic flag in the
container, `POST /start_profile` answers 404, volatile ECC 0 on both GPUs, no OOM / Traceback /
CUDA error line, unit `active` with `Restart=no` under `flock`. Solo decode on the restored
engine: **17.38 ms per draft step sampled, 17.09 ms greedy** (`overnight-p0-restore-bench-2.json`,
foreign token share 0.002).

Two restarts were used: one diagnostic boot (04:49 to 04:53, 212 s) and the restore (05:03 to
05:07, 217 s). The diagnostic boot was `opt-sw3-all.env` plus
`VLLM_DSV41_ENGRAM_FASTIO_VERIFY=50` and the torch profiler
(`serve/sweep-envs/overnight-p0-diag.env`). It booted with the same 1,563,032 KV tokens, so
arming the profiler costs no KV.

| Question | Answer |
| --- | --- |
| Where do the 17.2 ms of a solo decode step go? | 68.5% target-graph kernels, 20.5% GPU idle between steps, 7.4% drafter graph, 3.4% LM head and sampling. Table below. |
| Largest single items, solo | FITQ cold MoE 4.3 ms, GPU idle 3.5 ms, dense Marlin linears 2.4 ms |
| Is the PCIe all-reduce the decode bottleneck? | No. 87 launches cost 1.0 ms of 17.2 ms (6%). |
| FITQ wave boundary (audit rank 12) | Present. Gate-up kernel time is a staircase of about 33 us per level; a solo step mostly sits on level 3. |
| Vision, quiet engine, 1 / 4 / 8 images | time to first token 0.58 / 1.02 / 2.01 s; 653 tokens per 1024x1024 image |
| Vision accuracy | 24 of 24 fields on 8 task runs through the router |
| Image prefix caching | works: follow-up turns 97% cached, multimodal cache 1 of 1 and 4 of 4 hits |
| Vision + 250K text session | no error; least free GPU memory 1,249 MiB |
| Engram fast staging, live verify | `mismatches=0` on both ranks, 50 steps, 159,578 rows (see the caveat) |
| 300K tokenization | 0.5 s of a 55 to 97 s cold first token: not worth porting parallel tokenization |
| Patch #11, `repeat_last_n=128` | penalty 1.03: greedy loops 0 of 9 (4 of 9 without), 300K task 2 of 3 fully correct (1 of 3 without); 1.05 broke the long review in 3 of 3 |
| 300K accuracy parity with `-sw2` | not closed: `-sw3` without a penalty is 7 of 12 with two reasoning loops, `-sw2` was 8 of 8 |

## 1. Solo decode step, split by GPU kernel

Method. vLLM 0.35.0 takes the profiler from `--profiler-config.*` (the `VLLM_TORCH_PROFILER_DIR`
variable is gone); with it set, `POST /start_profile` and `/stop_profile` exist and nothing is
recorded until they are called. `tools/decode_profile.py` starts the streams, measures the
unprofiled step from the spec-decode counters, then profiles a fixed number of worker steps.
`tools/profile_breakdown.py` reads the Kineto trace: every GPU event is charged the wall time
it runs (shared equally when CUDA-graph streams overlap), so rows add up to the step, and each
event is assigned to the graph replay that launched it. Steps are selected by vLLM's own
per-step annotation, which is how foreign requests were kept out: the first capture had another
client's prefill and a second decoder in it, so both captures were repeated on the same boot.

Solo capture: 118 consecutive steps of 6 rows (1 anchor + 5 drafts), rank 0. Rank 1 agrees
within 0.1 ms on every row. The profiler slows the step: 20.08 ms profiled against 17.6 to
18.0 ms unprofiled for the same stream on this boot (a coding prompt, 5.1 to 5.3 tokens per
step). "Scaled" multiplies every row by 17.2 / 20.08; it assumes the overhead spreads evenly,
which the trace cannot prove.

| Part of the step | GPU launches | Profiled ms | Scaled to 17.2 ms | Share |
| --- | ---: | ---: | ---: | ---: |
| **Target graph (one replay, 6 rows)** | 1,221 | **13.77** | **11.79** | 68.5% |
| FITQ cold MoE, 39 layers | 195 | 4.99 | 4.28 | 24.9% |
| Dense linears, Marlin MXFP8 | 210 | 2.83 | 2.43 | 14.1% |
| BF16 GEMM (cuBLAS and CUTLASS: `wo_a`-class, router) | 152 | 1.29 | 1.11 | 6.4% |
| All-reduce over PCIe (Ampere two-shot, Lamport) and all-gather | 87 | 1.20 | 1.03 | 6.0% |
| Hot MoE, Marlin MXFP4, 12 layers | 71 | 1.08 | 0.93 | 5.4% |
| Attention: sparse MLA, fused q-norm + RoPE + KV quant insert | 120 | 0.87 | 0.75 | 4.3% |
| mHC | 83 | 0.60 | 0.52 | 3.0% |
| Sparse indexer, top-k, compressor | 116 | 0.45 | 0.39 | 2.3% |
| PyTorch elementwise, index, reduce | 93 | 0.24 | 0.21 | 1.2% |
| Other small kernels | 50 | 0.11 | 0.09 | 0.5% |
| Activation and RMSNorm kernels | 42 | 0.08 | 0.07 | 0.4% |
| Engram, GPU part | 2 | 0.01 | 0.01 | 0.0% |
| **DSpark drafter graph (3 layers, 5 rows, Markov loop)** | 138 | **1.49** | **1.27** | 7.4% |
| its LM head and Markov-loop GEMMs | 15 | 0.58 | 0.50 | 2.9% |
| its dense, hot MoE, all-reduce, attention, mHC, rest | 123 | 0.90 | 0.77 | 4.5% |
| **Eager, between the graphs** | 66 | **0.69** | **0.59** | 3.4% |
| LM head GEMM of the target (one launch, 336 us) | 1 | 0.34 | 0.29 | 1.7% |
| Rejection sampler, top-p, temperature, resample | 26 | 0.17 | 0.14 | 0.8% |
| Logit all-gather and all-reduce, copies, rest | 39 | 0.18 | 0.16 | 0.9% |
| Attention-metadata graph | 44 | 0.03 | 0.03 | 0.1% |
| **GPU idle: CPU work, launch, waits** | | **4.11** | **3.52** | 20.5% |
| **Step** | 1,470 | **20.08** | **17.20** | 100% |

Notes on the rows:

- FITQ, per layer: gate-up GEMM 74 us, down GEMM 39 us, prep 5.5 us, activation quant 5.0 us,
  combine 4.4 us. Activation quantization and the expert grouping are inside this row.
- RoPE and the query norm are fused into the attention insert kernel (5.6 us per layer); the
  router's top-k (`_dsv4_topk_kernel`, 40 launches, 0.10 ms) is counted with the indexer row.
- No NCCL kernel runs in a decode step. NCCL and vLLM's `cross_device_reduce` appear only in
  eager prefill steps and in the vision tower (sections 4 and 5).
- The dense row is 210 launches of 12 to 22 us each: small kernels, not heavy ones.

### Where the time sits inside the step

Median offsets from the first kernel of the target replay (profiled clock):

| Segment | ms | GPU idle inside |
| --- | ---: | ---: |
| Target graph replay, first to last kernel | 13.75 | 0.03 |
| Target end to drafter start (LM head, verify, sampling) | 0.68 | 0.09 |
| Drafter graph replay | 1.52 | 0.03 |
| Drafter end to the next step's metadata replay | 0.08 | 0.04 |
| Metadata replay to the next target replay | 3.47 | 3.39 |

The GPU is busy end to end inside the graphs. The idle time is one block of about 3.4 ms per
step (2.9 ms scaled) after the next step's metadata graph has already run and before its
target graph is launched. That window holds the output copy, the engine core and scheduler,
the IPC between engine core and workers, `prepare_inputs` with the Engram stager, and the
graph launch call itself (0.77 ms of CPU per `cudaGraphLaunch` under the profiler). This trace
does not split those; a CPU-side profile (py-spy on the worker and the engine core) would.

## 2. Four concurrent streams

59 consecutive steps of 24 rows, rank 0 (rank 1 within 0.25 ms per row). Unprofiled: 7.71 ms
per draft, 30.8 ms per engine step, 594 tok/s for the four streams together. Profiled 32.69 ms.

| Part of the step | Profiled ms | Scaled to 30.8 ms | Share | Solo profiled, for comparison |
| --- | ---: | ---: | ---: | ---: |
| **Target graph (24 rows)** | **24.22** | **22.85** | 74.1% | 13.77 |
| FITQ cold MoE | 11.64 | 10.98 | 35.6% | 4.99 |
| Dense linears, Marlin MXFP8 | 3.38 | 3.19 | 10.3% | 2.83 |
| All-reduce over PCIe and all-gather | 2.63 | 2.48 | 8.0% | 1.20 |
| Hot MoE, Marlin MXFP4 | 2.01 | 1.89 | 6.1% | 1.08 |
| Attention | 1.62 | 1.52 | 4.9% | 0.87 |
| BF16 GEMM | 1.30 | 1.23 | 4.0% | 1.29 |
| mHC | 0.74 | 0.70 | 2.3% | 0.60 |
| Indexer, top-k, compressor | 0.45 | 0.42 | 1.4% | 0.45 |
| Elementwise, activation, other | 0.45 | 0.43 | 1.4% | 0.44 |
| **Drafter graph** | **2.03** | **1.92** | 6.2% | 1.49 |
| **Eager (LM head 0.35, logit all-gather 0.25, sampling 0.17, rest)** | **0.98** | **0.92** | 3.0% | 0.69 |
| Metadata graph | 0.03 | 0.03 | 0.1% | 0.03 |
| **GPU idle** | **5.44** | **5.13** | 16.6% | 4.11 |
| **Step** | **32.69** | **30.84** | 100% | 20.08 |

Going from 6 to 24 rows adds 12.6 ms (0.70 ms per row). FITQ is 6.65 ms of that (0.37 ms per
row; its gate-up GEMM goes from 74 to 186 us per layer), then all-reduce 1.43, idle 1.32, hot
MoE 0.93, attention 0.75, dense 0.55, drafter 0.54. Dense linears, BF16 GEMM, mHC and the
indexer barely move: at this size they are fixed cost.

## 3. Top five decode bottlenecks, solo, in ms per step (scaled to 17.2)

1. **FITQ cold MoE, 4.28 ms.** Gate-up GEMM 2.47 ms and down GEMM 1.31 ms; the three helper
   kernels 0.50 ms together. See the wave staircase below: most solo gate-up launches take
   three waves.
2. **GPU idle between steps, 3.52 ms.** One contiguous CPU-side gap per step. It is the
   largest item that is not kernel work, and it grows to 5.1 ms at four streams.
3. **Dense Marlin MXFP8 linears, 2.43 ms.** 210 launches at 12 to 22 us. At 6 rows each
   launch is far below what a 124-CTA grid can do, so the row is launch count times a floor.
   (Inference: fewer, fused launches would help more than a faster kernel.)
4. **DSpark drafter and verification, 1.86 ms** (drafter graph 1.27 + eager 0.59). The
   full-vocabulary LM head runs twice per step, once eager for the target (336 us) and once in
   the drafter graph (322 us), plus five Markov-loop GEMMs of 35 us: 0.71 ms scaled for those
   seven launches.
5. **BF16 GEMM in the target graph, 1.11 ms, and the PCIe all-reduce, 1.03 ms.** Forty
   `64x64_sliced1x2` GEMMs at 24.7 us are 0.85 ms of the first. The all-reduce is 77 two-shot
   launches at a 12 us median (one 1.8 ms outlier in 9,240), so cross-GPU handshakes are not
   where a solo step is lost.

For a 15 to 30% faster solo step, 2.6 to 5.2 ms must go. The rows above say where that much
exists: FITQ gate-up waves, the inter-step CPU gap, the 210 dense launches, and the duplicated
LM head. Hot MoE (0.93), attention (0.75), mHC (0.52) and the indexer (0.39) are each under 1 ms.

### FITQ decode wave boundary (`ENGINE_OPT_AUDIT.md` rank 12)

From the solo trace, 120 replays x 39 layers (`overnight-p0-fitq-wave-c1.json`). The gate-up
kernel always launches a 248 x 256 grid, and its duration falls on discrete levels:

| Gate-up duration | about 15 to 25 us | 40 to 45 us | 70 to 80 us | 105 to 110 us | 135 to 145 us |
| --- | ---: | ---: | ---: | ---: | ---: |
| Launches (of 4,680) | 48 | 492 | 3,856 | 256 | 6 |

The levels are about 33 us apart (down GEMM: about 10 us apart, six levels), and 38 of 39
layers move between levels from step to step, so the level follows the step's expert set, not
the layer. That is the wave structure the audit asked about, seen in production without a
competing benchmark. 82% of solo gate-up launches take three waves. If split-K kept them to
two, gate-up would drop from about 2.9 to about 1.9 ms profiled, roughly 0.9 ms of the 17.2
(inference from the level spacing; the 28-against-29 expert test in `tests/bench_stages.py`
was not run because the engine was up).

## 4. Mixed steps: a prefill chunk riding with decode rows (cap 512, interval 4)

The first capture recorded another client's cold prefill next to the solo decoder, which gives
the skip-tail cost without an extra restart. These steps run eagerly (no graph).

| Step | Steps | Wall | Largest rows |
| --- | ---: | ---: | --- |
| 1,018 prefill tokens (two requests at the cap) + 6 decode rows | 5 | 192 ms | FITQ 48.8, NCCL all-reduce 28.5, dense 23.9, attention 21.6, GPU idle 19.0, `cross_device_reduce` 14.4 |
| 512 prefill tokens + 12 decode rows | 4 | 210 ms | `cross_device_reduce` 64.9 (82 launches, 0.79 ms each), FITQ 38.7, GPU idle 35.0 |

Two things follow from the trace. A 512-token chunk costs as much wall time as a 1,018-token
one (with 6 decode rows in both: 189 ms for the one 512-token step, 183 to 195 ms for the four
1,018-token steps), so a decoder stalls about 190 ms per chunk either way and the cap halves
prefill throughput under load for no shorter stall. And the all-reduce in eager steps is 43
to 67 ms per step (22 to 32%): a call takes 0.4 to 0.8 ms through NCCL or
`cross_device_reduce`, against 12 to 27 us for the two-shot kernel inside the decode graph. `--long-prefill-token-threshold
768` or 1,024 with interval 4 is therefore worth one restart window in Wave 2; it was not run here.

## 5. Vision pipeline (`tools/vision_bench.py`, `dsv41_vision_offload.py`, CPU-resident tower)

Images are 1024x1024 PNGs drawn by the tool (table, bar chart, colored shapes, cost cards;
13 to 23 KB each), salted so every run is cold. One image is 653 prompt tokens.

### Latency

| Images | Prompt tokens | Quiet engine, production (05:09): first token / total | With another client decoding (diagnostic boot): first token / total | Decode, quiet |
| ---: | ---: | --- | --- | ---: |
| 1 | 684 | **0.58 s** / 0.97 s | 0.76 s / 2.32 s | 200 tok/s |
| 4 | 2,643 | **1.02 s** / 2.08 s | 2.32 s / 3.84 s | 207 tok/s |
| 8 | 5,255 | **2.01 s** / 3.06 s | 4.59 s / 5.89 s | 209 tok/s |

Quiet-engine split, from the engine's own counters (`overnight-p0-vision-prod.json`):

| Images | Render in the API server (decode, resize, patch, template) | Queue | Prefill phase (tower + language model) | First token |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.22 s (first image request after the boot) | 0.002 s | 0.35 s | 0.58 s |
| 4 | 0.11 s | 0.004 s | 0.90 s | 1.02 s |
| 8 | 0.21 s | 0.005 s | 1.77 s | 2.01 s |

CPU preprocessing is about 27 ms per image once warm (4 and 8 images) and the prefill phase
about 0.22 s per image. With
another client decoding, the cap of 512 and the interval of 4 admit one 512-token chunk every
fourth step; that fits the same requests taking 2.3 times longer on the diagnostic boot
(inference: the bench did not record the other client's load on that run, the engine counters show it).

Inside the prefill phase, from the profiled 4-image request (`overnight-p0-vision-trace-split-rank*.json`;
profiled clock, another client active, both ranks agree):

| Per image, per rank | Value |
| --- | ---: |
| Tower runs | once per image, inside the step that first prefills that image's tokens |
| Stage uploads host to GPU | 276 copies, 468 MiB, 18.8 ms of GPU copy time, 48 ms in the CPU `copy_` calls |
| Encoder window | 100 ms, GPU busy 91 ms |
| of which NCCL all-reduce | 49.5 ms (65 launches, 0.76 ms each) |
| of which uploads | 19.5 ms |
| of which attention (`flash_fwd_kernel`, 32 launches) | 12.3 ms |
| of which GEMMs and the rest | about 10 ms |
| Language-model part of that step (about 1,018 tokens, eager) | 169 ms |

Half of the tower's time is 65 NCCL ring all-reduces, and the whole tower (468 MiB per rank)
is uploaded again for every image. Both are direct Wave 2 targets: batch a request's images
through one tower pass, and take the tower's row-parallel all-reduce off NCCL.

GPU memory did not move during any vision request at 250 ms sampling: 79,833 / 79,821 MiB
used, 2,087 / 2,099 MiB free, before and during 1, 4 and 8 images.

### Prefix caching with images

A second question on the same conversation, engine counters per request:

| Conversation | Prompt tokens | Cached | Multimodal cache | First token |
| --- | ---: | ---: | --- | ---: |
| 1 image | 791 | 768 (97.1%) | 1 hit of 1 query | 0.35 s |
| 4 images | 2,883 | 2,816 (97.7%) | 4 hits of 4 queries | 0.17 s |

The uncached remainder is the new turn rounded to a 128-token block. The same check on
production before the restart gave 82.3% (640 of 778) and 97.7%.

### Accuracy

Four tasks through the router (`:8012`), each answered as JSON and compared field by field
with the values drawn into the image; no model grades anything.

| Task | Fields | `reasoning_effort` none, T=0 | high, T=0.7 |
| --- | ---: | --- | --- |
| Table: batch code, one cell, row with the largest value | 3 | 3 of 3 | 3 of 3 |
| Bar chart: tallest label and value, shortest label | 3 | 3 of 3 | 3 of 3 |
| Count red squares, blue circles, green triangles, yellow squares | 4 | 4 of 4 | 4 of 4 |
| Two images: site with the larger total, and the difference | 2 | 2 of 2 | 2 of 2 |

24 of 24 fields, 8 of 8 task runs, on the diagnostic boot; first token 0.30 s for one image
without reasoning. The run on production before the restart scored 22 of 24 because the
grader rejected `SITE BRAVO` for `BRAVO`; the grader now strips the word the card itself
prints. The differences were right in both runs.

### Vision during a 250K text session

`overnight-p0-vision-conc.json`, diagnostic boot. A 250,081-token text session was warmed,
a 6,000-token reply started on it (249,984 tokens cached), and a cold 4-image request was
sent 6 s into that reply.

| | Value |
| --- | --- |
| Errors, OOM or Traceback lines in the engine log | 0 |
| GPU memory peak, whole test | 80,671 / 80,663 MiB |
| Least free GPU memory | **1,249 / 1,257 MiB** (the peak is the 250K prefill, not the images) |
| GPU memory while the image request ran | 80,109 / 79,899 MiB, flat |
| Image request: first token / total | 2.43 s / 4.11 s |
| Text stream gap between chunks, before / during / after the image request | p50 22.8 / 28.8 / 19.0 ms; p95 134.5 / 195.0 / 23.5 ms; max 168 / 275 / 30 ms |
| Text stream decode | 192.5 tok/s over the reply |

The "before" gaps already include another client's traffic. The cold 250K prefill took 112.6 s
(2,222 tok/s): it ran four minutes after a restart on a log-like prompt whose Engram rows
were not in the page cache.

## 6. Engram fast staging, live verification

Diagnostic boot, `VLLM_DSV41_ENGRAM_FASTIO_VERIFY=50`, from `docker logs deepseek-hosted`
(`overnight-p0-engram-verify.log`):

```
(Worker_TP0) Engram fast staging (verification finished): steps=49 rows=77573 read-ahead hit/miss=28824/1184 jobs=4 cancelled=0 sync rows=48749 (not cached 2867) host 16.766 ms/step verified steps=50 rows=77573 mismatches=0
(Worker_TP1) Engram fast staging (verification finished): steps=49 rows=82005 read-ahead hit/miss=31542/272 jobs=4 cancelled=0 sync rows=50463 (not cached 3553) host 17.189 ms/step verified steps=50 rows=82005 mismatches=0
```

Both ranks: 50 staging steps, 159,578 rows compared byte for byte with the shipped reader on
the live GPU engine, 0 mismatches, read-ahead hits and misses both exercised, fast path still on.

Caveat. The 50-step budget was used up at 04:53:17, the second the engine first answered a
health check and one second before my real-code prefill started (29,363 tokens, then decode;
it ran on the fast path without error). So the verified rows came from the engine's warmup and
whatever request arrived first, not from the real-code prompt as planned. To cover real code
explicitly, set the variable to a few thousand on the next diagnostic boot; I did not spend a
third restart on it.

## 7. 300K accuracy and Patch #11 (`repeat_last_n`)

`repetition_penalty` and `repeat_last_n` are accepted as top-level request fields by this
engine (`extra_body` in the OpenAI client), so everything here ran without a restart.
`tools/realctx_eval.py` and `tools/longctx_eval.py` gained `--extra-json` for it.

### 300K real-code synthesis, reasoning high, T=0.7, same prompt (299,363 tokens) and seeds

| Arm | Fully correct | Structured fields | Review check | Reasoning loop | What failed |
| --- | ---: | ---: | ---: | ---: | --- |
| No penalty (production, after the restore) | 1 of 3 | 38 of 57 (19, 0, 19) | 1 of 3 | **1 of 3** | seed 2 reasoned to the 20,000-token cap with no answer; seed 3's review was 1,352 words, under the length check |
| `repetition_penalty` 1.03, `repeat_last_n` 128 | **2 of 3** | 56 of 57 (18, 19, 19) | 3 of 3 | 0 | seed 1 missed one field (`importers`) |
| `repetition_penalty` 1.05, `repeat_last_n` 128 | 0 of 3 | 57 of 57 | **0 of 3** | 0 | two reviews ran to the 20,000-token cap (3,832 and 5,702 words); one missed the exact last line |

The no-penalty arm ran last, on the restored engine; its first request already found 299,264
of 299,363 tokens cached, so the 300K prefix survived both restarts in the NVMe KV tier.

The open parity question from the optimization sprint is not closed by this, and it does not
look like noise: without a penalty `-sw3` is now 7 of 12 fully correct with two reasoning loops
(6 of 9 earlier, 1 of 3 tonight), against 8 of 8 on `-sw2`. No A/B on `-sw2` ran tonight, so
the cause is still not attributed to an `-sw3` feature.

Each run has 19 structured fields (JSON part) and a review of about 2,000 words with a fixed
shape; "fully correct" needs both.

### Greedy reasoning at 16K (temperature 0, reasoning high), three prompts x three requests

Prompts: the current multi-hop prompt and the two salts that looped on 2026-12-19
(`stab16-high-2-1797708919`, `prod-262k-1797708183`). A loop is a reply that ran to the
output cap.

| Arm | Looped to the cap | Correct |
| --- | ---: | ---: |
| No penalty | **4 of 9** | 5 of 9 |
| `repetition_penalty` 1.03, `repeat_last_n` 128 | **0 of 9** | 9 of 9 |
| `repetition_penalty` 1.05, `repeat_last_n` 128 | 1 of 9 | 8 of 9 |

Greedy loops still happen on `-sw3` at the earlier rate, and 1.03 over the last 128 tokens
removed all of them in this sample. A forced-repetition probe ("output the word echo 250
times") shows the limits: 1.03 and 1.05 leave it unchanged, 1.3 changes the output
(`overnight-p0-p11-fire.json`). So the penalty is live, and at 1.03 it tips a marginal loop
without overriding an instruction.

Reading. 1.03 with `repeat_last_n=128` is a candidate default for reasoning requests: no
loop in 12 requests where the no-penalty arms looped in 5 of 12, and the 300K reviews kept
their shape. It is not regression-free on this sample: one seed got 18 of 19 structured
fields. 1.05 is too strong for long structured output: all three 300K reviews failed their
format, two by running to the 20,000-token cap. Three 300K seeds per arm is a small sample; an
8-seed 300K A/B (no penalty against 1.03, and `-sw2` against `-sw3`) is the check before
making 1.03 a default or calling `-sw3` accuracy-verified.

## 8. Tokenization of a 300K prompt

`tools/tokenize_timing.py`, the same 299,363-token real-code prompt, through `/tokenize`
(wall time includes the 1.2 MB upload and the 1.4 MB list of ids coming back):

| Prompt | As chat messages (template + tokenizer) | As plain text |
| --- | --- | --- |
| 149,262 tokens | 0.26 to 0.27 s loaded; 0.75 to 0.79 s on the diagnostic boot | 0.31 to 0.40 s |
| 299,363 tokens | 0.46 to 0.56 s (one run 1.04 s) | 0.70 to 0.78 s |

About 600K tokens per second on one core. A cold 300K request takes 55 s to its first token
with Engram rows in the page cache and 87 to 97 s on first touch (87.4 s tonight, under load),
so tokenization is under 1% of it. Porting upstream PR #72729 (parallel span tokenization)
would save about 0.4 s per 300K cold request: not worth Wave 2 time.

## 9. Files

- `tools/vision_bench.py`: the vision baseline (latency, cache, accuracy, concurrent).
- `tools/decode_profile.py`, `tools/profile_breakdown.py`, `tools/vision_trace_split.py`:
  capture and parsing of the profiler traces.
- `tools/tokenize_timing.py`; `--extra-json` in `tools/realctx_eval.py` and `tools/longctx_eval.py`.
- `serve/sweep-envs/overnight-p0-diag.env`: the diagnostic boot. Not a production configuration.
- `results/sweep-20261219/overnight-p0-*`: summaries, per-kernel detail
  (`overnight-p0-breakdown-*.json`), torch's own tables (`overnight-p0-torch-table-*.txt`),
  queue scripts and logs.
- Chrome traces (10 files, 74 MB) are not in git: server
  `work/sweep-20261219/work/overnight-p0-prof/` and `/tmp/overnight-p0-prof/`.

## 10. What is not established

- The split of the 3.5 ms inter-step GPU idle time (needs a CPU-side profile).
- How the profiler's 2.1 to 2.9 ms of overhead divides between kernel rows and the idle row.
- Engram verification on a real-code prompt (section 6).
- 300K accuracy parity of `-sw3` with `-sw2`, and Patch #11 at more than three 300K seeds per arm (section 7).
- The vision per-image split on a quiet engine: the trace was taken with another client active.
- A clean four-stream figure on the restored production boot; 594 tok/s is from the diagnostic boot.
