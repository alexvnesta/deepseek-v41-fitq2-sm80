# Overnight triage: inter-step gap, 300K parity, V3 and `lp768`, checkpoint facts (2026-12-20 UTC)

Wave 2A of the overnight campaign. DeepSeek-V4.1-Flash-1214 production stack on
`ubuntuserver.local` (dual A100 80GB, TP=2), image `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3`. Branch
`sweep-20261219` (not pushed). Raw files: `results/sweep-20261219/overnight-triage-*`. Work ran
from 05:17 to 06:10 UTC. It answers the four questions that gate the `-sw4` build (Wave 2B).

## Outcome

**Production is unchanged and healthy: image `-sw3`, overrides file identical to
`opt-sw3-all.env`.** Neither config-only candidate was a strict win, so neither was installed.
Checked after the last restart (06:01 UTC): engine 200, router 200, GPU KV 1,563,032 tokens, 0
log errors, 0 ECC errors on both GPUs, `Restart=no`, `flock` `ExecStart` intact, autorecover
timer active.

| Question | Answer |
| --- | --- |
| 1. What is the GPU-idle gap? | The Engram host stager. On an unprofiled engine about 1.6 to 2.0 ms solo and 3.5 ms at four streams. 1.9 ms of the 3.52 ms reported earlier is `cudaGraphLaunch` slowed by the profiler. Engine core, IPC, `AsyncOutput` and `prepare_inputs` add 0. Patch target: `eio_read` (serial row probe) and `stage_step` (two tables in series). |
| 2. Is `-sw3` as accurate as `-sw2` at 300K? | Yes, within what 8 seeds can show: `-sw3` 6 of 8, `-sw2` 7 of 8, same prompt and seeds, 0 loops on both, one-sided Fisher p = 0.50. Fast Engram staging verified on real 300K code: 5,000 steps on each rank, 0 mismatches. |
| 3a. `--mm-encoder-tp-mode data` | Not adopted. Costs 26,315 KV tokens, warm first token is the same within 4% (0.26 / 0.98 / 1.89 s against 0.26 / 0.97 to 1.00 / 1.93 to 1.96 s), one accuracy field missed of 24. |
| 3b. Long-prefill cap 768 | Not adopted. Cold 150K prefill under load about 22% faster (15 to 29% by run pairing), but a new 2K to 8K prompt arriving during it waits twice as long (2.1 / 4.0 / 8.1 s against 1.1 / 2.0 / 4.1 s). A trade-off for Alex to decide, not a strict win. |
| 4. Checkpoint facts | Shapes match the blueprint; `wo_a` in FP8 frees 688 MiB per GPU; `mtp.2.confidence_head.proj.weight` exists (BF16 `[1, 5376]`, no bias); 992 hot experts on 12 layers, layer 39 all hot; the hot call must never see expert id `-1`. |
| Quirks | Sampling check `unclear` fixed in the tool (4 of 4 prompts clean through the router). Autorecover fingerprint hashes a stale launcher (reported, not edited). Router probe should use `reasoning_effort='none'` (reported, not edited). |

## 1. The GPU-idle gap between decode steps

### Answer

**The gap is the Engram host stager, and nothing else that can be patched.** The 3.52 ms figure
in `OVERNIGHT_PROFILE.md` was the profiled 4.11 ms scaled by 17.2 / 20.08; more than half of it
(1.9 ms) is `cudaGraphLaunch` running slowly *because the profiler is attached* (one CUPTI
record per graph node, 1,221 nodes). Without the profiler that call costs about 0.1 ms. The gap
on an unprofiled engine is about **1.6 to 2.0 ms solo and 3.5 ms at four streams**, and it is:

| Part of the gap | Solo, 6 rows (ms) | Four streams, 24 rows (ms) | Where |
| --- | ---: | ---: | --- |
| Engine core scheduler, ZMQ and shm IPC, `AsyncOutput`, `prepare_inputs` | **0.00** | **0.00** | overlapped with the GPU; see "slack" below |
| Stream sync returns to Python after the GPU goes idle | 0.01 | 0.01 | `dsv41_engram_fastio.py:382-383` |
| Engram unique-row plan, two tables | 0.42 | 0.49 to 0.56 | `prepare_unique_plan`, `common/disk_engram.py:343-380` |
| Engram row read into pinned buffers, two tables | 0.69 median, 1.28 mean | 2.33 to 2.63 | `_fill_weight` to `eio_read`, `engram_fastio.c:290-320` |
| Three host-to-device copies + row-decode kernel launch, two tables | 0.31 | 0.35 to 0.41 | `_decode_to_staged_rows`, `common/disk_engram.py:605-655` |
| Python between the stager and the launch | 0.05 | 0.06 to 0.07 | `model_runner.py:2133` to the replay |
| `cudaGraphLaunch` of the target graph | about 0.1 (1.88 to 1.90 with the profiler) | about 0.1 (1.69 to 1.82 with the profiler) | graph replay |
| **Gap, unprofiled** | **about 1.6 median, 2.2 mean** | **about 3.4 to 3.6** | |
| Gap as profiled (for reference) | 3.39 median, 3.92 mean | 5.21 median, 5.24 to 5.32 mean | |

Solo values are rank 0 (rank 1 within 0.03 ms on every row but the read: 0.72 median, 1.38
mean). Ranges at four streams are rank 0 to rank 1. The Engram rows are on the profiled clock
but contain no call the torch profiler hooks heavily (numpy, ctypes, about ten small torch CPU
ops), and they close the books without the profiler: see the cross-check.

### How it was measured

1. **Existing Kineto traces, re-read on the CPU side** (`tools/gap_split.py`, new; traces
   `c1b` and `c4b` of the 04:49 diagnostic boot, 119 solo steps and 59 four-stream steps per
   rank; `overnight-triage-gap-c{1,4}-rank{0,1}.json`). The traces carry no Python stacks, but
   they carry every CUDA runtime call and torch CPU op of the worker's main thread, which is
   enough: the window from the last GPU event before the stager's sync returns to the first
   kernel of the target replay is cut at `cudaStreamSynchronize`, the `aten::index_put_` that
   ends each unique-row plan, the first `cudaMemcpyAsync` of each table, the `cuLaunchKernelEx`
   of each row-decode kernel, and `cudaGraphLaunch`. The segments add up to the gap (solo mean
   3.923 of 3.923 ms).
2. **py-spy 0.4.4 on the live production engine, no profiler** (`tools/pyspy_gap.py`, new;
   run from the host with `sudo -n`, `--nonblocking --idle`, nothing installed in the
   container; `overnight-triage-pyspy-c1*.json`, `-c4-worker.json`). It gives the share of the
   worker's main-thread wall time per Python frame.

What py-spy adds is the ratio the profiler distorts. Worker TP0, solo, 100 Hz for 30 s, 2,907
main-thread samples:

| Worker main thread | Share of wall time |
| --- | ---: |
| Inside the stager's stream sync (waiting for the GPU) | 48.5% |
| Waiting for the next RPC on the shm queue | 39.4% |
| Engram weight rows (`_fill_weight`, `RowReader.read`) | 2.6% |
| Engram unique-row plan | 1.0% |
| Engram uploads + row-decode launch | 0.6% |
| Engram hash, id copy, read-ahead bookkeeping (before the sync) | 0.9% |
| **Target graph replay (`cudaGraphLaunch`)** | **0.3%** |
| Sampling (logits, rejection sampler), `sample_tokens` rest | 2.9% |
| `prepare_inputs`, attention metadata, rest of `execute_model` | 2.5% |
| Drafter propose and replay | 0.3% |

The graph replay is 0.3% of the worker's wall time against 4.2% for the three post-sync Engram
buckets: a ratio of 1 to 12. In the profiled trace the same two things are 1.9 ms against
1.4 ms. So the profiler inflates `cudaGraphLaunch` roughly 15 to 20 times and leaves the Engram
host work about as it is, and the unprofiled launch is about 1.42 / 12 = 0.1 ms.

py-spy is not usable for absolute milliseconds here: the engine step went from 15.5 to
19.0 ms per draft step while it sampled (16.9 to 23.8 ms when the engine core was sampled as
well at 500 Hz), and another client was generating in the same windows (see section 6). Only
shares within the worker thread are used above. The four-stream capture ran partly on eager
steps for that reason and is kept in the results for reference only.

### Cross-check without any profiler

Profiled step minus unprofiled step, same streams, same boot (`OVERNIGHT_PROFILE.md`):
solo 20.08 - (17.6 to 18.0) = 2.1 to 2.5 ms; four streams 32.69 - 30.8 = 1.9 ms. The inflated
part of `cudaGraphLaunch` is 1.8 ms solo and 1.6 to 1.7 ms at four streams. So the profiler's
whole overhead is that one call, and it lands in the idle row, not in the kernel rows.

Unprofiled step minus profiled GPU-busy time: solo (17.6 to 18.0) - 15.97 = 1.6 to 2.0 ms;
four streams 30.8 - 27.25 = 3.55 ms. The table above gives 1.6 to 2.2 and 3.4 to 3.6 ms.

**Consequence for `OVERNIGHT_PROFILE.md`.** Its "Scaled to 17.2 ms" column shrinks every kernel
row by 14% to make room for an idle row that is twice its real size. The "Profiled ms" column
is the better estimate of the unprofiled kernel time: FITQ cold MoE about 5.0 ms (not 4.28),
dense Marlin linears 2.8 (not 2.43), BF16 GEMM 1.3, all-reduce 1.2, drafter graph 1.5. Size
S1, S2 and S4 from the profiled column.

### What is not in the gap

- **Engine core, scheduler, ZMQ, shm IPC.** In every one of the 356 steps examined the worker
  was already blocked in the stager's `synchronize()` when the GPU went idle ("cpu late" in 0
  steps). It had been waiting there for a median of **10.3 ms solo and 21.6 ms at four
  streams**. The engine core schedules step N+1 while step N is still on the GPU, so nothing
  upstream of the sync can delay a step until it grows by that much. py-spy on the engine
  core: 97% of its main-thread samples are waits (worker replies, input queue);
  `scheduler.schedule` 0.3%, `update_from_output` 0.2%.
- **`AsyncOutput`.** The output copy runs on its own thread (`cudaEventSynchronize` there
  returned 0.67 ms after the target graph ended in the step inspected, when sampling was
  done) and the next step never waits for it.
- **`prepare_inputs` before the sync** (batch state, attention metadata, Engram hash launch):
  2.0 ms of worker CPU per step, all of it while the GPU is still busy with the previous step.
- **`stream.synchronize()` itself.** It returns 8 to 11 us after the last GPU event.

### Why the stager costs what it costs

A decode step stages `tokens x 12 hash heads` rows per table and rank: 72 rows solo, 288 at
four streams, two tables (Engram layers 1 and 14), one after the other on the worker's main
thread, after the sync because the row ids are hashes of the tokens the previous step just
sampled.

- **Row read: 4.0 to 4.8 us per 256-byte row.** For up to `PROBE_MAX_ROWS = 2048` rows
  `eio_read` issues one `preadv2(RWF_NOWAIT)` per row on the calling thread and sends only
  page-cache misses to the pool (`engram_fastio.c:290-320`). The 32 reader threads are idle in
  every decode step. 144 rows solo = 0.69 ms, 576 rows at four streams = 2.3 to 2.6 ms: this is
  the part of the gap that grows with concurrency. The solo mean (1.28 ms) is above the median
  because some steps hit rows that are not in the page cache.
- **Unique-row plan: 0.21 ms per table** for about eight torch CPU ops on a 72-element tensor
  (`reshape`, `ge`, `index`, `_unique2`, two `sort`, `index_put_`): dispatch overhead, not work.
- **Upload: 0.15 ms per table** for three `cudaMemcpyAsync` and one Triton launch of the
  row-decode kernel.

### What Wave 2B should patch (item E1, ranked)

All four are in the stager's decode path, bit-identical by construction, and checkable with
the existing `VLLM_DSV41_ENGRAM_FASTIO_VERIFY` (section 2 shows it clean on real code). Gate
them behind one switch, default off.

| # | Change | File and lines | Solo saving (est.) | Four streams (est.) |
| --- | --- | --- | ---: | ---: |
| E1a | Split the probe across pool threads when a read has 64 rows or more (today: serial up to 2,048 rows) | `serve/engram_fastio.c:290-320` (`eio_read`), `SYNC_BATCH`/`PROBE_MAX_ROWS` in `serve/dsv41_engram_fastio.py:69-72` | 0.3 ms | 1.8 ms |
| E1b | Stage the two tables concurrently (second table on a helper thread; ctypes and torch CPU ops release the interpreter lock) | `serve/dsv41_engram_fastio.py:384-410` (`FastStaging.stage_step` loop) | 0.4 ms | 0.8 ms on top of E1a |
| E1c | Do the unique-row plan in the native library or numpy for steps under 64 tokens | `serve/dsv41_engram_fastio.py:393`, replacing the call into `common/disk_engram.py:343-380` | 0.35 ms | 0.4 ms |
| E1d | One pinned buffer and one copy per table, both tables' row-decode in one launch | `common/disk_engram.py:605-655` through a wrapper in the stager | 0.15 ms | 0.2 ms |

Estimated total: solo gap 1.6 to 2.0 ms down to about 0.6 ms (**about 1.0 to 1.3 ms of a
17.2 ms step, 6 to 7%**); four streams 3.5 ms down to about 0.9 ms (**about 2.6 ms of 30.8 ms,
8%**). These are estimates from the measured per-part times; only the parts themselves are
measured. Do not spend Wave 2B time on the engine core, the IPC, `AsyncOutput` or the graph
launch: none of them is in the gap. Removing the remaining 0.5 ms and the sync needs the fetch
inside the graph (`cudaLaunchHostFunc`), which stays a Wave 3 item as the blueprint said.

## 2. 300K accuracy parity, `-sw3` against `-sw2`

### Check B: the same prompt and the same seeds on both images

One prompt (`--salt overnight-p0-p11`, 299,363 tokens: the prompt on which `-sw3` scored 1 of 3
earlier tonight), seeds 1 to 8, reasoning high, T=0.7, no penalty, `tools/realctx_eval.py`
against the engine port. Seed 1 runs alone, seeds 2 to 8 four at a time on its prefix.

Each arm sent its own `cache_salt` request field. That changes the block hashes and not one
prompt token, and it is what makes the comparison fair: without it the second image would
have loaded the first image's 300K prefix from the NVMe KV tier (the profile saw that prefix
survive two restarts) and only the decode would have been compared. Both arms report
`cached=0` on seed 1 and 299,264 of 299,363 on seeds 2 to 8.

| Arm | Fully correct | Structured fields | Review check | Reasoning loops | What failed |
| --- | ---: | ---: | ---: | ---: | --- |
| `-sw3`, production (`opt-sw3-all.env`), 05:21 to 05:25 | **6 of 8** | 151 of 152 | 7 of 8 | **0** | seed 3: one field (`importers`); seed 6: review 1,356 words, under the length check |
| `-sw2`, point E (`deepseek_hosted_fitq.env.bak-pre-opt-20261220T0213Z`), 05:36 to 05:44 | **7 of 8** | 151 of 152 | 8 of 8 | **0** | seed 7: one field (`importers`) |
| `-sw3`, diagnostic boot (verification on, V3, cap 768), 05:47 to 05:50, seeds 1 to 3 | 3 of 3 | 57 of 57 | 3 of 3 | 0 | nothing |

**Verdict: parity on this prompt, within sampling noise.** One request apart (7 of 8 against 6
of 8; Fisher exact, one-sided p = 0.50), the same number of structured fields (151 of 152),
no loop in 16 requests, and the one hard field of the task (`importers`: every file that
imports a given module) is missed once on each image. `-sw2` is not 8 of 8 when it gets the
prompt `-sw3` struggled with, so the earlier 8 of 8 against 7 of 12 compared different prompts
and different runs. Three more `-sw3` seeds on the diagnostic boot (its own cold prefill, third row) were 3 of 3.

What this does not show: that the two images are equal to within a few percent. Sixteen
requests cannot separate 75% from 88%. All `-sw3` no-penalty 300K requests so far are
22 of 31 fully correct with two loops (6 of 9 and 1 of 3 before this session, 6 of 8 and 3 of 3 in it), against 15 of 16 on `-sw2`, over four different prompts; every failure but the two earlier loops is a single missed field or a
short review. Seeded requests are not reproducible across runs on this engine when other
requests share their steps (the same prompt and seeds 1 to 3 gave 1 of 3 at 05:10 and 2 of 3
here), so run-to-run variance on one prompt is as large as the difference in question.

The fallback A/B (`MAX_LOGITS_MB=512` and the stock indexer workspace on `-sw3`) was not run:
its trigger was a clear `-sw2` win with several loops, and neither happened.

Conditions differed between the arms in load, not in input: the Hindsight worker (section 6)
generated 26,244 tokens during `-sw2`'s cold prefill and 2,130 during `-sw3`'s, so the `-sw2`
prefill took 193 s (1,549 tok/s: point E's reader, cap 512 with a decoder present) against
55.5 s (5,394 tok/s) on `-sw3`. Load changes which rows share a step, not what the model is
asked.

### Check A: Engram fast staging verified on real 300K code

Diagnostic boot (`serve/sweep-envs/overnight-triage-diag.env`), `VLLM_DSV41_ENGRAM_FASTIO_VERIFY=5000`,
from `docker logs deepseek-hosted` (`overnight-triage-engram-verify.log`):

```
(Worker_TP0) Engram fast staging (verification finished): steps=4999 rows=5743320 read-ahead hit/miss=4559074/621528 jobs=626 cancelled=0 sync rows=1184246 (not cached 298165) host 6.646 ms/step verified steps=5000 rows=5743320 mismatches=0
(Worker_TP1) Engram fast staging (verification finished): steps=4999 rows=6988622 read-ahead hit/miss=5722825/383018 jobs=626 cancelled=0 sync rows=1265797 (not cached 532394) host 7.897 ms/step verified steps=5000 rows=6988622 mismatches=0
```

**`mismatches=0` on both ranks: 5,000 staging steps and 12,731,942 rows compared byte for byte
with the shipped reader.** This time the budget covered real code. The engine answered its
first health check at 05:47:34; the cold prefill of the 299,363-token real-code prompt
(`cache_salt` of its own, `cached=0`, 76.9 s to the first token) started at 05:47:35 and the
budget ran out at 05:50:45, five seconds after the third seed of that prompt finished. So the
verified steps are the boot warmup, the whole cold 300K prefill (about 300 steps of up to
1,024 tokens) and about 4,500 decode steps of the three reasoning replies, minus whatever
steps the Hindsight worker's requests took. Every path was exercised: read-ahead hits
(10.3M rows) and misses (1.0M), synchronous reads (2.45M rows), rows that were not in the page
cache (830,559), 626 read-ahead jobs per rank. The fast path stayed on (no "disabled" line).

No failing condition exists to report: `READAHEAD`, `SCALE_RAM` and the offset and gather code
in `engram_fastio.c` all produced the shipped reader's bytes. Engram fast staging is not a
candidate cause for any accuracy difference.

## 3. Config-only A/Bs

One diagnostic boot carried both (`serve/sweep-envs/overnight-triage-diag.env`: production plus
`--mm-encoder-tp-mode data`, `--long-prefill-token-threshold 768`, and the verification of
section 2). They do not interact in the numbers used below: the cap only applies while other
requests are eligible in the step (a lone prompt gets the full 1,024 tokens,
`v1/core/sched/scheduler.py:801-811`), so quiet vision times do not see it, and the jitter
workload has no image. The verification budget was used up before the first vision request.

### V3: `--mm-encoder-tp-mode data`

| | Production (`weights`) | V3 (`data`) |
| --- | --- | --- |
| GPU KV tokens at boot | 1,563,032 | **1,536,717** (26,315 fewer, 1.7%) |
| Vision tower in page-locked host memory, per rank | 0.453 GiB | 0.904 GiB |
| Largest per-stage GPU transient | 45.0 MiB | 90.0 MiB |
| Page-locked host memory still held by torch after the weight load, per rank | 1.14 GiB | 2.27 GiB |
| First token, 1 / 4 / 8 images, first pass after the boot | 0.58 / 1.02 / 2.01 s (`OVERNIGHT_PROFILE.md`); 0.40 / 0.99 / 1.97 s tonight after the restore, quiet | 0.58 / 1.03 / 1.91 s (another request in flight for 1 and 4) |
| First token, 1 / 4 / 8 images, warm pass, quiet | **0.26 / 0.97 / 1.96 s** and 0.26 / 1.00 / 1.93 s (two passes, quiet) | **0.26 / 0.98 / 1.89 s** |
| Accuracy, 8 task runs through the router | 24 of 24 fields (`OVERNIGHT_PROFILE.md`) | **23 of 24**: `shape_count` at effort none, T=0 answered 3 yellow squares, gold 4; 7 of 8 task runs fully correct |
| Image prefix caching, follow-up turn | 768 of 791 and 2,816 of 2,883 cached; multimodal cache 1 of 1, 4 of 4 | 768 of 857 and 2,816 of 2,883 cached; multimodal cache 1 of 1, 4 of 4 |
| 4 images during a 250K text reply: errors | 0 | 0 |
| same: GPU memory used, peak | 80,671 / 80,663 MiB (least free 1,249 / 1,257) | 79,967 / 80,301 MiB (least free 1,953 / 1,619) |
| same: image request first token / total | 2.43 / 4.11 s (cap 512, another client active) | 1.33 / 2.62 s (cap 768, quiet) |
| same: text stream gap during the image request, p50 / p95 / max | 28.8 / 195.0 / 275 ms | 22.4 / 29.4 / 248 ms |

**Not adopted.** Encoding on both ranks buys nothing that shows at these sizes: against a warm
production pass the first token is the same for 1 and 4 images and 2 to 4% lower for 8 (1.89 s
against 1.93 and 1.96 s), which is inside the pass-to-pass spread. The 0.58 s single-image
figure in `OVERNIGHT_PROFILE.md` was a first request after a boot; warm it is 0.26 s on either
setting. The cost is certain: 26,315 fewer GPU KV tokens and twice the page-locked host
memory. The one missed field was a single greedy sample; it was not repeated, so it is not
evidence that the mode changes answers, only a reason not to call accuracy equal. The
concurrent test did not fail or run out of memory, but its timing columns compare different
caps and different background load and should not be read as a V3 gain.

### Scheduler cap: `--long-prefill-token-threshold 768` against 512 (both with interval 4)

`tools/concurrency_matrix.py --workload jitter --warm-k 150 --cold-k 150`: two warm 150K
sessions decode follow-ups while a cold 150K prompt prefills
(`overnight-triage-jitter-summary.json`).

| | 512, sprint 03:48 (`opt-sw3-jitter.json`) | 512, tonight 05:30 | 768, run 1 05:52 | 768, run 2 05:54 |
| --- | ---: | ---: | ---: | ---: |
| Cold 150K prefill under load | 63.3 s (2,357 tok/s) | 59.1 s (2,525) | **44.8 s (3,335)** | **50.2 s (2,975)** |
| Decode of the two streams during it, pooled | 60.8 tok/s | 68.2 | 60.4 | 54.6 |
| Gap between chunks during it, p50 / p95 / max | 23.2 / 167.9 / 630 ms | 22.8 / 138.6 / 191 | 23.2 / 165.2 / 215 | 31.4 / 169.9 / 203 |
| Warm follow-up first token during it, median / max | 0.88 / 5.18 s | 0.59 / 0.67 | 0.67 / 0.98 | 0.80 / 1.05 |
| Two streams before the cold prompt, pooled, p50 gap | 148.6 tok/s, 22.3 ms | 146.4, 22.3 | 149.6, 22.3 | 148.7, 22.8 |
| Warm 150K prefill alone | 5,629 / 5,696 tok/s | 2,928 / 2,825 (Hindsight active) | 5,681 / 5,761 | 5,769 / 5,732 |
| Tokens another client generated during the run | 591 | 10,462 | 0 | 4,562 |
| Answers correct, errors | 25 of 25, 0 | 26 of 26, 0 | 22 of 22, 0 | 22 of 22, 0 |

The cap at 768 does what the trace predicted: the cold prompt finishes **22% sooner on the means**
(47.5 s against 61.2 s; 15 to 29% depending on which runs are paired) because a chunk step costs
about the same wall time whether it carries 512 or 768 prefill tokens. Decode during the prefill
and small follow-ups are within the run-to-run spread, which is set by whether the Hindsight
worker was active (it was in "512 tonight" and in "768 run 2"); the quiet pair (sprint against run
1) is 60.8 against 60.4 tok/s and 23.2 against 23.2 ms.

**The jitter workload cannot see the cost of the change**, because its follow-ups are under 256
uncached tokens and fit into what either cap leaves over. `tools/midturn_probe.py` (new)
measures the case the cap was introduced for: one stream decodes, a cold 150K prompt prefills,
and never-seen prompts of 2K, 4K and 8K tokens arrive one after another.

| New prompt arriving during the cold prefill | Cap 768 (diagnostic boot, quiet) | Cap 512 (production, after the restore) |
| --- | ---: | ---: |
| 1,770 to 1,843 tokens: first token | 2.06, 2.14 s | **1.06, 1.17 s** (1,652 and 1,924 tokens) |
| 3,562 to 3,973 tokens | 4.07, 3.91 s | **1.86, 2.14 s** (3,529 and 3,953 tokens) |
| 7,929 to 7,946 tokens | 8.00, 8.22 s | **4.05, 4.05 s** (7,833 and 7,805 tokens) |
| The cold 150K prompt itself | 45.9 s (3,262 tok/s) | 58.8 s (2,541 tok/s) |

Both runs had no other client (0 foreign tokens). The new prompt advances at about 0.5 s per
1,000 tokens at cap 512 and 1.0 s per 1,000 tokens at cap 768: the cold prompt takes its cap
out of the 1,024-token step budget first, so the newcomer gets 512 tokens per step in one case
and 256 in the other. The cold prompt gains 22% (58.8 s to 45.9 s) and the newcomer loses 2x.

**Not adopted; production keeps 512.** It is a real trade-off, not a strict win: 768 is better
when cold long prompts overlap with small follow-ups only (the jitter workload), 512 is better
when agents open new mid-size turns during someone else's long prefill, which is the case the
cap was installed for. If Alex prefers the faster long prefill, the change is one flag
(`serve/sweep-envs/opt-p1d-lp768-psi4.env` has it on the `-sw2` flag set;
`overnight-triage-diag.env` minus the verify and vision lines is the `-sw3` equivalent). A
fairer scheduler (split the step budget by remaining tokens rather than first come first
served) would remove the trade-off and belongs in Wave 2B's list, below E1.

## 4. Checkpoint facts for Wave 2B (`-1214`, read from `config.json` and the safetensors headers)

Read-only: `config.json`, `model.safetensors.index.json`, the JSON headers of the six shards
(no tensor data), `fitq_t3/manifest.json`. The blueprint's shapes were inferred from the `-1017`
fixture; **they all hold on `-1214`.**

Topology: 40 layers, hidden 5120, 64 heads x 512, `q_lora_rank` 1280, `o_lora_rank` 1024,
`o_groups` 8, shared-expert intermediate 2304, 3 DSpark layers (`mtp.0` to `mtp.2`, 128 experts,
top 3), Engram layers 1 and 14, compressed layers 2 to 39 (ratio 2 on layers 2 to 19, 1 on 20
to 39), KV-source layers 2, 8, 14, 20, index-source layers 2, 8, 14, 20, 24, 28, 32, 36.
Quantization: FP8 E4M3 weights with 32x32 E8M0 block scales; routed experts FP4 or FITQ.

### Dense MXFP8 linears (S1, S2)

Checkpoint shape is the full tensor; the per-rank shape is how TP=2 shards it (row split for
`wq_b` and `wo_a`, column split for `wo_b` and the shared `w2`, replicated for the rest). The
per-rank shapes are derived from the layer types, not read from a running engine.

| Suffix in vLLM | Checkpoint tensors | Checkpoint shape | Per-rank shape, TP=2 | FP8 MiB per layer, per rank | 40 layers | 43 with DSpark |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `fused_wqa_wkv` | `attn.wq_a` + `attn.wkv` | [1280, 5120] + [512, 5120] | [1792, 5120] | 8.75 | 350 MiB | 376 MiB |
| `wq_b` | `attn.wq_b` | [32768, 1280] | [16384, 1280] | 20.00 | 800 MiB | 860 MiB |
| `wo_a` | `attn.wo_a` | [8192, 4096] (8 groups x [1024, 4096]) | 4 groups x [1024, 4096] | 16.00 | 640 MiB | 688 MiB |
| `wo_b` | `attn.wo_b` | [5120, 8192] | [5120, 4096] | 20.00 | 800 MiB | 860 MiB |
| `gate_up_proj` (shared expert) | `ffn.shared_experts.w1` + `.w3` | 2 x [2304, 5120] | [2304, 5120] | 11.25 | 450 MiB | 484 MiB |
| `down_proj` (shared expert) | `ffn.shared_experts.w2` | [5120, 2304] | [5120, 1152] | 5.63 | 225 MiB | 242 MiB |
| indexer `wq_b` (8 layers only) | `attn.indexer.wq_b` | [4096, 1280] | [2048, 1280] | 2.50 | 20 MiB total | |

An S2 GEMV copy costs one byte per weight, so the "FP8 MiB" columns are also the VRAM price of
covering that suffix. Scale tensors are 1/1024 of the weight bytes.

**`wo_a` BF16 saving (S1 phase B).** Today the engine holds `wo_a` as BF16: 4 x 1024 x 4096 x 2
bytes = **32.0 MiB per layer and rank, 1,376 MiB per GPU over 43 layers** (1,280 MiB for the 40
target layers). Phase B keeps the FP8 codes (16.0 MiB per layer, 688 MiB) and drops the BF16
copy: **net 688 MiB (0.67 GiB) freed per GPU**, 640 MiB if the three DSpark layers stay on
`bmm`. Phase A (both copies) costs 688 MiB per GPU and is for the parity test only. The freed
688 MiB covers, for example, `fused_wqa_wkv` + `down_proj` GEMV copies (618 MiB over 43 layers).

### DSpark confidence head (D1)

**Present.** Exactly one tensor: `mtp.2.confidence_head.proj.weight`, BF16, shape [1, 5376]
(5120 hidden + 256 Markov rank), no bias. It sits next to `mtp.2.markov_head.{embed,head}.weight`
([129280, 256] each) and `mtp.2.norm.weight`. D1 does not need the top-1-probability fallback.
Not checked: whether the engine allocates `draft_token_confidence_probs` without
`enable_adaptive_verification`, and how well the head predicts acceptance.

### Routed experts and the hot bucket (D1)

- `n_routed_experts_per_layer`: 40 values, 208 to 312, sum 9,808 (17 distinct sizes; the global
  `n_routed_experts: 245` is not used per layer). `num_experts_per_tok` 6.
- `fitq_hybrid_experts` (plan `f2_dspark_k238`): FP4 ("hot") experts on **12 layers**: 0 (48),
  1 (80), 7 (120), 8 (40), 9 (24), 10 (24), 12 (32), 26 (32), 36 (80), 37 (112), 38 (112),
  39 (288); 992 in total. FITQ ("cold"): 8,816 experts on 39 layers, 110 GiB in `fitq_t3/`.
  `n_fp4 + n_fitq` equals the layer's expert count on every layer.
- **Layer 39 is all hot** (288 FP4, 0 FITQ). `maybe_fitq_hybrid_moe_method` returns `None` for
  it (`nvidia/fitq_moe.py:674-675`), so it runs the stock Marlin MoE with **no `expert_map`**.
  28 layers are FITQ only (`FitqTP2MoEMethod`), 11 are hybrid (`FitqHybrid2BucketMoEMethod`).
- Expert ids are hot first: in the safetensors the FP4 experts of a layer are `experts.0` to
  `experts.H-1` (the manifest's `orig_fp4_ids` holds the original ids). The router's `topk_ids`
  are in that order.
- `fitq_hot_expert_map` = `[0 .. H-1]` followed by `[-1] * C` (`nvidia/fitq_moe.py:601-609`),
  length `K_l`. The hot Marlin kernel therefore already receives `-1` for every cold expert on
  every step: mapping to `-1` is its normal "not mine" case, not an untested one.
- **What D1 must not do: pass `topk_ids = -1` into the hot call.** The map is indexed by the id,
  so `-1` reads the last entry. On the 11 hybrid layers that entry is `-1` (harmless by
  accident); on layer 39 there is no map at all and `-1` goes straight into the kernel. Mask
  with a valid sentinel instead: on hybrid layers any cold id (for example `K_l - 1`, which the
  hot map sends to `-1` and which the cold call masks separately with its own `-1`); on layer
  39 zero the row's `topk_weights` and keep the ids, or leave layer 39 unmasked. The cold FITQ
  call takes `-1` directly (the blueprint cites the kernel's range check).

## 5. Small quirks

All three were read-only inspections; nothing on the server was edited.

### `sampling_default_check.py` returns `unclear` on one prompt of four

**A test-design artifact, not an override edge case.** The `unclear` prompt is not a fixed one:
prompt 1 (seed 4243) in `opt-p1a-sampling-router.json`, prompt 0 (seed 4242) in
`opt-sw3-sampling-router.json`, prompt 3 (seed 780) in `opt-sw3-sampling-router-2.json`, none in
`opt-p1a-sampling-engine.json`. It is not a deterministic prompt either: in every `unclear` row
greedy differs from the omitted-sampling reply and the 0.7/0.95, 1.0/1.0 and greedy texts all
differ. In the `opt-p1a` router row the "omitted" text is byte-identical to the 0.7/0.95 text
the same prompt and seed produced in `opt-sw3-sampling-router.json`, so the default was applied
and the reply was a 0.7/0.95 sample.

Cause: seeded sampling repeats only while the request has the engine step to itself (the
tool's own comment says so). The tool retried a prompt when its 0.7/0.95 pair or its greedy
pair disagreed, but the "omitted" request is a single sample with no control; when another
client's request shares its step it matches neither reference. Tonight that other client was
identified (section 6).

Fix applied in `tools/sampling_default_check.py`: a set is also repeated when "omitted" matches
neither the 0.7/0.95 nor the 1.0/1.0 text. After the final restart the fixed tool ran through the
router (`overnight-triage-final-sampling-router.json`): all four prompts report the default as
0.7/0.95, "omitted" equal to the 0.7/0.95 text and different from the 1.0/1.0 text, greedy
repeatable; verdict `defaults_applied: 0.7/0.95`, `explicit_values_respected: true`. Whether a
retry was needed in that run is not recorded, so this shows the tool now reaches a verdict, not
how often the interference occurs.

### `deepseek-autorecover`

- Units: `~/.config/systemd/user/deepseek-autorecover.{service,timer}` with the drop-in
  `deepseek-autorecover.service.d/live.conf` (`AUTORECOVER_LIVE=1`). Script:
  `/home/alex/dsv41-a100-qual-20261125/ops/deepseek_autorecover.py tick`, every 30 s
  (`OnUnitActiveSec=30s`).
- It restarts `deepseek-hosted` only when the unit is inactive or failed after a run it saw
  healthy, with no systemd stop job for that run, no hold file, a 60 s grace period, fewer than
  two restarts in six hours, an unchanged fingerprint, no Xid outside 13/31/43/45, the router
  reachable and ready on `deepseek`, the `experiment.lock` free and no GPU compute app. A
  `systemctl --user stop` or restart is recorded as an operator stop and left alone, which is
  why none of tonight's four windows was touched (`restarts: []` in its state file).
- **The fingerprint is stale.** It hashes the unit text, `scripts/run_deepseek_hosted.sh` (the
  A4NX launcher kept for rollback), `serve_a100.sh`, `runtime-direction-1214-L25.gguf` and
  `patches/`. It does not hash the live launcher `run_deepseek_hosted_fitq.sh`, the overrides
  file `deepseek_hosted_fitq.env`, `fitq/_fitq_C_best.so` or the image. Its state file shows
  the same fingerprint `8b5386bdcd51` on every run since 2026-12-19 14:00, across the launcher
  edit, `-sw2` to `-sw3` and every overrides change.
- Consequence: the `config_changed` guard cannot fire for any change we actually make. After a
  real crash or a bare `docker stop` it restarts the engine within 60 to 90 s into whatever the
  launcher and overrides file say at that moment. That is the right behavior while the
  overrides file holds production; during a diagnostic window it would bring back the
  diagnostic configuration. Worth fixing when units may be edited: hash
  `run_deepseek_hosted_fitq.sh` and `deepseek_hosted_fitq.env` instead of the A4NX launcher.
  Not changed tonight (no unit or script edits).

### Router health probe (`switcher.py`)

- Source: `/home/alex/strata-deepseek-test-20261024/reliability-optimization-20261025/apps-model-router/switcher.py:252-258`
  (system unit `llm-router.service`). Body: one user message "Reply with exactly READY and no
  other final answer.", `reasoning_effort: 'low'`, `temperature: 0`, `seed: 1`,
  `max_tokens: 256`, timeout 180 s.
- **It is not periodic.** It runs only inside `switch()`, when the router itself starts the
  engine (router start with the engine down). It last fired around 2026-12-19 14:14; none of
  the roughly twenty operator restarts since then triggered it. The per-request readiness check
  is a GET.
- Cost per firing: one short prompt and at most 256 output tokens on a freshly loaded engine.
  No KV eviction, no decode steps taken from a user.
- Verdict: **harmless day to day, one cheap robustness fix worth making.** The probe requires
  `finish_reason == 'stop'`; reasoning at temperature 0 loops to the cap in roughly 4 of 10
  requests on this model, and a looped probe sets the router's `fault`, which blocks requests
  and makes autorecover stand down. Change `reasoning_effort` to `'none'` (no reasoning, so no
  loop) and keep `temperature: 0, seed: 1` so the probe stays deterministic; T=0.7 is not
  needed once reasoning is off. Not changed tonight. Not measured: the probe's actual token
  count and whether it has ever looped.

## 6. Measurement conditions

- **Restarts of production: three**, all through `tools/sweep_window.sh` with
  `ROLLBACK_ENV=sweep-envs/opt-sw3-all.env`, all `rc=0`, no `daemon-reload`, no unit edited.
  `-sw2` point E 05:33 to 05:36 (GPU KV 1,284,299); diagnostic `-sw3` 05:44 to 05:47 (GPU KV
  1,536,717); production `-sw3` restored 05:58:26 to 06:01:40 (GPU KV 1,563,032). The overrides
  file was backed up first as `scripts/deepseek_hosted_fitq.env.bak-pre-triage-20261220T0530Z`
  (identical to `opt-sw3-all.env`).
- **Another client was using the engine all night**: the `hindsight-api` process on the same
  host runs consolidation jobs through the router on port 8012. It was not stopped. Each
  result file records `foreign` generation tokens for its run; rows above say when it was
  active. It slowed the `-sw2` cold prefill of Check B (193 s, 26,244 foreign tokens) and the
  "512 tonight" jitter run, and it is why the stochastic half of the final `sweep_bench` shows
  a foreign share of 0.463. A `dash-ci` virtual machine also held about 3.5 CPU cores.
- **Final `sweep_bench` (06:02, `overnight-triage-final-bench.json`)**: greedy pass, foreign
  share 0.002: prose 127.2, code 294.8, math 210.2 tok/s, pooled 193.5 tok/s, 16.78 ms per
  draft step (sprint: 131.4 / 277.7 / 205.3, pooled 191.8, 17.04 ms). The stochastic pass was
  contaminated (foreign share 0.463) and is not comparable.
- **py-spy perturbs the engine.** Sampling both processes at 500 Hz moved the step from 16.9 to
  23.8 ms; the worker alone at 100 Hz from 15.5 to 19.0 ms. Only shares within one thread are
  used from it, never milliseconds. The c=4 capture ran partly on eager (non-graph) steps.
- **Kineto inflates `cudaGraphLaunch`** about 15 to 20 times (section 1). All millisecond
  figures in section 1 marked "profiled" carry that; the unprofiled figures are derived.
- Parity runs used a separate `cache_salt` per arm; without it the NVMe KV tier hands the
  prefix computed by one image to the other and the comparison is not independent.
- Scratch left on the server: `/tmp/overnight-triage/` (14 MB: the py-spy 0.4.4 binary under
  `pyspy/`, raw stack files, `tensors.json`). It is useful to Wave 2B for re-measuring E1 and
  goes away at the next reboot. No process started by this work is still running.

## 7. Files

Committed on `sweep-20261219` (not pushed):

- `OVERNIGHT_TRIAGE.md` (this file).
- Tools: `tools/gap_split.py` (gap split from Kineto traces), `tools/pyspy_gap.py` (py-spy
  sampling of worker and engine core under N streams), `tools/midturn_probe.py` (new mid-size
  prompts during a cold prefill), `tools/sampling_default_check.py` (retry fix).
- Overrides: `serve/sweep-envs/overnight-triage-diag.env` (the diagnostic boot),
  `overnight-triage-diag-nov3.env` (same without V3; prepared, not run).
- `results/sweep-20261219/overnight-triage-*`:
  - Gap: `gap-c{1,4}-rank{0,1}.json`, `pyspy-c1.json`, `pyspy-c1-worker.json`,
    `pyspy-c4-worker.json`.
  - Parity: `parity-sw3.json`, `parity-sw2.json`, `parity-summary.json`,
    `verify-synth300.json` (Check A seeds), `engram-verify.log`.
  - V3: `vision-v3.json`, `vision-v3-lat2.json`, `vision-v3-conc.json`; production baseline
    `final-vision.json`, `final-vision-lat2.json`, `final-vision-lat3.json`.
  - Cap: `jitter-base.json`, `jitter-lp768.json`, `jitter-lp768-b.json`,
    `jitter-summary.json`, `midturn-lp768.json`, `midturn-lp512.json`.
  - Windows: `{sw2,diag,final}-window.log`, `-boot.json`, `-outgoing-boot.json`,
    `-docker-boot.log`; `final-checks.txt`, `final-bench.json`,
    `final-sampling-router.json`; the queue scripts and their logs.

Traces read for section 1 are not in the repository: `/tmp/overnight-p0-prof/` on the server
(from the `OVERNIGHT_PROFILE.md` boot).

## 8. What is not established

- **The unprofiled size of the gap is derived, not measured directly.** 1.6 to 2.0 ms solo and
  3.5 ms at four streams come from the trace split minus the profiler's `cudaGraphLaunch`
  overhead, cross-checked by step-time arithmetic. No instrument measured GPU-idle time on an
  unprofiled engine. A few `perf_counter` stamps around `stage_step` in `-sw4` would settle it.
- **E1 savings are estimates** (1.0 to 1.3 ms solo, 2.6 ms at four streams). Nothing was
  patched or timed. Per-row read cost (4.0 to 4.8 us) is from profiled steps.
- **Parity rests on 8 seeds per arm.** 6 of 8 against 7 of 8 cannot exclude a real difference
  of one or two seeds in eight. Pooled over the night `-sw3` without a penalty is 22 of 31 with
  two loops in earlier runs; `-sw2` is 15 of 16. Those pools mix prompts and conditions, so
  they do not show a regression either, but the 380K-style reasoning loop on `-sw3` is not
  ruled out as more frequent. The toggle-by-toggle narrowing was not run because its trigger
  (a clear `-sw2` win) did not occur.
- **Check A verified the staged rows on 5,000 steps per rank of one prompt family.** It does
  not cover vision requests or steps after the budget ran out.
- **V3 accuracy**: one missed field in 24, one sample; not repeated on either setting.
- **V3 and the cap were measured on the same boot.** The argument that they do not interact is
  from the scheduler code, not from separate boots.
- **Cap 768 against 512 mid-size probe**: one run each, two turns per size, quiet engine. The
  2x ratio is consistent across all six pairs, but tails under real mixed traffic were not
  measured.
- **Per-rank tensor sizes in section 4** are computed from the checkpoint shapes and TP=2, not
  read from the running engine's allocator.
- **The autorecover and router-probe findings** are from reading files and one read-only
  `deepseek_autorecover.py status` call; no recovery was triggered to test them.
