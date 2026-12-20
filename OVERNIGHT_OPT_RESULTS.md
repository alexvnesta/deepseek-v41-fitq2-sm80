# Overnight optimization campaign: final state and validation (2026-12-20 UTC)

Wave 2C, the last wave of the overnight campaign, and the summary of all of it. DeepSeek-V4.1-Flash-1214
production stack on `ubuntuserver.local` (dual A100 80GB PCIe, SM80, TP=2, engine `127.0.0.1:18141`,
router `127.0.0.1:8012`). Branch `sweep-20261219` (not pushed). Raw files of this wave:
`results/sweep-20261219/overnight-final-*`. Wave 2C ran from 08:53 UTC to 10:00 UTC.

## Outcome

**Production is unchanged: image `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (id `98c1a36182b5`), the
live overrides file identical to `serve/sweep-envs/opt-sw4.env` (E1 + V1 + V2), FITQ library
`_fitq_C_best.so` (`cc2bdb1ae8a8`).** No Wave 2C candidate cleared its gate, so nothing new was
installed, no `-sw5` image was built and no `_fitq_C_sw4.so` was installed.
`serve/sweep-envs/opt-overnight-final.env` carries the same settings lines as `opt-sw4.env` and
exists only so the final configuration has the name this wave was asked to use.

Wave 2C stopped the engine once (09:03:24 UTC, for the FITQ kernel diagnostic on both GPUs) and
restarted it once through `tools/sweep_window.sh` (healthy at 09:16:11 after 212 s, GPU KV
1,563,032 tokens as expected): 12 min 47 s of engine downtime. Everything in section 2 ran on
that boot (container started 09:12:40 UTC), and it was not restarted afterward.

Checked at 09:58 UTC, after the soak and the cleanup: `deepseek-hosted` and
`deepseek-autorecover.timer` both `active`; `Restart=no`, `NRestarts=0`, and the `flock`
`ExecStart` on `run_deepseek_hosted_fitq.sh` intact; container started 09:12:40, restart count
0, not OOM-killed; engine 200, router 200; GPU KV 1,563,032 tokens; overrides file byte-identical
to `opt-sw4.env`; 18,661 container log lines since boot with 0 matches for out of memory,
Traceback, CUDA error, EngineDeadError, ERROR, NaN or Xid; no Xid or OOM-kill line in the kernel
log; volatile ECC counters 0 / 0 on both GPUs (lifetime counters 6 and 901, as before). Images
`-sw2` (`50eb21eefc0f`), `-sw3` (`d34827e526ca`) and `-sw4` (`98c1a36182b5`) and
`fitq/_fitq_C_best.so` (`cc2bdb1ae8a837d0`) are unchanged.

| Phase 1 question | Gate | Measured | Decision |
| --- | --- | --- | --- |
| E1d: remove what is left of the Engram decode staging gap | `_decode_to_staged_rows` at or above 0.25 ms per step | about 0.135 ms per step (0.07 to 0.22); E1d would remove at most half of it | **skipped** |
| D1: use the DSpark confidence head to cut wasted draft rows | head separates accepted from rejected, at least +3% (0.5 ms per step), fits the budget | calibration cannot be measured without patching the engine; at least 7 patch sites; needs at least 91% precision at 50% recall for +3% | **skipped** |
| FITQ cold-MoE wave boundary | at least 0.4 ms per step of headroom | 3 CTAs per SM: 0.03 to 0.13 ms per step solo, +1.1% to +4.3% slower at two c=4 shapes; grid and split knobs: 0 | **not shipped**; built, bit-identical, default off |
| Vision tower batching (optional) | trivial only | needs a scheduler lookahead, not bit-identical, more peak memory | documented only |

Final validation on the production boot, in one line each (section 2 has the tables):

- Solo decode 16.42 ms per step at T=0.7 (200.6 tok/s pooled) and 16.10 ms greedy (203.6 tok/s);
  c=4 greedy 513.9 tok/s; cold prefill of real code 5,908 tok/s at 30K and 5,571 tok/s at 150K.
- 300K parity, 8 seeds: **8 of 8 fully correct, 152 of 152 structured fields, 0 reasoning
  loops** (`-sw3` 6 of 8 and `-sw2` 7 of 8 on the same prompt and seeds, 151 of 152 each).
- Router: `sampling_default_check.py` 4 of 4 prompts at the 0.7 / 0.95 default with explicit values respected; `toolcall_live_check.py` 4 of 4.
- Stress: `sweep_stress.py` all ok (175K cold prefill + 7 streams + image), needle found, 0 log errors, least free VRAM 1,293 / 1,539 MiB.
- 25-minute soak: verdict PASS. 575 requests, 0 HTTP errors, 0 content errors, no container
  restart, 0 flagged log lines, GPU memory flat (+2 MiB), volatile ECC 0 / 0. First token p50
  0.69 s; p95 44 s and max 229 s come from queueing behind cold prefills (section 2, caveat).

## 1. Progression, `-vo1` to final

The `-sw4` column is Wave 2B's production boot (08:32 UTC); the final column is tonight's last
boot (09:12 UTC) of the same image and the same settings, so differences between those two
columns are boot-to-boot and run-to-run variation, not a change. Tokens per step vary between
runs (the stack is not deterministic run to run), so ms per step is the number to compare for
decode. Earlier columns are quoted from the reports named under the table; they were not
re-measured tonight.

| Metric | `-vo1` | `-sw2` | `-sw3` | `-sw4` (08:32 boot) | Final (09:12 boot) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boot to healthy | 789 s | 148 s default, 172 s at 320K, 217 s point E | 297 s first boot, 212 to 232 s after | 182 to 262 s (247 s production boot) | 212 s |
| GPU KV cache (tokens) | 274,185 | 521,256 default; 1,284,299 at 327,680 with 1,024 batched tokens | 1,563,032 | 1,563,032 | 1,563,032 |
| Solo decode, T=0.7: ms per step | 17.32 | 17.47 | 17.32 | 16.49 | **16.42** |
| Solo decode, T=0.7: tok/s pooled | 190.8 | 184.9 to 185.2 | 183.8 | 194.4 | **200.6** |
| Solo decode, greedy: ms per step | 17.06 | 17.38 | 16.98 | 16.22 | **16.10** |
| Solo decode, greedy: tok/s pooled | 202.1 | 190.9 to 193.3 | 191.5 | 205.0 | **203.6** |
| Greedy medians, prose / code / math (tok/s) | 140.6 / 283.7 / 216.7 | not extracted | not extracted | 142.4 / 281.0 / 225.5 | 144.9 / 272.8 / 215.6 |
| c=4 aggregate, `sweep_bench` (tok/s) | 417 | 403 to 410 | 421.4 | 473.0 | 448.1 |
| c=4 greedy, `conc_decode_bench` 4 x 800 (median tok/s) | not measured | not measured | 464.75 | 503.0 | **513.9** |
| c=4 greedy, ms per draft row | not measured | not measured | 28.59 | 26.59 | 26.95 |
| Prefill, real code 30K, cold / hot (tok/s) | not measured | 2,234 to 2,426 / 3,500 to 3,576 | 5,672 / 5,848 | 5,692 / 5,944 | **5,908 / 5,910** |
| Prefill, real code 150K, cold / hot (tok/s) | not measured | 2,265 to 2,537 / 3,558 to 3,568 | 5,632 / 5,572 | 5,627 / 5,667 | **5,571 / 5,728** |
| Jitter (two warm 150K streams, cold 150K arrives): pooled decode during | not measured | 15.9 to 16.4 tok/s (cap 512, warm 150K / cold 280K); 11.0 without the cap | 60.8 and 68.2 tok/s | not measured | **67.1 tok/s** |
| Jitter: follow-up first token during the cold prefill | not measured | 0.4 to 1.0 s (cap 512); 62.9 to 104.4 s without the cap | median 0.88 s, max 5.2 s; rerun 0.59 to 0.67 s | not measured | median 0.78 s, max 0.96 s |
| Vision first token, 1 / 4 / 8 images (warm) | not measured | not measured | 0.269 / 1.002 / 1.949 s | 0.243 / 0.883 / 1.692 s | **0.244 / 0.863 / 1.684 s** |
| Vision accuracy (4 tasks, 12 fields per pass) | not measured | not measured | 11 of 12 (1 pass); 24 of 24 on 8 task runs through the router | 71 of 72 (6 passes) | 11 of 12 (1 pass) |
| 300K parity prompt, 8 seeds: fully correct | not measured | 7 of 8, 151 of 152 fields, 0 loops | 6 of 8, 151 of 152 fields, 0 loops | not measured | **8 of 8, 152 of 152 fields, 0 loops** |
| `sweep_stress.py`: least free VRAM, GPU 0 / GPU 1 | 1,905 / 1,545 MiB | 1,223 / 1,215 MiB | 1,531 MiB (GPU 0) | 1,231 / 2,069 MiB | 1,293 / 1,539 MiB |
| 25-minute soak | not run | not run | not run | not run | PASS: 575 requests, 0 errors, first token p50 0.69 s (p95 44 s under cold-prefill pile-ups), GPU memory +2 MiB, max 70 C |

Sources: `SWEEP_RESULTS.md` (`-vo1`, `-sw2` default), `LONGCTX_RESULTS.md` and `BALANCE_RESULTS.md`
(`-sw2` at 327,680, the cap), `OPT_SPRINT_RESULTS.md` (`-sw3`), `OVERNIGHT_PROFILE.md`,
`OVERNIGHT_TRIAGE.md`, `SW4_AB_RESULTS.md` (`-sw4`), and section 2 here (final). The `-sw2`
jitter row used a 280K cold prompt and is not the same workload as the 150K rows. The vision
accuracy miss tonight is the same one seen before: `red_squares` counted 4 against 5 at
temperature 0 with reasoning off.

From `-vo1` to the final boot: boot time 789 s to 212 s, GPU KV 274,185 to 1,563,032 tokens
(5.7x), solo decode 17.32 to 16.42 ms per step (-5.2%), cold real-code prefill about 2.3K
(`-sw2`, first measurement) to 5.6K to 5.9K tok/s.

## 2. Final validation on the production boot (09:12:40 UTC)

All of this ran from `results/sweep-20261219/overnight-final-queue.sh`, 09:20 to 09:57 UTC,
with no restart in between or after.

### Decode, prefill, jitter

| Check | Result | File |
| --- | --- | --- |
| `sweep_bench.py`, T=0.7 | 16.42 ms per step, 3.306 tokens per step, 200.6 tok/s pooled; medians prose 136.4 / code 279.2 / math 225.2 tok/s; `foreign_token_share` 0.004 | `overnight-final-bench.json` |
| `sweep_bench.py`, greedy | 16.10 ms per step, 3.286 tokens per step, 203.6 tok/s pooled; medians 144.9 / 272.8 / 215.6; `foreign_token_share` 0.002 | same |
| `sweep_bench.py`, c=4 | 448.1 tok/s aggregate | same |
| `conc_decode_bench.py`, c=4 greedy, 4 x 800 | median 513.9 tok/s, 26.95 ms per draft row, 4 clean repetitions | `overnight-final-c4.json` |
| Prefill, real code 30K: cold / hot / hot again | 5,908 / 5,910 / 5,925 tok/s | `overnight-final-prefill-{fresh,hot,hot2}.json` |
| Prefill, real code 150K: cold / hot / hot again | 5,571 / 5,728 / 5,688 tok/s | same |
| Jitter (`--workload jitter --warm-k 150 --cold-k 150`) | cold 149,228 tokens in 56.2 s (2,655 tok/s under load); two streams before: 156.3 tok/s pooled, gap p50 / p95 / max 21.0 / 22.6 / 157.6 ms; during: 67.1 tok/s pooled, 21.6 / 140.8 / 196.8 ms; 13 follow-up turns during the prefill: first token 0.55 to 0.96 s, median 0.78 s | `overnight-final-jitter.json` |

The first `sweep_bench` run was already clean (foreign share at or below 0.004), so the retry
loop did not fire. Per-position draft acceptance in that run: 0.759 / 0.555 / 0.410 / 0.320 /
0.262 at T=0.7 and 0.755 / 0.547 / 0.411 / 0.323 / 0.250 greedy.

### Vision

| Check | Result | File |
| --- | --- | --- |
| First token, 1 / 4 / 8 images, three passes | 0.244 / 0.856 / 1.710 s, 0.245 / 0.854 / 1.688 s, 0.243 / 0.872 / 1.679 s | `overnight-final-vision-lat{1,2,3}.json` |
| Accuracy, 4 tasks | 3 of 4 tasks, 11 of 12 fields (`red_squares` 4 against 5) | `overnight-final-vision-acc.json` |
| Prefix cache on the follow-up turn | 1 image: 640 of 776 prompt tokens cached, multimodal cache 1 of 1, first token 0.125 s; 4 images: 2,816 of 2,883 cached, 4 of 4, 0.127 s | `overnight-final-vision-cache.json` |
| 4-image request during a 250K text session | no error; vision first token 1.80 s, total 2.99 s; the text stream (249,962 prompt tokens, 249,856 cached) kept decoding, gap p50 17.3 ms before and 21.3 ms during (p95 121 ms, max 200 ms); least free VRAM 1,237 / 1,221 MiB; 0 log errors | `overnight-final-vision-conc.json` |

### 300K accuracy parity

`tools/realctx_eval.py --task synth --sizes 300 --efforts high --seeds 8 --salt overnight-p0-p11`,
T=0.7, no repetition penalty, against the engine port, with a `cache_salt` of its own (seed 1
reports `cached=0` and a 55.8 s cold first token at 5,366 tok/s; seeds 2 to 8 found 299,264 of
299,363 tokens cached). Same prompt, seeds and tool as Wave 2A's check B.

| Image and configuration | Fully correct | Structured fields | Review check | Reasoning loops |
| --- | ---: | ---: | ---: | ---: |
| `-sw2`, point E (Wave 2A) | 7 of 8 | 151 of 152 | 8 of 8 | 0 |
| `-sw3`, `opt-sw3-all.env` (Wave 2A) | 6 of 8 | 151 of 152 | 7 of 8 | 0 |
| **`-sw4`, `opt-sw4.env` (final boot)** | **8 of 8** | **152 of 152** | **8 of 8** | **0** |

All eight finished with `finish=stop`, 6,402 to 11,983 output tokens, reviews of 1,499 to 2,161
words (`overnight-final-parity.json`). Reading: `-sw4` with E1 + V1 + V2 is at least as accurate
as `-sw2` and `-sw3` on this prompt. Eight requests cannot separate 75% from 100% with any
confidence (Fisher exact against `-sw3`, one-sided p = 0.23), and seeded requests are not
reproducible across runs on this engine, so this is "no regression seen", not "improved".

### Router checks, stress, soak

| Check | Result | File |
| --- | --- | --- |
| `sampling_default_check.py` against `:8012` | 4 of 4 prompts: default is 0.7 / 0.95, the reply with sampling omitted equals the 0.7 / 0.95 reply and differs from 1.0 / 1.0, greedy repeats; `explicit_values_respected: true` | `overnight-final-sampling-router.json` |
| `toolcall_live_check.py` against `:8012` | 4 of 4 (streaming and not, two seeds): both parallel calls returned with `finish_reason: tool_calls`; "ALL OK" | `overnight-final-toolcall-router.json` |
| `sweep_stress.py` | all ok: 175,449-token cold prefill (first token 53.4 s, needle found) with 7 side streams of 12K and an image request; 0 log errors; least free VRAM 1,293 / 1,539 MiB | `overnight-final-stress.json` |
| `tools/overnight_soak.py`, 25 minutes | **PASS**, details below | `overnight-final-soak.json`, `overnight-final-soak.log` |

Soak workload (09:32:35 to 09:57:36 UTC, 1,500 s): two long sessions of 239,501 and 289,806
tokens on the engine port (cold first turn, then 170 warm follow-ups); two agent sessions of
15K and 40K through the router that alternate a parallel tool-call turn and a code question
and restart every six turns (51 session starts, 150 tool-call turns, 150 warm turns); a cold
150K prefill four times; 36 image requests (1 and 4 images, fresh and repeated); one burst of
six cold 190K sessions at minute 13.

| | Requests | HTTP errors | Content errors | Output tok/s | First token p50 | First token p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Minutes 0 to 5 | 88 | 0 | 0 | 33.4 | 0.79 s | 44.1 s |
| Minutes 5 to 10 | 153 | 0 | 0 | 59.0 | 0.65 s | 10.3 s |
| Minutes 10 to 15 (burst) | 99 | 0 | 0 | 38.1 | 0.82 s | 153.3 s |
| Minutes 15 to 20 | 98 | 0 | 0 | 35.6 | 0.69 s | 15.5 s |
| Minutes 20 to 25 | 137 | 0 | 0 | 49.9 | 0.68 s | 9.3 s |
| **Whole run** | **575** | **0** | **0** | 43.2 | 0.69 s | 44.1 s (max 229 s) |

- Correctness: all 150 tool-call turns returned the expected calls; every repeated image request
  found its prefix cached; 0 content errors in 575 requests; 64,774 output tokens.
- By kind, first token p50: warm agent turn 0.31 s (p95 0.81 s), warm long-session turn 0.81 s
  (p95 7.5 s), 1 image 0.28 s, 4 images 2.26 s, repeated image 0.15 s and 0.64 s, cold 150K
  44.1 to 50.1 s when it ran alone (167.0 s for the one that arrived during the burst).
- GPU: memory used 80,627 to 80,629 MiB on GPU 0 and 80,381 to 80,383 MiB on GPU 1 across 150
  samples, so nothing grew. That leaves 1,291 / 1,537 MiB by the measure the stress tool uses
  (total minus used); `nvidia-smi`'s own `memory.free` reads 570 / 816 MiB because the driver
  reserves 722 MiB per GPU. The sampler runs every 10 s and can miss short peaks: the vision
  benchmark above saw 1,237 / 1,221 MiB at the lowest. Temperature at most 70.3 / 68.6 C, power
  at most 252 / 246 W, volatile ECC 0 / 0.
- Engine: `/health` 200 on both ports in all 150 samples; at most 7 requests running and 10
  waiting; KV usage peaked at 51.9%; 54.03M of 58.92M prompt tokens were prefix-cache hits.
- KV tiers: 4.47 GB written from the GPU to the host tier in 8,773 chunks and 4.53 GB on to the
  NVMe tier; 21.3 MB (4 loads, 11,648 prompt tokens) read back. Spill was exercised
  continuously, reload only lightly: active KV never came near full, so nothing had to be
  evicted and fetched back in volume.
- Container not restarted (same id and start time before and after); 18,382 log lines scanned
  since boot, 0 flagged; no token generated for another client during the run.

Caveat seen in the soak, an existing scheduler property and not a change from tonight: when
several cold long prefills are queued at once, later arrivals wait for them in arrival order,
including requests that are almost entirely cached. At the start (four cold prefills, 584K
tokens together) a 684-token image request waited 79 s for its first token and the first
tool-call turns of the 15K and 40K agents took 99 to 100 s. During the burst (six cold 190K
prompts, finished in pairs after 76 to 78 s, 152 to 153 s and 227 to 229 s) eight warm
follow-ups waited 66 to 223 s, two tool-call turns took 75 and 226 s, and a 1-image request
waited 165 s. Total prefill throughput stayed near 4.9K tok/s through it and
nothing failed or timed out. With a single cold prefill in flight the same follow-ups get
their first token in 0.55 to 0.96 s (jitter row above). I did not trace which scheduler limit
produces the pairing; the launcher passes `--max-num-seqs 8`, the cap of 512 and interval 4.

## 3. Wave 2C diagnostics

### 3.1 E1: what is left of the Engram staging gap (0 restarts)

Wave 2B's E1 moved the decode-path Engram staging into one native call (`eio_stage_tables`)
followed by a per-table decode (`_decode_to_staged_rows`). The question was whether the decode
part, (b), is worth fusing into the native call as well (E1d).

- The stager's own progress lines from three boots (4,000 small steps each) give host time
  0.854 / 0.972 / 1.030 ms per step with 27.5% / 49.1% / 56.9% of the rows not in the page
  cache (229,548 of 834,823; 412,903 of 840,519; 467,371 of 821,126). A least-squares line
  through the three is about 2.87 us per missed row on a 0.69 ms intercept. The host has 152 GiB
  of RAM and 98 GiB of page cache against two 94.6 GiB Engram tables, so the misses are
  structural, not a warm-up effect.
- Live py-spy on the worker's main thread (solo decode, 25 s at 250 Hz, 6,132 samples;
  `overnight-final-e1-pyspy-c1.json`): of 58 samples in staging after the synchronization
  point, 41 (70.7%) are inside `eio_stage_tables`, 15 (25.9%) inside `_decode_to_staged_rows`
  (9 in the host-to-GPU copies, 5 in the Triton launch, 1 on the call line), 2 elsewhere. No
  sample landed on the padded-row zeroing.
- py-spy at 250 Hz slowed the engine from 16.43 to 55.06 ms per draft step, so only shares are
  used. Scaled to a step: (b) is about **0.135 ms per step** (15 of 6,132 samples; a binomial
  range of roughly 0.07 to 0.22 ms), (a) about 0.37 ms. Wave 2A's py-spy before E1 gave 0.11 ms
  for (b). Kineto's 0.31 ms is inflated by the profiler.
- E1d can remove at most the Python and launch overhead in (b), about half of it: 0.06 to
  0.07 ms per step, 0.4% of a step.

On the final boot the stager's 20,000-step line reports 0.927 ms (rank 0) and 1.035 ms (rank 1)
of host time per small step (`overnight-final-engram.log`), inside the range above.

**Gate (0.25 ms) not met; E1d was not built.** A warm microbenchmark of (a) is 0.073 ms, so
most of (a) on the live engine is page-cache misses and row probing. More host RAM (enough to
hold both Engram tables, about 190 GiB plus the rest) is the lever for it, not code.

### 3.2 D1: DSpark confidence head (0 restarts)

Read from the engine source that the image runs (`vllm_src`), then checked against live counters.

- `mtp.2.confidence_head` is built (`dspark.py:215`) and its weight is loaded (`:703`), but it
  runs only when `enable_adaptive_verification` is set (`dspark/speculator.py:168-171`). On the
  production path the fused Markov sampler returns before `compute_confidence`, and
  `draft_token_confidence_probs` is allocated and never written.
- Adaptive verification in this engine is a cost-model batch trimmer: it changes the batch
  shape, broadcasts from rank 0 and uses variable-length graphs. It has no threshold knob.
- No metric exports the confidences. The only related one is
  `vllm:spec_decode_num_accepted_tokens_per_pos`. The rejection sampler's call
  (`__call__(logits, input_batch, draft_logits=None)`) has no mask argument.
- A threshold cut needs at least seven patch sites: the fused Markov kernel, a new cross-rank
  MIN all-reduce so both ranks trim alike, the graph key and re-capture, the hot and cold MoE
  masks (layer 39 included), and the rejection sampler.

What the head would have to deliver, from live acceptance and the measured cost of a draft row
(0.81 ms on a 16.49 ms step):

| Acceptance by draft position | Tokens per step | Oracle saving (perfect head) |
| --- | ---: | ---: |
| 0.858 / 0.722 / 0.600 / 0.492 / 0.395 (earlier boot, 21,910 drafts, live mix) | 4.07 | 1.93 rows = 1.57 ms per step (+10.5%) |
| 0.759 / 0.555 / 0.410 / 0.320 / 0.262 (final boot, `sweep_bench` T=0.7) | 3.31 | 2.69 rows = 2.18 ms per step (+15%) |

The break-even survival probability of a draft row is about 0.16 to 0.20, below the acceptance
of every position, so no fixed depth cut helps: only a per-token signal can. For +3% the head
needs at least 91% precision at 50% recall on rejected rows (87.5% at full recall).

**Gate not met.** The head's calibration cannot be measured without the code changes above (it
never executes), and those changes plus parity checks did not fit this wave. Not attempted. If
it is taken up later, the first step is a default-off patch that only logs the head's output
next to the accept/reject outcome; that needs one diagnostic boot and decides the rest.

### 3.3 FITQ cold-MoE wave boundary (one GPU stop, 09:03 to 09:10 UTC)

`tests/bench_waves.py` (new) on real layer 2, rank 0 (244 cold experts), both GPUs, with the
shipped `_fitq_C_best.so` and a candidate built from the same source plus one switch. NT is the
number of distinct cold experts a step touches; a gate-up "unit" is one expert tile of 256 output
rows, 9 units and 4,423,680 bytes per expert per rank.

Kernel attributes from the CUDA occupancy API (identical on both GPUs):

| Kernel (t3 code, 12 planes) | Registers | Dynamic shared memory | CTAs per SM |
| --- | ---: | ---: | ---: |
| gate-up, decode (`gemm_kernel<12,true,8,4>`) | 96 | 35,024 B | 2 |
| down, decode (`gemm_kernel<12,false,8,4>`) | 95 | 35,024 B | 2 |
| gate-up and down, prefill | 128 | 39,568 B | 2 |
| decode kernels rebuilt with `__launch_bounds__(256, 3)` | 80 / 79 (0 spills) | 35,024 B | 3 |

Shipped library, 6 rows (solo decode shape), GPU with 124 SMs; times in us:

| NT | Gate-up units | Gate-up | Gate-up GB/s | Down | Whole call |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 108 | 45.5 | 1,167 | 23.8 | 83.9 |
| 18 | 162 | 75.7 | 1,052 | 33.8 | 123.8 |
| 24 | 216 | 76.7 | 1,385 | 42.9 | 134.3 |
| 27 | 243 | 79.2 | 1,508 | 50.1 | 144.8 |
| 28 | 252 | 109.6 | 1,130 | 51.0 | 175.8 |
| 32 | 288 | 110.9 | 1,277 | 60.2 | 186.7 |
| 36 | 324 | 111.9 | 1,423 | 60.7 | 188.5 |

On the 128-SM GPU the step is one expert later (80.4 us at NT=28, 108.2 us at NT=29). At 24 rows
(c=4 shape) NT 48 / 72 / 96 / 120 take 252 / 365 / 436 / 543 us for the whole call, with gate-up
reaching 1,619 to 1,624 GB/s at NT=96. A 1,024-row prefill call over all 244 experts takes 1.79
ms (gate-up 1,078 GB/s, down 802 GB/s). The three helper kernels take about 5 us each at 6 rows.

What the staircase is:

- Gate-up time follows the number of units on the most loaded SM, not the number of loop trips:
  about 44 us with one unit per SM (up to 124 units, NT up to 13), about 77 us with two (NT 14
  to 27), about 105 to 110 us with three. The cliff at NT 27 to 28 is 243 to 252 units crossing
  the 248-CTA grid.
- So the 70 to 80 us level that holds 82% of production's solo gate-up launches
  (`OVERNIGHT_PROFILE.md` section 3) is the two-units-per-SM level, not "three waves", and
  Wave 1's inference that split-K could move those launches down a level for about 0.9 ms per
  step does not hold: any step that touches 14 or more cold experts has more units than SMs.
  Production's NT, from the Wave 1 histogram of 4,680 launches: about 10% at 13 or fewer, 27% at
  14 to 20, 50% at 21 to 24, 7% at 25 to 27, 5.5% at 28 to 31, 0.4% above.
- A second CTA on an SM adds about 14% throughput (one unit alone 44 us, two together 77 us),
  and a third adds none: the best rate seen is 1.54 to 1.62 TB/s with two CTAs per SM and 1.56
  to 1.63 TB/s with three. That is about 78% of the A100's nominal 2.04 TB/s, and it is the
  ceiling for this kernel on this GPU.

Knob sweep on the shipped kernels (NT 24 / 28 / 32 / 36, every output bit-equal to the default):
a gate-up grid of one CTA per SM is slower (88.6 us at NT=24, 129.7 at NT=28); three or four
per SM, `split_max` 1 / 2 / 4, a down grid of three per SM and `split_dn` 2 / 4 all land within
2.5 us of the default. No knob setting is a gain.

Candidate: the same source with the decode kernels also compiled at 3 CTAs per SM, selected by
`FITQ_DECODE_CTAS=3` (default 2, the shipped behavior). Built on the server as
`work/modcall-fitq-20261218/build/_fitq_C_w2c.so` (sha256 `f83b0dfdbea1...`).

| Check | Result |
| --- | --- |
| Candidate at 2 CTAs per SM against the shipped library | within 0.6% on all 17 shapes, both GPUs |
| Candidate at 3 CTAs per SM, 6 rows | whole call -1.0% to -4.5%, except NT=24 (+1.7% and +2.6%) and NT=25 on the 128-SM GPU (+1.6%); the NT=28 cliff stays (109.6 to 105.4 us) |
| Candidate at 3 CTAs per SM, 24 rows | NT=48 +3.6% / +4.3%, NT=72 -5.4% / -5.3%, NT=96 +1.1% / +1.8%, NT=120 -4.6% / -2.7% |
| Candidate at 3 CTAs per SM, prefill | 0.0% / -0.2% (prefill kernels unchanged) |
| Bit parity against `_fitq_C_best.so` | 34 of 34 cases identical on each GPU, at both settings; deterministic, CUDA-graph replay identical |
| `tests/test_fitq_conformance.py` | pass with `FITQ_DECODE_CTAS=3` and with the default; 144 kernel-against-oracle cases, worst relative error 1.79e-03 fast path, 2.03e-03 general (bar 3e-03) |
| `tests/bench_hillclimb.py` gate | pass for both |

Weighted by production's NT distribution, 3 CTAs per SM is worth 0.03 to 0.13 ms per solo
step (0.2% to 0.8%), and it is slower at NT=24, the most common solo value, and at two of the
four c=4 shapes. **That fails the acceptance for this wave (a clear solo win with no regression
above 1%), so it is not in production**: `_fitq_C_sw4.so` was not installed under `fitq/`, no
`-sw5` image was built, and the source change stays in the repository behind its default-off
switch.

What is left, honestly: at the 1.6 TB/s ceiling a perfectly balanced gate-up would take
bytes / 1.6 TB/s, which for production's NT mix is about 18 us less per launch than now, about
0.7 ms per step over 39 layers, at zero overhead. Reaching for it means splitting units below
256 rows and balancing parts across SMs (a work queue, a larger split-K parts buffer in the
shared workspace, and a reduction pass per split). My estimate for what that would realize is
0.2 to 0.3 ms per step; it was not built or measured, the levers that could be measured tonight
returned 0 to 0.13 ms, and none of it reaches the 0.4 ms gate on evidence. Larger gains need
fewer bytes per expert (a format change) or fewer cold experts per step (a model change), both
out of scope.

### 3.4 Vision: why eight images cost four tower passes (documentation only)

The scheduler encodes only the images that overlap the current 512-token prefill chunk
(`v1/core/sched/scheduler.py:2200-2207`); the runner and `embed_multimodal` already batch
whatever they are handed. One 1024x1024 image is 653 tokens, so eight images arrive over four
or more chunks. The tower's all-reduces are row-parallel layers whose payload (about 11.2 MB)
is above the 8 MiB limit of the custom all-reduce, so they go through NCCL. Batching all images
of a request into one tower pass needs a scheduler lookahead, changes results in the last bits
(batch shape) and raises peak activation memory on GPUs that have 1.2 GiB free at the worst
moment. `--mm-encoder-tp-mode data` (V3) was measured in Wave 2A and not adopted. Not trivial,
so not attempted; the tower internals were inferred from the blueprint, not read from source.

## 4. Ledger: kept and rejected

### Before the overnight waves (2026-12-19 sweep to the 2026-12-20 sprint)

Quoted from `SWEEP_RESULTS.md`, `LONGCTX_RESULTS.md`, `BALANCE_RESULTS.md` and
`OPT_SPRINT_RESULTS.md`; listed so the progression table can be read.

| Item | Verdict | Number |
| --- | --- | --- |
| Fastpack weight loading | kept | boot 789 s to 261 s |
| JIT cache warm-up | kept | boot 261 s to 147 s |
| `KV_RESERVE_SCALE=0.75`, `MAX_BATCHED=1024`, `MAX_MODEL_LEN=327680` | kept | GPU KV 274,185 to 1,284,299 tokens (`-sw2`) |
| `--long-prefill-token-threshold 512` | kept | follow-up first token under a cold prefill 62.9 to 104.4 s down to 0.4 to 1.0 s |
| Image `-sw3`: fast Engram staging, 2x indexer workspace, logits 256 MB, `--prefill-schedule-interval 4`, generation-config defaults 0.7 / 0.95 | kept | cold prefill 2.2K to 5.6K tok/s; GPU KV 1,563,032 |
| Tool-call patch | kept | `toolcall_live_check.py` 4 of 4 |
| DSpark k=6 | rolled back | 18.29 / 18.01 ms per step |
| `fp8_ds_mla` KV | rejected | did not boot |
| `ENGRAM_IO_THREADS=8` | rejected | regression |
| `MAX_BATCHED=1536`, 400K context | rejected | see `BALANCE_RESULTS.md`, `LONGCTX_RESULTS.md` |
| Probabilistic draft sampling | not adopted | see `OPT_SPRINT_RESULTS.md` |

### Wave 1 (`OVERNIGHT_PROFILE.md`): profile, no production change

| Item | Verdict | Number |
| --- | --- | --- |
| Decode step breakdown | finding | 17.2 ms solo: FITQ cold MoE 4.28 ms, GPU idle 3.52 ms (profiled), dense Marlin linears 2.43 ms |
| PR #72729 (parallel tokenization) | not ported | `/tokenize` takes 0.46 to 0.56 s at 299,363 tokens; a port saves about 0.4 s of a 55 s cold request |
| Patch #11, `repetition_penalty` 1.03 with `repeat_last_n=128` | candidate, not a default | greedy 16K loops 0 of 9 (4 of 9 without); 300K 2 of 3 fully correct, 56 of 57 fields |
| Patch #11, `repetition_penalty` 1.05 | rejected | 300K 0 of 3: all three reviews failed their format, two ran to the 20,000-token cap |

### Wave 2A (`OVERNIGHT_TRIAGE.md`): triage, no production change

| Item | Verdict | Number |
| --- | --- | --- |
| GPU-idle gap between decode steps | finding | Engram host staging, 1.6 to 2.0 ms solo on an unprofiled engine |
| 300K parity, `-sw3` against `-sw2` | closed | 6 of 8 against 7 of 8, 151 of 152 fields each, 0 loops |
| V3 `--mm-encoder-tp-mode data` | not adopted | costs 26,315 KV tokens (1,536,717 left); first token unchanged within 4% |
| `--long-prefill-token-threshold 768` | not adopted | cold 150K prefill under load 22% sooner; a 2K / 4K / 8K newcomer waits 2.1 / 4.0 / 8.1 s against 1.1 / 2.0 / 4.1 s |

### Wave 2B (`SW4_AB_RESULTS.md`): image `-sw4`

| Item | Verdict | Number |
| --- | --- | --- |
| E1 decode-path Engram staging | **kept, live** | -0.83 ms per step solo at T=0.7, -0.76 ms greedy, c=4 +8.2%; bit-identical |
| V1 vision prefetch | **kept, live** | first token -14 / -51 / -85 ms at 1 / 4 / 8 images; bit-identical |
| V2 preprocessing pool | **kept, live** | first token about -8 / -63 to -90 / -134 to -144 ms at 1 / 4 / 8 images |
| S3 shared global top-k | rejected (KV) | -0.11 to -0.27 ms per step for 22,526 KV tokens |
| S4 one-shot all-reduce | rejected | -0.03 ms solo, -0.16 ms greedy: no clear live gain |
| S1 grouped FP8 `wo_a` | rejected | GPU KV 2,229,760 tokens, but +1.01 ms per step and c=4 -4.7% |
| S2 FP8 GEMV hybrid | rejected | -0.41 ms per step, needs the 618 MiB per GPU that only S1 frees |

### Wave 2C (this report)

| Item | Verdict | Number |
| --- | --- | --- |
| E1d native decode of staged rows | not built (gate) | target is 0.135 ms per step, removable part about 0.06 to 0.07 ms |
| D1 confidence-head draft trimming | not built (gate) | oracle +10.5% to +15%, but the head never runs; at least 7 patch sites |
| FITQ 3 CTAs per SM (`FITQ_DECODE_CTAS=3`) | built, bit-identical, not adopted | 0.03 to 0.13 ms per step solo; up to +4.3% slower at c=4 shapes |
| FITQ grid and split-K knobs | no gain | within 2.5 us of the default at every setting |
| FITQ sub-unit balancing | not built | ideal 0.7 ms per step at zero overhead; estimate 0.2 to 0.3 ms |
| Vision tower batching | documented | needs a scheduler lookahead; not bit-identical |
| `tools/overnight_soak.py`, `tests/bench_waves.py` | new tools | used for sections 2 and 3.3 |
| Final validation of `-sw4` | done | section 2 |

## 5. Optional 1-line decisions for Alex

None of these is enabled. Each is one change in
`/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env` (or one request field)
and, where it needs a restart, one `tools/sweep_window.sh` window.

1. **S3, shared global top-k.** Add `VLLM_DSV41_SHARE_GLOBAL_TOPK=1` to `EXTRA_ENV` (the measured
   set is `serve/sweep-envs/sw4-final.env`). Buys 0.11 to 0.27 ms per decode step for 22,526
   GPU KV tokens: 1,540,506 left, above the 1,500,000 floor. Bit-identical.
2. **S1, capacity mode.** Install `serve/sweep-envs/sw4-w2.env`. GPU KV 2,229,760 tokens (+42.7%)
   at `-sw3` solo speed (17.39 ms per step instead of 16.4 to 16.5). Worth it only if KV capacity
   matters more than 1 ms per step.
3. **Patch #11 for greedy and long-horizon callers.** Per request: `repetition_penalty: 1.03`,
   `repeat_last_n: 128`. Removed every greedy reasoning loop in the sample (0 of 9 against 4 of
   9) and kept the 300K review shape (2 of 3 fully correct, 56 of 57 fields). `1.05` fails: it
   broke the long structured review in 3 of 3 (two ran to the 20,000-token cap). Not a server
   default; tonight's 8 of 8 at T=0.7 without a penalty says sampled requests do not need it.
4. **`--long-prefill-token-threshold 768`.** A cold 150K prefill under load finishes about 22%
   sooner; a 2K to 8K prompt arriving during it waits twice as long (2.1 / 4.0 / 8.1 s against
   1.1 / 2.0 / 4.1 s). A preference between long-context throughput and newcomer latency.
5. **Two ops hygiene diffs, written up in `OVERNIGHT_TRIAGE.md` section 5, not applied** (this
   campaign did not edit units, `deepseek_autorecover.py` or `switcher.py`):
   - `deepseek_autorecover.py`: the fingerprint hashes the retired A4NX launcher; it should hash
     `run_deepseek_hosted_fitq.sh` and `deepseek_hosted_fitq.env`, so the `config_changed`
     guard can fire for the changes that are actually made.
   - `switcher.py:252-258`: the start-up health probe uses `reasoning_effort: 'low'` at
     temperature 0, which can loop to the cap and set the router's fault; `reasoning_effort:
     'none'` removes that.

Not a one-line change, for the record: host RAM. The remaining Engram staging time is page-cache
misses on two 94.6 GiB tables with 98 GiB of page cache (section 3.1).

## 6. Production state and rollback

Live overrides file `/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env`,
identical to `serve/sweep-envs/opt-sw4.env`; settings lines:

```
IMAGE=vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4
MAX_BATCHED=1024
MAX_MODEL_LEN=327680
KV_RESERVE_SCALE=0.75
EXTRA_ENV="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT=2 VLLM_DSV41_ENGRAM_FASTIO=1 VLLM_DSV41_ENGRAM_FASTIO_MODE=buffered VLLM_DSV41_ENGRAM_FASTIO_THREADS=32 VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM=1 VLLM_DSV41_ENGRAM_FASTIO_READAHEAD=1 VLLM_DSV41_ENGRAM_FASTIO_DECODE=1 VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1 VLLM_DSV41_MM_PREPROCESS_POOL=1"
EXTRA_VLLM_ARGS='--long-prefill-token-threshold 512 --prefill-schedule-interval 4 --override-generation-config {"temperature":0.7,"top_p":0.95}'
```

Rollback images `-sw2` (`50eb21eefc0f`), `-sw3` (`d34827e526ca`) and `-sw4` (`98c1a36182b5`)
and `fitq/_fitq_C_best.so` (`cc2bdb1ae8a8`) are untouched. Rollback to `-sw3`, on the serving
host (about 4 minutes of downtime):

```
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
WAIT_IDLE_S=300 SKIP_BENCH=1 bash tools/sweep_window.sh sw4-rollback sweep-envs/opt-sw3-all.env
```

Server-side leftovers of this wave, all outside the serving path: the candidate library
`work/modcall-fitq-20261218/build/_fitq_C_w2c.so` (not referenced by any env file), the synced
sources under `work/modcall-fitq-20261218/fitq-c-dsv41/`, `tools/overnight_soak.py` in the sweep
tools directory, and `results/overnight-final-*`. Removed from the
server: `/tmp/overnight-triage/` (14 MB) and `/tmp/overnight-p0-prof/` (74 MB), nothing else.

## 7. What is not established

- That `-sw4` is more accurate than `-sw3` or `-sw2`. Eight seeds on one prompt show no
  regression; they cannot show an improvement.
- The confidence head's calibration (section 3.2), and what sub-unit balancing in the FITQ
  gate-up kernel would realize (section 3.3). Both are estimates.
- The candidate FITQ library on the live engine. It was measured in the kernel benchmark only;
  it never served a request.
- The E1 split in absolute terms: the py-spy run slowed the engine 3.4x, so the 0.135 ms is a
  share scaled to a step, with a wide interval (15 samples).
- Soak length and depth: 25 minutes, with KV usage peaking at 52% and 21 MB reloaded from the
  host tier. It is not a multi-hour stability result and not a test of heavy eviction and
  reload.
- Why warm requests wait behind queued cold prefills (section 2, caveat). Observed and
  reported; the scheduler path was not traced and no setting was tried.
- The `-sw4` and final columns of the progression table differ by boot and run; no A/B stands
  behind the difference between 16.49 and 16.42 ms per step.

## 8. Files

- `OVERNIGHT_OPT_RESULTS.md`: this report.
- `csrc/fitq_fast.cu`, `csrc/fitq_common.h`, `csrc/fitq_moe.cu`: decode GEMM occupancy as a
  template parameter, `FITQ_DECODE_CTAS` (default 2), debug knobs 11 (CTAs per SM) and 15
  (kernel attributes). Default behavior is bit-identical to `_fitq_C_best.so`.
- `tests/bench_waves.py`: occupancy, wave and bandwidth diagnostic (`--save`, `--compare`).
- `tools/overnight_soak.py`: the soak (long sessions, agent sessions with tool calls, cold
  prefills, vision, one burst, 10 s sampler, log scan).
- `serve/sweep-envs/opt-overnight-final.env`: the final configuration, same settings lines as
  `opt-sw4.env`.
- `results/sweep-20261219/overnight-final-fitq/`, `overnight-final-fitq-summary.json`,
  `overnight-final-fitq-diag.{sh,log}`: section 3.3.
- `results/sweep-20261219/overnight-final-e1-pyspy-c1.json`, `overnight-final-fitq-outgoing-engram.log`:
  section 3.1.
- `results/sweep-20261219/overnight-final-queue.{sh,log}` and the `overnight-final-*` files named
  in section 2.

## 9. Post-review promotion and ops hygiene (2026-12-20 14:14 to 14:25 UTC)

Approved and applied after the morning review:

1. **Ops hygiene (`deepseek_autorecover.py` and `switcher.py`):**
   - `/home/alex/dsv41-a100-qual-20261125/ops/deepseek_autorecover.py` (backup `.bak-pre-fitq-fingerprint-20261220`): `Host.fingerprint()` now hashes the unit text, `scripts/run_deepseek_hosted_fitq.sh`, `scripts/deepseek_hosted_fitq.env`, and `fitq/*` (`_fitq_C_best.so`). `test_deepseek_autorecover.py` passed 34/34.
   - `/home/alex/strata-deepseek-test-20261024/reliability-optimization-20261025/apps-model-router/switcher.py` (backup `.bak-pre-ready-reasoning-none-20261220`): changed `Services.smoke()` from `reasoning_effort='low'` to `'none'` (keeping `temperature=0, seed=1`; verified 3/3 `READY` in 3 tokens, 0 reasoning tokens), and fixed `lifespan()` to call `_set_phase('ready', target_model=ctrl.active)` when attaching to an already-active backend so restarting `llm-router.service` no longer leaves `telemetry.phase='idle'` (which would block `deepseek_autorecover`). Restarted `llm-router.service` cleanly without touching `deepseek-hosted.service`.
2. **S3 promoted live (`serve/sweep-envs/sw4-final.env`, mirrored in `opt-overnight-final.env`):**
   - Added `VLLM_DSV41_SHARE_GLOBAL_TOPK=1` via `tools/sweep_window.sh prod-sw4-s3` (`ROLLBACK_ENV=sweep-envs/opt-sw4.env`).
   - Booted healthy in **197 s**; live logs confirm `E1 + S3 + V1 + V2` active on both TP ranks, GPU KV **1,540,506 tokens** (`4.70x` of 320K), 0 flagged log errors, volatile ECC `0 / 0`, router `:8012` `phase: ready`, and `deepseek_autorecover.py` automatically recorded the new invocation (`080b4d41797e42e2bca97deb0de15173`) and updated fingerprint (`a54f85731a15`).
