# FITQ DeepSeek long-context evaluation: results (2026-12-19)

Branch `sweep-20261219` (not pushed). Tool: `tools/longctx_eval.py`. Raw result, boot and window
files are in `results/sweep-20261219/longctx-*`.

## Outcome

**Keep `MAX_MODEL_LEN=327680`.** Nothing measured between 262K and 320K is worse than at or below
262K, and four 300K sessions were held in GPU KV at once.

Production was checked at 20:46 UTC after the last restart (20:34:58 UTC): engine (`:18141`) and
router (`:8012`) health 200, both report `max_model_len` 327680, unit active with `Restart=no` and
the flock `ExecStart` unchanged, 0 uncorrected and 0 corrected volatile ECC errors on both GPUs, no
`ERROR`, traceback or OOM line in the container log, no Xid or OOM-kill in the kernel log since
19:00 UTC.

| | Before | After |
| --- | --- | --- |
| `--max-model-len` | 262144 (hardcoded) | 327680 (`MAX_MODEL_LEN` in the overrides file; launcher default stays 262144) |
| GPU KV cache | 914,127 tokens (3.49 requests of 262,144) | 1,284,299 tokens (3.92 requests of 327,680) |
| Overrides file | `MAX_BATCHED=1024` | `MAX_BATCHED=1024`, `MAX_MODEL_LEN=327680` |
| DSH `contextWindow` (Mac desktop, server web) | 262144 | 327680 |
| Mac `model_ready_gate.py` context threshold | 262144 | 327680 |

Three things did not match the brief:

1. **GPU KV tokens are not constant across `max_model_len`.** The brief expected 914,127 at every
   setting. It came up at 1,284,299 with 327680 (twice) and 1,162,139 with 524288. See
   [KV size](#kv-size-changes-with-max_model_len).
2. **`fp8_ds_mla` does not boot on this image**, so that A/B has no quality result. The window
   rolled back by itself.
3. **The Track B ledger task is agentic**, so it does not place 155K tokens in one request. It
   scored 100.0 on FITQ, but it is not evidence about single-prompt quality at 155K.

## What was measured

Every prompt is seeded synthetic text (station log entries that never repeat), so the facts and
questions are identical at every size and only the amount of filler changes. Sizes are prompt
tokens as reported by the engine, within 0.1% of the target.

- **NIAH:** three 7-digit passcode records at depths 0.10, 0.50 and 0.95 in one document. Three
  questions, one per record: the middle one first (cold prefill), then end and start (prefix-cache
  hits). Pass = the reply contains exactly the expected code.
- **Multi-hop synthesis:** 40 reports. One JSON answer with a facility code reached through three
  facts in three reports (project, lead, office, code), the reports whose final audit status is
  RED after three later amendments, and the sum of their final budgets. Asked once with reasoning
  off at temperature 0 ("direct") and three times with reasoning `high` at temperature 0.7,
  seeds 1 to 3 ("think"). Pass = all three fields exact.
- **Instruction adherence:** output-format rules in the system message and a reference code at the
  very start; then filler with decoy codes and, at depth 0.85, a memo describing a different
  format; then a request that does not restate the rules. Pass = the reply is exactly the three
  required lines.
- A 16K control runs for multi-hop and adherence, so a failure of the task itself is not blamed on
  length.

All NIAH and adherence cells are one request at temperature 0. That is one sample per cell, not a
pass rate.

## Results

Engine port, one request at a time unless stated. "Cold" has 0 cached tokens.

### Single-fact NIAH

| Size | Window | Prompt tokens | Start | Middle | End | Cold TTFT | Prefill | Warm TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64K | 262144 | 63,926 | pass | pass | pass | 22.7 s | 2,813 tok/s | 0.31 to 0.34 s |
| 128K | 262144 | 127,982 | pass | pass | pass | 42.9 s | 2,982 tok/s | 0.50 to 0.59 s |
| 256K | 262144 | 255,960 | pass | pass | pass | 80.7 s | 3,172 tok/s | 0.90 to 1.01 s |
| 300K | 327680 | 300,036 | pass | pass | pass | 92.3 s | 3,251 tok/s | 1.10 to 1.12 s |
| 320K | 327680 | 319,973 | pass | pass | pass | 95.7 s | 3,345 tok/s | 0.92 to 1.09 s |
| 500K | 524288 | 499,970 | pass | pass | pass | 193.0 s | 2,590 tok/s | 1.57 to 1.62 s |

18 of 18. Another client was using the engine during the 64K to 300K NIAH requests, and the 500K
request was the first long request after a boot; both make those prefill rates low. The multi-hop and adherence rows below ran alone.

### Multi-hop synthesis

| Size | Window | Think (3 seeds) | Direct: code / RED list / sum | Cold TTFT | Prefill | Think decode | Think output |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16K (control) | 262144 | 3 of 3 | yes / no / no | 4.4 s | 3,683 tok/s | 200 to 229 tok/s | 781 to 985 tokens |
| 150K | 262144 | 3 of 3 | no / yes / no | 41.9 s | 3,584 tok/s | 206 to 233 tok/s | 1,224 to 1,716 |
| 250K | 262144 | 3 of 3 | no / no / no | 71.6 s | 3,491 tok/s | 204 to 219 tok/s | 1,063 to 1,911 |
| 300K | 327680 | 3 of 3 | no / no / no | 87.2 s | 3,438 tok/s | 202 to 216 tok/s | 1,252 to 1,922 |
| 320K | 327680 | 3 of 3 | yes / no / no | 93.4 s | 3,428 tok/s | 199 to 214 tok/s | 1,167 to 1,571 |
| 500K | 524288 | 3 of 3 | no / yes / no | 149.0 s | 3,357 tok/s | 192 to 213 tok/s | 1,067 to 1,569 |

With reasoning on: 18 of 18 here, and 26 of 26 over every sampled reasoning request of the day
(the 16K control ran 11 times).

Without reasoning the task fails at every size, including the control, so it says nothing about
320K against 262K:

- The budget sum was wrong in 19 of 19 direct requests.
- The three-hop facility code was right in 12 of 12 direct requests at 16K and in 1 of 7 at 150K
  and above (wrong twice at 150K, twice at 250K, at 300K and at 500K; right at 320K). At 150K,
  250K and 500K the reply was the code of another project lead's office. This loss happens between
  16K and 150K, inside the window production already had.

### Instruction adherence

| Size | Window | Exact three lines | Cold TTFT | Prefill | Decode |
| --- | --- | --- | --- | --- | --- |
| 16K (control) | 262144 | pass | 4.4 s | 3,627 tok/s | 241 tok/s |
| 150K | 262144 | pass | 44.3 s | 3,383 tok/s | 188 tok/s |
| 250K | 262144 | pass | 72.1 s | 3,470 tok/s | 226 tok/s |
| 300K | 327680 | pass | 88.6 s | 3,386 tok/s | 197 tok/s |
| 320K | 327680 | pass | 94.5 s | 3,385 tok/s | 201 tok/s |
| 500K | 524288 | pass | 154.2 s | 3,242 tok/s | 177 tok/s |

6 of 6. No reply used the format from the memo.

### Speed

Undisturbed cold prefill is flat at 3.1K to 3.7K tok/s from 16K to 500K, so cold time to first
token is close to 29 s per 100K prompt tokens: about 88 s at 300K, 94 s at 320K, 150 s at 500K.
A prefix-cache hit answers in about 1 s at 300K to 320K and 1.6 s at 500K. Decode is about
200 tok/s at every size.

`SWEEP_RESULTS.md` reports 5,745 tok/s cold prefill for this `MAX_BATCHED=1024` setting on a 29.8K
prompt made of one repeated sentence. This eval's non-repeating text never exceeded 3.7K tok/s.
The difference was not investigated.

### Several sessions at once (327680 window)

| Run | Result | Detail |
| --- | --- | --- |
| 3 cold 300K prompts sent together | 3 of 3 | Prefilled one after another: TTFT 87.6 s, 175.4 s, 262.3 s; 3,441 tok/s aggregate; peak KV in use 24% |
| 4 cold 300K prompts sent together | 4 of 4 | TTFT 87.2 s, 174.3 s, 261.0 s, 347.1 s; 3,466 tok/s aggregate; peak KV in use 24% |
| 4 follow-ups on those 4 sessions, sent together | 4 of 4 | 1,203,072 of 1,203,428 prompt tokens served from GPU KV; TTFT 1.1 to 1.5 s; 4 requests running; 56 to 87 tok/s per stream, 167 tok/s aggregate; peak KV in use sampled at 79% |

GPU memory used stayed at 80,083 and 80,521 MiB through all three runs. So four 300K sessions
(1.2M tokens) fit in GPU KV together and decode together. The engine does not prefill long prompts
in parallel: the fourth of four waits about 4.3 minutes longer than the first.

`tools/sweep_stress.py` on the final boot (175K cold prefill, seven side streams, one image):
all requests finished, needle quoted, at least 1,371 MiB free on each GPU, no log errors.

### Through the router (final boot)

320K NIAH and 320K adherence sent to `:8012`: 4 of 4, cold TTFT 110.0 s (first long request after
the boot) and 97.5 s.

### Track B `v4_longctx_state_amendment_ledger`

Run once on FITQ at 327680 through the router and the Mac tunnel with the DSH runner, effort
`high` (`local-llm-bench`, slug `deepseek-v4.1-flash-fitq-1214-high-longctx320k` under
`results_fitq_1214/`). The rest of Track B was not run.

| | FITQ production | Official API 1214 (existing result) |
| --- | --- | --- |
| Score | 100.0, 6 of 6 checks | 100.0 |
| Wall time | 275.8 s | 83.9 s |
| Steps / tool calls | 20 / 23 | 14 / 18 |
| Output tokens | 43,111 | 22,009 |

The agent reads the 48-document corpus with tools over 20 steps (29,545 input and 932,352
cache-read tokens in total, about 48K per step), so no single request holds 155K tokens.

## KV size changes with max_model_len

| `MAX_MODEL_LEN` | Boots | Consumed (weights + non-torch) | Free after warmup | KV blocks | GPU KV tokens | Requests of that length |
| --- | --- | --- | --- | --- | --- | --- |
| 262144 | 18:25, 19:05 | 74.75 GiB | 2.75 / 2.76 GiB | 9,070 | 914,127 | 3.49 |
| 327680 | 19:43, 20:34 | 74.42 GiB | 3.09 / 3.11 GiB | 12,201 | 1,284,299 | 3.92 |
| 524288 | 20:17 | 74.62 GiB | 2.88 / 2.90 GiB | 10,305 | 1,162,139 | 2.22 |

Same image, `MAX_BATCHED=1024` and reserve scale 0.75 in every row. Each value repeats exactly at
its own setting. Two effects are visible in the boot logs: the memory the engine holds after its
profiling pass differs by up to 0.33 GiB per GPU, which moves the block count by a third, and the
token estimate per block rises with request length (100.8 tokens per block at 262144, 105.3 at
327680, 112.8 at 524288). Why the held memory differs was not established. The transient reserve
(0.76 GiB) is the same in all three, the engine commits the KV pool at boot, and the runs above
put 1.2M tokens in use with no growth in GPU memory and no error. A multi-hour soak at this KV
size has not been run.

## Failure modes found

None of these is specific to contexts above 262K.

1. **Greedy reasoning loops.** With reasoning on and temperature 0, 4 of 10 requests fell into a
   repetition loop (`D-? D-? D-? ...`) and ran to the output cap with an empty answer: three times
   at 16K, once at 250K, with effort `low` and `high`. At temperature 0.7 the same prompts gave
   26 of 26 correct answers in 775 to 1,922 output tokens. Any client that sends temperature 0
   with reasoning is exposed, at any context size.
2. **Direct multi-hop answers are unreliable** at every size (above).
3. **Long prefills queue.** Covered above; it is the main cost of near-full prompts.
4. **`fp8_ds_mla` cannot be used.** The boot dies in kernel warmup at
   `ampere/quantize.py:568` (`assert kv_cache.shape[-1] == NVFP4_RECORD`): the sm80 decode path
   only handles the NVFP4 record.
5. **Over-window prompts are refused cleanly**, not truncated: a 300,038-token prompt on the
   262144 engine returned HTTP 400 ("maximum context length is 262144 tokens"). No request in
   this eval showed a gap between the tokens counted beforehand and the tokens the engine ran.
6. `reasoning_effort` accepts `low`, `high`, `xhigh`, `max` or an integer; `medium` is a 400.

## Restart windows

All through `tools/sweep_window.sh`: `systemctl --user stop`, `reset-failed`, `start`; no `pkill`,
no `daemon-reload`, no unit edit. Each window waited for zero requests in flight first.

| UTC | Change | Container start to ready | Healthy after | GPU KV tokens | Volatile ECC |
| --- | --- | --- | --- | --- | --- |
| 19:43 | 262144 to 327680 | 135 s | 168 s | 1,284,299 | 0 |
| 20:17 | 327680 to 524288 (500K arm) | 138 s | 152 s | 1,162,139 | 0 |
| 20:31 | `fp8_ds_mla` A/B at 327680 | failed in warmup | rolled back | none | 0 |
| 20:34 | rollback to 327680 (final) | 130 s | 172 s | 1,284,299 | 0 |

The engine was down three times: about 3 minutes, 3 minutes, and 6 minutes (the failed A/B and
its rollback). `deepseek-autorecover` is live; it logged the failed A/B as "never observed healthy"
and took no action, and it treated the stops as operator stops.

## What changed

- `serve/run_deepseek_hosted_fitq.sh` (installed on the server): `MAX_MODEL_LEN` (default 262144,
  refused unless a whole number) and `KV_CACHE_DTYPE` (default `fp8`) replace the hardcoded values.
- Server overrides file `scripts/deepseek_hosted_fitq.env` = `serve/sweep-envs/longctx-320k.env`.
- `tools/longctx_eval.py` (new), `serve/update_dsh_profile_context.py` (new).
- `tools/sweep_window.sh`: `ROLLBACK_ENV`, `WAIT_IDLE_S`, `SKIP_BENCH`, `EXPECT_KV_TOKENS`. A failed
  boot can now roll back to a named overrides file, which matters while production itself runs
  with one.
- DSH profiles and the Mac readiness gate, as in the first table. Running DSH processes
  (`dsh-web` on the server, the Mac app) were not restarted; they read the new value when they
  next start.

Backups:

| File | Backup |
| --- | --- |
| Server `scripts/run_deepseek_hosted_fitq.sh` | `.bak-pre-longctx-20261219` |
| Server `scripts/deepseek_hosted_fitq.env` | `.bak-pre-longctx-20261219` |
| Server `~/.dsh/profiles/web/cordis.patch.yml` | `.bak-pre-longctx320k-20261219` |
| Mac `~/.dsh/profiles/desktop/cordis.patch.yml` | `.bak-pre-longctx320k-20261219` |
| Mac `~/.local/lib/local-model-boot/model_ready_gate.py` | `.before-longctx-320k-20261219` |

Rollback to 262144, on the server:

```
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
SKIP_BENCH=1 bash tools/sweep_window.sh back-to-262k \
  /home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env.bak-pre-longctx-20261219
```

Then restore the two profile backups and the gate backup. The gate refuses a 262144 engine until
that is done.

500K on request: run the same script with `sweep-envs/longctx-500k.env` and
`ROLLBACK_ENV=sweep-envs/longctx-320k.env`, then again with `longctx-320k.env` to return. At
524288 the GPU KV holds 2.22 requests of full length.

## Not covered

- Real documents or code at 300K. All filler is synthetic prose.
- Long generations from a 300K context. The longest output here was 1,922 tokens.
- More than one sample per cell for NIAH and adherence.
- A soak at the 1.28M-token KV size, and the reason KV size moves with `max_model_len`.
- `SWEEP_RESULTS.md` still describes production as running without an overrides file at 521,256 KV
  tokens. The `MAX_BATCHED=1024` overrides file was already installed (19:05 UTC boot) when this
  work started; that file was not edited here.
- The `deepseek-autorecover` config fingerprint covers `run_deepseek_hosted.sh`, not the FITQ
  launcher or the overrides file, so an automatic restart would start whatever overrides file is
  installed at that moment. Seen while checking restart safety; not changed.
