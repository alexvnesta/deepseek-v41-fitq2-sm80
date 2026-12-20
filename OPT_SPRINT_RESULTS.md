# FITQ DeepSeek optimization sprint: results (2026-12-20 UTC)

DeepSeek-V4.1-Flash-1214 production stack on `ubuntuserver.local` (dual A100 80GB, TP=2).
Branch `sweep-20261219` (not pushed). Raw files: `results/sweep-20261219/opt-*`. Phase 1 changed
launch flags only (image `-sw2`); Phase 2 added image `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3`
(`serve/Dockerfile.sw3`). Work ran from about 02:13 to 04:20 UTC.

## Outcome

**Production runs image `-sw3` with `serve/sweep-envs/opt-sw3-all.env` since 03:45 UTC.**
Engine and router answer 200, the container log has no OOM, ERROR or Traceback line, volatile
ECC counters are 0 on both GPUs, the unit still has `Restart=no` and starts under `flock`.

| | Baseline (point E, `-sw2`) | Now (`-sw3`, all winners) |
| --- | --- | --- |
| GPU KV cache | 1,284,299 tokens | **1,563,032 tokens (+21.7%)** |
| Real-code prefill, first touch after a boot, 30K / 150K | 2,234 / 2,265 tok/s | **5,607 / 5,624 tok/s** |
| Real-code prefill, rows in page cache, 30K / 150K | 3,563 / 3,568 tok/s | **5,918 / 5,695 tok/s** |
| Cold 300K prompt, time to first token | 113 to 121 s first touch | 97 s first touch, **55 s** with rows in page cache |
| Decode, solo (ms per draft step, tokens per step) | 17.46 ms, 3.32 | 17.20 ms, 3.34 (unchanged) |
| Four concurrent streams | 310 tok/s | 408 tok/s (Phase 1A: 390) |
| Two streams decoding while another session cold-prefills | 14.9 tok/s, 219 ms between chunks (with the cap, Phase 1A) | **60.8 tok/s, 23 ms p50** (150K cold prompt) |
| New turn on a warm session during that prefill | 0.4 to 1.0 s (8 turns) | median 0.88 s, 12 of 13 under 1.5 s, one 5.2 s |
| Default sampling when a request omits it | 1.0 / 1.0 | 0.7 / 0.95 |
| Stress (`sweep_stress.py`) | pass, 1,809 MiB least free | pass, 1,531 MiB least free |

One result is **not** established: real-code accuracy at 300K. See "Accuracy at 300K" below.

## Phase by phase

Jitter = `concurrency_matrix.py --workload jitter`: two warm 150K sessions decode while a third
session prefills cold. The cold prompt was 280K in Phase 1 and 150K for `-sw3`, so the cold
prefill times of those rows are not comparable; the decode and first-token columns are.

| Window | Change | GPU KV tokens | Prefill 30K / 150K, first touch; hot | Jitter: decode during cold prefill | Jitter: follow-up first token | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| opt-base | point E | 1,284,299 | 2,234 / 2,265; 3,563 / 3,568 | not run (point E, measured earlier) | 0.4 to 1.0 s | baseline |
| opt-p1a | logits budget 256 MB, generation-config override | 1,352,087 | 2,610 / 2,499; 3,619 / 3,550 | 14.9 tok/s, p50 219 ms | 0.91 to 1.16 s (8 turns) | kept |
| opt-p1b | `--prefill-schedule-interval 4`, no cap | 1,352,087 | 150K hot 2,620 (another client active) | 49.0 tok/s, p50 19.1 ms | **100 and 111 s** | rejected |
| opt-p1c | cap 512 and interval 4 | 1,352,087 | 150K hot 2,614 (another client active) | 40.6 tok/s, p50 29.6 ms, p95 280 ms | median 0.94 s; 25 of 29 under 2 s, max 7.6 s | kept |
| opt-p1e | probabilistic draft sampling, `MAX_BATCHED=800` | 1,572,558 | 30K: 2,495; 2,748 | not run | not run | not adopted |
| opt-sw3 | `-sw3`: fast Engram staging, 2x indexer workspace, tool-call fixes, plus p1a and p1c | 1,563,032 | **5,607 / 5,624; 5,918 / 5,695** | **60.8 tok/s, p50 23.2 ms, p95 168 ms** | median 0.88 s; max 5.2 s (13 turns) | live |

Notes on single windows:

- **opt-p1c, cost of the interval.** The 280K cold prefill took 184 s under load (1,522 tok/s)
  against 124 s in opt-p1a. The cold session pays for the other sessions' decode speed.
- **opt-p1e was read short on purpose** (one decode bench, 30K prefill twice) and another client
  was generating during it (foreign token share 0.59), so it is a weak read. Hot 30K prefill at
  800 batched tokens was 2,748 tok/s against 3,563 to 3,619 at 1024 on quieter boots: no sign of
  the more-than-5% gain that would justify the change. Tokens per step with probabilistic draft
  sampling were 3.92 at temperature 0.7, inside the 3.90 to 4.13 measured for the greedy draft
  at the same level of foreign traffic. Neither knob is shown to help; neither is shown to hurt.
- **opt-sw3 boot took 297 s** because a new image id starts with an empty JIT cache (24 TileLang
  compiles). Later boots of the same image should take about as long as `-sw2` (127 to 194 s);
  that was not measured.
- **opt-sw3 memory.** The reclaimed indexer workspace went to the KV pool, so headroom is
  smaller: least free memory in the stress run was 1,531 MiB on GPU 0 (1,809 MiB in opt-p1a),
  and the jitter run peaked at 80,647 MiB of 81,920. No OOM in any run.
- **Fast Engram staging counters** after 20,000 steps on the live engine: read-ahead hit 24.3M
  rows, missed 1.6M (rank 0), host time 2.1 to 2.3 ms per step, no fallback to the shipped
  reader logged.

## Image `-sw3` and bit-exactness

Three patches, each sha256-pinned to the file it edits (`serve/SHA256SUMS.sw3`) and each with a
runtime switch:

| Patch | Switch | State in production |
| --- | --- | --- |
| `patch_engram_fastio` | `VLLM_DSV41_ENGRAM_FASTIO=1`, `_MODE=buffered`, `_THREADS=32`, `_SCALE_RAM=1`, `_READAHEAD=1` | on |
| `patch_indexer_workspace` | `VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT=2` | on |
| `patch_dsv41_toolcalls` (vllm #74951 and #75792) | on by default; `VLLM_DSV41_TOOLARG_GROUNDING=0`, `VLLM_DSV41_TOOLCALL_SLOT_ARGS=0` | on |

Verified on the built image, in a CPU-only container without network:

- `test_engram_fastio.py`: 19 passed, none skipped. It compares the fast path with the shipped
  `DiskEngramStager.stage_step` byte for byte (weight rows, scale rows, row map, decoded rows),
  on a synthetic table with rows straddling pages and on random rows of the real 101 GB shard.
- `test_indexer_workspace.py`: 27 passed. `test_dsv41_toolcalls.py`: 21 passed, each fix with
  its switch on and off.
- The installed `dsv41_engram_fastio.py` has the same sha256 as `serve/dsv41_engram_fastio.py`.

Reader settings come from `tools/engram_io_bench.py`, two copies at once as two ranks read
(`sw3-test/io-bench-{a,b}.json` on the server): per job of 12,288 rows, the shipped loop takes
104 to 110 ms cold and 68 ms hot; buffered with 32 threads takes 25 to 28 ms cold and 1.4 ms hot.
Direct I/O never gets faster than 29 ms, hybrid is uneven, and 64 threads gain under 10% over 32.

Live checks through the router (`:8012`):

- `sampling_default_check.py`, twice: 0.7 / 0.95 on 3 of 4 prompts each time, the fourth
  "unclear" (a different prompt each run); explicit values are respected. Same as Phase 1A.
- `toolcall_live_check.py` (new): two parallel calls with the payload `{"x": 1}` against two
  schemas come back as `{"x": 1}` and `{"arguments": {"x": 1}}`, 4 of 4 (two seeds, with and
  without streaming). The model chooses how it writes the calls, so the exact failing text of
  #75792 is proven by the unit test, not by this request.

## Accuracy at 300K: not established

`realctx_eval.py --task synth`, 300K real-code prompt, reasoning high, temperature 0.7.
Baseline on `-sw2` (BALANCE_RESULTS.md): 8 of 8 runs correct. On `-sw3`:

| Run | Result |
| --- | --- |
| router, seed 1 (the cold prefill request) | **fail: reasoning looped to the 20,000-token cap, no reply** |
| engine, seeds 1 to 5 (new prompt) | 4 pass; seed 4 answered 18 of 19 fields |
| router, seeds 2 to 4 on the looped run's cached prefix | 19 of 19 fields all three; seed 4 failed a review check |

That is 6 of 9 fully correct against 8 of 8 before, with three different kinds of miss. The
difference is not statistically clear (one-sided Fisher p = 0.12) and nothing points at one
feature: the prefix built by the looped request answered 57 of 57 fields afterward, so that
prefill was sound, and the router passes prompt and reasoning effort through unchanged (checked
with cached-token counts). But it is not parity either, and no opt window on `-sw2` ran this
eval, so Phase 1A's logits budget is as untested as the `-sw3` features. **Open item:** run 8
seeds at 300K on `opt-p1a-keep.env` and on `opt-sw3-all.env` (about 10 minutes each), and one
boot with `VLLM_DSV41_ENGRAM_FASTIO_VERIFY` set to compare live reads with the shipped reader.

## Phase 3 note: Morrowmake/vllm-cmp170hx

Read from its public README and `vllm_sm80/envs.py` at tag `dsv41-flash-recipe-1.0.2-plugin`;
nothing from it was run or measured here.

- It serves DeepSeek-V4.1-Flash on sm_80 as a plugin (`vllm_sm80`) plus a short patch queue on
  an exact upstream commit, every speed feature behind a switch that is off by default.
- Decode candidates: `VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE`, `_SPLITKV_DECODE`, `_FUSED_MHC`,
  `_DRAFT_PROLOGUE_FUSED`, `VLLM_DSPARK_ADAPTIVE_DEPTH`.
- Prefill candidates: `VLLM_DEEPSEEK_V41_MOE_PREFILL_TC`, `_PREFILL_SPLIT_REDUCE`,
  `_PREFILL_CE_ALLREDUCE`, `VLLM_AMPERE_SPARSE_MLA_PREFILL_WIDE`.
- Engram: `VLLM_ENGRAM_NATIVE_READ`, `VLLM_ENGRAM_ROW_CACHE_GIB`, `_ROW_CACHE_PRELOAD`,
  `VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER` overlap with `patch_engram_fastio`; compare first.
- Its recipe targets four CMP 170HX cards with EXL3 weights, not FITQ on two A100s, so each
  item needs a port and its own A/B; its engine pins differ from vLLM 0.35.0.

## Backups and rollback

On the server, under `/home/alex/dsv41-a100-qual-20261125`:

- `scripts/deepseek_hosted_fitq.env.bak-pre-opt-20261220T0213Z`: point E, before the sprint.
- `scripts/deepseek_hosted_fitq.env.bak-pre-sw3-20261220T0340Z`: the opt-p1e test file that was
  live just before `-sw3` (not a rollback target).
- `scripts/run_deepseek_hosted_fitq.sh.bak-pre-opt-20261220T0213Z`: the launcher; the live
  launcher is byte-identical to `serve/run_deepseek_hosted_fitq.sh` at this commit.
- Image `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2` is untouched and stays the rollback image.

Roll back to Phase 1A on `-sw2` (the launcher's default image), from
`work/sweep-20261219` on the server:

```bash
ROLLBACK_ENV=sweep-envs/opt-p1a-keep.env WAIT_IDLE_S=300 SKIP_BENCH=1 \
  bash tools/sweep_window.sh rollback-p1a sweep-envs/opt-p1a-keep.env
```

Roll back to point E, the last configuration with a passing 300K accuracy run:

```bash
cp scripts/deepseek_hosted_fitq.env.bak-pre-opt-20261220T0213Z work/sweep-20261219/sweep-envs/point-e.env
cd work/sweep-20261219 && ROLLBACK_ENV=sweep-envs/point-e.env WAIT_IDLE_S=300 SKIP_BENCH=1 \
  bash tools/sweep_window.sh rollback-e sweep-envs/point-e.env
```

Turn one `-sw3` feature off: copy `sweep-envs/opt-sw3-all.env`, delete that feature's entries
from `EXTRA_ENV` (`VLLM_DSV41_ENGRAM_FASTIO*`, or `VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT`; for
the tool-call fixes add `VLLM_DSV41_TOOLARG_GROUNDING=0` or `VLLM_DSV41_TOOLCALL_SLOT_ARGS=0`),
and run `sweep_window.sh` with the copy and `ROLLBACK_ENV=sweep-envs/opt-sw3-all.env`.
`sweep_window.sh` never daemon-reloads and stops only by unit name.

## Files

- `serve/Dockerfile.sw3`, `serve/SHA256SUMS.sw3`, `serve/overlay_patch.py`, the three
  `serve/patch_*.py` with `serve/dsv41_engram_fastio.py`, `serve/engram_fastio.c`, and their tests.
- `serve/sweep-envs/opt-*.env`: every window; `opt-sw3-all.env` is the live overrides file.
  `opt-p1d-lp768-psi4.env` was prepared and not run.
- `tools/engram_io_bench.py`, `tools/engram_pagecache.py`, `tools/sampling_default_check.py`,
  `tools/toolcall_live_check.py`.
- `results/sweep-20261219/opt-*`: boot reports, benches, prefill probes, jitter, stress,
  sampling, tool-call and 300K synthesis records, queue scripts and logs.
