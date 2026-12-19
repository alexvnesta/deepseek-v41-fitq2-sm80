# FITQ DeepSeek production sweep: results (2026-12-19)

Branch `sweep-20261219` (not pushed). Phase 1 detail is in `SWEEP_PREP_REPORT.md`; raw boot,
bench and stress files for every window are in `results/sweep-20261219/`.

## Outcome

Production is serving `deepseek-v4.1-flash` on `:18141` from the committed launcher defaults, with
no overrides file. Checked at 18:54 UTC after the last restart: engine and router (`:8012`) health
200, unit active, 0 uncorrected and 0 corrected volatile ECC errors on both GPUs, no errors or
tracebacks in the container log.

| | Before (14:00 UTC boot) | After (18:43 UTC boot) |
| --- | --- | --- |
| Image | `vllm-dsv41-fitq:0.35.0-sm80-vo1` | `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2` |
| Cold boot, container start to ready | 789 s | 148 s |
| FITQ packing + weight processing | 579 s | 29 s |
| "Model loading took" | 620.7 s | 65.2 s |
| init engine (profile, KV, warmup) | 136.3 s | 54.0 s |
| JIT kernel warmup / TileLang compiles | 44 s / 24 | 1.1 s / 0 |
| Kernels JIT-compiled during inference | 6 | 0 |
| GPU KV cache | 274,185 tokens (1.05x) | 521,256 tokens (1.99x) |
| Solo decode, pooled, T=0.7 | 190.8 tok/s | 184.9 / 185.2 tok/s |
| Solo decode, pooled, greedy | 202.1 tok/s | 193.3 / 190.9 tok/s |
| Time per draft step (T=0.7 / greedy) | 17.32 / 17.06 ms | 17.47 / 17.38 ms |
| Tokens per draft step (T=0.7 / greedy) | 3.31 / 3.46 | 3.24 / 3.34 |
| Cold prefill, 29.8K tokens | 6,838 tok/s | 6,724 / 6,746 tok/s |
| Warm prefix hit TTFT | 0.22 s | 0.17 s |
| c=4 aggregate decode | 417 tok/s | 410 / 403 tok/s |
| DSpark | k=5 | k=5 |

Decode reading: the "before" column is one clean bench run on a container that had been up for
four hours; the "after" column is two runs on a fresh boot. Across same-configuration runs today,
pooled tok/s moved by up to about 5% from acceptance variance alone, while time per draft step
repeated within about 1%. Time per step is 1 to 2% higher after than before. W1, which changes
nothing on the decode path, already showed most of that (17.43 / 17.17 ms), so I cannot attribute
it to a patch or rule it out; treat decode speed as unchanged to within 2%.

## Windows

Six restarts, 18:01 to 18:46 UTC, about 20 minutes of engine downtime in total (163 to 299 s each,
stop to healthy). Each row is the configuration of the previous keeper plus one change. Bench
figures are from clean re-runs (`foreign_token_share` under 0.01); see "Measurement notes".

| Window | Change | Boot | GPU KV tokens | ms/step (T=0.7 / greedy) | Cold prefill 29.8K | c=4 agg | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none (no restart) | 789 s | 274,185 | 17.32 / 17.06 | 6,838 tok/s | 417 | reference |
| W1 | image `-sw1`: fastpack; JIT cache on (first fill) | 261 s | 272,670 | 17.43 / 17.17 | 6,884 | 424 | **kept** |
| W2 | image `-sw2`: + JIT warmup patch, warm cache | 147 s | 272,670 | 17.56 / 17.29 | 6,761 | 401 | **kept** |
| W3 | + KV reserve scale 0.75 | 145 s | 521,256 | 17.40 / 17.21 | 6,787 | 417 | **kept** |
| W4b | + `MAX_BATCHED=1024` | 116 s | 914,127 | 17.52 / 17.36 | 5,745 | 397 | rolled back |
| W5 | + DSpark k=6, causal prefix 5 (at 2,048) | 140 s | 467,025 | 18.29 / 18.01 | 6,741 | 359 | rolled back |
| final | launcher defaults = W3 | 148 s | 521,256 | 17.47 / 17.38 | 6,735 | 407 | production |

### W1: zero-copy FITQ packer — kept

Boot 789 s to 261 s. Both ranks packed 39 layers (54.61 GiB each) in 26 s wall, of which 2.4 s was
the host-to-GPU copy. Pools are byte-identical to the shipped packer (CPU verification, prep
report section 2), and the clean bench matches baseline. Needle recall and the vision request pass.

One open observation: the fastpack log line reports 1.13 GiB of pinned host memory still allocated
by torch per rank after the 2.02 GiB staging buffer is released. That is smaller than the staging
buffer, so the buffer itself was freed; what holds the remaining 1.13 GiB, and whether the stock
image holds the same amount, was not determined.

### W2: persistent JIT caches and warmup coverage — kept

Boot 261 s to 147 s. With the cache filled by W1, TileLang compiles went from 24 to 0, JIT warmup
from 44 s to 1 s, and engine init from 136 s to 46 s. After the full bench (sampled, greedy,
prefill, concurrent, vision) the log has no "JIT compilation during inference" lines; W1 still
had five. Cache size on disk: 79 MB.

### W3: KV reclaim through the reserve scale — kept

GPU KV 272,670 to 521,256 tokens with `VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE=0.75`: the
sizing now reserves the measured 0.96 GiB transient peak instead of 1.28 GiB of allocator growth.
The 1 GiB safety margin in vLLM's formula is untouched.

Memory-pressure check (`tools/sweep_stress.py`: one 175,449-token cold prefill, seven concurrent
12K-token streams, then a vision request, GPU memory sampled every second):

| Run | All requests OK / needle | Peak used, GPU0 / GPU1 | Minimum free, GPU0 / GPU1 | OOM or traceback |
| --- | --- | --- | --- | --- |
| baseline (4 h uptime) | yes / yes | 80,015 / 80,375 MiB | 1,905 / 1,545 MiB | none |
| W3 | yes / yes | 80,569 / 80,665 MiB | 1,351 / 1,255 MiB | none |
| final (same config) | yes / yes | 80,697 / 80,705 MiB | 1,223 / 1,215 MiB | none |

Residual risk: about 0.3 GiB less free GPU memory than before under the same load. The stress run
is one minute at the launcher's concurrency limit, not a multi-hour soak; allocator fragmentation
over days was not tested. If an out-of-memory error ever appears, `KV_RESERVE_SCALE=1` restores
the stock sizing (see Rollback).

### W4b: `--max-num-batched-tokens 1024` — rolled back

GPU KV rose to 914,127 tokens (transient peak 0.76 GiB instead of 0.96 GiB) and the stress check
passed, but cold prefill was 16% slower in both sizes measured:

| Solo cold prefill | 2,048 (final) | 1,024 (W4b) |
| --- | --- | --- |
| 29.8K tokens | 6,724 / 6,746 tok/s | 5,737 / 5,753 tok/s |
| 175K tokens | 6,519 / 6,524 tok/s | 5,492 tok/s (one run) |

That is over the 10% limit set in the prep report, and 521K already clears the 400K target. It
remains a one-line option if GPU-resident KV matters more than cold time-to-first-token:
`MAX_BATCHED=1024` in the overrides file. The 1,024 setting alone (without the reserve scale) was
not run.

### W5: DSpark k=6 with causal prefix 5 — rolled back

| | k=5 (final, same image and KV settings) | k=6, prefix 5 |
| --- | --- | --- |
| Time per draft step, T=0.7 / greedy | 17.47 / 17.38 ms | 18.29 / 18.01 ms |
| Tokens per step, T=0.7 / greedy | 3.24 / 3.34 | 3.38 / 3.51 |
| Pooled solo tok/s, T=0.7 / greedy | 185.1 / 192.1 | 184.7 / 194.5 |
| Per-position acceptance, T=0.7 | 73 / 53 / 41 / 32 / 26% | 72 / 53 / 39 / 30 / 25 / 19% |
| c=4 aggregate | 407 tok/s | 359 tok/s |
| GPU KV | 521,256 tokens | 467,025 tokens |

The sixth position is accepted 19% of the time and each step costs 5% more, so solo throughput is
flat, concurrent throughput drops 12%, and KV shrinks by 54K tokens. Acceptance at positions 1 to 5
is unchanged, so the causal prefix did its job; the extra position just does not pay for itself.

**k=7 was not run.** It adds another, lower-acceptance position at a similar per-step cost, and
every restart interrupts other clients of this server. This is an extrapolation from k=6, not a
measurement. A k=6 arm without the causal prefix was also not run.

## What changed on the server

| Path | Change |
| --- | --- |
| `…/dsv41-a100-qual-20261125/scripts/run_deepseek_hosted_fitq.sh` | Replaced by this branch's `serve/run_deepseek_hosted_fitq.sh` (sha256 `b9d73758…`). Original kept as `run_deepseek_hosted_fitq.sh.bak-pre-sweep-20261219` (sha256 `ae5b44a8…`) |
| Docker images | New tags `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2` (`50eb21eefc0f`, production) and `-vo1-sw1` (`f4b400910fa7`, unused, left in place). `-vo1` and `-sm80` unchanged |
| `…/cache-fitq/jit/50eb21eefc0f/` | New: Triton and TileLang compile caches for the production image (79 MB, regenerable) |
| `/usr/local/libexec/a100-idle-clock.py` | Replaced by `serve/a100-idle-clock.py` (dead Qwen/GLM URLs and branches removed). Original kept as `a100-idle-clock.py.bak-20261219`. Only `a100-idle-clock.service` was restarted; verified 390 MHz after 15 s idle, 1,410 MHz under load, 390 MHz again after |
| `…/work/sweep-20261219/` | New scratch directory: build context, tools, results |

Not changed: the systemd unit and its `10-fitq.conf` drop-in (`Restart=no`, `flock` on
`experiment.lock`), the router, the A4NX launcher `run_deepseek_hosted.sh`, the model directory,
Engram shards, and the L3 KV store. No `daemon-reload` was run. No overrides file is installed.

The launcher's default `docker run` arguments differ from the W3 window's only in the name of the
JIT cache directory (image id instead of `sweep`); this was checked by dry run before the final
restart and then by the final boot.

## Rollback

All paths below are under `/home/alex/dsv41-a100-qual-20261125/`. Restart means
`systemctl --user stop deepseek-hosted; systemctl --user reset-failed deepseek-hosted; systemctl --user start deepseek-hosted`
(the unit allows two starts per 600 s; `reset-failed` clears the counter). No `daemon-reload` is
needed for any of these.

| To undo | Put in `scripts/deepseek_hosted_fitq.env`, then restart |
| --- | --- |
| KV reclaim only | `KV_RESERVE_SCALE=1` |
| JIT cache only | `JIT_CACHE=0` (or delete `cache-fitq/jit/50eb21eefc0f` to rebuild it) |
| Fastpack only | `FITQ_FASTPACK=0` |
| Everything, keeping the new launcher | `IMAGE=vllm-dsv41-fitq:0.35.0-sm80-vo1` and `JIT_CACHE=0` |

Full rollback to the pre-sweep files:

```bash
cd /home/alex/dsv41-a100-qual-20261125/scripts
cp -p run_deepseek_hosted_fitq.sh.bak-pre-sweep-20261219 run_deepseek_hosted_fitq.sh
rm -f deepseek_hosted_fitq.env
systemctl --user stop deepseek-hosted; systemctl --user reset-failed deepseek-hosted; systemctl --user start deepseek-hosted
# idle clock
sudo cp -p /usr/local/libexec/a100-idle-clock.py.bak-20261219 /usr/local/libexec/a100-idle-clock.py
sudo systemctl restart a100-idle-clock
```

The pre-sweep boot takes about 13 minutes. The A4NX rollback is unchanged: remove `10-fitq.conf`
as its header describes.

## Measurement notes

- Another client starts generating on this server within seconds of every boot. The first bench
  of each window therefore ran with 7 to 47% foreign tokens in the engine-wide speculative-decoding
  counters and slower sampled runs. `sweep_bench.py` now reports `foreign_token_share`; every
  figure in the tables above comes from a re-run with a share under 0.01. The contaminated first
  runs are kept in `results/sweep-20261219/` (`*-bench.json` without `rerun`,
  `baseline-bench-run1.json`).
- Tables show the mean of the re-runs where there were two.
- Boot times are container start to "Application startup complete" from `docker logs -t`. All
  boots today read weights from a warm page cache; a boot after a host reboot will add disk time
  for about 109 GiB of FITQ pools.
- `w5-solo-long.json` (5,078 tok/s at k=6) is a single run and may have overlapped other traffic;
  it is not used in the comparison.

## Not done, and what waits for Alex

1. **S4b drafter overlay:** structurally compatible, but it is a model change and a 7.85 GB
   download. Not started.
2. **`--no-swa-bounded-replay` A/B:** a correctness check for #64584 (fix #71845 is not in 0.35.0),
   not a speed item. Not run.
3. **`MAX_BATCHED=1024`:** your call if 914K GPU KV tokens is worth 16% slower cold prefill.
4. **Lower `--max-num-seqs` or `--max-logprobs`:** would free more GPU memory but changes client
   limits. Not tested.
5. **DSpark k=7, per-batch-size k schedule, PLD:** not run (see W5).
6. **Multi-hour soak** of the W3 KV setting, and the origin of the 1.13 GiB of pinned host memory.
7. `-vo1-sw1` can be removed with `docker rmi vllm-dsv41-fitq:0.35.0-sm80-vo1-sw1` once nobody
   needs it; it shares all but one thin layer with production.
