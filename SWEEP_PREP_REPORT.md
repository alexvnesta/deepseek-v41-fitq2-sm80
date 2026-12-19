# FITQ DeepSeek production sweep: Phase 1 prep report (2026-12-19)

> Phase 2 has since run. Outcomes, kept and rolled-back decisions, and the current rollback steps
> are in `SWEEP_RESULTS.md`; this file is the Phase 1 record and plan as written before any restart.

Branch `sweep-20261219` (not pushed). Host `ubuntuserver.local`, 2x A100 80GB PCIe, TP=2.
Everything in this report was done CPU-only. **Production was not restarted or modified in
Phase 1**: the unit, the launcher on the server (`sha256 ae5b44a8…`), `cache-fitq`, the router and
the idle-clock daemon are untouched. New on the server: the scratch directory
`/home/alex/dsv41-a100-qual-20261125/work/sweep-20261219/` and two experimental image tags.

## 1. State of each item

| Item | State after Phase 1 | Evidence |
| --- | --- | --- |
| Zero-copy FITQ packer (`fastpack`) | Built into `-sw1`/`-sw2`; byte-identical on CPU; **not yet booted on GPU** | Section 2 |
| Triton/TileLang cache persistence | Env lines ready; **cross-boot hit unverified** (needs GPU) | Section 3 |
| JIT warmup coverage patch | Built into `-sw2`; **GPU-untested** | Section 3 |
| KV reclaim | Patch built in (inert by default); arithmetic checked against the boot log; **GPU-untested** | Section 4 |
| DSpark causal prefix, k=6/7 | Patch built in (inert by default); 119 unit tests pass in-image; **GPU-untested** | Section 5 |
| min_p (#67061) | Already fixed in vLLM 0.35.0; nothing to do | Section 6 |
| swa_bounded_replay (#64584) | Default on; follow-up fix #71845 is not in 0.35.0; proposed as a later correctness A/B | Section 6 |
| Engram IO threads / row cache | Keep `VLLM_DSV41_ENGRAM_IO_THREADS=0`; no row cache option in this image | Section 6 |
| S4b drafter overlay | Structurally drop-in, but it is a model change and a 7.85 GB download: **waits for Alex** | Section 6 |
| PLD | Multi-day port; out of scope for this sweep | Section 6 |
| `a100-idle-clock.py` tidy | Tidied copy in `serve/`; **not installed** yet | Section 7 |
| `KV_RAM_GIB` | Keep 16 GiB | Section 4 |

## 2. Cold boot: zero-copy FITQ packer

Baseline boot of the running container (started 14:00:58 UTC, `tools/boot_report.py`):

| Phase | Baseline |
| --- | --- |
| Total, container start to "Application startup complete" | 789 s |
| FITQ ext loaded to backends selected (packing + weight processing) | 579 s |
| "Model loading took" | 73.79 GiB, 620.69 s |
| init engine (profile, KV, warmup) | 136.30 s |
| JIT kernel warmup | 43.95 s, 24 TileLang compiles |
| CUDA graph capture | 8 s, 0.80 GiB |
| GPU KV | 274,185 tokens (1.05x of max_model_len) |

`serve/fitq_fastpack.py` replaces the per-expert Python loop in `_pack_fitq_layer_for_tp` with a
precomputed plan, threaded `preadv` straight into one staging buffer, and a single host-to-GPU
copy per layer. `serve/patch_fitq_fastpack.py` wires it into
`models/deepseek_v41/nvidia/fitq_moe.py` (sha256-pinned, `--apply/--check/--revert`).
`VLLM_DSV41_FITQ_FASTPACK=0` selects the shipped packer at runtime without changing images.

CPU verification, in a throwaway container from the production image, TP=2, layers 0, 13 (largest,
304 FITQ experts) and 38, both ranks (`work/sweep-20261219/fastpack/verify_0_13_38.log` on the
server): pool bytes, meta and offsets **identical** to the shipped packer on all checks, both for
the plan alone and for the patched `_pack_fitq_layer_for_tp` end to end. Re-run on layers 37/38
inside both built images: identical.

| Packing time per layer per rank | Shipped packer | fastpack |
| --- | --- | --- |
| Page-cached | 1.4 to 52.8 s | 0.07 to 0.26 s (4 to 8 threads) |
| Page cache dropped (layers 20/21) | not measured | 0.40 to 0.42 s (8 threads) |

The staging buffer (about 2 GiB per rank) is pinned by default (`VLLM_DSV41_FITQ_PACK_PIN=0` makes
it pageable). After the last FITQ layer it is released and torch's pinned host cache is emptied;
the log line reports how much pinned memory torch still holds.

**Expected in W1:** the 579 s phase drops to tens of seconds; total boot in the 200 to 300 s range.
The share of the 579 s that is not packing has not been measured separately, so the total is an
estimate. One log line per rank: `FITQ fastpack: rank r/2 packed 39 layers, …`.

Reproduce the CPU check:

```bash
Q=/home/alex/dsv41-a100-qual-20261125; M=$Q/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3
N=/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia
docker run --rm --network none -e CUDA_VISIBLE_DEVICES= --cpus 10 -v $M:/m:ro --entrypoint python3 \
  vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2 $N/fitq_fastpack.py verify --manifest /m/fitq_t3/manifest.json \
  --ref $N/fitq_moe.py.orig-fitq-fastpack --patched $N/fitq_moe.py --layers 0,13,38 --tp-size 2 --threads 8
```

## 3. JIT caches and warmup

Findings (image inspection plus the production boot log):

- The launcher mounts `cache-fitq` at `/root/.cache`, but Triton 3.8.0 writes to `/root/.triton/cache`
  and TileLang 0.1.12 to `/root/.tilelang/cache`. Both are discarded by `docker run --rm`, so every
  boot recompiles everything. `cache-fitq` holds 52 KB today.
- FlashInfer kernels are ahead-of-time; CuTe DSL has no cache; inductor is unused. Nothing to persist.
- Six Triton kernels compile during inference on the current image (first requests pay for it):
  `_block_scores_kernel`, `_mask_candidates_kernel`, `_fused_mm_input_norm_kernel`,
  `_compute_global_topk_indices_and_lens_kernel`, `_gumbel_sample_kernel`, `_resample_kernel`.

Changes:

- Launcher knob `JIT_CACHE=1` (W1 onward): mounts `cache-fitq/jit/<key>` at `/jit-cache` and sets
  `TRITON_CACHE_DIR=/jit-cache/triton`, `TILELANG_CACHE_DIR=/jit-cache/tilelang`. The path inside
  the container is constant because Triton records absolute cache paths. `<key>` defaults to the
  first 12 hex digits of the image id, so a rebuilt image starts from an empty cache instead of
  loading kernels compiled from other sources. The sweep windows pin `JIT_CACHE_KEY=sweep` so
  `-sw1` and `-sw2` share one cache: the two images differ only in Triton kernel sources, and
  Triton hashes the source into its keys. If either image is rebuilt during the sweep, delete
  `cache-fitq/jit/sweep` first.
- `serve/patch_jit_warmup.py` (image `-sw2`, 7 edits in 4 sha256-pinned files): stops four kernels
  from re-specializing on integer arguments or pointer alignment, and adds a third warmup pass at
  temperature 0.9 so the two sampling kernels compile before the server reports ready. This patch
  is not env-gated; the switch is the image tag.

**Expected in W2 (second boot, warm caches):** init engine from 136 s to roughly 45 to 50 s
(inferred from the baseline warmup and compile timings, not measured), `tilelang_compiles` near 0,
and `jit_during_inference` empty in `boot_report.py` after the bench. TileLang's cross-boot cache
hit is the unverified part.

## 4. KV reclaim

How the extensible KV cache is sized in this image (`v1/worker/extensible_kv_cache.py`):

```
KV = min(requested - non_kv_used, headroom - margin) - max(transient_peak, torch_reserve_growth)
margin = max(1 GiB, 0.75 x peak);  blocks = min over TP ranks
```

Current boot: 2.64 GiB free after weights, peak 0.96 GiB, torch reserve growth 1.28 GiB, so
0.36 GiB of KV = 3,256 blocks = 274,185 tokens. That is about 761K tokens per GiB of fp8 KV
(research note C's 5,291 bytes per token does not apply to the GPU pool).
`--gpu-memory-utilization` is not the binding term. The engine refuses to boot if GPU KV is below
1.0x of `max_model_len` (262,144); the current margin is 5%, so nothing that costs GPU memory
(k=6/7 included) can be tried before KV is reclaimed.

Candidates:

| Window | Change | Expected KV | Risk |
| --- | --- | --- | --- |
| W3 | `VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE=0.75` (`serve/patch_kv_reserve_scale.py`) | reserve term 1.28 to 0.96 GiB (floor is the measured peak), KV about 0.68 GiB, roughly 517K tokens | Less slack for allocator fragmentation; checked with `sweep_stress.py` |
| W4 | `MAX_BATCHED=1024` | Depends on how far the transient peak falls; read from W4's boot log | Slower cold prefill (fewer tokens per step) |
| W4b | Both | Sum of the two effects | Both |

The reserve-scale patch only ever lowers the reserve term to the measured transient peak, never
below it (checked in both images with the boot-log numbers: scale 1.0 gives 0.36 GiB, scale
0.75/0.5/0 all give 0.68 GiB).

Not pursued: `--max-num-seqs` below 8 and `--max-logprobs` reductions change what clients can do
(left for Alex); shrinking CUDA graph capture sizes saves at most part of 0.80 GiB and costs decode
speed at higher concurrency.

`KV_RAM_GIB`: keep 16 GiB. The host has 152 GiB, 66 GiB used and 103 GiB of page cache, and that
page cache is doing work: each Engram shard keeps about 34 of 101.5 GB resident. The NVMe L3 tier
backs L2, so a larger L2 buys little and takes RAM from Engram.

**Win condition for a KV window:** boots, GPU KV at or above 400K tokens, `sweep_stress.py` passes
(all requests complete, needle quoted, no OOM or traceback, both GPUs keep free memory), and
decode tok/s and cold prefill within noise of the previous window (for W4: cold prefill regression
under 10%).

## 5. DSpark k=6/7 with causal prefix

- `ComputeDSparkNoncausalSWAIndicesKernel` lives in `v1/attention/backends/mla/sparse_swa.py:1304`.
  The drafter was trained with block size 5; with k above 5 the extra positions see a window the
  training never produced.
- `serve/patch_dspark_causal_prefix.py` adds `VLLM_DSPARK_CAUSAL_PREFIX=P`: the first P draft
  positions keep a causal end position, `min(prefix_len + P, seq_len)`. It is read once at import
  into a Triton constexpr, is inert when unset, raises at import on an invalid value, and is safe
  under CUDA graphs. 119 unit tests pass inside `-sw2`.
- The image has no `adaptive_k`, but `num_speculative_tokens_per_batch_size: [[start,end,k],…]`
  exists and k=6/7 is accepted by the config parser.

| Window | Config |
| --- | --- |
| W5 | `DSPARK_K=6`, `VLLM_DSPARK_CAUSAL_PREFIX=5`, KV winner |
| W6 | `DSPARK_K=7`, `VLLM_DSPARK_CAUSAL_PREFIX=5`, KV winner |
| optional | `SPEC_CONFIG` with `num_speculative_tokens_per_batch_size [[1,1,7],[2,8,5]]` if k=7 wins solo but loses at c=4 |

Metrics come from `/metrics` deltas over the solo section of `sweep_bench.py`
(`vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total` and the per-position series).
Reference per-position acceptance at k=5 from the research notes: 80.9 / 64.2 / 50.9 / 40.5 / 32.5%
(re-measured in the baseline bench before any window).

**Win condition:** median solo decode tok/s at least 3% above the k=5 run on the same image,
positions 1 to 5 within 1.5 points of the k=5 acceptance, no more than 2 to 3% loss at c=4, GPU KV
still at or above 1.0x.

## 6. Compatibility checks (no GPU needed)

- **min_p (#67061):** the fix is already in vLLM 0.35.0. No patch.
- **swa_bounded_replay (#64584):** on by default; the follow-up fix #71845 is not in 0.35.0.
  A `--no-swa-bounded-replay` A/B is a correctness test with a cold-prefill cost, not a speed win.
  Proposed for after this sweep; not in the six windows.
- **Engram IO threads:** threaded reads are slower than the current inline path when the shards
  are page-cached (`agent-compat/pread_bench.py`). Keep `VLLM_DSV41_ENGRAM_IO_THREADS=0`. There is
  no row cache option in this image.
- **S4b drafter overlay:** same tensor names, shapes and dtypes as the current drafter
  (`agent-compat/s4b-index-delta.json`); it would need a view directory and an index remap. The
  gain is unproven, it is a 7.85 GB download and it changes the model being served. Waits for Alex.
- **PLD:** needs a port of the lookup proposer onto this fork's DSpark scheduler path. Multi-day.

## 7. Housekeeping: `a100-idle-clock.py`

`serve/a100-idle-clock.py` is the server's `/usr/local/libexec/a100-idle-clock.py`
(sha256 `a81a097d…`, original kept in the local gitignored `work/idle-clock/`) with the dead
Qwen and GLM metric/health URLs and branches removed. The DeepSeek JSON-health branch that the A4NX
rollback uses is kept. Install (planned for a quiet moment in Phase 2; no `daemon-reload` needed):

```bash
sudo cp -p /usr/local/libexec/a100-idle-clock.py /usr/local/libexec/a100-idle-clock.py.bak-20261219
sudo install -m 0755 a100-idle-clock.py /usr/local/libexec/a100-idle-clock.py
sudo systemctl restart a100-idle-clock && systemctl is-active a100-idle-clock
# rollback: sudo cp -p …bak-20261219 /usr/local/libexec/a100-idle-clock.py && sudo systemctl restart a100-idle-clock
```

## 8. Images

| Tag | Image id | Contents |
| --- | --- | --- |
| `vllm-dsv41-fitq:0.35.0-sm80-vo1` | `debdc24dae70` | Production. Unchanged. |
| `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw1` | `f4b400910fa7` | + fastpack, kv_reserve_scale, dspark_causal_prefix |
| `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2` | `50eb21eefc0f` | `-sw1` + jit_warmup |

Each is one thin Python-only layer (`serve/Dockerfile.sweep`); every patcher is sha256-pinned to
its target and `--check` passes for all of them, and for the vision-offload patch, in both images.

```bash
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219/build   # copy of serve/ files
docker build -f Dockerfile.sweep --build-arg PATCHES="fitq_fastpack kv_reserve_scale dspark_causal_prefix" \
  -t vllm-dsv41-fitq:0.35.0-sm80-vo1-sw1 .
docker build -f Dockerfile.sweep -t vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2 .
```

## 9. A/B procedure (Phase 2)

Mechanics. The launcher in this branch reads an optional overrides file,
`scripts/deepseek_hosted_fitq.env`. With the file absent it runs the production image with the
production arguments (dry run with a stubbed `docker`: identical argv apart from the added
`-e VLLM_DSV41_FITQ_FASTPACK=1`, which the production image ignores). The systemd unit and its
drop-in are not edited, so `Restart=no` and the `flock` on `experiment.lock` stay as they are and
no `daemon-reload` is needed at any point.

One-time setup, after Track B is done:

```bash
Q=/home/alex/dsv41-a100-qual-20261125; S=$Q/work/sweep-20261219
scp tools/{sweep_window.sh,sweep_bench.py,sweep_stress.py,boot_report.py,bench_tier3.py} ubuntuserver.local:$S/tools/
scp -r serve/sweep-envs ubuntuserver.local:$S/
# on the server
cp -p $Q/scripts/run_deepseek_hosted_fitq.sh $Q/scripts/run_deepseek_hosted_fitq.sh.bak-pre-sweep-20261219
install -m 0755 <new launcher> $Q/scripts/run_deepseek_hosted_fitq.sh     # takes effect at the next start
python3 $S/tools/sweep_bench.py --label baseline --out $S/results/baseline-bench.json
python3 $S/tools/sweep_stress.py --label baseline-stress --out $S/results/baseline-stress.json
```

One window (run detached on the server so an SSH drop cannot interrupt it):

```bash
cd $S && nohup tools/sweep_window.sh w1-fastpack sweep-envs/w1-fastpack.env > results/w1-fastpack.nohup 2>&1 &
```

`sweep_window.sh <label> <overrides.env|none>` refuses to start while requests are in flight, saves
the outgoing boot report, installs the overrides, runs `systemctl --user stop deepseek-hosted`,
waits for the GPUs to be free, clears the start-limit counter, starts the unit, waits for
`:18141/health` plus the served model id, waits for the router on `:8012/health`, then writes
`results/<label>-boot.json` and `results/<label>-bench.json`. If the engine does not come up
within 1,500 s it saves the log tail, removes the overrides and starts the unit on defaults (exit 3).

| # | Label / overrides file | Question | Keep if |
| --- | --- | --- | --- |
| 0 | `baseline` (no restart) | Reference decode, prefill, c=4, acceptance, stress | n/a |
| 1 | `w1-fastpack.env` | Does fastpack cut cold boot, with identical serving behavior? | Boot at least 200 s faster; bench within noise of baseline; needle and vision OK |
| 2 | `w2-jit-warmup.env` | Do persisted caches and wider warmup cut engine init and first-request JIT? | Init engine faster; no JIT-during-inference lines; bench within noise |
| 3 | `w3-kv-reserve075.env` | KV at 2,048 batched tokens with the reserve term scaled | Section 4 |
| 4 | `w4-kv-batched1024.env` or `w4b-…` | KV with a 1,024-token batch (chosen from W3's memory lines) | Section 4 |
| 5 | `w5-dspark-k6.env` | k=6 + causal prefix 5 | Section 5 |
| 6 | `w6-dspark-k7.env` | k=7 + causal prefix 5 | Section 5 |

After every window: `:18141/health` and `:8012/health` return 200, `boot_report.py` shows no errors
and 0 volatile ECC errors on both GPUs, and the bench JSON is compared with the previous keeper.
At the end the winners become the launcher defaults, the overrides file is removed, and one final
restart confirms production boots from the committed launcher alone.

## 10. Rollback

| Scope | Steps |
| --- | --- |
| One window | `rm $Q/scripts/deepseek_hosted_fitq.env; systemctl --user stop deepseek-hosted; systemctl --user reset-failed deepseek-hosted; systemctl --user start deepseek-hosted` (or `tools/sweep_window.sh rollback none`) |
| Fastpack only, same image | `FITQ_FASTPACK=0` in the overrides file, restart |
| KV / DSpark patches | Unset their env variables (they are inert by default), restart |
| JIT cache only | `JIT_CACHE=0` in the overrides file (or delete `cache-fitq/jit/<key>`), restart |
| Whole sweep | `cp -p scripts/run_deepseek_hosted_fitq.sh.bak-pre-sweep-20261219 scripts/run_deepseek_hosted_fitq.sh`, remove the overrides file, restart. Optionally `docker rmi` the `-sw1`/`-sw2` tags and `rm -rf cache-fitq/jit` |
| A4NX rollback | Unchanged: remove `10-fitq.conf` as its header describes. `run_deepseek_hosted.sh` is not touched by this sweep |

Nothing in the sweep deletes or rewrites model files, Engram shards, or the L3 KV store. The JIT
caches are regenerable. No candidate changes which model is served or what data reaches it.

## 11. Waiting for Alex (not done in this sweep)

1. S4b drafter overlay: model change plus a 7.85 GB download.
2. `--no-swa-bounded-replay` correctness A/B.
3. Lowering `--max-num-seqs` or `--max-logprobs` to free more GPU memory (client-visible limits).
