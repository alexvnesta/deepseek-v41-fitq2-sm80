# Sweep window overrides (2026-12-19)

One file per A/B restart window, as installed at
`/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env` by
`tools/sweep_window.sh`. They record what each window ran against the launcher at
commit `d4c523d`, whose defaults were still the pre-sweep configuration. The launcher
defaults have since moved to the winners (W1 to W3), so re-running an old file today
would not reproduce its window exactly. Results are in `SWEEP_RESULTS.md`.

`w4-kv-batched1024.env` and `w6-dspark-k7.env` were prepared but not run.

## Long-context windows (2026-12-19, later the same day)

Run against the launcher that takes `MAX_MODEL_LEN` and `KV_CACHE_DTYPE`; results are in
`LONGCTX_RESULTS.md`.

- `longctx-320k.env` is the production overrides file since 20:34 UTC.
- `longctx-500k.env` is a temporary test window only.
- `longctx-320k-fp8dsmla.env` does not boot on this image.

## Balance windows (2026-12-19 to 2026-12-20 UTC)

Operating points of the performance, concurrency, accuracy and context-size evaluation; results
are in `BALANCE_RESULTS.md`. Each was installed by `tools/sweep_window.sh` with
`ROLLBACK_ENV=sweep-envs/balance-a-320k-b1024.env`.

- `balance-a-320k-b1024.env` is point A, the configuration that was live when the evaluation
  started (same content as `longctx-320k.env`). No restart was needed to measure it.
- `balance-b-320k-b1536.env` is point B (1536 batched tokens).
- `balance-c-400k-b1024-lp512.env` is point C (409,600 window, with the long-prefill cap).
- `balance-d-320k-b1024-io8-lp512.env` is point D (8 Engram I/O threads and the long-prefill
  cap). The I/O threads were rejected.
- `balance-e-320k-b1024-lp512.env` is point E (point A plus the long-prefill cap only).

## Optimization sprint windows (2026-12-20 UTC)

Results are in `OPT_SPRINT_RESULTS.md`. Each was installed by `tools/sweep_window.sh`; from
window opt-p1b on with `ROLLBACK_ENV=sweep-envs/opt-p1a-keep.env`.

- `opt-p1a-lp512-logits256-gencfg.env` is window A (with its diagnostic); `opt-p1a-keep.env` is
  the same without the diagnostic, the Phase 1 rollback target on image `-sw2`.
- `opt-p1b-psi4-nocap.env` (prefill interval 4 without the long-prefill cap) was rejected.
- `opt-p1c-lp512-psi4.env` (cap and interval together) was kept.
- `opt-p1d-lp768-psi4.env` was prepared but not run.
- `opt-p1e-probdraft-b800.env` (probabilistic draft sampling, 800 batched tokens) was not adopted.
- `opt-sw3-all.env` is the production overrides file since 03:45 UTC: image `-sw3` with fast
  Engram staging, the 2x indexer workspace, and the opt-p1a and opt-p1c flags.
- `overnight-p0-diag.env` is `opt-sw3-all.env` plus `VLLM_DSV41_ENGRAM_FASTIO_VERIFY=50` and the
  torch profiler (`--profiler-config.*`, traces under `cache-fitq/vllm-prof`). One diagnostic boot
  on 2026-12-20 04:49 to 05:03 UTC for `OVERNIGHT_PROFILE.md`; not a production configuration.
- `overnight-triage-diag.env` is `opt-sw3-all.env` plus `VLLM_DSV41_ENGRAM_FASTIO_VERIFY=5000`,
  `--long-prefill-token-threshold 768` and `--mm-encoder-tp-mode data`. One diagnostic boot on
  2026-12-20 05:44 to 05:58 UTC for `OVERNIGHT_TRIAGE.md`; not a production configuration and
  neither flag was adopted. `overnight-triage-diag-nov3.env` is the same without the vision
  flag; prepared as a fallback, not run.

## Image `-sw4` and the final configuration (2026-12-20 UTC)

Results are in `SW4_AB_RESULTS.md` (every `sw4-*.env` window is listed in its section 1) and
`OVERNIGHT_OPT_RESULTS.md`.

- `opt-sw4.env` is the production overrides file since 08:32 UTC: image `-sw4` with E1, V1 and
  V2 on. It is the `ROLLBACK_ENV` for any later window.
- `opt-overnight-final.env` has the same settings lines as `opt-sw4.env`. The last wave of the
  overnight campaign adopted nothing new; the file names the configuration that the final
  validation (300K parity, router checks, stress, 25-minute soak) ran on. It was not installed.
- `sw4-final.env` (S3 on), `sw4-w2.env` (S1) and `sw4-w3.env` (S1 + S2) are measured sets that
  were not adopted; see "Optional 1-line decisions for Alex" in `OVERNIGHT_OPT_RESULTS.md`.
