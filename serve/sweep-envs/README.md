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
