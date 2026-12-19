# Sweep window overrides (2026-12-19)

One file per A/B restart window, as installed at
`/home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env` by
`tools/sweep_window.sh`. They record what each window ran against the launcher at
commit `d4c523d`, whose defaults were still the pre-sweep configuration. The launcher
defaults have since moved to the winners (W1 to W3), so re-running an old file today
would not reproduce its window exactly. Results are in `SWEEP_RESULTS.md`.

`w4-kv-batched1024.env` and `w6-dspark-k7.env` were prepared but not run.
