# Session handoff — FITQ 2.0 SM80 (2026-12-26)

Hindsight `shared-memory` (127.0.0.1:18766) was refusing connections at the end of this session, so this file holds what should be retained there. Retain it (tags `agent:antigravity`, `project:fitq-c-dsv41`, `project:ubuntuserver-stack`, `type:milestone`) once the bridge is back.

## State
- Branch `fitq2-sm80`: `ecca627` → `0bd2da8` → `9569114` (Round 3b + P0 fixes).
- Kernel `_fitq2_C.so` sha256 `3d52b9e330d8efa9bee53ea865c3bbb01a5e12ae2a1ec63663eb35d56f88f7b8` (`ubuntuserver.local:/home/alex/work/fitq2-build/`).
- Image `vllm-dsv41-fitq2:0.35.0-sm80-dev` (`4b9c4171`): 7 FITQ 2.0 patches + 7 upstream vLLM backports (#73388, #74126, #74588, #77451, #70550) + serving P0 fixes. 31/31 CPU tests pass in the container.
- `fitq` on ubuntuserver: branch `fitq-2.0.1-dsv41-opt` (`c36cae3`, on upstream v2.0.2).
- The 510 GB `deepseek-ai/DeepSeek-V4.1-Flash-1214` download into `/data/hf_cache` was started this session (PIDs 915564/915599).

## Verified on A100 (0/0 ECC before and after)
- Conformance gates 0–3, `linear-parity` (15 fq codes + plain8), and the real-shard parity test all pass. The real-shard test runs Layer 0 + Layer 1 of `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` (768 experts) against `reader2` FP64: cos ≥ 0.9999986, and TP=2 invariance and CUDA Graph replay pass.
- P0 regressions pass: K==0 is caught by TORCH_CHECK; plain8 MoE runs on the native fast path (cos 1.0000000 vs general); the SwiGLU clamp preserves NaN; dn_rot_out=1024 is chunked correctly.
- Round 3b performance: DeepSeek-V4.1 geomean 1.587× vs the first pass and 0.812× vs FITQ 1.0 `t3`. At M=64, `mix 2.20` is 0.94× t3 and `fq2` is 0.96× t3. Hy4.1 geomean is 1.434×; `fq4` M=64 hits 1,350 GB/s.
- M=1 `fq2` = 65.3 µs (FITQ 1.0 t3 = 55.0 µs; Round 2b = 63.4 µs).

## Gotchas
- A pure `atomicAdd` work queue cost +12 µs at M=1 (all 372 CTAs hit the counter at t=0). Fix: a static SM-interleaved first wave, with atomics only from the second wave on.
- `docker run ... python3 - << PY` needs `-i`. Without it stdin is empty and the run exits 0, so the checks silently never execute.
- `fitq --table exact` writes 393 GB of BF16 for DeepSeek-V4.1, not the 196.6 GB FP8 that `fitq plan` reports. Use `--table fq6`.
- `--vision fq6` leaves the vision linears uninitialized in vLLM unless they are dequantized at load (now done by `serve/`). The script default is `--vision exact`.
- `--max-expert-codes 1` disables per-expert personalization; the default is now 3.
- The lock that `deepseek-autorecover` actually uses is `/home/alex/strata-deepseek-test-20261024/experiment.lock`.

## Next
1. When the download finishes, run `personalize/run_dsv41_fitq2_convert.sh --profile dspark-1p95 --confirm-live` (about 24–29 h of GPU downtime). This waits on Alex.
2. Kernel work still open: M=1 is ~10 µs behind t3, and the `fq4`–`fq6` linears run at 228–700 GB/s. The remaining items are in `docs/audits/KERNEL_ROOFLINE_AUDIT.md`: max_W SMEM sizing for more L1, V=8/V=16 cooperative decode, and TR=64 prefill.
3. Hy4.1 SM80: `docs/HY41_SM80_IMPLEMENTATION_PLAN.md` (PP=2 split 25/17).
