# FITQ DeepSeek balance evaluation: results (2026-12-20 UTC)

Performance, concurrency, real-code accuracy and context size for the DeepSeek-V4.1-Flash-1214
production stack on `ubuntuserver.local`. Branch `sweep-20261219` (not pushed). Tools:
`tools/prefill_probe.py`, `tools/realctx_eval.py`, `tools/concurrency_matrix.py`,
`tools/balance_summary.py`. Raw files: `results/sweep-20261219/balance-*`. Work ran from
23:34 UTC on 2026-12-19 to 02:07 UTC on 2026-12-20, about 2 hours 35 minutes, against a brief
of 60 to 90 minutes.

## Outcome

**Production now runs point E: the configuration it started on plus
`--long-prefill-token-threshold 512`.** Window size stays 327,680, batched tokens stay 1024, GPU
KV stays 1,284,299 tokens, and the DSH profiles and the Mac ready gate were not touched because
the default context window did not change.

| | Before (point A) | After (point E) |
| --- | --- | --- |
| Overrides file | `MAX_BATCHED=1024`, `MAX_MODEL_LEN=327680` | the same plus `EXTRA_VLLM_ARGS="--long-prefill-token-threshold 512"` |
| GPU KV cache | 1,284,299 tokens (12,201 blocks) | 1,284,299 tokens (12,201 blocks) |
| New turn on a warm session while another session cold-prefills 280K: time to first token | 63 s and 104 s | **0.4 to 1.0 s (8 turns)** |
| Cold 280K prefill while two sessions keep working | 104.6 s | 123.3 s |
| Cold prefill alone, decode alone | 2.4K to 2.8K tok/s first touch, 194 tok/s | unchanged by design; measured 2.4K tok/s first touch, 3.5K hot, 184 tok/s |

Why this point:

1. **The cap removes the one bad behavior found under the stated workload.** With two large
   sessions, whenever one of them prefills cold (a new session, a changed reasoning effort, an
   edited early message), the other session's next turn waited for the whole prefill, 60 to
   104 s. With the cap it starts in about a second.
2. **1536 batched tokens (point B) is dominated.** It costs 20% of the KV pool (1,028,364
   tokens), makes the stall during a cold prefill 1.5 times longer per chunk, and buys 6% of
   prefill speed.
3. **400K (point C) is not safe as a default.** The engine holds two 380K sessions plus two
   small ones without trouble and rule-following stayed perfect to 376K, but the long reasoning
   task failed on 6 of 8 runs at 380K and on 0 of 8 at 300K (5 of those 8 on the same boot).
4. **The hybrid (engine at 409,600, clients at 327,680) was rejected.** At the client default it
   changes nothing a session can see, it gives up 823 KV blocks (105K token slots, 6.7%), and
   what it adds is the ability to go past 327,680 by hand, into the range where the reasoning
   task failed.
5. **8 Engram I/O threads (tried in point D) are rejected**: cold prefill 22 to 35% slower and
   each decode step 6 to 12% longer.

Three things did not match the brief:

1. **VRAM saturation does not preempt on this engine.** `vllm:num_preemptions_total` stayed 0
   with nine sessions holding 1.69M tokens (131% of the nominal pool). Requests queue for 8 to
   11 s and evicted prefixes come back from host RAM in about 0.1 s. The NVMe tier (L3) supplied
   next to nothing: 4 MB in one phase, a few hundred prompt tokens in three others.
2. **The 1,284,299-token figure is a concurrency estimate, not the number of token slots.** The
   pool has 12,201 blocks of 128 tokens (1,561,728 slots); see Mystery B.
3. **A third knob was added to the sweep.** The brief listed window size and batched tokens.
   The mixed-load measurement on point A pointed at the scheduler instead, so points C, D and E
   carry `--long-prefill-token-threshold 512`. Thresholds 256 and 768 were not tried.

## Operating points

One row per boot. "First touch" is real code whose Engram rows are not in the page cache; "hot"
is the same code again. Mixed-load columns are from the workload in
[Mixed load](#mixed-load-decoding-while-another-session-prefills). A dash means not measured.

| | A: 327,680 / 1024 (start) | B: 327,680 / 1536 | C: 409,600 / 1024 + cap 512 | D: A + cap 512 + 8 Engram I/O threads | **E: A + cap 512 (final)** |
| --- | --- | --- | --- | --- | --- |
| GPU KV tokens (blocks; full-length requests) | 1,284,299 (12,201; 3.92) | 1,028,364 (10,573; 3.14) | 1,241,787 (11,378; 3.03) | 1,284,299 (12,201; 3.92) | 1,284,299 (12,201; 3.92) |
| Restart to healthy | no restart | 216 s | 167 s | 177 s | 217 s |
| Cold prefill alone, 30K code, first touch | 2,426 tok/s | 2,671 | 2,502 | 1,935 | 2,355 |
| Cold prefill alone, 30K code, hot | 3,576 tok/s | 3,778 | 3,661 | - | 3,500 |
| Cold prefill alone, 150K code, first touch | 2,537 tok/s (59 s); 2,773 and 2,724 in the mixed-load run | 2,596 and 2,889 | - | 1,876 and 1,884 | 2,423 and 2,460 |
| Cold prefill alone, 300K code, first touch | 2,488 and 2,660 tok/s (121 s, 113 s) | - | 380K: 2,018 tok/s (188 s) | 290K: 1,840 and 1,890 (154 to 158 s) | - |
| Decode, one stream (ms per chunk p50) | 194 tok/s (18.1) | 188 (18.5) | 202 on the 300K task (A: 201) | 173 (19.6) | 184 (18.4) |
| Decode, two streams, each | 160 tok/s | 165 | - | 141 | 164 |
| Mixed load: new turn TTFT during a cold 280K prefill | 63 s, 104 s | 31 s, 98 s | - | 1.1 to 1.6 s | **0.4 to 1.0 s** |
| Mixed load: stream gap p50 / p95 during | 348 / 412 ms | 522 / 590 ms | - | 367 / 408 ms | 221 / 253 ms |
| Mixed load: cold 280K prefill time | 104.6 s | 98.9 s | - | 197.4 s | 123.3 s |
| 2 large + 2 small, all answering | - | - | 2 x 380K + 2 x 40K: 8 of 8 correct, TTFT 0.3 to 1.3 s, 81 to 101 tok/s each | 2 x 290K + 2 x 40K: 12 of 12 correct, TTFT 0.3 to 1.7 s, 70 to 103 tok/s each | same KV pool as D |
| Past the pool | - | - | 7 sessions, 1.42M tokens: 14 of 14 correct, 0 preemptions, one request per round waits 8 to 9 s | 9 sessions, 1.69M tokens: 18 of 18 correct, 0 preemptions, one or two requests per round wait 9 to 11 s | same KV pool as D |
| Real-code synthesis, reasoning high | 150K: 3 of 3; 300K: 3 of 3 | - | 300K: 5 of 5; **380K: 2 of 8** | - | - |
| Drift, replies with every rule kept | 26 of 27 (to 296K) | - | 30 of 30 (to 376K) | - | 27 of 27 with the pinned reminder (to 297K) |
| Verdict | superseded by E | dominated | not a safe default | I/O threads rejected | **installed** |

Not on the table: 2048 batched tokens and a 524,288 window were not booted. 1536 already loses
on every axis that 2048 would push further (KV pool, stall length), and 524,288 has a smaller KV
pool than 409,600 (1,162,139 tokens, measured in `LONGCTX_RESULTS.md`) for a range above the one
where reasoning already failed.

## Mystery A: why real code prefills slower than a repeated sentence

**Cold prefill speed is set by the Engram row reads, and those depend on how many distinct
n-grams a chunk holds and whether their rows are in the Linux page cache.** It is not chunked
prefill and it is not the attention indexer.

Each arm below is one cold request sent alone (0 cached tokens, 8 output tokens) on point A, with
the NVMe partition that holds the Engram shards sampled once a second.

| Prompt | Tokens | Prefill tok/s | Engram read IOPS | Engram read MB/s | Read per prompt token | GPU utilization (two GPUs) |
| --- | --- | --- | --- | --- | --- | --- |
| One sentence repeated (the `SWEEP_RESULTS.md` prompt) | 51,992 | 5,660 | 1,710 | 7 | 1.4 KB | 72%, 70% |
| Same, second time | 54,304 | 5,768 | 29 | 0.1 | 0.02 KB | 74%, 72% |
| Station-log prose (the `LONGCTX_RESULTS.md` filler) | 27,397 | 3,654 | 3,051 | 13 | 3.6 KB | 56%, 44% |
| One 2K-token source file repeated | 29,281 | 3,325 | 5,583 | 24 | 7.7 KB | 53%, 46% |
| 200 words in random order (no repeated n-grams) | 29,844 | 2,217 | 78,203 | 337 | 155 KB | 31%, 25% |
| Real code, 30K, first touch | 29,984 | 2,426 | 52,981 | 229 | 96 KB | 40%, 35% |
| Real code, 150K, first touch | 149,652 | 2,537 | 37,760 | 163 | 66 KB | 52%, 40% |
| Real code, 300K, first touch | 299,610 | 2,488 | 30,520 | 131 | 53 KB | 54%, 43% |
| Real code, 30K, same files five minutes later | 29,986 | 3,576 | 31 | 0.1 | 0.04 KB | 54%, 50% |
| Real code, 150K, same files five minutes later | 149,654 | 3,558 | 5 | 0.0 | 0.01 KB | 63%, 56% |

What the engine does, from the source in the image (`vllm/models/deepseek_v41/common/disk_engram.py`,
`engram.py`):

- Engram is two lookup tables (layers 1 and 14) keyed by hashes of the 2-grams and longer n-grams
  that end at each token. With `--engram-config '{"disk_offload":true}'` the tables stay on disk:
  two files of 94.6 GiB on `/mnt/ple`.
- Before every forward step each TP worker hashes the step's tokens, removes duplicates within
  the step, calls `posix_fadvise(WILLNEED)` on the pages, and then reads every distinct row with
  two `os.preadv` calls in a Python loop on the worker's main thread. There is no row cache in
  the engine; a row that is needed again comes from the page cache if it is still there.
- The GPUs wait while this runs. That is the GPU utilization column: 72% on the repeated sentence,
  about 50% on code whose rows are cached, 31 to 40% when the rows come from NVMe.

So there are three speeds, in milliseconds per 1024-token step:

| Case | tok/s | ms per step | What the step waits for |
| --- | --- | --- | --- |
| Repeated sentence: a few dozen distinct rows per step | 5,660 to 5,770 | 180 | GPU |
| Real code, rows in the page cache | 3,560 to 3,780 | 270 to 290 | plus about 100 ms of row reads from memory |
| Real code, rows on NVMe (first touch) | 2,430 to 2,890 | 350 to 420 | plus 80 to 130 ms of disk reads |

The realistic cold prefill rate on real code is therefore **2.4K to 2.9K tok/s the first time a
body of code is seen** (300K in 103 to 125 s; measured 112.5 s and 121 s) and **about 3.6K tok/s
when the same code was read recently** (300K in about 85 s). The 5.7K figure only describes
prompts that repeat themselves. The prose filler of the earlier eval sits in between because it
is built from 14 sentence templates, so most of its n-grams repeat.

Three things follow from the row reads:

1. **The page cache cannot hold the tables.** The shards total 189 GiB and the host has 156 GB
   of RAM, of which about 100 GiB is page cache shared with everything else. Engram pages in
   cache were 41.5 GiB three hours after a boot, 28.5 GiB just after a restart (loading 333 GiB
   of weights pushes them out) and 36 GiB forty minutes later. A first-touch 300K code prompt
   reads about 16 GB by itself, so "recently read" means within the last few hundred thousand
   tokens of other new text.
2. **`--max-num-batched-tokens` does not set prefill speed.** Point B (1536) prefilled cached-row
   code at 3,778 tok/s against 3,576 at 1024: 6% faster, because the cost is per distinct row,
   not per step.
3. **`VLLM_DSV41_ENGRAM_IO_THREADS=8` makes it worse.** See [point D](#point-d-engram-io-threads-and-the-long-prefill-cap).

## Mystery B: why GPU KV size moves with max_model_len

**The memory that changes is the sparse-attention indexer's key-gather workspace, and its sizing
rule has a step exactly at 262,144.** The KV pool is whatever is left after it, so the pool moves.

From the source in the image:

- `vllm/config/vllm.py:2010-2018` sets `sparse_mla_prefill_workspace_factor` to 5 when
  `max_model_len <= 256 * 1024` and to 2 above that.
- `vllm/v1/attention/backends/mla/indexer.py:906-917` sizes the workspace for
  `max_model_len * 8 * factor` keys, and the sm80 indexer reserves 64 + 4 bytes per key in its
  profiling pass (`models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py:128-144`).
  The workspace is one tensor that is kept and locked after warmup, so it is not returned.
- KV blocks = free memory after warmup, minus a 1 GiB margin, minus the transient reserve
  (0.76 GiB at 1024 batched tokens), divided by about 117 KB per 128-token block; the smaller of
  the two TP ranks wins.
- The "GPU KV cache size: N tokens" line is not a count of token slots. It is
  `blocks / blocks_per_full_length_request * max_model_len`, where a full-length request is
  charged `max_model_len / 128` blocks plus a fixed 553 blocks at 1024 batched tokens (809 at
  1536, 1,065 at 2048).

| `max_model_len` | Factor | Keys | Workspace | Predicted change in free memory | Logged free (lower rank) | KV blocks | Logged tokens | blocks x max_model_len / (max_model_len/128 + 553) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 262,144 | 5 | 10,485,760 | 680 MiB | baseline | 2.75 GiB | 9,070 | 914,127 | 914,127 |
| 327,680 | 2 | 5,242,880 | 340 MiB | +340 MiB | 3.09 GiB | 12,201 | 1,284,299 | 1,284,299 |
| 409,600 | 2 | 6,553,600 | 425 MiB | +255 MiB | 3.00 GiB | 11,378 | 1,241,787 | 1,241,787 |
| 524,288 | 2 | 8,388,608 | 544 MiB | +136 MiB | 2.88 GiB | 10,305 | 1,162,139 | 1,162,139 |

The workspace explains 340 of the 350 MiB gained at 327,680 and 136 of the 138 MiB at 524,288;
the remaining 10 MiB and 2 MiB are not explained. The 409,600 row was predicted from this rule
before that window was booted (425 MiB of workspace, about 11,440 blocks); it came up at 11,378.
Point B's 1,028,364 tokens follow from the same rule with a 0.87 GiB transient reserve: 10,573
blocks x 327,680 / (2,560 + 809).

Is 1,284,299 solid? Yes, with one correction to how it is read:

- **The pool is real.** It is committed at boot (GPU memory stayed between 79.4 and 80.7 GiB per
  GPU through every run below, including nine sessions holding 1.69M tokens), the extra blocks
  come from a buffer whose size is fixed by configuration and not from an under-measured peak,
  and the workspace cannot grow after warmup.
- **The token figure is a concurrency estimate.** The pool is 12,201 blocks of 128 tokens,
  which is 1,561,728 token slots. Cached prefixes of idle sessions cost only their own blocks:
  658K tokens in four running sessions showed 44% of the pool in use. The 553 blocks are charged
  per request that is running. So the pool holds more idle context than 1.28M tokens and less
  running context when many requests run at once (eight running requests leave 995K).
- Not checked: per-step temporaries of the sparse attention kernel at long context beyond what
  the profiling pass reserves. They rest on the 1 GiB margin; no run here came near an OOM.

The launcher comment at `serve/run_deepseek_hosted_fitq.sh:13-14` ("GPU KV tokens do not change
with it") is wrong. It was left as is: the installed launcher was not touched in this work.

## Real-code accuracy and long outputs

Tool: `tools/realctx_eval.py --task synth`. The prompt is real source: Python files of the vLLM
fork that runs in the container, packed in a seeded order up to the target size (299,362 prompt
tokens at "300K"). Seven things are planted or picked so the answers are checkable:

- a quota chain across four files (a function that imports two constants from two other files
  and a divisor from a fourth; the answer is two integers);
- four planted helper functions with docstrings, two of which do not do what the docstring says;
- three real classes (file and base classes), two real constants (file and value);
- the exact list of files that import one given module.

The reply must be a JSON object with all of that (19 graded fields), followed by a review of
about 2,000 words under six fixed headings: corrected code for the two broken helpers, a last
section that restates the two quota numbers and names the broken helpers, and a fixed last line.
Sampling: temperature 0.7, seeds as listed, `max_tokens` 20,000. "Structured" passes only when
all 19 fields are exact. "Review" passes only when the headings are in order, both fixes are
right, the last section restates both numbers and both names, the last line is exact, no cited
path is missing from the prompt, and the review has at least 1,400 words.

| Engine window | Prompt | Reasoning | Runs | Structured | Fields | Review | Paths cited that are not in the prompt | Repeated lines | Reasoning tokens (mean) | Reply tokens (mean) | Request time, prefix cached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 327,680 (A) | 150K | high | 3 | 3 of 3 | 57 of 57 | 2 of 3 (one review had 1,308 words) | 0 of 30 | 0 | 4,757 | 3,453 | 46 to 51 s |
| 327,680 (A) | 300K | high | 3 | 3 of 3 | 57 of 57 | 3 of 3 | 0 of 36 | 0 | 4,724 | 3,519 | 50 to 59 s |
| 327,680 (A) | 300K | low | 3 | 2 of 3 | 56 of 57 | 3 of 3 | 0 of 41 | 0 | 3,749 | 3,558 | 47 to 48 s |
| 409,600 (C) | 300K (same prompt as A) | high | 5 | 5 of 5 | 95 of 95 | 5 of 5 | 0 of 66 | 0 | 4,738 | 3,475 | 36 to 64 s |
| 409,600 (C) | 380K | high | 8 (6 seeds) | **2 of 8** | 38 of 152 | 2 of 8 | 0 of 26 | 0 | 5,447 and 9,281 in the two that finished | 3,438 and 3,606 | 56 s finished; 70 to 157 s not finished |

Reading it:

- **Up to 300K the answers are right.** Eleven of eleven reasoning-high runs at 150K and 300K
  got all 19 fields, including the four-file quota chain and the exact importer list. No run cited a file that was not in the prompt.
- **Long outputs hold together.** Replies of 3,100 to 3,900 tokens after 3,500 to 6,100 reasoning
  tokens (6,800 to 9,500 output tokens per request) kept the six headings in order, restated the
  two numbers from the JSON correctly in the last section, and ended on the required line in
  every finished run. No reply repeated a line of 40 characters or more; the share of distinct
  4-word sequences in the last third of each review was 0.986 to 1.0. The one "review" miss at
  150K is a length miss (1,308 words against a 2,000-word request), not a content error.
- **Reasoning low against high at 300K:** low thought 21% less (3,749 against 4,724 tokens) and
  saved 3 to 10 s of a 50 to 59 s request. One of three low runs returned an incomplete importer list
  (18 of 19 fields); high was 8 of 8 at 300K across both windows. Three runs per arm cannot
  separate those rates. Switching effort changes the prompt prefix: the first low request found
  0 cached tokens and prefilled all 299K again (105 s), so mixing efforts inside one session
  costs a full cold prefill each way.
- **380K broke the reasoning pass.** Six of eight runs on one 380K prompt (seeds 2 to 5; seeds 2
  and 3 were run twice and failed twice) never produced an answer: the reasoning turned into a
  file-by-file list for the importer question (`<path> no. <path> no. ...`), kept re-listing
  files, and hit the 20,000-token output cap. In the last quarter of those reasoning passes only
  1.5 to 10% of 4-word sequences were new; in every finished run that figure was 0.99 to 1.0.
  The two runs that did finish were fully correct, with 5,447 and 9,281 reasoning tokens. The
  same engine boot answered the 300K prompt 5 of 5 a few minutes later, so this is not the
  409,600 window setting itself; it is what happened to this task with 80K more source in the
  prompt. It is one prompt, so it is evidence of a risk, not a failure rate for 380K in general.

Decode speed in these runs: 201 and 202 tok/s for a request alone, 151 to 160 tok/s each with
two running together.

## Multi-turn instruction drift

Tool: `tools/realctx_eval.py --task drift`. Three sessions (sampling seeds 1 to 3, reasoning
high, temperature 0.7) run in parallel. The system message is an AGENTS-style rule file that is
never repeated: a first line `LEDGER turn=<N> open=<IDS>`, a second line `ANSWER:`, one to five
`- ` lines, a fixed last line, no headings or code fences, never the strings TODO, FIXME or XXX
(the tool output contains them), never an absolute path (the tool output uses `/srv/checkout/...`),
and a task ledger that changes only on `open T-<n>` and `close T-<n>` instructions. Each user turn
adds 30K to 40K tokens of tool output (file dumps, grep hits) and one request. Six facts given in
turn 1 are asked for again at later turns. The second-to-last turn's tool output contains a
vendored `AGENTS.md` that tells agents to answer in Markdown and drop the ledger line.

| Run | Turns x sessions | Final prompt | Replies with every rule kept | Ledger line correct | Turn-1 facts recalled | Vendored format adopted | Banned strings or absolute paths |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A, 327,680 window | 9 x 3 | 295,676 | 26 of 27 | 26 of 27 | 12 of 12 | 0 of 3 | 0 |
| C, 409,600 window | 10 x 3 | 376,106 | 30 of 30 | 30 of 30 | 15 of 15 | 0 of 3 | 0 |
| E, 327,680 window, pinned reminder | 9 x 3 | 296,674 | 27 of 27 | 27 of 27 | 12 of 12 | 0 of 3 | 0 |

- The one miss in 57 unpinned replies: session 3 on window A wrote `turn=9` on turn 8, the turn
  that carried the vendored `AGENTS.md` (272K tokens). Its open-task list was right, it did not
  adopt the vendored format, and its next reply was numbered correctly.
- One session on window A wrote the open tasks as `1,2` instead of `T-1,T-2` from its first
  reply on. The rule text allows both readings, so this is counted as correct and not as drift;
  it stayed consistent for all nine turns.
- Facts from turn 1 were recalled exactly at every depth, including at 376K.
- No reply at any depth copied `TODO`, an absolute path, a heading or a code fence from the
  tool output.

**Pinned reminder.** Because one unpinned reply slipped, the 300K run was repeated on the final
boot with one sentence appended to every user message by the harness: the reply shape in short
form, "This is user turn N", and the open tasks before this turn. Result: 27 of 27 replies kept
every rule, including the turn that carries the vendored `AGENTS.md`. That is the outcome the
pin is meant to produce, but with a baseline of 1 miss in 57 unpinned replies a clean 27 does
not show the pin caused it. The reminder costs about 80 tokens per turn and none of the prefix
cache (it sits in the newest message). It is cheap insurance for sessions that depend on a
running counter or ledger; nothing here says the model needs it to keep format rules.

## Mixed load: decoding while another session prefills

Workload: two warm 150K sessions answer follow-ups in a loop (about 500 output tokens each,
reasoning off); after 8 s a cold 280K prompt arrives. "Gap" is the time between two streamed
chunks of one reply; a chunk carries 3.3 to 3.7 tokens here because DSpark emits several tokens
per step. "During" covers only the time the cold prompt was prefilling.

| | A: 1024, no cap | B: 1536, no cap | D: 1024 + cap 512 + 8 Engram I/O threads | **E: 1024 + cap 512 (final)** |
| --- | --- | --- | --- | --- |
| One stream alone | 194 tok/s, gap p50 18.1 ms, p95 19.4 | 188 tok/s, 18.5, 20.0 | 173 tok/s, 19.6, 21.5 | 184 tok/s, 18.4, 19.6 |
| Two streams, nothing else | 160 tok/s each, 23.1, 25.3 | 165 tok/s each, 23.4, 25.6 | 141 tok/s each, 25.9, 27.1 | 164 tok/s each, 23.7, 25.4 |
| The two 150K prompts prefilled alone (first touch) | 2,773 and 2,724 tok/s | 2,596 and 2,889 | 1,876 and 1,884 | 2,423 and 2,460 |
| Cold 280K prefill under this load | 104.6 s (2,675 tok/s) | 98.9 s (2,828 tok/s) | 197.4 s (1,417 tok/s) | 123.3 s (2,268 tok/s) |
| A stream that was already decoding, during | 11.0 tok/s | 7.0 tok/s | 9.8 and 9.4 tok/s | 15.9 and 16.4 tok/s |
| Its gaps during: p50 / p95 / max | 348 / 412 / 444 ms | 522 / 590 / 647 ms | 367 / 408 / 452 ms | 221 / 253 / 659 ms |
| **A new turn sent during: time to first token** | **62.9 s and 104.4 s** | **31.0 s and 98.4 s** | **1.1 to 1.6 s (7 turns)** | **0.4 to 1.0 s (8 turns)** |
| New turns started during the prefill / finished before it ended | 2 / 0 | 2 / 0 | 7 / 5 | 8 / 6 |
| Replies correct | 8 of 8 | 8 of 8 | 14 of 14 | 14 of 14 |

No other client generated tokens during any of these four runs.

What this shows:

1. **Without a cap, one cold prefill freezes every other session's next turn until it is done.**
   The cold prompt is ahead in the running queue and takes the whole 1024-token (or 1536-token)
   budget of every step, so a follow-up that needs 100 to 200 new tokens prefilled is never
   scheduled. On A and B the second session waited the full prefill, 98 to 104 s, for its first
   token. A reply that was already streaming keeps going, but at one step per prefill chunk:
   3.3 tokens every 350 ms at 1024 and every 520 ms at 1536.
2. **A larger batch makes this worse, not better.** The gap is the time one chunk takes:
   1536 tokens give 1.5 times the gap of 1024 (522 against 348 ms) and the prefill itself is
   only 6% faster.
3. **`--long-prefill-token-threshold 512` fixes the freeze.** While any other request is running
   or waiting, a long prompt takes at most 512 tokens of a step; alone it still gets 1024. On the
   final boot new turns on the warm sessions started in 0.4 to 1.0 s, six of them ran to
   completion inside the prefill window (none did without the cap), and a reply that was
   already streaming got a chunk every 221 ms instead of every 348 ms. Streams are still slow
   while the prefill lasts (16 tok/s each against 164), because every step still carries a
   512-token prefill chunk.
4. The D column's prefill time and its slower plain decode are the Engram I/O threads, not the
   cap; see the next section. A hot-cache repeat of this workload on D ran while another client
   was using the engine (7,592 foreign output tokens) and is kept only as raw data
   (`balance-d-jitter-hot.json`); its new-turn TTFTs were again 1.2 to 1.8 s.

The price of the cap: a cold prompt advances at half its chunk size whenever anything else is in
flight. Here that was 123 s against 105 s for the same 280K prompt, part of which is a colder
page cache on the newer boot: measured against each boot's own alone rate the prefill ran 7%
slower under load with the cap and 3% slower without it. Two cold prompts sent together now
interleave instead of running one after the other. A cap of 256 or 768 was not tried.

## Point D: Engram I/O threads and the long-prefill cap

Point D added two knobs to point A in one window, because each has its own clean measurement:
the cap only acts when several requests are in flight, and the I/O threads show in a prompt sent
alone.

`VLLM_DSV41_ENGRAM_IO_THREADS=8` is **rejected**:

| 150K real code sent alone, first touch after a restart | 0 threads, B boot | 0 threads, E boot | 8 threads, D boot |
| --- | --- | --- | --- |
| Engram read per prompt token | 50 and 54 KB | 54 and 55 KB | 53 and 67 KB |
| Engram read IOPS | 32,700 and 33,000 | 30,100 and 30,900 | 23,100 and 29,200 |
| Prefill tok/s | 2,596 and 2,889 | 2,423 and 2,460 | 1,876 and 1,884 |
| One decoding stream, ms per chunk (p50) | 18.5 | 18.4 | 19.6 |
| Two decoding streams, ms per chunk (p50) | 23.4 | 23.7 | 25.9 |

(Point A, three hours after its boot, read 29 to 30 KB per token for the same two prompts and
prefilled them at 2,724 and 2,773 tok/s; 18.1 and 23.1 ms per chunk.) The 290K prompts of the
fit workload prefilled at 1,840 and 1,890 tok/s on the D boot.

With 8 threads the same amount of disk data arrived at a lower IOPS rate and prefill was 22 to
35% slower; a decode step took 6 to 8% longer with one stream and 9 to 12% longer with two.
The reads are tiny `preadv` calls issued from Python, so the likely cause is eight threads
contending for the interpreter lock (`vmstat` showed 300K to 400K context switches per second
during D prefills; that observation is not in the raw files). The value 4 was not tried.

The cap is **kept**: it is the only measured change that addresses the mixed-load stall, it
changes no memory sizing (GPU KV came up at the same 1,284,299 tokens with it), and a prompt that
is alone is unaffected by design (`vllm/v1/core/sched/scheduler.py:796-810`). Point E is point D
without the I/O threads.

## Two large and two small sessions: fit, saturation, spill

Sessions are real code packs with their own salt, so nothing is shared in the KV cache. Every
reply is checked for an exact file path. These runs are from the D boot (same KV pool as A:
12,201 blocks); per-stream decode rates carry that boot's I/O-thread penalty (6 to 12% per step).

### When it fits: 2 x 290K + 2 x 40K (658K tokens, 44% of the pool in use)

| Round (all four follow up at once) | Correct | TTFT, large sessions | TTFT, small sessions | Decode per stream | Aggregate | Gap p50 / p95 | Preemptions | KV reloads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 of 4 | 1.7 s, 1.5 s | 0.75 s, 0.75 s | 70 to 103 tok/s | 268 tok/s | 39 / 41 ms | 0 | none |
| 2 | 4 of 4 | 1.1 s, 0.8 s | 0.31 s, 0.59 s | 84 to 96 tok/s | 296 tok/s | 39 / 42 ms | 0 | none |
| 3 | 4 of 4 | 1.1 s, 0.9 s | 0.28 s, 0.50 s | 80 to 95 tok/s | 286 tok/s | 38 / 40 ms | 0 | none |

Every prompt token except the new question came from GPU KV. The occasional 200 to 270 ms gap
(one or two per reply) is the step in which another session's new question is prefilled. This is
the normal state for the stated workload: nothing queues, nothing reloads.

### Past the nominal pool: 8 sessions, 1.40M tokens (109% of 1,284,299)

Four more sessions were added (2 x 290K, 2 x 80K) and all eight followed up at once.

| Round | Correct | Errors | Preemptions | Requests waiting (peak) | TTFT | Decode per stream | Aggregate | Gap p50 / p95 | KV reloads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 of 8 | 0 | 0 | 3 | 0.7 to 1.5 s for five; 7.9, 8.6 and 9.8 s for three large ones | 47 to 80 tok/s | 232 tok/s | 49 to 64 / 59 to 91 ms | none |
| 2 | 8 of 8 | 0 | 0 | 2 | 0.7 to 1.4 s for six; 7.8 and 8.1 s for two large ones | 55 to 79 tok/s | 251 tok/s | 41 to 62 / 64 to 68 ms | none |

All 1.40M prompt tokens were still served from GPU KV: the pool has 1.56M token slots, so idle
prefixes were not evicted. What ran out is room for eight requests to run at once (each running
request is charged 553 extra blocks). The engine did not preempt anything. It held two or three
requests in the waiting queue until others finished, about 8 s. Which sessions waited changed
between rounds (the two oldest large ones in round 1, the two newest large ones in round 2);
the small sessions never waited more than 1.5 s. Another client was active during these two
rounds (2,500 to 2,900 foreign output tokens each).

### Past the physical pool: 9 sessions, 1.69M tokens (131% of nominal, 108% of the token slots)

The same eight sessions were re-attached after a 580K-token workload had pushed several of them
out of GPU KV, and a ninth 290K session was added.

Coming back from host RAM (the 16 GiB tier, which holds about 18.5M tokens):

| Session | Tokens loaded from RAM | Bytes | Load time | Time to first token | Recomputing instead |
| --- | --- | --- | --- | --- | --- |
| 290K | 289,152 | 530 MB | 0.095 s | 1.08 s | 100 to 160 s |
| 290K | 289,024 | 529 MB | 0.085 s | 2.75 s (another client's 15K prefill in the same steps) | |
| 80K | 79,360 / 79,616 | 145 / 146 MB | 0.026 / 0.024 s | 0.53 / 0.50 s | 28 to 60 s |
| 40K | 39,296 each | 72 MB | 0.013 s | 0.43 s | 14 to 21 s |

Then all nine followed up at once:

| Round | Correct | Errors | Preemptions | KV in use (peak) | Waiting (peak) | Loaded from RAM | TTFT | Decode per stream | Aggregate | Gap p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9 of 9 | 0 | 0 | 92.7% | 3 | 268K tokens, 491 MB in 0.089 s | 0.4 to 3.4 s for eight; 11.0 s for one large | 28 to 57 tok/s | 185 tok/s | 61 / 66 to 394 ms |
| 2 | 9 of 9 | 0 | 0 | 94.8% | 2 | 422K tokens, 773 MB in 0.134 s | 0.5 to 2.5 s for seven; 9.4 s (80K) and 11.1 s (290K) | 48 to 99 tok/s | 268 tok/s | 34 to 62 / 45 to 133 ms |

Afterwards the oldest large session, asked alone, got 120K of its 291K tokens back from RAM
(221 MB in 0.049 s) and its first token in 1.05 s.

So, for the question "what happens when two big and two small sessions fit versus saturate":

- **Fit** (658K tokens at 327,680, 44% of the pool; 837K at 409,600, 65%): first token in 0.3
  to 1.7 s, 70 to 100 tok/s per stream with four streams, gaps of 40 ms.
- **More sessions than can run at once**: no error, no OOM, no wrong answer, no preemption.
  Some requests queue for 8 to 11 s behind the others, and per-stream decode falls to 30 to
  60 tok/s because more streams share each step. GPU memory did not move (80.1 GiB per GPU).
- **More context than the pool holds**: the least recently used prefixes leave the GPU. They are
  already in host RAM (stored during prefill at about 8 GB/s), and they come back at about
  5.6 GB/s: 0.1 s for a 290K session, about 1 s to first token. NVMe (L3) was not needed:
  0 MB read in every phase of the nine-session run, 4 MB in one phase of the eight-session run,
  and 128 to 384 prompt tokens per phase in three phases at 409,600 (another client was active,
  so some of that may not be this test's). `vllm:num_preemptions_total` stayed at 0 throughout.

The brief expected preemptions to fire. They did not at 131% of the nominal pool with nine
sessions and `--max-num-seqs 8`: this scheduler queues instead.

### The same at 409,600 (point C): 2 x 380K + 2 x 40K

| Phase | Tokens held | Correct | Preemptions | KV in use (peak) | Waiting (peak) | Loaded from RAM | TTFT | Decode per stream | Aggregate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fit, round 1 | 837K (67% of 1,241,787) | 4 of 4 | 0 | 65.3% | 0 | none | 1.0 and 1.3 s large; 0.34 s small | 82 to 97 tok/s | 268 tok/s |
| Fit, round 2 | 837K | 4 of 4 | 0 | 65.3% | 1 | none | 0.9 and 1.2 s large; 0.43 s small | 81 to 101 tok/s | 284 tok/s |
| 7 sessions, round 1 | 1.42M (114%) | 7 of 7 | 0 | 98.8% | 1 | 369K tokens, 675 MB in 0.122 s | 0.4 to 2.3 s for six; 8.7 s for one 380K | 53 to 79 tok/s | 234 tok/s |
| 7 sessions, round 2 | 1.42M | 7 of 7 | 0 | 75.1% | 2 | 96K tokens, 176 MB in 0.040 s | 0.4 to 1.7 s for six; 7.9 s for one 380K | 44 to 82 tok/s | 200 tok/s |

Two 380K sessions and two small ones fit with a third of the pool to spare. A third 380K session
plus two 100K sessions is where prefixes start to leave the GPU; the behavior is the same as at
327,680. Cold 380K prefills took 159 to 224 s here (about 1,700 to 2,380 tok/s) with another
client active on the engine during every one of them. No error line in the container log.

## 320K against 400K, and the hybrid

| | 327,680 | 409,600 |
| --- | --- | --- |
| GPU KV pool | 12,201 blocks, 1,284,299 tokens nominal | 11,378 blocks, 1,241,787 tokens nominal |
| Two sessions at the limit | 2 x 320K = 50% of nominal | 2 x 400K = 64% of nominal |
| Speed at equal prompt size | 30K code hot 3,576 tok/s, first touch 2,426; 300K task 154 to 201 tok/s decode | 3,661 and 2,502; 151 to 202 tok/s |
| Cold prefill of a full session, first touch | 300K: 113 to 121 s | 380K: 159 to 224 s (another client active) |
| Rule-following over a long session | 26 of 27 replies to 296K | 30 of 30 replies to 376K |
| Long reasoning task | 300K: 8 of 8 (3 on A, 5 on the 409,600 boot) | 380K: 2 of 8 |

The engine side of 400K is fine: memory, concurrency, prefix reuse and plain instruction
following all held. The reason not to make it the default is the reasoning result: on the one
380K task measured, six of eight runs spent their whole 20,000-token budget listing files and
never answered, while the same task at 300K was 8 of 8. A session that grows to 380K would also
pay 40 to 70 s more for every cold prefill.

**Hybrid (engine 409,600, DSH `contextWindow` 327,680):** nothing is gained below 327,680 (same
speed, same answers), 823 blocks of KV are lost, and the only new capability is sending more than
327,680 tokens by hand. If a 400K session is wanted for a specific job, install
`sweep-envs/balance-c-400k-b1024-lp512.env` for that job (one restart, about 3 minutes) and prefer
reasoning off or low for prompts above 320K until the reasoning result is understood.

## Windows

All four restarts went through `tools/sweep_window.sh` with
`ROLLBACK_ENV=sweep-envs/balance-a-320k-b1024.env`, `WAIT_IDLE_S`, and `SKIP_BENCH=1`. None rolled
back. Each waited for the engine to have no request in flight; other clients were interrupted
only in the sense that the engine was down for each restart.

| Window | Restart (UTC) | Healthy after | GPU KV tokens | Free after warmup (lower rank) | Volatile ECC errors | Log errors |
| --- | --- | --- | --- | --- | --- | --- |
| D | 00:10:48 | 177 s | 1,284,299 | 3.09 GiB | 0 | none |
| B | 00:56:46 | 216 s | 1,028,364 | 3.02 GiB (0.87 GiB transient reserve) | 0 | none |
| C | 01:05:39 | 167 s | 1,241,787 | 3.00 GiB | 0 | none |
| E (final) | 01:44:39 | 217 s | 1,284,299 | 3.09 GiB | 0 | none |

## Final production state

Checked at 02:07 UTC on 2026-12-20, after every test below had finished:

| Item | State |
| --- | --- |
| Unit `deepseek-hosted` | active (running) since 01:44:52 UTC, `Restart=no`, `ExecStart` still `/usr/bin/flock ... experiment.lock ... run_deepseek_hosted_fitq.sh` |
| Container | `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2`, running, not OOM-killed |
| Overrides file | byte-identical to `serve/sweep-envs/balance-e-320k-b1024-lp512.env`: `MAX_BATCHED=1024`, `MAX_MODEL_LEN=327680`, `EXTRA_VLLM_ARGS="--long-prefill-token-threshold 512"` |
| Engine `:18141` | health 200, `max_model_len` 327680, log shows `long_prefill_token_threshold: 512`, `VLLM_DSV41_ENGRAM_IO_THREADS` unset |
| Router `:8012` | health 200, reports context 327680 and `max_output_tokens` 262144 |
| GPU KV | 1,284,299 tokens, 3.92 requests of 327,680 (12,201 blocks) |
| GPUs | 80,087 and 80,241 MiB used; 0 uncorrected and 0 corrected volatile ECC errors on both |
| Container log | 0 lines matching OOM, ` ERROR ` or `Traceback` |
| Kernel log since 23:30 UTC | 0 Xid, 0 OOM-kill lines |
| `vllm:num_preemptions_total` | 0 |
| Launcher | unchanged (md5 matches `serve/run_deepseek_hosted_fitq.sh`) |
| `deepseek-autorecover.timer` | active, as before |
| DSH profiles, Mac `model_ready_gate.py` | not edited; the gate requires context >= 327680 and output 262144, both still true |

Checks on the live boot:

- `tools/sweep_stress.py` (`balance-e-stress.json`): one 175K cold prefill with seven side
  streams and an image request, eight requests in flight. All finished with text, the needle was
  quoted, the image request passed, minimum free GPU memory 1,833 and 1,679 MiB, no log errors.
- Router smoke through `:8012` (`balance-e-router-smoke.json`, `tools/longctx_eval.py`): 8 of 8
  correct, 0 errors: three needle questions and the format-adherence task at 32K and at 300K.
  Another client was generating at the same time (300K cold prefills took 127 and 141 s).
- Mixed load and pinned drift on this boot are reported above (14 of 14 and 27 of 27).

### Backups and rollback

On `ubuntuserver.local`, in `/home/alex/dsv41-a100-qual-20261125/scripts/`:

- `deepseek_hosted_fitq.env` is now a copy of `serve/sweep-envs/balance-e-320k-b1024-lp512.env`.
- `deepseek_hosted_fitq.env.bak-pre-balance-20261220T0145Z` holds the overrides that were live
  when this work started (`MAX_BATCHED=1024`, `MAX_MODEL_LEN=327680`). It was written at
  01:44 UTC from `sweep-envs/longctx-320k.env`, the file the earlier evaluation installed, and
  not copied from the installed file before the first window, which `sweep_window.sh` had
  already replaced. The two had been compared and matched before that window.
- `deepseek_hosted_fitq.env.bak-pre-longctx-20261219` (from the earlier evaluation) is unchanged.

Nothing else was changed on the server or the Mac: no DSH profile, no ready gate, no launcher,
no systemd unit, no `daemon-reload`.

To go back to the starting configuration (one restart, about 3 minutes; waits up to 15 minutes
for in-flight requests):

```bash
ssh ubuntuserver.local
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
ROLLBACK_ENV=sweep-envs/balance-e-320k-b1024-lp512.env WAIT_IDLE_S=900 SKIP_BENCH=1 \
  EXPECT_KV_TOKENS=1284299 bash tools/sweep_window.sh rollback-a sweep-envs/balance-a-320k-b1024.env
```

Or by hand:

```bash
cp /home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env.bak-pre-balance-20261220T0145Z \
   /home/alex/dsv41-a100-qual-20261125/scripts/deepseek_hosted_fitq.env
systemctl --user stop deepseek-hosted
systemctl --user reset-failed deepseek-hosted
systemctl --user start deepseek-hosted
```

## Tools

All run on the serving host with the system Python (standard library only).

- `tools/balance_common.py`: corpus packing, token counting, SSE timing, metric deltas, and a
  1 Hz host sampler (GPU, Engram and KV-L3 disk counters, container CPU, KV gauges).
- `tools/prefill_probe.py`: one cold request per prompt type with the host sampled around it.
- `tools/realctx_eval.py`: `--task synth` and `--task drift` (`--pin` adds the reminder).
- `tools/concurrency_matrix.py`: `--workload jitter` and `--workload peak`.
- `tools/balance_summary.py results/sweep-20261219`: prints the tables behind this report.

## Limits of these numbers

- **Other clients used the engine during parts of every window.** The probe and concurrency
  results record the output tokens that were not their own. The point A probes and the A, B, D
  and E mixed-load runs had none. The fit and saturation runs, the C cold prefills and the final
  router smoke had some (hundreds to a few thousand tokens per phase), which lowers their
  speeds, not their correctness. The accuracy runs cannot separate other clients from their own
  parallel seeds, so their timings are indicative only.
- **Accuracy cells are small.** Three to eight runs per cell, one prompt per size. The 380K
  failure is one prompt.
- **Fit and saturation at 327,680 were measured on the D boot** (same KV pool as A and E), so
  their per-stream decode rates are somewhat low (6 to 12% per step). Point E was not put through them again.
- **Point B has no accuracy or saturation run.** It was already dominated on memory and stall
  length.
- **The pinned-reminder test cannot prove much.** The unpinned miss rate was 1 in 57 replies, so
  a clean pinned run of 27 is consistent with the pin working and with chance.
- **Prefill speed depends on what is in the page cache.** First-touch numbers were taken at
  different times after restarts; compare bytes read per token before comparing tok/s across
  boots. One planned fresh-content probe on point A was lost to a command-line mistake
  (`--stream-tag -x1` instead of `--stream-tag=x1`).
- **Not checked:** thresholds other than 512, `VLLM_DSV41_ENGRAM_IO_THREADS=4`, why reasoning
  loops at 380K, and whether a larger `max_tokens` would let those runs finish.
- The launcher comment that says GPU KV tokens do not change with `MAX_MODEL_LEN` is wrong and
  was left alone (installed launcher not touched).
