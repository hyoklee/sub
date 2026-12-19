# Marlinks-NS with clio-core CAE and ALCF models (2026-12-11 to 12-13)

**Status.** Complete: data access measured, and all 50 agent runs
(25 endpoints × 2 modes) scored. The sweep ran from 2026-12-11 06:28 to
2026-12-13 18:56 UTC, paused for 37 h on 12-11/12.

**Setup.**
- One Aurora login node.
- clio-core: hyoklee/core `sub/dev-hdf5` c09dc9aa8, which is `dev`
  6f67feeb9 plus four fork branches. The runtime has 32 workers and a
  40 GB RAM tier.
- clio-agent: `develop` 1e4ae515d (0.9.7.5).
- Data: Zenodo 15611778 v1.0.0, 14.1 GB; X is 14.95 GB raw.

## 1. clio-core change: parallel inflate of gzip-chunked HDF5

`X` is gzip-4 in 51,200 chunks. CAE's HDF5 assimilator read it with one
`H5Dread`, which inflated every chunk on one runtime thread: 92.7–96.1 s.

`feat/cae-hdf5-parallel-inflate` (1a8424fbd, deb1ab5e0):
- reads the raw chunks with `H5Dchunk_iter` + `pread`;
- inflates and unshuffles them on `CAE_HDF5_INFLATE_THREADS` threads
  (default 16);
- checks the first and last chunk against `H5Dread`;
- falls back to `H5Dread` for any other filter, unallocated chunk or error.

| inflate threads | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| assimilate X (s) | 92.7–96.1 | 43.8–52.0 | **10.7–10.8** | 8.7–8.8 |

**Testing:**
- all 6 datasets are byte-identical to h5py;
- a new unit test covers shuffle+deflate float64 and deflate int32 with
  edge chunks;
- 15/15 CAE HDF5 and Dataverse tests pass.

## 2. Getting the data: 3 cold reps, median

| path | total (s) | detail |
|---|---|---|
| curl, 16 ranged streams | 256.9 [229.0–265.4] | download only |
| clio-cae, 16 streams | 299.5 [273.0–301.3] | prefetch 258.1 + assimilate 32.9 [10.5–35.7] |
| clio-cae, 32 streams | 166.5 [162.9–170.1], n=2 | prefetch 145.0 + assimilate 15.6 |

**Notes:**
- Zenodo bandwidth dominates.
- curl at 32 streams was not measured.
- One 32-stream rep hung: a runtime task never completed after the inflate
  finished, with no HDF5 or CAE code on any stack. It was killed after
  51 min.

## 3. Reading and analysing: 5 reps, median

| | from files (h5py) | from clio-core | speed-up |
|---|---|---|---|
| one window | 1.38 s | 0.29 s | 4.8× |
| one day (8,616 windows) | 12.35 s | 0.87 s | 14× |
| 10 channels, all windows | 7.50 s | 6.82 s | 1.1× |
| all of X | 92.58 s | 6.80 s | 13.6× |
| quick analysis (all checks but Table 3) | 130.8 s | 45.9 s | 2.9× |
| full analysis (with Table 3), n=1 | 1,112.5 s | 1,243.9 s | 0.89× |

**Notes:**
- The JSON is identical in all 6 comparisons.
- The full analysis is XGBoost-bound: 941 s vs 1,168 s. XGBoost's 64
  threads share the node with the runtime's 32 workers.

## 4. Paper vs data

[sub_key_findings.md](sub_key_findings.md):
- Table 3 reproduces within 0.5 points.
- Nine inconsistencies, chiefly:
  - class counts 24,250 / 50,521, not 22,347 / 52,424;
  - channels 59–61 non-zero in 862 windows;
  - a 20 h hole and 359 windows per hour;
  - bands of 4–96.95 Hz with a 47.58–52.21 Hz notch;
  - a below-1 km MAE that needs a model trained on near windows only.

## 5. ALCF models through clio-agent (50 runs)

25 endpoints:
- Tara 11;
- Minerva 4 (3 new there);
- Metis 3;
- Sophia 7 (new: tool calling, ≥ 64k context).

Each runs × {cte, posix}, capped at 45 minutes. There are 16 checks, 8 of
them discovery checks. Calibration: the paper scores 7/16 (0/8) and the
reference report 15/16 (8/8).

| Model (cluster) | cte (clio-core) | posix (files) |
|---|---|---|
| muse-spark-bf16 (minerva) | **16/16 (8/8)** | 0 (timeout) |
| nemotron-3-ultra (tara) | 15/16 (7/8) | **14/16 (6/8)** |
| nemotron-35-super-vl (tara) | 15/16 (7/8) | **14/16 (6/8)** |
| inkling-bf16 (tara) | 14/16 (6/8) | 0 (timeout) |
| gemma-4-31B-it (metis) | 5/16 | 11/16 (3/8) |
| gpt-oss-120b (sophia) | 5/16 (1/8) | 10/16 (3/8) |
| gpt-oss-120b (metis) | 8/16 (2/8) | 0 (timeout) |
| gemma-4-31B-it (sophia) | 0 (empty response) | 8/16 (1/8) |
| gpt-oss-120b (tara) | 4/16 | 0 (timeout) |
| 16 other endpoints | 0 | 0 |

**Why the other runs scored 0:**
- 18 timeouts without `answer.md` (19 runs hit the cap; muse-spark on
  Minerva wrote its answer first);
- 8 HTTP 503 ("not ready" on Sophia, "not live" on Minerva);
- 2 context overflows (Metis Mistral-Large-3, 32k);
- 9 exits without deliverables, including 2 empty responses and 1
  truncated output.

**Findings:**
- **Totals by mode:**

  | | scoring runs | sum of scores | sum of discovery |
  |---|---|---|---|
  | clio-core (cte) | 8 | 82 | 31 |
  | files (posix) | 5 | 57 | 19 |

- **The strong models do better with clio-core.** All four models at
  ≥ 14/16 either scored only with it or scored higher with it.
  - The one perfect answer, muse-spark-bf16 on Minerva, came through
    clio-core.
  - So did every run that found the notch or the ship_info issues.
- **Three mid-size models did better on files:** gemma-4-31B (Metis and
  Sophia) and gpt-oss-120b (Sophia).
- **Timeouts are compute-bound.** The 7 timed-out logs checked show no
  provider errors. A 90-minute cap would likely turn several into answers.
- **Gateway outage:** 2026-12-11 03:41–05:01 UTC, HTTP 500 for bodies over
  about 8–10 KB on every cluster. The sweep started after it recovered.


### 5a. Addendum 2026-12-15: 90-minute re-runs (20 runs)

The 18 zero-score timeouts were re-run with a 90-minute cap, plus Ergo on
Minerva. 6 of 20 now score:
- muse-spark-bf16 Minerva posix **16/16 (8/8)**;
- mistral-large-4 Tara cte, muse-spark-bf16 Tara posix and
  inkling-2-small Minerva posix 15/16 (7/8);
- inkling-bf16 Tara posix 11/16 (3/8);
- gemma-4-31B-it-262k Tara cte 7/16 (1/8).

The other 14 still score 0: 10 hit the 90-minute cap again, and all 4
Ergo runs failed. On posix, replies were cut off at the harness's
32,768-token output cap, all of it reasoning. On cte, the runs were still
working (60 and 118 tool calls) when the cap hit.

**This revises the conclusion above.** Best run per tag across both
sweeps: clio-core 10 runs, 104 points (39 discovery); files 9 runs, 114
points (44 discovery). With 90 minutes the strong models find the notch
and the other discoveries from the files too. At 45 minutes clio-core's
advantage was mainly that more runs finished in time. One run per tag, so
this is a tendency, not a measurement.

Tables: [../bench/sub/results/agents_90m.md](../bench/sub/results/agents_90m.md);
details: [../wiki/concept-alcf-models.md](../wiki/concept-alcf-models.md).


### 5b. Addendum 2026-12-16: Ergo with a 131k output cap

Ergo was re-run on Tara and Minerva, both modes, 90 minutes each, with its
full 1M context and a 131,072-token output cap. All four score 0/16:
- three hit the time cap, and Minerva files ended on an HTTP 404 from
  the endpoint;
- Ergo made 22–44 tool calls per run, about 2½ minutes per step;
- two runs again had a reply that reasoned through the whole output cap.

~~Neither the output cap nor a different client would fix this.~~
Corrected in 5c: through Claude Code (alcf-ai) Ergo scored 16/16. Getting
there exposed four clio-agent bugs (ALCF sign-in under globus-sdk 4, the
token carry-over, the first-message retry and the SSE reconnect budget).
They are fixed on the fork. Details:
[../wiki/concept-alcf-models.md](../wiki/concept-alcf-models.md).

### 5c. Addendum 2026-12-18: Ergo through alcf-ai, and the updated clio-agent

Minerva only, 90 minutes per run, same prompts, workspace, preflight,
Stop hook and locks.
- **alcf-ai** (Claude Code through the gateway's Anthropic `messages`
  endpoint, `alcf-ai agent run claude -m ergo -c minerva`):
  **Ergo scored 16/16 (8/8 discovery) with clio-core**, its first score in
  any run. `answer.md` was done 66 minutes in, after 72 tool calls (7.8M
  input, 77k output tokens). Its `verify.py` re-runs in 21 s (the XGBoost
  part runs with `--baseline`).
  - Both alcf-ai attempts lost Ergo 80–85 minutes into the cte run: the
    first ended on an HTTP 504 at 18:27, when all four Minerva models
    stopped; the second on a 404 at 20:10. Each posix run then started
    against a stopped model (404) and never ran. Files with alcf-ai is
    still untested.
- **clio-agent** (fork `develop` 2016ac4ef: upstream's unified auth plus
  the fork's fixes): both runs 0/16. Each ended on a reply that reasoned
  through the whole 131,072-token cap with no text (posix after 52 min,
  with `verify.py`; cte after 23 min). clio-agent fails the turn on this
  error although it marks it recoverable.

**Why the clients differ.** Under Claude Code no Ergo reply exceeded
~8.9k tokens (about 285 replies, none at the cap). Under clio-agent
(OpenAI chat-completions path) 10 replies in 6 runs reasoned through the
whole cap (first counted as 5: the count missed the rotated `.zst` trace
files; recounted with
[../bench/sub/truncation_episodes.py](../bench/sub/truncation_episodes.py)). The cause is not confirmed; the endpoint and request shape
differ. One run per mode, so this is a tendency.

alcf-ai 0.23.0 needed a local patch first: `agent run` compared Typer's
vendored `ParameterSource` with Click's, so `agent run claude` always
failed with "--provider-prefix is only supported for OpenCode and Codex".

Tables: [../bench/sub/results/agents_alcfai2.md](../bench/sub/results/agents_alcfai2.md),
[../bench/sub/results/agents_alcfai.md](../bench/sub/results/agents_alcfai.md),
[../bench/sub/results/agents_ergo_dev.md](../bench/sub/results/agents_ergo_dev.md).
Details: [../wiki/concept-alcf-models.md](../wiki/concept-alcf-models.md).

### 5d. Addendum 2026-12-19: clio-agent with the truncation retry

Same Minerva setup as 5c, with clio-agent fork `develop` 2016ac4ef plus
the fix from iowarp/clio-agent#2430. When a reply spends the whole output
budget on reasoning, the fix sends the step again, up to
`CLIO_LM_TRANSIENT_RETRIES` (2) times. **Both runs still score 0/16 with
no deliverables.** posix ended at 85 min, when the Stop hook's third
re-drive also failed; cte hit the 90-minute cap.

| run | LM calls | replies at the cap | episodes | saved by a resend | budget ran out | minutes in capped replies |
|---|---|---|---|---|---|---|
| before the fix, files (5c) | 48 | 4 | 4 | — | 4 | 20.3 |
| before the fix, clio-core (5c) | 29 | 4 | 4 | — | 4 | 17.1 |
| with the fix, files | 58 | 17 | 8 | 4 | 4 | 65.4 |
| with the fix, clio-core | 76 | 11 | 7 | 6 | 1 | 42.8 |

An episode is a run of consecutive capped replies.
- **The retry works as designed.** 10 of 15 episodes ended in a usable
  reply after one or two resends. Each of these would have failed the
  turn before. 23 resends gave 10 recoveries.
- **It does not make Ergo finish.** These runs hit the cap much more often
  than before (28 capped replies in 134 calls, against 8 in 77). Each
  capped reply takes about 3.8 minutes (210–273 s). They took 65 of
  posix's 85 minutes and 43 of cte's 90.
- One run per mode at a busy time, so the higher rate may be load or
  chance. The retry has no visible way to cause it: it re-sends the same
  request.
- Takeaway: on the chat-completions path, Ergo's long reasoning, not the
  error handling, is what stops it. A smaller per-call output cap would
  make each capped reply cheaper. It would also cut off the few long
  replies that did produce tool calls (up to 111k tokens in cte).

Tables: [../bench/sub/results/agents_ergo_retry.md](../bench/sub/results/agents_ergo_retry.md),
[../bench/sub/results/truncation_ergo_retry.json](../bench/sub/results/truncation_ergo_retry.json),
[../bench/sub/results/truncation_ergo_dev.json](../bench/sub/results/truncation_ergo_dev.json),
[../bench/sub/results/truncation_ergo.json](../bench/sub/results/truncation_ergo.json).

### 5e. Addendum 2026-12-19: the retry with a 32k output cap

Same setup as 5d (clio-agent fork `develop` + the #2430 retry), with the
per-call output cap lowered from 131,072 to 32,768 tokens
(`SUB_MAX_TOKENS=32768`; `meta.json` now records the cap and context).

| run | output cap | LM calls | capped replies | episodes | saved by a resend | budget ran out | minutes in capped replies | end | score |
|---|---|---|---|---|---|---|---|---|---|
| files | 131,072 | 58 | 17 | 8 | 4 | 4 | 65.4 | truncated, 85 min | 0/16 |
| clio-core | 131,072 | 76 | 11 | 7 | 6 | 1 | 42.8 | 90-minute cap | 0/16 |
| files | 32,768 | 111 | 16 | 7 | 5 | 2 | 12.7 | `answer.md` at 64 min, then truncated at 66 min | **15/16 (7/8)** |
| clio-core | 32,768 | 49 | 12 | 6 | 2 | 2 (+ 2 turns failed by the notice bug) | 9.6 | turn failed at 22 min (notice timeout) | 0/16 |
| clio-core, re-run with the notice fix | 32,768 | 45 | 15 | 7 | 3 | 4 | 13.1 | truncated, 23 min (Stop hook capped) | 0/16 |

- **Ergo scored 15/16 (7/8 discovery) on files.** This is its first score
  through clio-agent. `answer.md` came at 64 minutes, and its `verify.py`
  re-runs in 847 s. It found every reference finding and 7 of the 8
  discoveries. It missed only `table3_reproduced`: it called Table 3 "not
  reproduced exactly", although accuracy and F1 were within 0.45 points.
  It read `X` in 82–92 s.
- **Why the smaller cap helps:** a capped reply now costs about 1 minute,
  not 3.8. The resend can then afford to try again: capped replies took
  13 of the 66 minutes, against 65 of 85 at the 131k cap.
- **clio-core did not finish.** Each run lost four turns within 23
  minutes, and the run ends after the Stop hook's 3 re-drives. In the
  re-run, all four were episodes where the reply and both resends were
  capped. In the first run, two were such episodes and two were the
  notice bug below.
- **A bug in the retry**, found by the first clio-core run: the retry's
  notice to the person waited up to 10 s for the live stream. That stream
  was still busy with the discarded reply's reasoning, so the wait timed
  out and failed the turn. Fixed on the PR branch (241b544b9: catch and
  log, as the stall notice already did). In the re-run the guard fired
  once and the turn went on.
- One run per configuration, so the files-vs-clio-core difference here
  is not a finding about clio-core.

Tables: [../bench/sub/results/agents_ergo_32k.md](../bench/sub/results/agents_ergo_32k.md),
[../bench/sub/results/agents_ergo_32k2.md](../bench/sub/results/agents_ergo_32k2.md),
[../bench/sub/results/truncation_ergo_32k.json](../bench/sub/results/truncation_ergo_32k.json),
[../bench/sub/results/truncation_ergo_32k2.json](../bench/sub/results/truncation_ergo_32k2.json).

Per-run tables: [../bench/sub/results/agents.md](../bench/sub/results/agents.md).
Deliverables: [../bench/sub/agent_runs/](../bench/sub/agent_runs/).
Wiki: [../wiki/concept-clio-core-performance.md](../wiki/concept-clio-core-performance.md),
[../wiki/concept-alcf-models.md](../wiki/concept-alcf-models.md).
