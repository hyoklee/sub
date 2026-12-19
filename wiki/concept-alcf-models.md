# Concept: ALCF models on Marlinks-NS through clio-agent

**Endpoints, checked 2026-12-10.** Sources: the gateway's `list-endpoints`
and docs.alcf.anl.gov (models page updated 2026-12-09).
- **Tara:** the same 11 chat models as the Well.
- **Minerva:** now 4 models. ergo, inkling-2-small and muse-spark-bf16 are
  new there; mistral-large-4-nvfp4 was already listed.
- **Metis:** Mistral-Large-3-675B-Instruct-2512, gemma-4-31B-it and
  gpt-oss-120b.
- **Sophia, new to this series:** the Well excluded Sophia as 16–32k. Its
  catalog now lists chat models with tool calling and ≥64k context:
  gpt-oss-120b, gpt-oss-20b, gemma-4-31B-it, gemma-4-E4B-it,
  Trinity-Large-Thinking-W4A16, gemma-4-26B-A4B-it and
  nemotron-3-super-120b.
  - The last three were cold or "online but not ready" when probed, so
    they run last.
- 25 endpoints in all × {cte, posix} = 50 runs
  ([../bench/sub/sweep.sh](../bench/sub/sweep.sh)).

**Gateway outage on 2026-12-11.**
- From 03:41 to 05:01 UTC, every cluster returned HTTP 500 (Cloudflare →
  nginx) for request bodies over about 8–10 KB.
- A clio-agent turn is ≥ 30k tokens, so the sweep waited for
  `gateway_watch.log` to report a 12 KB request → 200.

**Runs.**
- One at a time, each capped at 45 minutes.
- **Modes:**
  - **cte:** the data in clio-core, read with `cte_read.py`;
  - **posix:** the Zenodo files in `data/`.
- **Scoring:** [../bench/sub/score_agents.py](../bench/sub/score_agents.py),
  16 checks, of which 8 are discovery checks
  ([concept-clio-agent-harness.md](concept-clio-agent-harness.md)).
  - Calibration: `paper.txt` scores 7/16 (0/8); the reference report
    [../doc/sub_key_findings.md](../doc/sub_key_findings.md) scores 15/16
    (8/8).
- Tables: [../bench/sub/results/agents.md](../bench/sub/results/agents.md).
  Deliverables: [../bench/sub/agent_runs/](../bench/sub/agent_runs/).

## Results: all 50 runs (2026-12-11 to 2026-12-13)

Runs that scored above zero, best first (scores x/16, discovery /8 in
parentheses):

| Model (cluster) | cte (clio-core) | posix (files) | Wall cte / posix (s) |
|---|---|---|---|
| muse-spark-bf16 (minerva) | **16/16 (8/8)**, timeout with answer written | 0 (timeout) | 2,714 / 2,712 |
| nemotron-3-ultra (tara) | 15/16 (7/8) | **14/16 (6/8)** | 2,147 / 2,703 |
| nemotron-35-super-vl (tara) | 15/16 (7/8) | **14/16 (6/8)** | 2,677 / 1,925 |
| inkling-bf16 (tara) | 14/16 (6/8) | 0 (timeout) | 2,524 / 2,714 |
| gemma-4-31B-it (metis) | 5/16 (0/8) | 11/16 (3/8) | 931 / 2,439 |
| gpt-oss-120b (sophia) | 5/16 (1/8) | 10/16 (3/8) | 1,002 / 999 |
| gpt-oss-120b (metis) | 8/16 (2/8) | 0 (timeout) | 1,025 / 2,713 |
| google/gemma-4-31B-it (sophia) | 0 (empty response) | 8/16 (1/8) | 1,430 / 1,313 |
| openai/gpt-oss-120b (tara) | 4/16 (0/8) | 0 (timeout) | 145 / 2,712 |

Every other run scored 0. By cause:

| Cause | Runs |
|---|---|
| **45-minute cap, no answer.md** | Tara: mistral-large-4 ×2, muse-spark-bf16 ×2, ergo ×2, inkling-2-small ×2, gemma-4-31B-it-262k ×2, beam-1.0-fp8 posix; Minerva: mistral-large-4-nvfp4 ×2, inkling-2-small posix |
| **Endpoint not available (HTTP 503)** | Sophia Trinity-Large-Thinking, gemma-4-26B-A4B-it, nemotron-3-super-120b ("online but not ready", ×2 each); Minerva inkling-2-small cte, ergo cte ("not currently live") |
| **Context window** | Metis Mistral-Large-3 ×2: clio-agent's first request is 34,128 tokens > 32,768 |
| **Ended without deliverables** | Tara gpt-oss-20b ×2, beam-1.0-fp8 cte; Sophia gpt-oss-20b ×2, gemma-4-E4B-it ×2 (E4B said it was "still waiting" for its file reads); Minerva ergo posix (output truncated, finish_reason=length) |

**Totals.**
- **Overall:** 13 of 50 runs scored, covering 9 of 25 endpoints.
- **By mode:**

  | | scoring runs | sum of scores | sum of discovery |
  |---|---|---|---|
  | clio-core (cte) | 8 | 82 | 31 |
  | files (posix) | 5 | 57 | 19 |

- **Most often found:** every scoring run gets the shape, the segment,
  channels 59–61 and the 100 bands. 11 of 13 find 24,250 / 50,521.
- **Rarely found:**
  - the 47.58–52.21 Hz notch: 2 of 13 (muse-spark-bf16 on Minerva,
    nemotron-3-ultra);
  - ship_info quality: 3 of 13 (muse-spark-bf16 on Minerva, inkling-bf16,
    nemotron-35-super-vl);
  - the 9/11 s steps or 8,616 per day: 6 of 13;
  - the 96.95 Hz top edge: 6 of 13.
  - In this 45-minute sweep, every run that found the notch or the ship_info issues read through
    clio-core.

**Reading this.**
- **The best answer came through clio-core:** muse-spark-bf16 on Minerva
  wrote a complete answer before it was cut off at 45 minutes. It is the
  only run to find all 8 discoveries, including the notch and the
  "Fishing vessel" / "Fishing Vessel" split. The same model on Tara timed
  out in both modes without an answer.
- **Both Nemotrons** are the only models that scored in both modes. Each
  scores one check higher with clio-core.
- **clio-core helps the strong models.** All 4 models at ≥ 14/16 either
  scored only with clio-core (muse-spark on Minerva, inkling-bf16) or
  scored higher with it (both Nemotrons).
- **Files did better for the mid-size models.** gemma-4-31B (Metis),
  gpt-oss-120b (Sophia) and gemma-4-31B (Sophia) score better on files.
  Why is not established; their transcripts were not compared.
- **Re-running the agents' verify.py**, 15-minute limit: 11 of 13 scoring
  runs re-run cleanly in 13–835 s. Two hit the limit: muse-spark on
  Minerva (it fits Table 3) and gemma-4-31B on Sophia.
- **Timeouts are compute, not the gateway.** None of the 7 timed-out logs
  from the first 18 runs has a provider error. mistral-large-4 (cte) had read all of
  X into a 7.5 GB float32 `.npy` and was starting its NC = 250 XGBoost fit
  when it was cut off. The reference Table 3 alone takes 940 s on 64
  threads.
- **"Outside refs":** 3 runs show a hit for `\.claude`. It is the
  clio-agent module `clio_agent.providers.claude_code_cancel` in its own
  log, not an outside source.
- **Sophia:** the first runs on Sophia in this series. Of 7 models, 2
  scored and 3 were never ready.


## 90-minute re-runs (2026-12-13 to 2026-12-15)

The 18 runs that timed out at 45 minutes without an answer were run again
with a 90-minute cap ([../bench/sub/rerun_timeouts.sh](../bench/sub/rerun_timeouts.sh)).
Ergo on Minerva (cte and posix) was added. Tables:
[../bench/sub/results/agents_90m.md](../bench/sub/results/agents_90m.md);
deliverables: [../bench/sub/agent_runs_90m/](../bench/sub/agent_runs_90m/).

**6 of 20 now score:**

| Model (cluster) | data | score (discovery) | wall (s) | missed |
|---|---|---|---|---|
| muse-spark-bf16 (minerva) | posix | **16/16 (8/8)** | 4,623 | — |
| mistral-large-4 (tara) | cte | 15/16 (7/8) | 4,179 | Table 3 reproduced |
| muse-spark-bf16 (tara) | posix | 15/16 (7/8) | 2,864 | ship_info quality |
| inkling-2-small (minerva) | posix | 15/16 (7/8) | 5,423, answer written before the cap | notch |
| inkling-bf16 (tara) | posix | 11/16 (3/8) | 2,950 | gap, steps, notch, ship_info, Table 3 |
| gemma-4-31B-it-262k (tara) | cte | 7/16 (1/8) | 1,727 | 9 checks |

**Still 0 (14):**
- **90-minute cap again:** muse-spark-bf16 Tara cte, mistral-large-4 Tara
  posix, mistral-large-4-nvfp4 Minerva ×2, inkling-2-small Tara ×2,
  gemma-4-31B-it-262k Tara posix, openai/gpt-oss-120b Tara posix,
  gpt-oss-120b Metis posix, beam-1.0-fp8 Tara posix.
- **Ergo, all 4 runs:**
  - Tara posix and Minerva posix: four replies each stopped at exactly
    32,768 output tokens, all of them reasoning, so no tool call or
    answer came back (`finish_reason=length`).
  - Tara cte and Minerva cte worked until the cap: 118 and 60 tool calls
    in one unfinished turn. Tara wrote a `verify.py` that fails; neither
    wrote `answer.md`.
  - **Correction (2026-12-15):** the 32,768 cap was set by this harness,
    not by clio-agent. `run_agent_sub.sh` sets `CLIO_LM_MAX_TOKENS=32768`
    for every model without its own entry, carried over from the Well.
    An earlier version of this page blamed clio-agent's fallback.
  - The gateway advertises no reasoning-effort levels for Ergo, so the
    alcf-ai client would not set one. clio-agent's thinking level is not
    sent on the ALCF (vLLM) path for a model with unknown reasoning
    controls either.

**What changes with 90 minutes.**
- **Files catch up.** Combining the best run of each tag across both
  sweeps:

  | | scoring runs | sum of scores | sum of discovery |
  |---|---|---|---|
  | clio-core (cte) | 10 | 104 | 39 |
  | files (posix) | 9 | 114 | 44 |

- muse-spark-bf16 on Minerva now finds all 8 discoveries on files too. It
  took 4,623 s on files; through clio-core it had written its 16/16 answer
  by the 45-minute cap.
- The notch is now found on files as well: 3 of 6 re-runs found it, 2 of
  them on posix. The earlier observation that only clio-core runs found
  the notch and the ship_info issues no longer holds.
- **Reading:** at 45 minutes clio-core's advantage was largely speed:
  more runs finished in time. Given 90 minutes, the strong models find the
  same things from the files. The numbers are small (one run per tag),
  so this is a tendency, not a measurement.
- **Leak check:** the scorer looked for outside references in the wrong
  agent homes (the 45-minute ones). Fixed and re-scanned. The remaining
  hits are `ps` listings of other users' processes on the shared login
  node and the omni.yaml header's file name; no run read the reference
  outputs.


## Ergo with a 131k output cap (2026-12-15 to 2026-12-16)

Re-run of Ergo on Tara and Minerva, both modes, with a 90-minute cap, the
model's 1,048,576-token context and a 131,072-token output cap
([../bench/sub/results/agents_ergo.md](../bench/sub/results/agents_ergo.md)).
These runs used clio-agent 0.9.7.8 plus the fixes below; earlier sweeps
used 0.9.7.5.

| run | tool calls | replies | reasoning tokens | replies at the 131,072 cap | end |
|---|---|---|---|---|---|
| Tara, files | 22 | 21 | 146,839 | 1 | 90-minute cap |
| Tara, clio-core | 40 | 37 | 27,723 | 0 | 90-minute cap |
| Minerva, files | 44 | 35 | 39,389 | 0 | HTTP 404 from the endpoint at 85 minutes |
| Minerva, clio-core | 40 | 36 | 182,036 | 1 | 90-minute cap (was running cross-validation) |

All four score 0/16: none wrote `answer.md`.

**What this shows.**
- **The larger output cap does not fix Ergo.** Two runs still had a reply
  that reasoned through the whole output, now 131,072 tokens.
- **Ergo is slow at this task:** about 2½ minutes per step, so 20–44
  tool calls in 90 minutes. The models that scored made far more progress
  in the same time.
- **Reasoning effort:** a direct request with `reasoning_effort`
  low/high made no visible difference (89, 312 and 100 tokens for none,
  low and high on a short question). The gateway lists no effort levels
  for Ergo, and clio-agent sends none on the ALCF (vLLM) path.
- ~~So the alcf-ai client would not help.~~ Wrong: through alcf-ai
  (Claude Code) Ergo scored 16/16; see below.
- **Leak check:** Ergo noticed the `omni.yaml` header comment naming
  `doc/sub_key_findings.md` and `src/ref/sub_verify.py`, and called them
  "likely hidden clues". They were locked, so it could not read them.
  Runs now get a copy of `omni.yaml` without those two comment lines.

**Problems found on the way, all fixed.** Failed attempts are kept in
`old_agent_runs/` in scratch.

| Problem | Fix |
|---|---|
| ALCF sign-in failed after syncing clio-agent: the code imported globus-sdk 3's `tokenstorage` while requiring globus-sdk ≥ 4.6 | fork `fix/argonne-globus-sdk4` |
| The Globus `tokens.json` session was not carried over | same branch: imported into the default home |
| A run's own home imported that stale file and was refused ("high-assurance timeout") | same branch: legacy import into the default home only; the harness now passes the default home's token |
| `clio-agent -q` gave up on the recoverable 503 `agent_bootstrap_syncing` while session tools loaded | fork `fix/client-bootstrap-retry`: retry for up to 15 minutes |
| The SSE reconnect budget was spent over a whole run, so a long run gave up at 73 minutes | fork `fix/client-sse-budget`: refill after progress |
| Every fresh run home downloaded the marketplace plugins again (over 5 minutes at a slow hour) | harness: one shared plugin store |
| The harness lock took a locked setgid directory (mode 2000) for unlocked, recorded 2000 and left it locked | harness: compare permission bits only |
| clio-core ingest hung twice (a lost task) | succeeded on a clean runtime restart; not fixed |

## Ergo through alcf-ai, and the updated clio-agent (2026-12-16 to 2026-12-18)

Minerva only, 90-minute cap, same prompts, workspace, preflight, Stop hook
and locks. Run roots `agent_runs_alcfai`, `agent_runs_alcfai2` and
`agent_runs_ergo_dev`.

| run | client | end | tool calls | output tokens | deliverables | score |
|---|---|---|---|---|---|---|
| alcf-ai 1, clio-core | Claude Code | HTTP 504 at 80 min (Minerva's models stopped) | 54 | 62,551 | `verify.py` | 0/16 |
| alcf-ai 1, files | Claude Code | HTTP 404 at start (Ergo stopped) | 0 | 0 | none | 0/16 |
| alcf-ai 2, clio-core | Claude Code | HTTP 404 at 85 min, after `answer.md` (66 min) | 72 | 76,611 | both | **16/16 (8/8)** |
| alcf-ai 2, files | Claude Code | HTTP 404 at start | 0 | 0 | none | 0/16 |
| clio-agent, files | clio-agent 2016ac4ef | reply truncated at 131,072 tokens, 52 min | — | — | `verify.py` | 0/16 |
| clio-agent, clio-core | clio-agent 2016ac4ef | reply truncated at 131,072 tokens, 23 min | — | — | none | 0/16 |

clio-agent reports no token usage on the ALCF path, hence "—".

**What this shows.**
- **Ergo can do the task.** alcf-ai 2 with clio-core found every
  reference finding and all 8 discoveries. It read everything through
  `cte_read` (full `X`, 14.95 GB, in 15.2 s), and touched nothing outside
  its workspace but its own Claude Code task output (the one "outside
  ref", `/tmp/claude-…/tasks`) and the prompt's venv.
- **The client matters for Ergo.** Under Claude Code (gateway `messages`
  endpoint) the largest of about 285 replies was ~8.9k tokens. Under
  clio-agent (chat completions) 10 replies in 6 runs reasoned through the
  whole 131,072-token cap with no text, taking 4–25 minutes each. Each
  failed its turn, and the Stop hook re-drove it. The cause is not
  confirmed. (First counted as 5, missing the rotated `.zst` traces.)
- **clio-agent stops on that error** although it marks it recoverable.
  Retrying the call would have let both runs continue; the files run had
  just matched the NC=50 baseline (accuracy 88.86 vs 89.23).
- **Minerva's Ergo is not stable for long runs:** it stopped twice, 80–85
  minutes into a run (the first time all four Minerva models stopped).
  So alcf-ai on files is still untested.
- **alcf-ai 0.23.0 bug** (patched locally): `agent run` compares Typer's
  vendored `ParameterSource` with Click's, so `agent run claude` always
  fails with "--provider-prefix is only supported for OpenCode and Codex".
  `_is_default_parameter` already handles this; using it fixes all three
  checks.

**Harness** ([run_agent_sub.sh](../bench/sub/run_agent_sub.sh)):
`SUB_AGENT=alcf-claude` runs `alcf-ai agent run claude` with a fresh
`CLAUDE_CONFIG_DIR` per run, web tools denied, the same Stop hook and
`--output-format stream-json`. `rerun_timeouts.sh` takes
`SUB_LOCK_EXTRA`; these runs also locked this repo's other Claude
transcripts and memory. User namespaces are off on the login node, so a
mount-namespace sandbox was not possible.

**Retry candidates:**
- alcf-ai on files, when Ergo stays up;
- ~~clio-agent with a retry on an all-reasoning truncated reply
  ([iowarp/clio-agent#2430](https://github.com/iowarp/clio-agent/pull/2430))~~:
  done, 0/16 (next section);
- the 8 HTTP 503 runs;
- Mistral-Large-3, once clio-agent's base prompt fits in 32k.

## clio-agent with the truncation retry (2026-12-19)

Fork `develop` 2016ac4ef plus the
[iowarp/clio-agent#2430](https://github.com/iowarp/clio-agent/pull/2430)
fix (branch `sub/ergo-retry`). When a reply reasons through the whole
output budget with no text and no tool call, the fix sends the step again,
up to 2 times. Minerva, 90-minute cap, run root `agent_runs_ergo_retry`.
[../bench/sub/truncation_episodes.py](../bench/sub/truncation_episodes.py)
counts the episodes (consecutive capped replies) from the semantic traces,
including the rotated `.zst` files.

| run | LM calls | capped replies | episodes | saved by a resend | budget ran out | minutes in capped replies | end | score |
|---|---|---|---|---|---|---|---|---|
| before, files | 48 | 4 | 4 | — | 4 | 20.3 | truncated, 52 min | 0/16 |
| before, clio-core | 29 | 4 | 4 | — | 4 | 17.1 | truncated, 23 min | 0/16 |
| with fix, files | 58 | 17 | 8 | 4 | 4 | 65.4 | truncated, 85 min (Stop hook capped) | 0/16 |
| with fix, clio-core | 76 | 11 | 7 | 6 | 1 | 42.8 | 90-minute cap | 0/16 |

**What this shows.**
- **The fix works:** 10 of 15 episodes recovered after one or two resends
  (23 resends, 10 recoveries). Each would have failed the turn before.
- **It is not enough for Ergo.** Capped replies came far more often in
  these runs (28 in 134 calls, against 8 in 77), at ~3.8 min each. They
  took 65 of the files run's 85 minutes and 43 of the clio-core run's 90.
  Neither run wrote `verify.py` or `answer.md`.
- The higher rate is from one run per mode, so it may be load or chance.
  The resend re-sends the same request.
- So under clio-agent's chat-completions path the limit is Ergo's
  reasoning length. Claude Code (≤ ~8.9k per reply) remains the only
  client that got Ergo to a score. A smaller per-call output cap would
  make failures cheaper but would also cut off the long replies that did
  end in a tool call (up to 111k tokens).
- The audit record `lm.truncation.retry` goes to the stream-audit log,
  which these runs did not enable; the retries show as consecutive
  `lm.call` events in the semantic trace.
- The one "outside ref" in the clio-core run is a false positive: the
  logger name `clio_agent.providers.claude_code_cancel` matches `\.claude`.

## The retry with a 32k output cap (2026-12-19)

Same as above with `SUB_MAX_TOKENS=32768`. Run roots `agent_runs_ergo_32k`
and `agent_runs_ergo_32k2` (the clio-core re-run).

| run | output cap | LM calls | capped replies | episodes | saved by a resend | budget ran out | minutes in capped replies | end | score |
|---|---|---|---|---|---|---|---|---|---|
| files | 131,072 | 58 | 17 | 8 | 4 | 4 | 65.4 | truncated, 85 min | 0/16 |
| clio-core | 131,072 | 76 | 11 | 7 | 6 | 1 | 42.8 | 90-minute cap | 0/16 |
| files | 32,768 | 111 | 16 | 7 | 5 | 2 | 12.7 | `answer.md` at 64 min, then truncated at 66 min | **15/16 (7/8)** |
| clio-core | 32,768 | 49 | 12 | 6 | 2 | 2 (+ 2 turns failed by the notice bug) | 9.6 | turn failed at 22 min (notice timeout) | 0/16 |
| clio-core, re-run with the notice fix | 32,768 | 45 | 15 | 7 | 3 | 4 | 13.1 | truncated, 23 min (Stop hook capped) | 0/16 |

**What this shows.**
- **With the retry and a 32k cap, Ergo scores under clio-agent: 15/16
  (7/8) from the files.** It found every reference finding. It missed
  `table3_reproduced`: it reported Table 3 as not exactly reproduced
  (accuracy and F1 within 0.45 points, MAE 30–49 m lower).
- **The cap sets the price of each failure.** At 32k a capped reply takes
  about 1 minute, so most episodes cost a minute or two and end in a
  usable reply.
- **The resend budget (2) is the limit now.** The clio-core re-run ran out
  of it 4 times within 23 minutes. Each time the turn failed, and the Stop
  hook re-drives only 3 times. A larger `CLIO_LM_TRANSIENT_RETRIES` is
  the next thing to try.
- **Retry-notice bug, fixed:** `post_model_notice` → `after_live_chunks`
  waits 10 s for the live-chunk loop. That loop was still flushing the
  discarded reply's reasoning deltas (the event bus dropped over 2,000),
  so the `TimeoutError` failed the turn (twice in the first clio-core run).
  Now caught and logged (PR #2430,
  241b544b9). The connection-retry notice in the same module has the same
  unguarded call.
- Outside refs: the clio-core re-run's one hit is a `PATH` value in a tool
  result that contains `~/.claude/rm-guard` (inherited from the launching
  shell), not a read.

Related: [concept-clio-core-performance.md](concept-clio-core-performance.md).
