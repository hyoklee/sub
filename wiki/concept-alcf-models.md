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

**Retry candidates:**
- the 8 HTTP 503 runs;
- Ergo with a lower reasoning effort or a larger output cap;
- Mistral-Large-3, once clio-agent's base prompt fits in 32k.

Related: [concept-clio-core-performance.md](concept-clio-core-performance.md).
