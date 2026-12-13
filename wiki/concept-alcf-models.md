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

## Results so far: 18 of 50 runs (Tara, 2026-12-11)

| Model (Tara) | Score cte | Score posix | Discovery cte | Discovery posix | Wall cte / posix (s) |
|---|---|---|---|---|---|
| nemotron-3-ultra | **15/16** | 14/16 | **7/8** | 6/8 | 2,147 / 2,703 |
| nemotron-35-super-vl | **15/16** | 14/16 | **7/8** | 6/8 | 2,677 / 1,925 |
| openai/gpt-oss-120b | 4/16 | 0 (timeout, verify.py only) | 0/8 | 0/8 | 145 / timeout |
| beam-1.0-fp8 | 0 (exited, no deliverables) | 0 (timeout) | 0 | 0 | 255 / timeout |
| openai/gpt-oss-20b | 0 (exited, no deliverables) | 0 (exited, no deliverables) | 0 | 0 | 174 / 186 |
| mistral-large-4 | 0 (timeout) | 0 (timeout) | 0 | 0 | timeout |
| muse-spark-bf16 | 0 (timeout) | 0 (timeout) | 0 | 0 | timeout |
| google/gemma-4-31B-it-262k | not run: preflight got no manifest rows | 0 (timeout) | – | 0 | – / timeout |

**Reading this.**
- **Both Nemotron models find almost everything.** Each found 24,250 /
  50,521, channels 59–61 non-zero, the 20 h hole and the 2,464-window day,
  the 9/11 s steps, and the 96.95 Hz top band.
- **They also reproduce Table 3.** nemotron-3-ultra's global MAE (799.72 m)
  and unrestricted below-1 km MAE (421.42 m) equal the reference to the
  digit.
- **What they missed:**
  - nemotron-3-ultra missed only the ship_info quality issues in cte, and
    also the notch in posix;
  - nemotron-35 missed the 47.58–52.21 Hz notch in both modes, and also
    ship_info in posix.
- **cte vs posix:** with both modes run, each Nemotron scores one check
  higher with clio-core (15 vs 14).
  - The posix runs spend 90 s per full read of X.
  - nemotron-3-ultra finished 556 s sooner with clio-core. nemotron-35
    took 752 s longer.
- **Timeouts (7 runs) are compute, not the gateway.**
  - None of the 7 timed-out agent logs has a provider error. The only HTTP
    error is a 401 from Hugging Face's model-metadata catalog.
  - mistral-large-4 (cte) had read all of X into a 7.5 GB float32 `.npy`
    and was starting its NC = 250 XGBoost fit when it was cut off.
  - The reference Table 3 alone takes 940 s on 64 threads.
- **Not the leaders here:** muse-spark-bf16 and mistral-large-4 led the
  Well, but here they wrote nothing within 45 minutes.
- **Quick exits:** gpt-oss-20b and beam-1.0-fp8 (cte) ended in about
  3–4 min with rc 0 and no deliverables, despite the stop hook.
- **"Outside refs":** 3 runs show a hit for `\.claude`. It is the
  clio-agent module `clio_agent.providers.claude_code_cancel` in its own
  log, not an outside source.

**Pending:**
- the other 32 runs (Tara inkling ×2 and ergo, Minerva, Metis, Sophia);
- a retry of gemma-262k cte.

Related: [concept-clio-core-performance.md](concept-clio-core-performance.md).
