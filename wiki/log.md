# Log (newest first)

## 2026-12-19 — Ergo under clio-agent with a 32k cap: 15/16
- With the #2430 retry and `SUB_MAX_TOKENS=32768`, Ergo scored **15/16
  (7/8)** from the files, its first clio-agent score; `answer.md` at 64
  min. Capped replies cost ~1 min each instead of ~3.8.
- clio-core: 0/16 twice, each run ending within 23 minutes after four
  failed turns. In the re-run, all four were the 2-resend budget running
  out.
- Found and fixed a bug in the retry: its notice could time out and fail
  the turn (PR #2430, 241b544b9).
- The harness records `max_tokens` and `context` in `meta.json`.

## 2026-12-19 — clio-agent truncation retry on Ergo
- clio-agent fork `develop` + the iowarp/clio-agent#2430 fix, Minerva:
  both runs 0/16, no deliverables (files ended at 85 min after the Stop
  hook's last re-drive; clio-core hit the 90-minute cap).
- The resend rescued 10 of 15 truncation episodes, but Ergo hit the
  131,072-token cap 28 times in 134 calls (~3.8 min each), using 65 and
  43 of the 90 minutes.
- New `bench/sub/truncation_episodes.py`. It reads the rotated `.zst`
  traces too, and corrects the earlier count to 10 capped replies in 6
  runs (was 5).

## 2026-12-18 — Ergo through alcf-ai and the updated clio-agent
- **alcf-ai** (Claude Code, Minerva): the second attempt scored **16/16
  (8/8)** with clio-core, Ergo's first score. Both attempts lost Ergo
  80–85 min into the cte run (HTTP 504 at 18:27 on 2026-12-16, when all
  Minerva models stopped; 404 at 20:10), so neither files run started.
- **clio-agent** fork `develop` 2016ac4ef: both runs 0/16, each ended by
  a reply that reasoned through the 131,072-token cap.
- No Claude Code reply passed ~8.9k tokens; under clio-agent 10 replies
  in 6 runs hit the cap (first counted as 5; see 2026-12-19). Corrected the 2026-12-16 claim that a different
  client would not help.
- Patched alcf-ai 0.23.0 locally (`ParameterSource` comparison broke
  `agent run claude`). Harness: `SUB_AGENT=alcf-claude`; scorer reads
  Claude Code's stream-json.
- Opened iowarp/clio-agent#2430: send a step again when its reply spent
  the whole output budget reasoning. alcf-ai has no public repository; the
  bug report goes to its author by email.

## 2026-12-16 — Ergo re-run with a 131k output cap
- All four runs score 0/16; two replies reasoned through the whole
  131,072-token cap. Ergo makes 22–44 tool calls in 90 minutes.
- Fixed on the clio-agent fork: the first-message retry
  (`fix/client-bootstrap-retry`), the SSE reconnect budget
  (`fix/client-sse-budget`), and the legacy token import limited to the
  default home (`fix/argonne-globus-sdk4`).
- Harness: the default home's ALCF token, one shared plugin store, and
  the setgid lock check.

## 2026-12-15 — clio-agent update, Ergo corrections
- clio-agent `develop` fast-forwarded to 8110abac3 (0.9.7.8). Syncing its
  environment exposed a bug: ALCF sign-in failed under globus-sdk 4, and
  the Globus `tokens.json` session was not carried over. Fixed on the
  fork, branch `fix/argonne-globus-sdk4` (408c1fce2), with tests.
- Correction: the 32,768-token cap on Ergo came from this harness
  (`CLIO_LM_MAX_TOKENS`), not from clio-agent. Ergo's cte runs were
  working until the cap, not stalled.

## 2026-12-15 — 90-minute re-runs scored
- 20 runs (the 18 zero-score timeouts plus Ergo on Minerva), 90-minute cap.
  6 score, including muse-spark-bf16 Minerva posix 16/16.
- With the longer cap, files (posix) match or beat clio-core in total
  score; the 45-minute advantage was mostly finishing in time.
- Ergo failed all 4 runs: reasoning used the whole 32,768-token output.
- Fixed `score_agents.py` scanning the wrong agent homes for a
  suffixed run root.

## 2026-12-15 — AIS check and Hormuz cables
- Checked the vessel labels against VLIZ OpenAIS vessel density for
  June 2023 (`src/ref/sub_ais_check.py`). Raw campaign AIS is not public.
- New inconsistency I-10: recreational craft are 24–33% of vessel time
  offshore Zeebrugge but 0.1% of near-cable windows. See
  [concept-ais-check.md](concept-ais-check.md).
- Added which cables cross the Strait of Hormuz to
  [concept-hormuz-transfer.md](concept-hormuz-transfer.md), with two
  corrections to the first answer.

## 2026-12-13 — query: ship counts in the Strait of Hormuz
- Filed [concept-hormuz-transfer.md](concept-hormuz-transfer.md).
- The answer is no, as published: the model gives one nearest vessel, the
  site is one in the North Sea, and there is no data from Hormuz.
- A cable crossing the traffic separation lanes could count passages after
  retraining.
- This corrects the first answer in the conversation, which said most
  traffic would not come near a cable.


## 2026-12-13 — sweep complete, all 50 runs scored
- Sweep resumed at 04:42 and finished at 18:56. gemma-4-31B-it-262k cte
  was retried; it timed out.
- `score_agents.py` left orphaned `verify.py` processes when a re-run hit
  its 15-min limit: four used about 90 cores. Fixed to run each re-run in
  its own process group and kill the group, then re-scored.
- **Results:** 13 of 50 runs scored.
  - **Best:** muse-spark-bf16 on Minerva, cte, 16/16 (8/8), written just
    before its 45-min cut-off.
  - **By mode:** cte 82 points vs posix 57.
  - **Failures:** 19 timeouts, 8 × HTTP 503 (Sophia not ready, Minerva not
    live), and Metis Mistral-Large-3 over 32k.
  - See [concept-alcf-models.md](concept-alcf-models.md).


## 2026-12-13 — partial agent sweep scored; wiki written
- The sweep was paused after 18 of 50 runs, all Tara, from 06:28 to 15:04
  on 2026-12-11, to write this wiki.
  - The pause is needed because runs lock `wiki/`, `doc/` and `results/`.
  - The remaining 32 runs resume with `sweep.sh`, which skips runs that
    have a `meta.json`.
  - That includes `cte_tara_google_gemma-4-31B-it-262k`, whose preflight
    got no manifest rows within the timeout.
- Scored with `score_agents.py --rerun` → `bench/sub/results/agents.json`
  and `agents.md`; see [concept-alcf-models.md](concept-alcf-models.md).
- Wrote [concept-clio-core-performance.md](concept-clio-core-performance.md),
  [concept-alcf-models.md](concept-alcf-models.md),
  [overview.md](overview.md) and
  [../doc/20261211_sub_clio_cae_alcf_models.md](../doc/20261211_sub_clio_cae_alcf_models.md).

## 2026-12-11 — timing, gateway outage, sweep start
- From 03:41 to 04:51 the ALCF gateway returned HTTP 500 from
  Cloudflare/nginx for every request body above about 8–10 KB, on Tara,
  Minerva and Sophia. No proxy was involved. It recovered at 05:01. Every
  clio-agent request is at least 30k tokens, so nothing could run until
  then.
- `perf_ingest.sh 3`:
  - curl 256.9 s;
  - CAE 16 streams 299.5 s;
  - CAE 32 streams 166.5 s;
  - one 32-stream rep hung in the runtime after the inflate finished
    (51 min; killed).
- `perf_access.sh 5`:
  - full X 92.6 s (h5py) vs 6.8 s (CTE);
  - quick analysis 130.8 s vs 45.9 s;
  - JSON identical 6/6;
  - full analysis 1,112 s vs 1,244 s, because XGBoost slows beside the
    runtime.
- Reference JSON regenerated with `noisy_nonzero_runs` and
  `one_window_drops_*`.
- Agent sweep started at 06:28. Its first launch failed instantly, before
  any run: the wrapper's `B` variable was overwritten by `clio_env.sh`.

## 2026-12-10/11 — clio-core fix
- HDF5 assimilation of X took 92.7–96.1 s: one thread inflating 51,200
  gzip chunks inside a runtime worker.
- `feat/cae-hdf5-parallel-inflate` (hyoklee/core 1a8424fbd, deb1ab5e0):
  - reads the chunks with `H5Dchunk_iter` + `pread`;
  - inflates them on 16 threads (10.7 s);
  - falls back to `H5Dread` for anything else;
  - adds a unit test with shuffle+deflate and deflate-only edge chunks;
  - 15/15 CAE HDF5 and Dataverse tests pass.
- Merged into `sub/dev-hdf5` (c09dc9aa8) and pushed.

## 2026-12-10 — paper vs data
- Downloaded Zenodo 15611778 (14.1 GB, md5 OK) and wrote
  `src/ref/sub_verify.py`.
- Table 3 reproduces within 0.5 points.
- Nine inconsistencies; see [concept-paper-vs-data.md](concept-paper-vs-data.md).
- Committed `feat(omni)` f4a866d and `feat(ref)` c636a08.

## 2026-12-10 — setup
- Repo turned into an LLM wiki following [well](https://github.com/hyoklee/well).
- clio-agent `develop` fast-forwarded to 1e4ae515d (0.9.7.5).
- clio-core rebuilt from `dev` 6f67feeb9 with the Well's three open fork
  branches. `fix/cae-hdf5-strings` is upstream as #1504.
- ALCF model list checked (docs.alcf.anl.gov, models page updated
  2026-12-09):
  - Minerva now serves ergo, inkling-2-small and muse-spark-bf16;
  - seven Sophia chat models with tool calling and ≥64k context were
    added. Three were cold or not ready when probed and run last;
  - 25 endpoints in all.
