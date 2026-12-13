# Concept: the clio-agent harness for Marlinks-NS

[../bench/sub/run_agent_sub.sh](../bench/sub/run_agent_sub.sh) is adapted
from the Well's `run_agent_well.sh`, itself from jerk.
- **Agent:** clio-agent `develop` 1e4ae515d (0.9.7.5), run unattended
  (`clio-agent -q --json --workspace`), with one agent home per run on
  `/lus/flare`.
- **Provider:** `argonne_metis`, with `CLIO_LM_API_BASE` set to the
  gateway URL:
  - `…/resource_server/<cluster>/api/v1` for Tara, Minerva and Metis;
  - `…/sophia/vllm/v1` for Sophia.
- **Context window** comes from docs.alcf.anl.gov (models page,
  2026-12-09). The output cap is 32k (16k for 64k windows).
  - 1M: Tara and Minerva, except below;
  - 262k: gemma-4-31B-it-262k (Tara), gemma-4-31B-it (Metis), Sophia's
    gemma-4-26B-A4B-it and nemotron-3-super-120b;
  - 131k: gpt-oss-120b (Tara, Metis), Sophia's gpt-oss-20b, gemma-4-E4B-it
    and Trinity-Large-Thinking;
  - 128k: Sophia's gemma-4-31B-it;
  - 64k: gpt-oss-20b (Tara), Sophia's gpt-oss-120b;
  - 32k: Mistral-Large-3 (Metis).
- **Workspace:**
  - `paper.txt` (pdftotext of `doc/sub.pdf`);
  - `prompt.txt` ([prompt_cte.txt](../bench/sub/prompt_cte.txt) or
    [prompt_posix.txt](../bench/sub/prompt_posix.txt));
  - cte mode: `cte_read.py`, `clio_env.sh`, `clio_sub.yaml` and `omni.yaml`;
  - posix mode: `data/` with hard links to the record's four files
    (read-only).
- **Task** ([task.txt](../bench/sub/task.txt)): verify the paper's key
  findings from the data. Deliverables are `verify.py` and `answer.md`.
  The prompt names the topics (dimensions, period, noisy channels,
  segment, bands, class balance, environment, Table 3) but none of the
  inconsistencies.
- **Preflight (cte):** the runtime must still list 16 manifest rows.
- **Stop hook:** `deliverables_stop_hook.py` makes the agent continue until
  `verify.py` and `answer.md` exist, at most 3 times.
- **Locks:** while an agent runs, everything that holds answers or another
  copy of the data is `chmod 000` and restored on exit:
  - `src/`, `doc/`, `wiki/` and `results/`;
  - `ref/`, `ref_misc/`, `zen/`, `perf*` and `dvcache`;
  - other runs' workspaces and homes, the scratchpad, and `~/well` and
    `~/jerk` with their scratch directories.

**Scoring** ([../bench/sub/score_agents.py](../bench/sub/score_agents.py)):
16 regex checks on `answer.md`.
- **8 stated in the paper,** passable by quoting it: shape, period,
  segment, channels 59–61, 22,347, the meteo ranges, Table 3 numbers, and
  100 bands.
- **8 discovery checks:**
  - 24,250 / 50,521;
  - 59–61 not always zero (862);
  - the 20 h hole or 2,464 windows on 22 June;
  - 359 per hour, 8,616 per day or the 9/11 s steps;
  - 96.95 Hz;
  - the 47.58–52.21 Hz notch;
  - the ship_info case duplicate, misspelling or 2,198 NaN;
  - Table 3 numbers computed rather than quoted. This needs a value within
    15% of the reference global MAE, or 1.5 points of its accuracy or F1,
    that is not printed in the paper.
- **Calibration:** `paper.txt` scores 7/16 and 0/8 discovery.
- **Also:** every `verify.py` is re-run with timing, and the workspace and
  agent home are grepped for outside references.

**Lessons carried over from the Well.**
- Keep `sweep.log` and the runtime log out of the lock list.
- Edit `run_agent_sub.sh` during a sweep only by `mv`-ing a new copy into
  place.
- `ulimit -c 0` everywhere ([the Well wiki](https://github.com/hyoklee/well/blob/main/wiki/concept-home-quota.md)).

Related: [concept-alcf-models.md](concept-alcf-models.md).
