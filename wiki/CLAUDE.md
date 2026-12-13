# Marlinks-NS DAS Wiki — Schema

This wiki documents the Marlinks-NS DAS dataset (Ramirez-Torres et al.,
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
in Submarine Cable Protection", arXiv:2607.28306; data: Zenodo record
15611778, doi:10.5281/zenodo.15611778). It covers three things:
- what the data shows against the paper;
- how the data is ingested into clio-core with CAE;
- how ALCF models analyse it through clio-agent.

The pattern is [../llm-wiki.md](../llm-wiki.md), as in
[well](https://github.com/hyoklee/well) and
[jerk](https://github.com/hyoklee/jerk). The LLM maintains every file under
`wiki/`. Raw sources are never modified: the paper `../doc/sub.pdf` and the
Zenodo files, which are not stored in git.

## Directory layout

```
wiki/
  CLAUDE.md              ← this file (schema)
  index.md               ← catalog of all wiki pages
  log.md                 ← append-only event log, newest first
  overview.md            ← high-level synthesis
  source-*.md            ← one page per raw source (paper, Zenodo record, OMNI)
  concept-*.md           ← reusable concept / entity pages
```

Long reports live in `../doc/`, with a `YYYYMMDD_` prefix for dated runs.
Code lives in `../src/` and `../bench/`, and OMNI files in `../omni/`.
Bulk data, runtime state and agent workspaces live on
`/lus/flare/projects/IOWarp/hyoklee/sub` (never `/home`: quota).

## Page conventions

- GitHub-flavored markdown. Prose cross-references use `[[page-name]]`;
  actual links use `[text](file.md)`.
- A source page lists: origin (URL or path), size, structure, key fields, and
  the clio-core tags it becomes.
- A concept page lists: definition, where it appears, numbers with their
  source, and related concepts.
- Every number is reproducible. Name the script and the JSON it came from:
  - `../src/ref/sub_verify.py` → `../bench/sub/results/reference_verify.json`;
  - `../src/ref/sub_access.py` → `../bench/sub/results/perf_access.jsonl`.
- When a claim contradicts the paper, say so on the page and in
  [concept-paper-vs-data.md](concept-paper-vs-data.md).

## Workflows

### Ingest a new source (a new Zenodo version, the companion GitHub repo)
1. Extend `../omni/make_omni.py` (or add an OMNI file in `../omni/`).
2. Start the runtime with `../bench/sub/clio_run.sh`.
3. Run `clio-cae` and check the manifest with `cte_read.manifest()`.
4. Re-run `sub_verify.py` on the files and with `--cte`; the JSON must match.
5. Write `source-<name>.md`, update the affected `concept-*.md` pages and
   `index.md`, and append to `log.md`.

### Run a benchmark
1. Run `../bench/sub/perf_ingest.sh` and `perf_access.sh` for data access,
   and `sweep.sh` / `run_agent_sub.sh` for models.
2. Score with `score_agents.py --rerun` and `summarize.py`.
3. Write a dated `../doc/YYYYMMDD_*.md`, then update
   [concept-clio-core-performance.md](concept-clio-core-performance.md),
   [concept-alcf-models.md](concept-alcf-models.md) and `log.md`.
4. Agent runs lock `src/`, `doc/`, `wiki/` and every other copy of the data
   with `chmod 000`.

### Answer a query
1. Read `index.md`, then the pages it points to.
2. If the answer is new and durable, file it on a concept page and log it.

### Lint
- Orphan pages (no inbound link from `index.md` or another page).
- Numbers that disagree between pages and the results JSON.
- Fork branches noted here that have since been merged upstream.
