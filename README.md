# sub

Submarine Cable Protection via Distributed Acoustic Sensing.

This is an LLM wiki for the **Marlinks-NS DAS dataset**:
- the paper: Ramirez-Torres et al., "A Distributed Acoustic Sensing Dataset
  for Vessel Detection and Localization in Submarine Cable Protection",
  arXiv:2607.28306v2 ([doc/sub.pdf](doc/sub.pdf));
- the data: Zenodo record
  [15611778](https://zenodo.org/records/15611778), one 14.1 GB HDF5 file.

It follows the [LLM wiki pattern](llm-wiki.md) used by
[well](https://github.com/hyoklee/well) and
[jerk](https://github.com/hyoklee/jerk). Start at
[wiki/index.md](wiki/index.md).

## Results

- **Paper vs data** ([doc/sub_key_findings.md](doc/sub_key_findings.md)).
  Every value in the record was checked.
  - **Reproduces:**
    - shapes, dates, segment, the Eq. 1 bands and the environmental ranges;
    - XGBoost Table 3: classification within 0.5 points, global MAE 3.6–5.0%
      lower.
  - **Ten inconsistencies:**
    - "nearby" count 24,250, not 22,347;
    - channels 59–61 are non-zero in 862 windows;
    - 228 h with a 20 h hole, not "ten days of continuous recording";
    - 359 windows per hour;
    - top band edge 96.95 Hz;
    - notch 47.58–52.21 Hz, not 49–51;
    - segment 2,552.5 m;
    - ship_info duplicates and NaN;
    - the below-1 km MAE needs a model trained on near windows only;
    - recreational vessels are missing from the labels (checked against
      VLIZ OpenAIS, June 2023).
- **clio-core**
  ([doc/20261211_sub_clio_cae_alcf_models.md](doc/20261211_sub_clio_cae_alcf_models.md)).
  - **New CAE change:** inflating deflate-chunked HDF5 datasets in parallel
    cuts the assimilation of X from 95 s to 11 s.
  - **Ingest from Zenodo:** 299 s against 257 s for curl at 16 streams, or
    167 s with 32 streams.
  - **Once ingested:**
    - all of X reads in 6.8 s instead of 92.6 s;
    - a day in 0.87 s instead of 12.4 s;
    - the quick analysis takes 45.9 s instead of 130.8 s;
    - the output is identical.
- **ALCF models through clio-agent** (same report): 25 endpoints on Tara,
  Minerva, Metis and Sophia, each run with clio-core and with the files.
  - **Best:** muse-spark-bf16 on Minerva, 16/16 with clio-core. Next are
    nemotron-3-ultra and nemotron-35-super-vl (15/16 clio-core, 14/16
    files) and inkling-bf16 (14/16 clio-core).
  - **By mode:** clio-core runs total 82 points against 57 on files.
    With a 90-minute cap (re-runs of the 18 zero-score timeouts, plus Ergo
    on Minerva), files catch up: 114 points against 104, best run per tag.
    clio-core's lead at 45 minutes came mostly from finishing in time.
  - **Zero scores:** 37 of 50 runs scored 0, from timeouts, HTTP 503 and
    context limits.

## Layout

| Path | What |
|---|---|
| `wiki/` | the LLM-maintained wiki ([schema](wiki/CLAUDE.md)) |
| `doc/` | paper and reports |
| `omni/make_omni.py`, `omni/marlinks_ns_das.omni.yaml` | clio-core CAE OMNI: the Zenodo record → `iowarp::sub/marlinks_ns` |
| `src/ref/` | reference analysis: `sub_verify.py` (`<dir>` or `--cte`), `sub_access.py` |
| `bench/sub/` | runtime config, `cte_read.py`, timing scripts, agent harness, scorer, results, each agent run's deliverables |

## Reproduce

```bash
source bench/sub/clio_env.sh                  # clio-core build (see below)
bench/sub/clio_run.sh                         # private runtime, port 9815
clio-cae omni/marlinks_ns_das.omni.yaml       # ingest from Zenodo
PYTHONPATH=bench/sub:$PYTHONPATH python src/ref/sub_verify.py --cte
bench/sub/perf_ingest.sh 3 && bench/sub/perf_access.sh 5 && bench/sub/perf_inflate.sh
bench/sub/sweep.sh && bench/sub/score_agents.py <runs> --rerun > bench/sub/results/agents.json
```

Until these are merged upstream, clio-core must be built from hyoklee/core
`sub/dev-hdf5`, which merges four branches into `dev`:

| Branch | What it does |
|---|---|
| `fix/cae-manifest-merge` | the manifest of a prefix shared by several transfers |
| `feat/cae-omni-prefetch` | parallel download of an OMNI file's web sources |
| `fix/cae-web-resolve-once` | resolves each web source once |
| `feat/cae-hdf5-parallel-inflate` | inflates deflate-chunked HDF5 datasets on several threads |

clio-agent `develop` needed no change.
