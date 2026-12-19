# Overview

**The dataset.**
- Marlinks-NS DAS (arXiv:2607.28306v2): one 14.1 GB HDF5 file on Zenodo,
  record 15611778.
- It holds 74,771 ten-second windows × 250 channels × 100 log-spaced
  bands of acoustic energy. The channels cover a 2.55 km stretch of a
  28 km cable buried offshore Zeebrugge, Belgium, in the North Sea.
- Each window is labelled with the AIS distance to the nearest vessel and
  that vessel's type, length and beam.
- The paper's baseline is XGBoost with day-wise 10-fold CV, for detection
  within 1 km and for distance regression.
- See [source-paper.md](source-paper.md) and
  [source-zenodo-record.md](source-zenodo-record.md).

**What the data shows** ([concept-paper-vs-data.md](concept-paper-vs-data.md)).
- **Reproduced:** shapes, dates, segment, Eq. 1 bands, the environmental
  ranges, and Table 3.
  - Classification is within 0.5 points, and global MAE 3.6–5.0% lower
    ([concept-xgboost-baseline.md](concept-xgboost-baseline.md)).
- **Inconsistent:**
  - the class counts: 24,250 vs 22,347 "nearby";
  - the "zeroed" channels 59–61, which are non-zero in 862 windows;
  - "ten days of continuous recording": in fact 228 h with a 20 h hole,
    and 359 windows per hour;
  - the band limits: top 96.95 Hz, notch 47.58–52.21 Hz;
  - the segment length;
  - ship_info quality;
  - a below-1 km MAE that needs a model trained only on near windows.

**clio-core** ([concept-clio-core-performance.md](concept-clio-core-performance.md)).
- **Ingest:** CAE fetches the record from Zenodo
  ([source-omni.md](source-omni.md)).
  - At 16 streams it takes 299 s against 257 s for curl.
  - Zenodo bandwidth dominates; with 32 streams CAE takes 167 s.
- **The fix:** inflating X's 51,200 gzip chunks took 95 s on one runtime
  thread. The new `feat/cae-hdf5-parallel-inflate` makes it 11 s
  ([concept-cae-zenodo-hdf5-ingest.md](concept-cae-zenodo-hdf5-ingest.md)).
- **Reads, once ingested:**
  - all of X in 6.8 s instead of 92.6 s;
  - a day in 0.87 s instead of 12.4 s;
  - the quick analysis in 45.9 s instead of 130.8 s;
  - identical JSON either way.
- **Full analysis:** XGBoost dominates it, and it ran 24% slower beside
  the live runtime.

**ALCF models** ([concept-alcf-models.md](concept-alcf-models.md)).
- 25 endpoints on Tara, Minerva, Metis and Sophia (Sophia is new), each run
  with clio-core and with the files: 50 runs, 13 of which scored.
- **Leaders:**
  - muse-spark-bf16 on Minerva: 16/16 with clio-core, the only run to find
    all 8 discoveries;
  - nemotron-3-ultra and nemotron-35-super-vl: 15/16 with clio-core and
    14/16 on files;
  - inkling-bf16: 14/16 with clio-core.
- **By mode:** clio-core runs score 82 in total (31 discovery) against
  57 (19) on files. Three mid-size models did better on files.
- **Failures:**
  - 19 runs hit the 45-minute cap; Table 3 alone takes 15 minutes on 64
    threads;
  - 8 met HTTP 503 endpoints;
  - Metis Mistral-Large-3 cannot hold clio-agent's 34k-token first request.
- **90-minute re-runs** of the 18 zero-score timeouts, plus Ergo on
  Minerva: 6 of 20 now score, including muse-spark-bf16 on Minerva at
  16/16 from the files. Taking the best run of each tag, files total 114
  (44 discovery) against 104 (39) for clio-core. At 45 minutes,
  clio-core's lead came mostly from finishing in time. Ergo failed all 4
  runs: on files its reasoning used up the harness's 32,768-token output
  cap; with clio-core it was still working at 90 minutes.
  Re-run with a 131k output cap, it still scores 0 on all four: slow
  (about 2½ minutes per step) and still prone to replies that are all
  reasoning.
  Through alcf-ai (Claude Code) on Minerva, Ergo scored **16/16 (8/8)**
  with clio-core; its replies stayed under 9k tokens. Under clio-agent,
  with a retry for all-reasoning replies (PR #2430) and a 32k output cap,
  it scored **15/16 (7/8)** from the files; its clio-core runs still ran
  out of retries. See
  [concept-alcf-models.md](concept-alcf-models.md).
- The harness is described in
  [concept-clio-agent-harness.md](concept-clio-agent-harness.md).
