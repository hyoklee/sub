# Concept: analysing Marlinks-NS with and without clio-core

Both paths run the same analysis and produce the same JSON:
- **posix:** the Zenodo files, read with h5py, pandas and zipfile.
- **cte:** the same record after `clio-cae omni/marlinks_ns_das.omni.yaml`,
  read through [../bench/sub/cte_read.py](../bench/sub/cte_read.py).

`check_quick` was identical in 5/5 reps and `check_full` in 1/1.

**Setup.**
- One Aurora login node.
- clio-core `sub/dev-hdf5` c09dc9aa8, which includes the parallel inflate
  ([concept-cae-zenodo-hdf5-ingest.md](concept-cae-zenodo-hdf5-ingest.md)).
- The runtime has 32 workers, a 40 GB RAM tier and port 9815.
- The files are on Lustre (`/lus/flare`).
- Values are medians, with [min–max] across reps.

## 1. Getting the data (Zenodo → usable)

[../bench/sub/perf_ingest.sh](../bench/sub/perf_ingest.sh) →
[../bench/sub/results/perf_ingest.jsonl](../bench/sub/results/perf_ingest.jsonl).
Every rep starts cold: a new runtime and an empty cache.

| path | total (s) | of which |
|---|---|---|
| curl, 16 ranged streams (`fetch_ref.sh`, no md5) | 256.9 [229.0–265.4], n=3 | download only; the data is still gzip-chunked |
| clio-cae, 16 streams | 299.5 [273.0–301.3], n=3 | prefetch 258.1 + HDF5 assimilate 32.9 [10.5–35.7] |
| clio-cae, 32 streams | 166.5 [162.9–170.1], n=2 | prefetch 145.0 + assimilate 15.6 [11.7–19.6] |

- **Zenodo is the bottleneck.** About 55 MB/s with 16 streams and 97 MB/s
  with 32. curl at 32 streams was not measured, so "cae_s32 beats curl"
  compares different stream counts.
- **CAE vs curl at 16 streams:** CAE costs 10–40 s more. In exchange the
  data arrives already inflated and indexed.
- **Assimilation varies** from 10.5 to 35.7 s. That is with the
  16-thread parallel inflate; a single thread took 92.7–96.1 s
  ([../bench/sub/results/perf_inflate.jsonl](../bench/sub/results/perf_inflate.jsonl)).
  The spread follows whether the just-staged 14 GB file is still in the
  page cache.
- **One failed rep:** 32 streams, rep 2. After the inflate had finished,
  the client waited 51 min on a runtime task that never completed. All
  workers were idle in `SuspendMe`, with no HDF5, zlib or CAE frames. It is
  recorded as `transfers: 0`; the stacks are in
  `$S/perf_ingest/hang_cae_s32_2.stacks.txt`.

## 2. Reading

[../src/ref/sub_access.py](../src/ref/sub_access.py) →
[../bench/sub/results/perf_access.jsonl](../bench/sub/results/perf_access.jsonl),
5 reps each:

| read | posix (h5py) s | cte s | speed-up |
|---|---|---|---|
| one window `X[37000]` (0.2 MB) | 1.38 [1.08–1.77] | 0.29 [0.24–0.43] | 4.8× |
| one hour `X[37000:37360]` | 1.13 [1.13–1.17] | 0.14 [0.14–0.15] | 8× |
| one day `X[30000:38616]` (1.7 GB) | 12.35 [11.15–12.77] | 0.87 [0.83–0.89] | 14× |
| 10 channels `X[:,120:130,:]` | 7.50 [4.91–8.13] | 6.82 [6.67–11.52] | 1.1× |
| all of X (14.95 GB) | 92.58 [88.09–103.80] | 6.80 [6.54–7.82] | 13.6× |

- **Why h5py is slow:**
  - every read inflates gzip chunks on one thread;
  - a 10-s window touches 800 chunks of 1169 × 8 × 4;
  - a full read is 51,200 inflates.
- **What CTE stores:** inflated row-major 1.5 MB blobs, which `read_rows`
  reads 4-way parallel.
- **The channel slice gains nothing** from CTE. CTE blobs are row-major,
  so a channel subset still reads every blob. h5py's chunks are only 8
  channels wide, so it reads just 2 of 32 channel columns.

## 3. Analysis

[../src/ref/sub_verify.py](../src/ref/sub_verify.py):
- **quick** runs every check except Table 3;
- **full** adds the 90 XGBoost fits.

| run | posix total s | cte total s | read posix / cte | checks posix / cte | xgboost posix / cte |
|---|---|---|---|---|---|
| quick, n=5 | 130.8 [125.8–139.4] | 45.9 [32.4–61.9] | 89.8 / 6.85 | 26.7 / 29.8 | – |
| full, n=1 | 1,112.5 | 1,243.9 | 94.7 / 7.4 | 30.3 / 29.3 | 940.9 / 1,167.5 |

- **Quick analysis:** clio-core is 2.9× faster. The gain is all in reading,
  83 s.
- **Full analysis:** XGBoost on 64 threads dominates. It ran 24% slower
  beside the live runtime: the runtime's 32 workers and 64 XGBoost threads
  shared the node. So the read gain of 87 s was lost.
- Pin the runtime or XGBoost to separate cores, or stop the runtime once
  X is loaded, to keep the gain.

**Bottom line.**
- clio-core turns a 90-s gzip read into about 7 s, and a day's slice from
  12 s into under 1 s.
- Ingest from Zenodo is network-bound either way.
- The parallel inflate makes CAE's extra cost over a bare download
  10–40 s instead of about 95 s.

Related: [concept-alcf-models.md](concept-alcf-models.md) (the same two
paths given to agents).
