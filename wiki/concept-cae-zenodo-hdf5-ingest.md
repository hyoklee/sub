# Concept: CAE ingest of a 14 GB gzip-chunked HDF5 file from Zenodo

**Path.** `clio-cae omni/marlinks_ns_das.omni.yaml`:
1. **Prefetch:** the http(s) assimilator stages each web file like a
   one-file Dataverse dataset, with ranged GETs on 16 streams of 64 MB
   parts into `CAE_DATAVERSE_CACHE`.
2. **Assimilate:** the HDF5 assimilator reads each dataset whole and stores
   it as 1.5 MB `chunk_*` blobs, plus `description` ("tensor<float64,
   74771, 250, 100>") and `attributes`.

**Where the time goes** (cold, before the fix below; 365 s in all):
- prefetch 257 s, at about 55 MB/s from Zenodo;
- HDF5 assimilation 92.7–96.1 s, almost all of it one `H5Dread` of `X`.
  HDF5 inflates the 51,200 gzip chunks one after another on the calling
  runtime worker. The runtime log fills with "worker STALLED / RESCUE"
  lines meanwhile.

**Fix:** `feat/cae-hdf5-parallel-inflate` (hyoklee/core, deb1ab5e0).
- **When it applies:** a chunked dataset whose filters are only deflate
  and optionally shuffle, with every chunk allocated, ≥ 64 MiB
  (`CAE_HDF5_INFLATE_MIN_BYTES`), with zlib and HDF5 ≥ 1.14.
- **What it does:** lists the chunks with `H5Dchunk_iter`, `pread`s them,
  and inflates and unshuffles them on `CAE_HDF5_INFLATE_THREADS` threads
  (default 16). It then scatters each chunk's clipped region into the
  dataset buffer.
- **Safety check:** the first and last chunk regions are read back with
  `H5Dread` and compared. Anything else falls back to `H5Dread`.
- **Results,** from the staged file ([../bench/sub/perf_inflate.sh](../bench/sub/perf_inflate.sh) →
  [../bench/sub/results/perf_inflate.jsonl](../bench/sub/results/perf_inflate.jsonl)):

  | inflate threads | assimilate (s) | clio-cae (s) |
  |---|---|---|
  | 1 (old `H5Dread`) | 92.7–96.1 | 100.1–105.3 |
  | 4 | 43.8–52.0 | 50.2–58.5 |
  | 16 (default) | **10.7–10.8** | 17.1–17.2 |
  | 32 | 8.7–8.8 | 15.0–15.2 |

- **Tests:**
  - every byte of the six datasets matches h5py;
  - `cae_hdf5_assim` gains a shuffle+deflate float64 dataset and a
    deflate int32 dataset with edge chunks in every dimension;
  - the 15 CAE HDF5 and Dataverse tests pass.

**Branches in `sub/dev-hdf5`** (c09dc9aa8, on `dev` 6f67feeb9):
`fix/cae-manifest-merge`, `feat/cae-omni-prefetch`,
`fix/cae-web-resolve-once` (from the Well, still not upstream) and
`feat/cae-hdf5-parallel-inflate` (new). `fix/cae-hdf5-strings` was merged
upstream as #1504. The S26 and S50 string datasets need it.

Related: [concept-clio-core-performance.md](concept-clio-core-performance.md),
[source-omni.md](source-omni.md).
