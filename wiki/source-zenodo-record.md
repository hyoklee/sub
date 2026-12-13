# Source: Zenodo record 15611778 (Marlinks-NS DAS v1.0.0)

**Origin.** https://doi.org/10.5281/zenodo.15611778, version 1.0.0, published
2026-07-31, CC BY 4.0. This is the only version (Zenodo API, checked
2026-12-11). Reference copy:
`/lus/flare/projects/IOWarp/hyoklee/sub/ref/`, fetched with
[../bench/sub/fetch_ref.sh](../bench/sub/fetch_ref.sh). The md5 matches the
record.

| File | Bytes | Content |
|---|---|---|
| `dataset_sensor_range_1440_1690_0.h5` | 14,116,019,082 | the data (below) |
| `README.md` / `README.pdf` | 23,103 / 96,617 | documentation; dtypes, noisy channels, day-wise CV |
| `misc.zip` | 6,706 | `fbands.csv` (100 band limits), `meteorological_daily_summary.csv`, CITATION, CHANGELOG, … |
| `src.zip` | 3,991 | five h5py examples (inspect, load full, load slice, full-vs-slice check, split one day) |

## HDF5 layout

From [../src/ref/sub_verify.py](../src/ref/sub_verify.py) and h5py. There
are no root attributes.

| Dataset | Shape | dtype | Chunks | Filter | Stored |
|---|---|---|---|---|---|
| `X` | 74,771 × 250 × 100 | float64 | 1169 × 8 × 4 | gzip 4 | 14,112,339,081 B (raw 14,954,200,000) |
| `y` | 74,771 | float64 | 2337 | gzip 4 | 564,985 B |
| `datetimes` | 74,771 | S26 | 585 | gzip 4 | 175,247 B |
| `ship_info/type` | 74,771 | S50 | 585 | gzip 4 | 38,621 B |
| `ship_info/length` | 74,771 | float32 | 2337 | gzip 4 | 5,792 B |
| `ship_info/beam` | 74,771 | float32 | 2337 | gzip 4 | 5,334 B |

**Packaging, which matters for every reader:**
- **Little gain from gzip.** It saves 5.6% on `X` (14.11 of 14.95 GB),
  because band energies in float64 barely compress.
- **The cost is decompression.** Reading `X` with h5py takes 88–95 s on
  Aurora, nearly all of it single-threaded zlib.
- **Chunks are time-major and narrow:** 1169 windows × 8 channels × 4 bands,
  about 300 KB raw, 51,200 chunks in all.
  - One 10 s window (250 × 100) touches 800 chunks and inflates 240 MB.
  - One day touches 8 chunk rows, all 800 chunks of each.
- Timings: [concept-clio-core-performance.md](concept-clio-core-performance.md).

## Fields

- **`X`:** band energies in (m/m)², ≥ 0. No NaN or Inf, minimum non-zero
  4.6e-40, maximum 2.7e-4. Axes are (window, channel, band). Channel *c* is
  cable distance (1440 + *c*)·10.21 m; band *b* is row *b* of `fbands.csv`.
- **`y`:** distance from the cable to the closest AIS vessel at the
  window's midpoint, 13.35–9,127.73 m (median 1,722.4 m).
- **`datetimes`:** `%Y-%m-%d %H:%M:%S%z` UTC, from
  `2023-06-16 02:00:08+00:00` to `2023-06-25 14:18:24+00:00`. Strictly
  increasing, with no duplicates.
- **`ship_info`:**
  - `type`: 33 strings. The largest are Hopper Dredger 13,382, Container Ship
    11,503 and Chemical/Oil Products Tanker 10,577; "Unknown" has 2,536.
  - `length` 12–601 m and `beam` 4–59 m, each NaN in 2,198 windows.

## In clio-core

[source-omni.md](source-omni.md) puts everything under `sub/marlinks_ns`:
- `…/dataset_sensor_range_1440_1690_0.h5/{X,y,datetimes,ship_info/*}`;
- `…/misc.zip/misc/*`, `…/src.zip/src/*` and `…/README.md`.

That makes 16 manifest rows and 6 HDF5 dataset tags. `X` is stored
decompressed as 9,508 blobs of 1.5 MB.

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md),
[concept-time-and-folds.md](concept-time-and-folds.md),
[concept-noisy-channels.md](concept-noisy-channels.md),
[concept-labels-and-ship-info.md](concept-labels-and-ship-info.md),
[concept-frequency-bands.md](concept-frequency-bands.md).
