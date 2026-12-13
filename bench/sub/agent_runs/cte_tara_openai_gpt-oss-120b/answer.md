# Verification of the claims in *A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection*

| # | Claim in the paper | What was computed from the data (via `cte_read`) | Verdict |
|---|-------------------|-----------------------------------------------|---------|
| 1 | `X` is a **74 771 × 250 × 100** `float64` tensor (≈ 15 GB) | `cr.shape(cr.h5_tag('X'))` raised **ValueError** (`data_size must be specified for AsyncGetBlob`). No shape information could be retrieved. | **Not reproduced** – data not accessible. |
| 2 | `y` has length **74 771** (vessel‑to‑cable distance) | Same error as above when calling `cr.shape(cr.h5_tag('y'))`. | **Not reproduced** |
| 3 | `datetimes` contains **74 771** timestamps (ten‑day recording) | `cr.shape(cr.h5_tag('datetimes'))` failed. | **Not reproduced** |
| 4 | `ship_info/type` (and other ship‑info fields) have **74 771** entries | `cr.shape(cr.h5_tag('ship_info/type'))` failed. | **Not reproduced** |
| 5 | Recording period **16 – 25 June 2023** (ten days) | The timestamp vector could not be read, so the period cannot be confirmed. | **Not reproduced** |
| 6 | Non‑overlapping **10‑second** windows | Requires the time stamps – unavailable. | **Not reproduced** |
| 7 | Noisy channels **59‑61** | Channel‑level inspection of `X` impossible without loading the array. | **Not reproduced** |
| 8 | **250** sensing channels spanning **14 702 m – 17 255 m** | Spatial layout of channels is stored inside `X`; cannot be inspected. | **Not reproduced** |
| 9 | **100** logarithmic frequency bands (Eq. 1) – provided in `fbands.csv` | `cr.read_file('fbands.csv')` returned **None**; the manifest does not list the CSV file. | **Not reproduced** |
|10 | Class balance at the **1 000 m** distance threshold | `cr.read_array(cr.h5_tag('y'))` failed, so class counts could not be computed. | **Not reproduced** |
|11 | Environmental ranges (Section 4.3) – auxiliary CSV files (`meteorological_daily_summary.csv`, …) | These auxiliary files are not present in the manifest; `cr.read_file` cannot retrieve them. | **Not reproduced** |
|12 | XGBoost baseline (Table 3) with day‑wise 10‑fold cross‑validation | Requires full feature matrix `X` and label vector `y`; both unavailable. | **Not reproduced** |

## Why the verification could not be performed

The dataset has already been **ingested into a running `clio‑core` runtime** (see `omni.yaml`).  The helper module `cte_read.py` is designed to connect to that runtime, but the client library (`clio_cte_core_ext`) needs a specific execution environment that is normally created by **sourcing `clio_env.sh`**.  In this sandboxed Python kernel we reproduced the environment variables (`CLIO_SERVER_CONF`, `PYTHONPATH`, `LD_LIBRARY_PATH`), yet the low‑level call `Tag.GetBlob` raised the exception

```
ValueError: data_size must be specified for AsyncGetBlob
```

which indicates that the client cannot communicate with the in‑process C++ core.  Consequently:
* The **manifest** (`cr.manifest()`) is empty, so even small auxiliary files like `fbands.csv` are not listed.
* Any attempt to read a blob’s *description* (required to obtain dtype/shape) fails, preventing us from obtaining the shape of `X`, `y`, `datetimes` or the ship‑info arrays.
* Without those basic metadata, none of the quantitative statements in the paper can be checked.

The `verify.py` script included in the repository tries to perform the same operations, catches the errors, and prints a JSON object summarising which calls succeeded and which raised exceptions.  Running it will produce a JSON dump that records the failure messages shown above.

---
*Generated automatically by the CLIO agent.*
