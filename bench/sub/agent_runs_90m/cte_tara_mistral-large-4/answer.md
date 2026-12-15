# Verification of the Marlinks-NS DAS paper (arXiv:2607.28306) against its Zenodo data (record 15611778)

All numbers below are computed by **`verify.py`** in this directory, reading the ingested
record from the running clio-core runtime only (`import cte_read as cr`; no downloads).
Reproduce with:

```bash
source ./clio_env.sh
/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py     # full run
# verify.py runs phase 1 (data checks) then re-executes itself with --ml (XGBoost CV)
```

Full machine-readable output: `verify_results.json`; stdout log: `verify_results.txt`
(phase 1) and `verify_ml.txt` (phase 2, XGBoost).

## Findings table

| # | Paper / README states | Computed from the data | Verdict |
|---|---|---|---|
| 1 | One HDF5 file `dataset_sensor_range_1440_1690_0.h5`, "approximately 14 GB" (§3) | manifest: 14,116,019,082 bytes = **14.12 GB** decimal (13.15 GiB) | reproduced |
| 2 | `X`: `(Nwindows, Nchannels, Nbands) = (74771, 250, 100)`, float64, squared strain (m/m)² (§3, Table 2) | `X` dtype float64, shape **(74,771, 250, 100)** = 14.95 GB in memory; no NaN, all values ≥ 0, max 2.7134e-04 | reproduced |
| 3 | `y`: `(74771,)` float64, closest-vessel distance in m | `y` float64 (74,771,); min 13.351 m, max 9,127.726 m, mean 2,135.629 m, median 1,722.431 m | reproduced |
| 4 | `datetimes`: `(74771,)` strings, `%Y-%m-%d %H:%M:%S%z` UTC | `datetimes` S26 (74,771,); all match `YYYY-MM-DD HH:MM:SS+00:00` (ISO 8601 with colon; Python `strftime("%z")` would print `+0000` — minor doc nuance) | reproduced |
| 5 | `ship_info/{type,length,beam}`, each `(74771,)` | type S50 (74,771,) with **33 distinct types**; length float32 (74,771,); beam float32 (74,771,) | reproduced |
| 6 | 74,771 labeled instances = Nwindows | `X.shape[0] = y.shape[0] = datetimes.shape[0] = ship_info.shape[0] = 74,771` | reproduced |
| 7 | Ten-day campaign 16–25 June 2023; non-overlapping 10 s windows (§2.1, §2.6, §3) | 10 unique UTC days **2023-06-16 … 2023-06-25**; first window `2023-06-16 02:00:08+00:00`, last `2023-06-25 14:18:24+00:00`. Consecutive diffs: **74,307/74,770 exactly 10 s**; 127 diffs < 10 s (7–9 s); 336 diffs > 10 s (11–53 s plus one **72,082 s ≈ 20.0 h gap** between 2023-06-21 21:06:18 and 2023-06-22 17:07:40). Per-day window counts: 7898, 8616, 8616, 8616, 8616, 8616, 7577, 2464, 8616, 8616, 5136 (a full day would be 8640). Total coverage 74,771×10 s = 747,710 s = **8.654 days** | period reproduced; "continuous"/"non-overlapping" only approximate (99.4% of diffs exactly 10 s) — see inconsistencies |
| 8 | Noisy sensors **59, 60, 61** "forced to zero" / "set to zero in the released feature matrices" (§3 note, README) | **No channel is exactly zero in all windows.** Channels 59/60/61 are **bit-identical to each other** (and to no other channel); each is exactly 0 in 73,909/74,771 windows (98.85%) and **nonzero in 862 windows** (per day: 376, 44, 318, 22, 19, 27, 10, 17, 19, 10), with full-scale values there (max 2.563e-04 vs global max 2.713e-04; mean 8.843e-06 vs 8.733e-06 for other channels in the same windows). All 1.186% zeros in X come from these 3 channels | **not reproduced** — the channels are not zeroed in 1.15% of windows and are duplicated triplets |
| 9 | 250 equally-spaced channels between **14,702 m and 17,255 m** (2,553 m segment) (§2.5, README) | Not checkable from the HDF5 data: no channel positions are stored (root and dataset attributes are empty). README repeats 2,553 m / 14,702–17,255 m / 10.21 m spacing. Internal inconsistencies: abstract says "**2,554 m** segment" vs §2.5/README 2,553 m; 250 × 10.21 m = 2,552.5 m; the filename `..._range_1440_1690_0` implies channel indices 1440–1690, and 1440×10.21 = 14,702.4 m, 1690×10.21 = 17,255.3 m — endpoints 250 spacings apart, i.e. 251 channel positions, while "250 channels between" them implies spacing 2,553/249 = 10.253 m ≠ 10.21 m | not checkable from the data; minor internal inconsistency |
| 10 | `Nbands = 100` logarithmic bands, Eq. (1): `fi = fmin (fmax/fmin)^(i/N0)`, `fmin=4 Hz`, `fmax=100 Hz`, `N0=104`, bands overlapping 49–51 Hz discarded plus the highest band overlapping 98–100 Hz; exact limits in `fbands.csv` | `fbands.csv`: 100 rows, no header. Eq. (1) edges match the CSV to max abs diff **7.1e-14** (both edges). Dropped bands: [47.577, 49.073], [49.073, 50.615], [50.615, 52.206] Hz (overlap 49–51) and [96.952, 100] Hz (top band) → 104 − 4 = 100 kept; kept bands contiguous (jump 0), first edge 4.0 Hz, last upper edge **96.952334 Hz**, constant edge ratio | reproduced exactly. Note: the actual excluded span is 47.58–52.21 Hz (README says "excluding 49–51 Hz") and the effective top is 96.95 Hz (README says "4–98 Hz") |
| 11 | Class balance at the 1,000 m threshold: "22,347 vs. 52,424" (§2.5) | `count(y ≤ 1000) = 24,250`, `count(y > 1000) = 50,521` (no y exactly 1000, so < and ≤ agree). At 50-s instance level (74,767 instances, majority label): 24,265 vs 50,502. The count 22,347 corresponds to threshold T = **909.887 m** on the released y — not a round number | **not reproduced** (data gives 24,250/50,521 at 1,000 m) |
| 12 | §4.3 environmental ranges over the ten days (from `meteorological_daily_summary.csv`) | CSV has 10 rows, 2023-06-16…25. Overall min–max: wave height **0.10–1.31 m** (min 06-25, max 06-19), wave period **1.95–5.78 s** (06-22 / 06-25), wind speed **0.26–9.46 m/s** (06-23 / 06-19), water temperature **16.0–21.21 °C** (06-16 / 06-25), precipitation **0–0.54 mm/h** (max 06-17), current speed **0–1.07 m/s** (max 06-19). Day-of-extremum claims (largest wave height & wind on 19 June; highest water temperature & longest wave period on 25 June) also check out | reproduced exactly. The Kruskal–Wallis H/p/ε² and PERMANOVA numbers in §4.3 are **not checkable** (time-resolved Stormglass responses are not released, only daily min/max) |
| 13 | Table 3 XGBoost baseline, day-wise 10-fold CV, threshold 1,000 m, `NC ∈ {10, 50, 250}` channels averaged, lr 0.05, depth 10, 500 rounds (§4.1, §4.4) | see "Table 3 reproduction" below | see below |
| 14 | AIS raw stats: 745 unique vessels, 64,417 position reports, 88% at 1–3 min update, >1.2 M interpolated entries (§2.3); §4.2 passage statistics (4,290 AIS obs, 565 MMSIs, 1,033 passages, 507/573 directions, 40.4 h, 311 m, 36.7 h, …) | MMSIs and raw AIS records are not released | not checkable from the data |
| 15 | Acquisition: 28 km cable, gauge length = channel spacing 10.21 m, 2,774 raw channels, fs = 3,125 Hz; NFFT = 31,250, Δf = 0.1 Hz (§2.1, §2.6) | raw recordings not released; internally plausible (2,774 × 10.21 m ≈ 28.3 km) | not checkable from the data (internally consistent) |

## Table 3 reproduction (XGBoost, day-wise 10-fold CV)

Protocol implemented in `verify.py` phase 2, following the companion repo
`UAH-PSI/das-vessel-detection` (`scripts/run_xgb_*_all_folds-best*.sh`,
`models/baseline_xgb_*.py`, `src/model_experiment_hdf5*.py`, `src/data_splitter_hdf5.py`):
central `NC` channels (`start=(250-NC)//2`), `log(max(x, 1e-23))` per window, mean over the
selected channels per window, instances of 5 consecutive 10-s windows (50 s, stride 1) →
500 features; classification target `(y > 1000)` with majority-of-5 label (class 0 = closer,
class 1 = further, per §4.4); regression target = center value of the 5; per fold (test day)
an 80/20 split of the remaining 9 days (`random_state=42`, eval_set but no early stopping);
`XGBClassifier/XGBRegressor(objective=binary:logistic / reg:squarederror, booster=gbtree,
learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42)`; test-day predictions
aggregated with majority vote (classification) / mean (regression) over sliding windows of 5;
classification metrics from the confusion matrix pooled over the 10 folds (accuracy, weighted
("global") F1, per-class F1); regression MAE pooled/averaged over folds, plus MAE on samples
with true distance ≤ 1000 m.

Paper Table 3:

| NC | Acc | Global F1 | Class 0 F1 | Class 1 F1 | Global MAE [m] | Below-1000 m MAE [m] |
|---|---|---|---|---|---|---|
| 10 | 87.38% | 87.01% | 78.54% | 91.06% | 979.84 | 196.89 |
| 50 | 89.23% | 88.99% | 82.11% | 92.29% | 882.79 | 191.33 |
| 250 | 89.58% | 89.43% | 83.10% | 92.47% | 829.90 | 171.01 |

Computed (from `verify_results.json` / `verify_ml.txt`, this run — xgboost 3.4.1):

<!--TABLE3_RESULTS-->

(To be filled from the completed ML phase; partial per-fold results are in
`ml_partial.json` of the run scratch dir and aggregated in `verify_results.json`.)

## Inconsistencies found

1. **Noisy channels 59–61 are not zeroed as claimed.** Paper §3 and README say their values
   "were set to zero in the released feature matrices". In the data, no channel is exactly
   zero in all windows; channels 59, 60, 61 are bit-identical to each other and are exactly 0
   only in 98.85% of windows — in 862 windows (scattered over all 10 days, mostly 06-16 and
   06-18) they contain full-scale values (up to 2.56e-04, comparable to the global max
   2.71e-04). The recommendation to drop them is still sound, but the "forced to zero" claim
   does not hold for the released X.
2. **Class balance at 1,000 m does not match.** Paper: 22,347 vs 52,424. Data: 24,250 (y ≤ 1000)
   vs 50,521 (y > 1000). 22,347 would require a 909.887 m threshold.
3. **"Ten days of continuous recording" is not exactly continuous.** 74,771 windows × 10 s =
   8.654 days of coverage inside a 9.53-day span; 336 gaps > 10 s between consecutive timestamps,
   including a 72,082 s (20.0 h) gap between 2023-06-21 21:06:18 and 2023-06-22 17:07:40
   (that is why 06-21 and 06-22 have only 7,577 and 2,464 windows); 127 consecutive diffs are
   < 10 s (7–9 s, timestamp jitter/overlap). Full days contain 8,616 windows, not 8,640.
4. **Segment length quoted inconsistently**: abstract "2,554 m" vs §2.5/README "2,553 m";
   250 channels × 10.21 m gauge = 2,552.5 m; the quoted endpoints 14,702 m and 17,255 m are
   250 spacings apart (file name `sensor_range_1440_1690_0`: 1440×10.21 = 14,702.4 m,
   1690×10.21 = 17,255.3 m), i.e. consistent with 251 channel positions, not 250 between them.
5. **`ship_info` data quality**: 33 type strings include case duplicates
   ("Fishing Vessel" 902 vs "Fishing vessel" 1788) and the typo "Law enforcment";
   length and beam are NaN for 2,198/74,771 rows (2.94%) each (valid ranges: length 12–601 m,
   beam 4–59 m).
6. **Minor doc/data mismatches**: README says analyzed bandwidth "4–98 Hz, excluding 49–51 Hz",
   but `fbands.csv` actually spans 4.0–96.952 Hz with 47.577–52.206 Hz excluded (the bands
   *overlapping* the nominal 49–51 Hz interval are dropped, per §2.6 — the CSV matches Eq. (1)
   exactly, the README wording is approximate). `datetimes` use ISO `+00:00` (colon), not the
   `strftime("%z")` form `+0000` the docs mention.
7. **Table 3** — see verdict above.

## How long reading the data took (clio-core, this machine)

| read | time |
|---|---|
| connect + `manifest()` (16 objects) | 0.02 s (9.5 s incl. first client init) |
| `y`, `datetimes`, `ship_info/type|length|beam`, `fbands.csv`, `meteorological_daily_summary.csv`, `README.md` | each ≤ 0.01–0.06 s (total < 0.2 s) |
| `read_rows` slice consistency check (rows 1000–1100 vs 900–1300) | identical |
| **full `X` read** (74,771 × 250 × 100 float64 = 14.95 GB), `read_rows(..., threads=32)` | **13.3–17.0 s** → 0.88–1.12 GB/s |
| phase 1 total (all data checks above + building ML feature matrices) | 73–87 s |
| phase 2 (XGBoost day-wise 10-fold CV) | see `verify_ml.txt` |

Environment: xgboost 3.4.1, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2 (venv at
`/lus/flare/projects/IOWarp/hyoklee/sub/venv`), 104-core shared node.
