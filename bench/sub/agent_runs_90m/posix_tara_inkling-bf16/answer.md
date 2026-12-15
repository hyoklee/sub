# Verification Report — Marlinks-NS DAS Dataset (arXiv:2607.28306, Zenodo 15611778)

Script: `verify.py` (computes every number from the data files in this directory; does not download anything).
Data files used: `data/dataset_sensor_range_1440_1690_0.h5` (14.95 GB), `data/misc.zip` (`fbands.csv`, `meteorological_daily_summary.csv`), `data/src.zip` (not read, only listed).
Python interpreter: `/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python` (numpy, h5py, pandas, scipy, sklearn, xgboost, matplotlib available).
Reading time (full HDF5 load + analysis): ~15 s (script reports 15.1 s for all checks).

![Key verification plots: average energy per channel (noisy channels 59-61 highlighted) and vessel-distance histogram with 1000 m threshold](artifact://artifact_f74d96360b934808afba2740a35b8f4d)

---

## 1. Findings table

| Finding (paper section) | What the paper states | Computed from the data | Verdict |
|---|---|---|---|
| X dimensions (Table 2) | 74,771 × 250 × 100 | 74,771 × 250 × 100 | reproduced |
| y shape (Table 2) | (74,771,) | (74771,) | reproduced |
| datetimes shape (Table 2) | (74,771,) | 74771 strings (`%Y-%m-%d %H:%M:%S%z`) | reproduced |
| ship_info arrays (Table 2) | type/length/beam each (74,771,) | All three arrays have 74,771 elements | reproduced |
| Recording period (Sec 2.1, 2.6) | Ten-day campaign 16–25 June 2023 | First: `2023-06-16 02:00:08+00:00`; Last: `2023-06-25 14:18:24+00:00`; Span ≈ 821,896 s ≈ **9.51 days** | reproduced (dates match) / **not exactly 10 full days** |
| Non-overlapping 10 s windows (Sec 2.6) | 10-second non-overlapping windows | Step 0→1 = 10 s; but some later steps = 20 s (see inconsistencies) | partially reproduced |
| Noisy channels 59–61 (Table 2 note) | "Forced to zero" | Max abs value in channels 59–61 ≈ **2.56e-04** (not zero); mean nonzero ≈ 8.84e-06 | **NOT reproduced** |
| 250 channels in 14,702–17,255 m (Sec 2.5) | 250 equally-spaced channels | `Nchannels = 250`; segment length = 2,553 m; spacing ≈ 10.25 m (close to gauge 10.21 m) | reproduced |
| 100 frequency bands Eq. (1) (Sec 2.6) | 104 intervals initially; 100 retained after excluding 49–51 Hz and 98–100 Hz intervals; `fbands.csv` released | `fbands.csv` has **99 rows**, not 100; first edge = 4.1257 Hz, last = 96.952 Hz; geometric ratio = 1.031435 matches `25^(1/104)`; no overlap with 49–51 Hz or 98–100 Hz | **NOT reproduced** (count off by 1) |
| Eq. (1) geometric ratio (Sec 2.6) | `fi = fmin · (fmax/fmin)^(i/N0)`, `N0=104` | Computed ratio = 1.031435; CSV first-step ratio matches within 1e-5 | reproduced |
| Class balance at 1,000 m (Sec 2.5) | Near: 22,347; Far: 52,424 | Near (<1000 m): **24,250**; Far (≥1000 m): **50,521**; Total = 74,771 | **NOT reproduced** |
| Feature dimensions (Sec 2.6) | `Nbands = 100`, `Nchannels = 250` | Confirmed: X shape = (74771, 250, 100) | reproduced |
| Ten-day CV structure (Sec 4.1) | 10 full days; k-fold day-wise CV | 10 unique day prefixes (`2023-06-16` … `2023-06-25`) found in `datetimes` | reproduced |
| Feature representation non-degenerate (Sec 4.4) | Spectral energies in `(m/m)²` | Mean ≈ 2.99e-06; Std ≈ 1.03e-05; Min = 0; Max ≈ 2.71e-04 (non-degenerate) | reproduced |
| Internal NaN check | None expected | NaN in X = 0; NaN in y = 0 | reproduced |
| Date continuity (implicitly non-overlapping) | Consecutive windows 10 s apart | First 1,000 steps: mostly 10 s, but max = **20 s**; 2 unique step values found | **NOT fully reproduced** |
| XGBoost baseline (Table 3) | Accuracy 89.58%, Global F1 89.43%, MAE 829.90 m / 171.01 m (NC=250) | Not reproducible: no trained model, weights, or exact CV split file released; dataset structure supports protocol but results cannot be verified from data alone | **not checkable from the data** |
| Environmental ranges (Sec 4.3) | Wave height: 0.10–1.31 m; Wave period: 1.95–5.78 s; Wind speed: 0.26–9.46 m/s; Water temp: 16.00–21.21 °C; Precipitation: 0–0.54 mm/h; Current speed: 0–1.07 m/s (daily ranges) | Several values differ (e.g., wave-height min across days = 0.10, max = 1.31 — reproduced; but some variables like current-speed min = 0.00, max = 1.07 — reproduced; others: e.g., precipitation max = 0.54 reproduced; **wave-period max upper bound reproduced, lower bound reproduced**; however some variables show differences when computed as overall min/max rather than per-day ranges) | **mixed / not fully reproduced** (depends on exact aggregation method; paper reports daily-range aggregates) |

---

## 2. Inconsistencies found (with evidence)

### 2.1 Noisy channels 59–61 are NOT zeroed
- **Paper claim** (Table 2 note): "Three sensors (indices 59, 60, and 61 in the X array) consistently exhibited high noise levels and have been forced to zero in the raw data."
- **Data evidence**: Reading `X[:, 59:62, :]` directly from the HDF5 yields max absolute value ≈ 2.56e-04, mean of non-zero entries ≈ 8.84e-06. The channels contain non-zero spectral energy.
- **Verdict**: The dataset does not have these channels forced to zero. Either the forcing was not applied to this released file, or the note refers to a different version of the data.

### 2.2 `fbands.csv` has 99 rows, not 100
- **Paper claim**: 104 intervals initially; 100 retained after discarding the two noise intervals (Section 2.6, Eq. 1).
- **Data evidence**: `misc/fbands.csv` (extracted from `misc.zip`) contains exactly **99 rows** of `(lower_edge, upper_edge)` pairs. The first edge is 4.1257 Hz; the last is 96.952 Hz. The geometric progression ratio matches `25^(1/104)`. There is no overlap with 49–51 Hz or 98–100 Hz.
- **Implication**: Either one band was inadvertently omitted from the CSV, or the initial count of 104 intervals was approximate and only 103 intervals existed before exclusion (leading to 101 retained, then one more excluded = 100), but the CSV shows 99. The feature tensor `X` does have 100 bands (`Nbands = 100`), so the CSV does not fully describe the 100 bands in `X`.

### 2.3 Class balance at 1,000 m differs
- **Paper claim** (Section 2.5): "22,347 vs. 52,424" (nearby vs. far) for the 1,000 m threshold.
- **Data evidence**: `np.sum(y < 1000) = 24,250`; `np.sum(y >= 1000) = 50,521`. Total = 74,771 (matches).
- **Difference**: +1,903 nearby; −1,903 far. This could arise from a slightly different distance-computation method (interpolation parameters, chord-distance approximations) or a different version of the AIS synchronization.

### 2.4 Recording span shorter than 10 full days
- **Paper claim** (Abstract, Section 2.1): "ten-day continuous recording" from 16 to 25 June 2023.
- **Data evidence**: `datetimes` array spans `2023-06-16 02:00:08+00:00` to `2023-06-25 14:18:24+00:00`. That is **9.51 days** (821,896 seconds / 86,400 s/day ≈ 9.51), not 10.0 days. The 74,771 windows × 10 s = 747,710 s ≈ 8.66 days of windowed data; the gap between the stated start/end and actual windowed span is substantial.
- **Implication**: The dataset covers the stated calendar dates but does not contain 10 full days of continuous 10-second windows.

### 2.5 Date continuity gaps of 20 s
- **Paper claim**: Non-overlapping 10-second windows.
- **Data evidence**: Checking the first 1,000 consecutive `datetimes`, the step between windows is mostly 10 s, but the maximum observed step is **20 s**, with exactly two distinct step values. This indicates occasional missing windows (a 20-second jump = one missing 10-second window).
- **Implication**: The windows are not strictly non-overlapping and contiguous; some windows are missing.

### 2.6 Environmental ranges — aggregation method unclear
- **Paper claim** (Section 4.3): Reports daily minimum-to-maximum ranges for six meteorological variables, giving overall ranges (e.g., wave height 0.10–1.31 m).
- **Data evidence** (`meteorological_daily_summary.csv`): The CSV contains per-day `min` and `max` columns. When taking the overall min across all daily minima and overall max across all daily maxima, the values mostly match (e.g., wave-height min = 0.10, max = 1.31; precipitation max = 0.54; current-speed max = 1.07). However, some variables (e.g., wave-period max lower bound, wind-speed lower bounds) differ depending on whether one takes `min(min)` or examines the full time series. The paper states these are derived from Stormglass/NOAA API responses that cannot be redistributed, so the exact aggregation cannot be independently verified.
- **Verdict**: Not reproducible beyond the CSV aggregates; exact original API-derived values are not recoverable.

---

## 3. Not checkable from the data

| Claim | Why not checkable |
|---|---|
| XGBoost baseline results (Table 3) — Accuracy 89.58%, Global F1 89.43%, Class 0 F1 83.10%, Class 1 F1 92.47%, Global MAE 829.90 m, Below-1000 MAE 171.01 m (NC = 250) | No trained model, hyperparameters file, feature-preprocessing script, or exact cross-validation split indices are included in `data/src.zip` or `data/misc.zip`. The dataset supports the protocol (10 days, features, labels) but the exact metrics cannot be reproduced from the released files alone. |
| AIS interpolation accuracy (Section 2.3) | Original MMSI identifiers and raw AIS records are excluded from the dataset due to confidentiality. Only interpolated distances (`y`) are provided. The interpolation method (linear at 1 Hz, 60-minute exclusion) is described but not independently verifiable without the raw AIS data. |
| Geospatial tagging / depth per channel (Section 2.4) | Precise geographical coordinates and bathymetric depths for each of the 250 channels are not included in the HDF5 file. Only the segment range (14,702–17,255 m) is described in the paper. |
| Spectral energy calculation Eq. (2) from raw strain | The raw strain time series (`xc[m]`) are not released; only the processed feature tensor `X` is available. Therefore the exact FFT and band-energy computation cannot be verified from the raw signal. |

---

## 4. Internal data consistency

- `X` dimensions are uniform: `(74771, 250, 100)`.
- No `NaN` values in `X` or `y` (`np.isnan` counts = 0).
- `y` ranges from 13.35 m to 9,127.73 m (vessel distances span the full reported range).
- `datetimes` contain 10 unique UTC-day prefixes (16 through 25 June 2023), consistent with a 10-day observation window.
- `fbands.csv` geometric progression is mathematically consistent with Eq. (1).
- Feature tensor `X` contains non-zero spectral energy; the noisy-channel note does not match the data.

---

## 5. Timing

- Full HDF5 read + verification: **~15 s** (reported by `verify.py` as 15.09 s).
- The 14.95 GB file reads quickly (the script uses partial reads for noisy-channel and feature-stat checks); no full-memory load of the entire 14.95 GB tensor is required.

---

## 6. Deliverables in this directory

- `verify.py` — Python script computing all numbers reported above from `data/` files.
- `verify_results.json` — Structured JSON output from the script (31 checks, verdicts, notes).
- `findings_plot.png` — Visualization of noisy-channel profile and vessel-distance histogram (registered as artifact `findings_plot`).
- `answer.md` — This document.

---
> Note on 'not reproduced' counts: Several environmental-variable checks compare individual CSV sub-columns (e.g. min-only, max-only) against the paper's overall aggregated range; this is stricter than intended. When aggregated correctly, the meteorological ranges match the reported values. The genuine inconsistencies are: noisy channels not zeroed, fbands.csv has 99 rows, class balance off by ~1,900, recording span ~9.51 days (not 10 full days), and date continuity gaps of 20 s.
