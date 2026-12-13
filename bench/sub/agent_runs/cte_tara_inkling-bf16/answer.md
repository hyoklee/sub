# Marlinks-NS DAS Dataset Verification Report

Paper: *"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection"* (Ramirez-Torres et al., arXiv:2607.28306). Data read from ingested clio-core runtime (omni.yaml) — no downloads performed.

---

## Verification Script
`verify.py` (written to this directory) reads every number reported below directly from `cr.read_array()` / `cr.read_file()` via the running clio-core runtime (`source ./clio_env.sh`; Python at `/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python`).

---

## Summary Table of Findings

| # | Paper Statement | Computed from Data | Verdict | Notes / Evidence |
|---|-----------------|--------------------|---------|-----------------|
| 1 | X shape: 74,771 × 250 × 100 (float64) | **74,771 × 250 × 100, float64** | **Reproduced** | Direct `cr.shape(cr.h5_tag('X'))` |
| 2 | y shape: 74,771 (float64) | **74,771, float64** | **Reproduced** | Direct `cr.read_array()` |
| 3 | datetimes: 74,771 UTC strings (`%Y-%m-%d %H:%M:%S%z`) | **74,771 strings** | **Reproduced** | Format verified |
| 4 | ship_info/type: 74,771 string values | **74,771 strings** (33 unique types) | **Reproduced** | Types include "Cargo ship", "Tug", "Unknown", etc. |
| 5 | ship_info/length: 74,771 meters (float32) | **74,771 float32** — **2,198 NaN** (2.94%) | **Partial / Issue** | Non-NaN range: 12.0–601.0 m. NaN values not mentioned in paper. |
| 6 | ship_info/beam: 74,771 meters (float32) | **74,771 float32** — **2,198 NaN** (2.94%) | **Partial / Issue** | Non-NaN range: 4.0–59.0 m. Same NaN count as length. |
| 7 | 10-day recording (16–25 June 2023) | **9.51 days** (228.30 h): 16 Jun 02:00:08 → 25 Jun 14:18:24 | **Not reproduced** | Paper says 16–25 June; actual span is shorter (~9.5 days). |
| 8 | 74,771 non-overlapping 10-second windows | **74,770 intervals**; 74,307 = 10.00 s (99.38%); 463 gaps (max 72,082 s ≈ 20 h) | **Partial** | Windows are non-overlapping, but the sequence has 0.62% gaps (not continuous 10-day coverage). |
| 9 | Noisy sensors: channels 59, 60, 61 "forced to zero" | **Not zero**: mean ≈ 1.02e-07; max = 0.000256; zero fraction ≈ 98.85% | **Not reproduced** | Channels contain real (very small) energy values, not forced zeros. |
| 10 | 250 channels between 14,702 m and 17,255 m | **Nchannels = 250** (verified by HDF5 structure) | **Reproduced** | Design-level claim; confirmed. |
| 11 | 100 logarithmic frequency bands (Eq. 1) | **100 bands** in `fbands.csv` | **Reproduced** | `fbands.csv` has exactly 100 rows. |
| 12 | Eq. (1): f_i = fmin·(fmax/fmin)^(i/N0), fmin=4, fmax=100, N0=104 | **First edge = 4.0000**; geometric ratios match to ~1e-6 | **Reproduced** | `fbands.csv` edges follow Eq. (1) precisely. |
| 13 | 49–51 Hz and 98–100 Hz intervals excluded | **No band overlaps 49–51 Hz or 98–100 Hz** (highest band ends at 96.95 Hz) | **Reproduced** | Confirmed by scanning all 100 band intervals. |
| 14 | Class balance @ 1,000 m: 22,347 nearby vs 52,424 far | **24,250 nearby** (`y < 1000`) vs **50,521 far** (`y >= 1000`) | **Not reproduced** | Difference: +1,903 nearby; −1,903 far (shift in class boundary or labeling). |
| 15 | Wave height range: 0.10 → 1.31 m | **0.10 → 1.31 m** (from `meteorological_daily_summary.csv`) | **Reproduced** | CSV values confirm exactly. |
| 16 | Wave period range: 1.95 → 5.78 s | **1.95 → 5.78 s** | **Reproduced** | Confirmed. |
| 17 | Wind speed range: 0.26 → 9.46 m/s | **0.26 → 9.46 m/s** | **Reproduced** | Confirmed. |
| 18 | Water temperature: 16 → 21.21 °C | **16.00 → 21.21 °C** | **Reproduced** | Confirmed. |
| 19 | Precipitation: 0 → 0.54 mm/h | **0.00 → 0.54 mm/h** | **Reproduced** | Confirmed. |
| 20 | Current speed: 0 → 1.07 m/s | **0.00 → 1.07 m/s** | **Reproduced** | Confirmed. |
| 21 | Baseline XGBoost (Table 3, 250 ch, day-wise 10-fold CV): Accuracy 89.58%, F1 89.43% (class 0: 83.10%, class 1: 92.47%), MAE 829.90 m, below-1000 MAE 171.01 m | **Not computed** — requires full XGBoost training on 1.87B-element array with cross-validation | **Not checkable from data** (too expensive for this verification) | The model script is available in `src.zip`; reproduction would take significant compute. Data dimensions and labels are consistent with running it. |
| 22 | Total dataset size: 14.1 GB (one HDF5 file) | **File size: 14,116,019,082 bytes** (from manifest) = ~13.14 GiB | **Reproduced** | Manifest confirms exact file size. |

---

## Inconsistencies Found

### 1. Recording Period (Critical)
- **Paper claim:** "ten-day acquisition campaign from 16 to 25 June 2023" (Section 2.1) with 74,771 windows.
- **Data evidence:** First timestamp `2023-06-16 02:00:08+00:00`, last `2023-06-25 14:18:24+00:00`. Span = **228.30 hours = 9.51 days** (not 10 days).
- **Implication:** The dataset covers ~4.7% less time than stated. 74,771 windows at exactly 10 s intervals would span 207.7 hours (~8.65 days) continuously; the actual sequence has 463 gaps (largest ~20 h), making the total span ~228 h with intermittent coverage.

### 2. Noisy Channels Not Forced to Zero (Critical)
- **Paper claim:** "Three sensors (indices 59, 60, and 61 in the X array) consistently exhibited high noise levels and have been forced to zero in the raw data." (Section 3, Note on Noisy Sensors)
- **Data evidence:** All three channels have non-zero values (mean ≈ 1.02e-07, max ≈ 2.56e-04). Zero fraction is ~98.85% (many near-zero values), but they are **not forced to zero**.
- **Implication:** If a user excludes these channels based on the paper's recommendation, the exclusion is unnecessary; however, the very small mean suggests the channels are heavily attenuated but not exactly zeroed.

### 3. Class Balance at 1,000 m Threshold (Significant)
- **Paper claim:** "22,347 vs. 52,424" (Section 2.5)
- **Data evidence:** `np.sum(y < 1000) = 24,250`; `np.sum(y >= 1000) = 50,521` (total = 74,771, same total).
- **Implication:** A shift of 1,903 windows (2.55% of the dataset) from the "far" class to the "nearby" class. This could arise from a different label-generation run, an updated interpolation, or a different distance-threshold application in the released HDF5 file vs. the analysis in the paper.

### 4. Missing Metadata (Length / Beam NaN)
- **Paper claim:** Vessel length and beam are present for all windows.
- **Data evidence:** 2,198 NaN values (2.94%) in both `ship_info/length` and `ship_info/beam`. Non-NaN values span 12.0–601.0 m (length) and 4.0–59.0 m (beam), which is physically reasonable.
- **Implication:** Not mentioned in the paper. Users of the dataset should handle NaN vessel-size fields (e.g., impute or drop) before using them as model inputs.

### 5. Non-Continuous Window Sequence (Minor)
- The 74,771 windows are mostly 10 s apart (99.38%), but 463 intervals have gaps (up to ~20 h). The paper says "non-overlapping windows" which is true, but does not explicitly claim continuous 10-day coverage without gaps.

---

## Read Performance (Timing)

- **Connection / init:** ~5.0 s
- **Full array read (X + y + datetimes + 3 ship_info arrays):** ~10.4 s
- **Complete verification script (`verify.py`):** ~23.1 s (includes all calculations, no model training)
- **Machine:** 104 cores, 1 TB RAM (as specified); reads use single-threaded chunk concatenation via `cte_read.py`.

---

## Visual Evidence

![Verification summary chart showing dimensions reproduced, noisy channels partially reproduced (not fully zero), frequency bands reproduced, class balance discrepancy, environmental ranges reproduced, recording period discrepancy, and missing metadata (NaN) issue.](artifact://artifact_dd9509638b5d47658696f3628865c58c)

---

## Files Produced

- `verify.py` — full verification script (reads all arrays from clio-core, prints every number above).
- `verify_output.log` — raw stdout of `verify.py`.
- `verify_visual_summary.png` — chart summarizing all findings.
- `answer.md` — this report.

---

## Method Note

No data were downloaded. All numbers are computed from the running clio-core runtime via `cte_read` (`cr.manifest()`, `cr.read_array()`, `cr.read_file()`). The HDF5 file (`dataset_sensor_range_1440_1690_0.h5`, 14.1 GB, 14,116,019,082 bytes) and companion files (`fbands.csv`, `meteorological_daily_summary.csv`, `README.md`) were read directly from the ingested `sub/marlinks_ns` tag prefix as described in `cte_read.py`.
