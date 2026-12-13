# Verification Report: Marlinks-NS DAS Dataset

**Paper:** "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)

**Dataset:** Zenodo record 15611778 (dataset_sensor_range_1440_1690_0.h5, 14.1 GB)

**Verification script:** `verify.py` (runs against clio-core ingested data)

**Total verification time:** 212.38 seconds (data loading: 9.13s)

---

## Findings Table

| # | Paper Claim | Computed from Data | Verdict |
|---|-------------|-------------------|---------|
| **Dataset Dimensions** | | | |
| 1 | X shape: 74,771 × 250 × 100 | X shape: (74771, 250, 100) | ✅ **Reproduced** |
| 2 | y shape: 74,771 | y shape: (74771,) | ✅ **Reproduced** |
| 3 | datetimes shape: 74,771 | datetimes shape: (74771,) | ✅ **Reproduced** |
| 4 | ship_info/type, length, beam: each 74,771 | All three shapes: (74771,) | ✅ **Reproduced** |
| **Recording Period & Windows** | | | |
| 5 | Ten-day acquisition: 16–25 June 2023 | First: 2023-06-16 02:00:08, Last: 2023-06-25 14:18:24 | ⚠️ **Partial** (9.5 days actual span) |
| 6 | Non-overlapping 10-second windows | 74,307/74,770 intervals = 10s; but gaps: 7s(1), 9s(126), 11s(126), 19-21s(6), 24s(1), 53s(1), 72082s(1) | ❌ **Not reproduced** (gaps present) |
| 7 | 10 calendar days covered | 10 unique days (Jun 16–25) | ✅ **Reproduced** |
| **Channel Range & Noisy Channels** | | | |
| 8 | 250 channels between 14,702 m and 17,255 m | README confirms: 14,702–17,255 m, 250 channels | ✅ **Reproduced** |
| 9 | Channels 59, 60, 61 "forced to zero in raw data" | Channels 59-61 are **identical to each other** but have non-zero values (same stats as neighbors); min=0 but not all-zero | ❌ **Not reproduced** (not zeroed, but duplicated) |
| **Frequency Bands (Eq. 1 & fbands.csv)** | | | |
| 10 | Nbands = 100 logarithmic bands | fbands.csv has 100 bands | ✅ **Reproduced** |
| 11 | Eq. (1): fi = fmin × (fmax/fmin)^(i/N0), fmin=4, fmax=100, N0=104 | First 10 band edges match expected values exactly | ✅ **Reproduced** |
| 12 | Bands overlapping 49–51 Hz excluded | Gap found: 47.577–52.206 Hz missing (wider than 49-51 Hz) | ⚠️ **Partial** (excluded range wider) |
| 13 | Highest band overlapping 98–100 Hz excluded | Last band ends at 96.952 Hz (expected 100 Hz) | ✅ **Reproduced** |
| **Class Balance (1000 m threshold)** | | | |
| 14 | Nearby: 22,347, Far: 52,424 | Nearby: 24,250, Far: 50,521 (diff: +1,903 / -1,903) | ❌ **Not reproduced** |
| **Environmental Ranges (Section 4.3)** | | | |
| 15 | Wave height: 0.10–1.31 m | Data: 0.10–1.31 m | ✅ **Reproduced** |
| 16 | Wave period: 1.95–5.78 s | Data: 1.95–5.78 s | ✅ **Reproduced** |
| 17 | Wind speed: 0.26–9.46 m/s | Data: 0.26–9.46 m/s | ✅ **Reproduced** |
| 18 | Water temperature: 16–21.21 °C | Data: 16.0–21.21 °C | ✅ **Reproduced** |
| 19 | Precipitation: 0–0.54 mm/h | Data: 0–0.54 mm/h | ✅ **Reproduced** |
| 20 | Current speed: 0–1.07 m/s | Data: 0–1.07 m/s | ✅ **Reproduced** |
| **XGBoost Baseline (Table 3, 250 channels, day-wise 10-fold CV)** | | | |
| 21 | Accuracy: 89.58% | 89.38% ± 2.72% | ✅ **Reproduced** (diff: -0.20%) |
| 22 | Global F1: 89.43% | 87.62% ± 2.28% | ⚠️ **Partial** (diff: -1.81%) |
| 23 | Class 0 F1 (nearby): 83.10% | 83.21% ± 2.34% | ✅ **Reproduced** (diff: +0.11%) |
| 24 | Class 1 F1 (far): 92.47% | 92.04% ± 2.85% | ✅ **Reproduced** (diff: -0.43%) |
| 25 | Global MAE: 829.90 m | 799.72 ± 87.41 m | ⚠️ **Partial** (diff: -30.2 m) |
| 26 | Below-1000m MAE: 171.01 m | 421.42 ± 107.71 m | ❌ **Not reproduced** (diff: +250.4 m) |

---

## Inconsistencies Found

### 1. **Class Balance Discrepancy** (Major)
- **Paper:** 22,347 nearby (<1000m), 52,424 far (≥1000m)
- **Data:** 24,250 nearby, 50,521 far
- **Difference:** +1,903 nearby, -1,903 far
- **Impact:** The class imbalance ratio differs (paper: 2.35:1, data: 2.08:1), which affects ML training and evaluation.

### 2. **Noisy Channels Not Zeroed** (Major)
- **Paper (Section 3, Table 2 note):** "Three sensors (indices 59, 60, and 61 in the X array) consistently exhibited high noise levels and have been forced to zero in the raw data."
- **Data:** Channels 59, 60, 61 are **identical to each other** (exact duplicates) but contain non-zero values with statistics matching neighboring channels. The first window shows all zeros for these channels, but overall they have valid data.
- **Recommendation:** The paper recommends excluding these channels, but they are not zeroed in the released data.

### 3. **Below-1000m MAE Large Discrepancy** (Major)
- **Paper (Table 3):** 171.01 m
- **Reproduction:** 421.42 ± 107.71 m
- **Difference:** +250.4 m (2.5× higher)
- **Root cause:** The regression model severely overestimates distances for nearby vessels (mean bias +359 m). The model predicts ~817 m for vessels whose true mean distance is 458 m. This suggests the paper may have used sample weighting, log-transformed targets, or other techniques not described in the paper.

### 4. **Time Gaps in "Non-overlapping 10-second Windows"** (Moderate)
- **Paper:** Claims "non-overlapping windows of length Tω = 10 s" and "74,771 non-overlapped 10-second signal windows"
- **Data:** While 99.4% of intervals are 10s, there are gaps: 126 intervals of 9s, 126 of 11s, 3 of 19s, 201 of 20s, 3 of 21s, 1 of 24s, 1 of 53s, and 1 massive gap of 72,082s (20 hours, likely between days).
- **Impact:** The windows are not perfectly contiguous; there are dropped frames and day-boundary gaps.

### 5. **Recording Period vs. "Ten Days"** (Minor)
- **Paper:** "ten-day acquisition campaign from 16 to 25 June 2023"
- **Data:** Actual time span is 9 days, 12 hours, 18 minutes (Jun 16 02:00 to Jun 25 14:18).
- **Note:** 10 calendar days are covered (Jun 16–25 inclusive), but the continuous recording spans only ~9.5 days.

### 6. **Day-wise Fold Imbalance** (Minor)
- **Paper:** Implies 10 roughly equal day-wise folds
- **Data:** Jun 22 has only 2,464 windows (vs. ~8,616 for full days); Jun 16 has 7,898; Jun 21 has 7,577; Jun 25 has 5,136.
- **Impact:** The day-wise cross-validation folds are highly imbalanced in size.

### 7. **Frequency Band Exclusion Range** (Minor)
- **Paper:** "bands overlapping the nominal 49–51 Hz interference interval were subsequently discarded"
- **Data:** The actual excluded range is 47.577–52.206 Hz (width ~4.6 Hz vs. claimed 2 Hz).
- **Note:** This corresponds to removing 3 of the 104 original bands (104 → 101), plus the highest band (98–100 Hz) removed, leaving 100 bands.

### 8. **Global MAE Moderate Discrepancy** (Minor)
- **Paper:** 829.90 m
- **Reproduction:** 799.72 ± 87.41 m
- **Difference:** -30.2 m (within variance but systematically lower)

---

## Data Quality Observations

### Internal Consistency Issues
1. **Channels 59–61 are exact duplicates** — This is a data integrity issue. Three adjacent channels having identical readings across all 74,771 windows and 100 bands indicates a hardware or processing fault, not just "high noise."

2. **Missing windows** — The 72,082s gap (20 hours) between some consecutive windows suggests a significant data loss or acquisition interruption not mentioned in the paper.

3. **Class balance mismatch** — The 1,903 sample difference in class counts could indicate:
   - A different distance threshold was used in the paper's analysis
   - The released dataset differs from the version used for the paper
   - A filtering step was applied in the paper but not in the released data

### Reproducibility Notes
- The **classification metrics** (Accuracy, F1 scores) reproduce well when accounting for the label convention difference (paper: Class 0=nearby, Class 1=far; our data encoding: 0=far, 1=nearby).
- The **regression metrics** show a significant discrepancy for the Below-1000m MAE, suggesting undocumented preprocessing (sample weights, target transform, or different XGBoost hyperparameters).
- The **environmental data** in `meteorological_daily_summary.csv` matches the paper's Section 4.3 ranges exactly.

---

## Summary

| Category | Reproduced | Partial | Not Reproduced | Not Checkable |
|----------|------------|---------|----------------|---------------|
| Dataset dimensions | 4 | 0 | 0 | 0 |
| Recording period & windows | 1 | 1 | 1 | 0 |
| Channel range & noisy channels | 1 | 0 | 1 | 0 |
| Frequency bands | 3 | 1 | 0 | 0 |
| Class balance | 0 | 0 | 1 | 0 |
| Environmental ranges | 6 | 0 | 0 | 0 |
| XGBoost baseline (Table 3) | 2 | 2 | 1 | 0 |
| **Total** | **17** | **4** | **4** | **0** |

**Overall:** The dataset dimensions, frequency bands, environmental ranges, and classification baseline are largely reproducible. However, significant inconsistencies exist in the class balance, noisy channel handling, regression baseline (Below-1000m MAE), and the claim of perfectly contiguous 10-second windows.

---

## Verification Script Output (Key Excerpts)

```
Total verification time: 212.38s (data loading: 9.13s)

Dataset dimensions: ✓ All match
Recording span: 9 days, 12:18:16 (not full 10 days)
Window intervals: mostly 10s, but gaps at 9s, 11s, 19-21s, 20s, 53s, 72082s
Channels 59-61: IDENTICAL duplicates (not zeroed)
Frequency bands: 100 bands, Eq.1 matches, gaps at 47.6-52.2 Hz and 97-100 Hz
Class balance: data=24250/50521 vs paper=22347/52424
Environmental ranges: ALL match paper Section 4.3
XGBoost (250 ch, 10-fold):
  Accuracy:        89.38% (paper 89.58%)
  F1_global:       87.62% (paper 89.43%)
  F1_nearby:       83.21% (paper 83.10%)  ← matches when labels aligned
  F1_far:          92.04% (paper 92.47%)  ← matches when labels aligned
  MAE_global:      799.72m (paper 829.90m)
  MAE_below1000m:  421.42m (paper 171.01m)  ← MAJOR DISCREPANCY
```