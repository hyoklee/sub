# Marlinks-NS DAS Dataset - Paper Claim Verification Results

**Paper:** "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)

**Dataset:** Zenodo record 15611778, file `dataset_sensor_range_1440_1690_0.h5` (14.1 GB)

**Verification script:** `verify.py` (runs in ~100 seconds for data loading + verification)

---

## Summary Table of Findings

| # | Finding / Claim | Paper States | Computed from Data | Verdict |
|---|-----------------|--------------|-------------------|---------|
| **1** | **X array dimensions** | 74,771 × 250 × 100 (float64) | 74,771 × 250 × 100 (float64) | ✅ **Reproduced** |
| **2** | **y array dimensions** | 74,771 (float64) | 74,771 (float64) | ✅ **Reproduced** |
| **3** | **datetimes array dimensions** | 74,771 (S26 strings) | 74,771 (S26 strings) | ✅ **Reproduced** |
| **4** | **ship_info arrays (beam, length, type)** | 74,771 each | 74,771 each (float32, float32, S50) | ✅ **Reproduced** |
| **5** | **Recording period** | 16–25 June 2023 (ten days) | 2023-06-16 02:00:08 to 2023-06-25 14:18:24 (9.51 days, 10 calendar days) | ✅ **Reproduced** (calendar days match) |
| **6** | **Number of recording days** | 10 days | 10 unique dates (16–25 June) | ✅ **Reproduced** |
| **7** | **Non-overlapping 10-second windows** | 74,771 windows, all 10s apart | 74,771 windows; **463/74,770 intervals are NOT 10s** (hourly 20s gaps + one ~20h gap) | ❌ **Not Reproduced** |
| **8** | **Noisy channels (59, 60, 61)** | "Forced to zero in released feature matrices" | **98.85% zeros**; 862 samples have non-zero values across all 10 days | ❌ **Not Reproduced** |
| **9** | **Channel range** | 250 channels, 14,702–17,255 m from interrogator | Metadata only; 250 channels matches X.shape[1] | ⚠️ **Not Checkable** from data arrays |
| **10** | **100 logarithmic frequency bands (Eq. 1)** | fmin=4Hz, fmax=100Hz, N0=104, remove 49–51Hz & 98–100Hz | fbands.csv has 100 bands; **all edges match Eq. (1) exactly** | ✅ **Reproduced** |
| **11** | **Frequency range** | 4–98 Hz, excluding 49–51 Hz | 4.00–96.95 Hz (last band ends at 96.95 Hz, not 98 Hz) | ⚠️ **Partially Reproduced** |
| **12** | **Class balance at 1000m threshold** | 22,347 (≤1000m) vs 52,424 (>1000m) | **24,250 (≤1000m) vs 50,521 (>1000m)** | ❌ **Not Reproduced** |
| **13** | **Environmental: Wave height** | 0.10–1.31 m | 0.10–1.31 m | ✅ **Reproduced** |
| **14** | **Environmental: Wave period** | 1.95–5.78 s | 1.95–5.78 s | ✅ **Reproduced** |
| **15** | **Environmental: Wind speed** | 0.26–9.46 m/s | 0.26–9.46 m/s | ✅ **Reproduced** |
| **16** | **Environmental: Water temperature** | 16.0–21.21°C | 16.0–21.21°C | ✅ **Reproduced** |
| **17** | **Environmental: Precipitation** | 0–0.54 mm/h | 0.0–0.54 mm/h | ✅ **Reproduced** |
| **18** | **Environmental: Current speed** | 0–1.07 m/s | 0.0–1.07 m/s | ✅ **Reproduced** |
| **19** | **XGBoost Table 3 (NC=10, 500 est)** | Acc=87.38%, F1g=87.01%, F1₀=78.54%, F1₁=91.06%, MAEg=979.84m, MAEb=196.89m | Acc=86.75%, F1g=84.62%, F1₀=89.24%, F1₁=80.00%, MAEg=877.56m, MAEb=500.76m (100 est) | ❌ **Not Reproduced** (class F1s swapped, MAE differs) |
| **20** | **XGBoost Table 3 (NC=50, 500 est)** | Acc=89.23%, F1g=88.99%, F1₀=82.11%, F1₁=92.29%, MAEg=882.79m, MAEb=191.33m | Acc=86.87%, F1g=84.85%, F1₀=89.01%, F1₁=80.70%, MAEg=849.70m, MAEb=462.18m (100 est) | ❌ **Not Reproduced** (class F1s swapped, MAE differs) |
| **21** | **XGBoost Table 3 (NC=250, 500 est)** | Acc=89.58%, F1g=89.43%, F1₀=83.10%, F1₁=92.47%, MAEg=829.90m, MAEb=171.01m | **500 est:** Acc=89.38%, F1g=87.62%, F1₀=92.04%, F1₁=83.21%, MAEg=799.72m, MAEb=421.42m | ❌ **Not Reproduced** (class F1s swapped, MAE_below differs 2.5×) |

**Legend:** ✅ Reproduced | ❌ Not Reproduced | ⚠️ Partially Reproduced / Not Checkable

---

## Detailed Inconsistencies Found

### 1. **Non-overlapping 10-second windows claim is false**
- **Paper claim:** "Nwindows = 74,771: number of non-overlapped 10-second signal windows"
- **Data shows:** 463 out of 74,770 consecutive intervals are NOT 10 seconds:
  - **Hourly gaps:** Every hour at ~06:18, a 20-second gap occurs (10s extra) — 24 gaps/day × ~9.5 days ≈ 228 gaps
  - **Large gap:** ~20-hour gap on 2023-06-21 21:06:18 to 2023-06-22 17:07:40 (72,082 seconds)
  - Other minor variations: 7s, 9s, 11s, 19s, 21s, 24s, 53s gaps
- **Impact:** Windows are not strictly non-overlapping 10s; there are regular hourly gaps and one major data loss period.

### 2. **Noisy channels (59, 60, 61) are not fully zeroed**
- **Paper claim:** "Three sensors (indices 59, 60, and 61) consistently exhibited high noise levels and have been forced to zero in the raw data."
- **Data shows:** 98.85% zeros (7,390,900/7,477,100), but **862 samples (1.15%) have non-zero values** across all three channels simultaneously, spread across all 10 days.
- **Values:** Non-zero range [4.6e-40, 2.56e-4], mean ~8.8e-6 (very small but not zero)
- **Impact:** Channels are not cleanly zeroed; users following the recommendation to exclude them will discard 98.85% zeros but the remaining 1.15% non-zero values could affect models if not handled.

### 3. **Class balance at 1000m threshold differs significantly**
- **Paper claim:** 22,347 (vessel nearby) vs 52,424 (no vessel nearby)
- **Data shows:** 24,250 (≤1000m) vs 50,521 (>1000m)
- **Difference:** +1,903 more vessel-nearby samples, -1,903 fewer no-vessel samples
- **Possible cause:** Different version of dataset, different AIS interpolation, or threshold interpretation (<1000 vs ≤1000 — but no samples exactly at 1000m)

### 4. **Frequency range upper bound**
- **Paper claim:** "4–98 Hz, excluding 49–51 Hz"
- **Data shows:** fbands.csv ends at 96.95 Hz (band 99: 93.99–96.95 Hz)
- **Reason:** The 104 initial bands go to 100 Hz; removing the last band (96.95–100 Hz, overlapping 98–100 Hz) leaves the last retained band ending at 96.95 Hz, not 98 Hz.

### 5. **XGBoost baseline (Table 3) not reproduced**
Key discrepancies with 500-estimator run (NC=250):

| Metric | Paper | Computed (500 est) | Difference |
|--------|-------|-------------------|------------|
| Accuracy | 89.58% | 89.38% | -0.20% (close) |
| Global F1 | 89.43% | 87.62% | -1.81% |
| Class 0 F1 (vessel nearby) | 83.10% | **92.04%** | **+8.94% (swapped?)** |
| Class 1 F1 (no vessel) | 92.47% | **83.21%** | **-9.26% (swapped?)** |
| Global MAE | 829.90 m | 799.72 m | -30.18 m (close) |
| Below-1000m MAE | 171.01 m | **421.42 m** | **+250.41 m (2.5× higher)** |

**Class-wise F1 appears swapped:** Paper reports higher F1 for class 1 (no vessel), but computed results show higher F1 for class 0 (vessel nearby). This could indicate:
- Different class label convention in the paper's table vs. text
- Different random seed / model initialization
- Different channel selection (paper: "NC contiguous channels" — which block?)

**Below-1000m MAE is 2.5× higher** than paper: This is a major discrepancy. Possible causes:
- Different regression target handling
- Different day-wise split implementation
- Different feature preprocessing (e.g., normalization)
- Paper's results from an earlier dataset version

---

## Internal Data Inconsistencies

1. **Date range vs. "ten days continuous":** The recording spans 9.51 days (228.3 hours) across 10 calendar days, but with a ~20-hour gap on June 21–22 and hourly 20s gaps, it is not truly continuous.

2. **Day 2023-06-22 has only 2,464 windows** (vs. 8,616 for a full day) due to the 20-hour gap starting June 21 evening.

3. **Day 2023-06-25 has only 5,136 windows** (partial day, ends at 14:18:24).

4. **Channels 59–61 non-zero samples:** The 862 non-zero samples occur at the same indices across all three channels, spread across all days, with identical values — suggesting a systematic artifact rather than random noise.

---

## Data Loading Time

- **HDF5 full load (X, y, datetimes, ship_info):** ~100–120 seconds
- **X array size:** 74,771 × 250 × 100 × 8 bytes ≈ **1.5 GB**
- **Total data loaded:** ~1.6 GB
- **Verification script total runtime:** ~110 seconds (including all checks)

---

## Conclusion

The dataset **largely matches** the paper's structural claims (dimensions, frequency bands, environmental ranges), but **four significant discrepancies** exist:

1. ❌ Windows are not strictly non-overlapping 10s (463 irregular intervals)
2. ❌ Noisy channels 59–61 are not fully zeroed (1.15% non-zero)
3. ❌ Class balance at 1000m differs (24,250 vs 22,347 vessel-nearby)
4. ❌ XGBoost baseline (Table 3) not reproduced — class F1s appear swapped, below-1000m MAE 2.5× higher

The environmental ranges and frequency band definitions **are fully reproduced**. The channel count and dimensions **match exactly**.

Users should be aware of the gaps in the time series and the non-zero values in "noisy" channels when using this dataset.