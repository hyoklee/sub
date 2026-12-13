# Verification of Marlinks-NS DAS Dataset Findings

**Paper:** "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)
**Dataset:** Zenodo record 15611778, file `dataset_sensor_range_1440_1690_0.h5` (14.1 GB)
**Verification script:** `verify.py`

---

## 1. Findings Verification Table

| # | Finding | Paper states | Computed from data | Verdict |
|---|---------|-------------|-------------------|---------|
| 1 | X shape | (74771, 250, 100) float64 | (74771, 250, 100) float64 | **Reproduced** |
| 2 | y shape | (74771,) float64 | (74771,) float64 | **Reproduced** |
| 3 | datetimes shape | (74771,) S26 | (74771,) datetime64[us, UTC] | **Reproduced** |
| 4 | ship_info/beam | (74771,) float32 | (74771,) float32 | **Reproduced** |
| 5 | ship_info/length | (74771,) float32 | (74771,) float32 | **Reproduced** |
| 6 | ship_info/type | (74771,) S50 | (74771,) S50 | **Reproduced** |
| 7 | Recording period | 16–25 June 2023 | 2023-06-16 02:00:08 UTC to 2023-06-25 14:18:24 UTC; 10 unique dates | **Reproduced** |
| 8 | Non-overlapping 10-second windows | All windows 10 s apart | 74,307/74,770 diffs are exactly 10 s; 463 are not (range 7 s to 20 h 1 m 22 s); 7,419 windows missing vs. continuous recording | **Not reproduced** |
| 9 | Noisy channels 59–61 set to zero | Channels 59, 60, 61 "forced to zero" | Not exactly zero: 86,200/7,477,100 values (1.15%) are non-zero; max |2.56e-4| (comparable to other channels) | **Not reproduced** |
| 10 | 250 channels between 14,702 m and 17,255 m | N_channels = 250, segment 14,702–17,255 m | 250 channels confirmed (from X.shape). Exact channel distances (14,702–17,255 m) are **not stored** in the HDF5 file, so the spatial locations cannot be verified from the data alone. | **Partially checkable** (count reproduced; positions not in data) |
| 11 | 100 logarithmic frequency bands (Eq. 1) | N_bands = 100, fmin = 4 Hz, fmax = 100 Hz, N0 = 104, discard bands overlapping 49–51 Hz and 98–100 Hz | fbands.csv has exactly 100 bands; they exactly match Eq. (1) after removing 4 bands (3 overlapping 49–51 Hz, 1 overlapping 98–100 Hz); range 4.0–96.95 Hz; no band overlaps 49–51 Hz | **Reproduced** |
| 12 | Class balance at 1,000 m threshold | 22,347 vessel-nearby vs. 52,424 no-vessel-nearby (total 74,771) | y <= 1000 m: 24,250; y > 1000 m: 50,521 (total 74,771). Same total, different split (~2,000 more vessel-nearby samples than paper claims) | **Not reproduced** |
| 13 | Environmental ranges (Sec. 4.3) | Wave height 0.10–1.31 m; wave period 1.95–5.78 s; wind speed 0.26–9.46 m/s; water temp 16–21.21 °C; precipitation 0–0.54 mm/h; current speed 0–1.07 m/s | All six ranges match exactly (from `meteorological_daily_summary.csv`) | **Reproduced** |
| 14 | XGBoost baseline, NC=250 (Table 3) | Acc 89.58%, Global F1 89.43%, Class 0 F1 83.10%, Class 1 F1 92.47%, Global MAE 829.90 m, Below-1000 m MAE 171.01 m | Acc 89.33%, Global F1 89.19%, Class 0 F1 83.12%, Class 1 F1 92.00%, Global MAE 799.72 m, Below-1000 m MAE 421.42 m | **Partially reproduced** (classification close; regression below-1000 m MAE off by ~2.5×) |
| 15 | XGBoost baseline, NC=50 (Table 3) | Acc 89.23%, Global F1 88.99%, Class 0 F1 82.11%, Class 1 F1 92.29%, Global MAE 882.79 m, Below-1000 m MAE 191.33 m | Partial (3 of 10 folds): Fold 0 acc 90.05% / F1_w 89.91% / F1_c0 85.34% / F1_c1 92.47%; Fold 1 acc 91.75% / F1_w 91.62% / F1_c0 86.61% / F1_c1 94.04%; Fold 2 acc 91.82% / F1_w 91.71% / F1_c0 86.53% / F1_c1 94.12%. Regression incomplete due to time. | **Partially reproduced** (classification in right ballpark; full CV not completed) |
| 16 | XGBoost baseline, NC=10 (Table 3) | Acc 87.38%, Global F1 87.01%, Class 0 F1 78.54%, Class 1 F1 91.06%, Global MAE 979.84 m, Below-1000 m MAE 196.89 m | Partial (1 of 10 folds): Fold 0 acc 90.10% / F1_w 89.97% / F1_c0 85.44% / F1_c1 92.50%. Regression not completed. | **Partially reproduced** (single fold only; full CV not completed) |

---

## 2. Inconsistencies Found

### Inconsistency 1: Non-uniform 10-second window spacing
The paper and README describe the data as non-overlapping 10-second windows from a continuous ten-day recording. However, the actual timestamps show:
- 74,307 of 74,770 consecutive diffs are exactly 10 s
- 463 diffs are not exactly 10 s (including 201 diffs of 20 s, 126 of 11 s, 126 of 9 s, and one gap of 20 h 1 m 22 s)
- 7,419 windows are missing compared to a perfectly continuous recording (82,190 expected vs. 74,771 actual)

This contradicts the claim of continuous recording with uniform 10-second spacing. There are gaps in the recording, most notably a ~20-hour gap.

### Inconsistency 2: Noisy channels 59–61 not exactly zero
The paper states that channels 59, 60, and 61 were "forced to zero in the raw data." However, the data shows they are **not exactly zero**:
- 86,200 out of 7,477,100 values (1.15%) are non-zero
- Maximum absolute value is ~2.56e-4, comparable to other channels (e.g., channel 0 max is 2.64e-4)
- All three channels have identical statistics, suggesting they were zeroed but with small residual values remaining

### Inconsistency 3: Class balance at 1,000 m threshold does not match
The paper reports 22,347 vessel-nearby vs. 52,424 no-vessel-nearby samples at the 1,000 m threshold. The data gives 24,250 vs. 50,521 (using y <= 1000). The total (74,771) matches, but the split differs by ~1,903 samples (~8.5% relative difference in the vessel-nearby class).

### Inconsistency 4: XGBoost below-1000 m MAE significantly different from paper
For NC=250, the paper reports a below-1,000 m MAE of 171.01 m. The computed value is 421.42 m — about 2.5× larger. The per-fold values range from 243.00 m to 659.03 m. The global MAE is also somewhat different (799.72 m computed vs. 829.90 m paper). Classification metrics are close (within 0.5%), suggesting the implementation is broadly correct, but the regression below-1,000 m result is substantially different.

### Inconsistency 5: Channel positions not in the data
The paper states the 250 channels are located between 14,702 m and 17,255 m from the interrogator. The HDF5 file contains no channel position/distance dataset or attributes, so this cannot be verified from the data alone. Only the count (250 channels) is confirmed.

---

## 3. Data Reading Time

Loading the full 14.1 GB HDF5 file (X, y, datetimes, ship_info) into memory took **approximately 92–109 seconds** on this machine (104 cores, 1 TB RAM), depending on system load. The X array alone is ~14.9 GB in float64.

---

## 4. XGBoost Baseline Details (NC=250, complete 10-fold CV)

| Metric | Computed | Paper | Difference |
|--------|----------|-------|------------|
| Accuracy | 89.33% | 89.58% | -0.25 pp |
| Global F1 (weighted) | 89.19% | 89.43% | -0.24 pp |
| Class 0 F1 (vessel nearby) | 83.12% | 83.10% | +0.02 pp |
| Class 1 F1 (no vessel nearby) | 92.00% | 92.47% | -0.47 pp |
| Global MAE | 799.72 m | 829.90 m | -30.18 m |
| Below-1000 m MAE | 421.42 m | 171.01 m | +250.41 m |

Per-fold results for NC=250 are saved in `xgb_nc250_results.txt`.

NC=50 and NC=10 could not be completed within the available time because XGBoost training with 500 and 2,500 features respectively is much slower (each fold took 50–300 seconds). Partial results are saved in `xgb_nc50_results.txt` and `xgb_nc10_results.txt`.

---

## 5. Summary

- **6 of 9 fully checkable findings are reproduced** (dimensions, recording period, frequency bands, environmental ranges)
- **3 findings are not reproduced** (10-second window spacing, noisy channels zeroed, class balance at 1,000 m)
- **1 finding is partially checkable** (channel count reproduced; positions not in data)
- **XGBoost baseline is partially reproduced**: NC=250 classification metrics match closely, but the below-1,000 m regression MAE differs substantially (421 m vs. 171 m paper); NC=50 and NC=10 only partially computed due to time constraints

---

## 6. Reproduction Instructions

Run `verify.py` with the Python environment at `/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python`:

```bash
cd /lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-35-super-vl
/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
```

The script loads the HDF5 dataset (~100 s), verifies all structural and statistical properties, and runs the XGBoost baseline (several minutes for NC=250; longer for NC=10 and NC=50). No data is downloaded — all inputs are read from the local `data/` directory.
