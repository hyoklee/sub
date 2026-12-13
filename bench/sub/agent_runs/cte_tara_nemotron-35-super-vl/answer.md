# Verification of the Marlinks-NS DAS paper (Ramirez-Torres et al., arXiv:2607.28306)

**Dataset:** Zenodo record 15611778, HDF5 `dataset_sensor_range_1440_1690_0.h5` (14.1 GB), ingested into clio-core under tag prefix `sub/marlinks_ns`.
**Reader:** `cte_read.py` (`cr.manifest()`, `cr.shape()`, `cr.read_array()`, `cr.read_file()`).
**Data source:** clio-core only — nothing was downloaded; no clio runtime was started, stopped, or restarted.
**Machine:** aurora-uan-0010 (104 cores, 1 TB RAM).

## How the data was read

All arrays were read through `cte_read` from the running clio-core runtime. The full feature tensor `X` (74,771 × 250 × 100 float64, ≈ 15 GB) is resident in the clio-core RAM pool and was read with `cr.read_array(cr.h5_tag("X"))` in **≈ 9.7 s**. All smaller arrays (`y`, `datetimes`, `ship_info/*`) and the companion files (`fbands.csv`, `meteorological_daily_summary.csv`, `README.md`) were read in well under a second each. Total wall-clock time for the complete verification script (including the XGBoost experiments) was ≈ 805 s (≈ 13.5 min); the data-reading portion itself was ≈ 10 s.

## Findings table

| # | Finding (paper) | Paper states | Computed from clio-core data | Verdict |
|---|-----------------|--------------|------------------------------|---------|
| 1 | `X` dimensions | 74,771 × 250 × 100 float64 (Table 2) | float64, shape (74771, 250, 100) | **Reproduced** |
| 2 | `y` (closest-vessel distance [m]) | shape (74,771) | float64 (74771,), min 13.35 m, max 9127.73 m, no NaN | **Reproduced** |
| 3 | `datetimes` (UTC, `%Y-%m-%d %H:%M:%S%z`) | shape (74,771) | \|S26\| (74771,); first `2023-06-16 02:00:08+00:00`, last `2023-06-25 14:18:24+00:00` | **Reproduced** |
| 4 | `ship_info/{type,length,beam}` | each (74,771) | type \|S50\|, length float32, beam float32, all (74771,); 33 vessel types; length 12–601 m, beam 4–59 m (2,198 NaN each) | **Reproduced** |
| 5 | Ten-day recording period | 16–25 June 2023 (continuous) | 10 distinct dates, 2023-06-16 → 2023-06-25 | **Reproduced (span)**, but **not continuous** (see inconsistencies) |
| 6 | Non-overlapping 10 s windows, 74,771 total | Nwindows = 74,771 non-overlapping 10 s windows | 74,771 windows; non-overlapping (min gap 7 s); 74,307/74,770 intervals are exactly 10 s, but 463 deviate (mostly 20 s = one dropped window each hour; plus 9 s/11 s/19 s/21 s) | **Reproduced with gaps** |
| 7 | Noisy channels 59, 60, 61 "forced to zero" | channels 59–61 set to zero; exclude them | channels 59–61 are 98.8 % zeros (73,909/74,771 windows fully zero) but **not strictly zero**: 862 windows hold non-zero values (max 2.56×10⁻⁴, comparable to clean channels). No channel is fully all-zero. | **Not reproduced** (inconsistency) |
| 8 | 250 channels spanning 14,702–17,255 m | Nchannels = 250 between 14,702 m and 17,255 m | Nchannels = 250 ✓, but **no channel-position data is released**, so the 14,702–17,255 m range cannot be verified from the file | **Not checkable** (positions withheld) |
| 9 | 100 logarithmic bands (Eq. 1), `fbands.csv` | Nbands = 100; fmin=4, fmax=100, N0=104; drop 49–51 Hz and 98–100 Hz bands | `fbands.csv` has 100 rows, edges 4.0 → 96.9523 Hz; every band matches the theoretical geometric edges of Eq. (1); no band overlaps 49–51 Hz or 98–100 Hz (3 bands removed at the 49–51 Hz gap, the 98–100 Hz band excluded). `X.shape[2]=100` ✓ | **Reproduced** |
| 10 | Class balance at 1,000 m threshold | 22,347 near vs 52,424 far | 24,250 near (y<1000) vs 50,521 far (y>=1000) | **Not reproduced** (inconsistency) |
| 11 | Environmental ranges (§4.3) | wave height 0.10–1.31 m; wave period 1.95–5.78 s; wind 0.26–9.46 m/s; water temp 16–21.21 °C; precipitation 0–0.54 mm/h; current 0–1.07 m/s | min-of-min / max-of-max over the 10 days match **exactly** for all six variables | **Reproduced** |
| 12 | XGBoost baseline, day-wise 10-fold CV (Table 3) | NC=250: acc 89.58%, F1 89.43%, F1-c0 83.10%, F1-c1 92.47%, MAE 829.90 m, MAE<1000 171.01 m | My protocol (class 0 = near/y<1000, first-NC contiguous channels averaged, XGB lr=0.05, depth=10, 500 rounds): NC=250 → acc 89.33%, F1-w 89.19%, F1-c0 83.12%, F1-c1 92.00%, MAE 799.72 m, MAE<1000 421.42 m | **Not exactly reproduced** (classification in the ballpark; below-1000 m MAE ≈ 2.5× higher; protocol underspecified) |

### XGBoost detail (my day-wise 10-fold CV)

| NC | Accuracy | F1-weighted | F1 class 0 (near) | F1 class 1 (far) | MAE global | MAE <1000 m |
|----|----------|-------------|-------------------|------------------|------------|-------------|
| 10 | 87.57% | 87.29% | 80.93% | 90.20% | 880.31 m | 497.98 m |
| 50 | 87.32% | 86.98% | 81.23% | 89.55% | 853.38 m | 457.33 m |
| 250 | 89.33% | 89.19% | 83.12% | 92.00% | 799.72 m | 421.42 m |

Paper Table 3 (NC=250): acc 89.58%, F1 89.43%, F1-c0 83.10%, F1-c1 92.47%, MAE 829.90 m, MAE<1000 171.01 m.

My NC=250 classification metrics are close to the paper (F1-c0 83.12 vs 83.10), but the results do **not** reproduce Table 3 exactly: the below-1,000 m MAE is much higher than reported (421 vs 171 m for NC=250), and accuracy does not improve monotonically with NC in my run. Exact reproduction is not possible because the paper does not specify the channel block averaged, the random seed, early stopping, or the exact train/test split, and the in-data class balance itself differs from the paper (finding 10).

## Inconsistencies found

1. **Class balance at 1,000 m (major).** The paper states 22,347 vessel-nearby vs 52,424 no-vessel-nearby windows at the 1,000 m threshold. The released `y` gives 24,250 near vs 50,521 far (a difference of 1,903 windows in each class). Both sums equal 74,771, so the discrepancy is in the split, not the total. This also means the paper's Table 3 class-wise scores cannot be exactly reproduced from the released labels.

2. **Noisy channels 59–61 not strictly zero.** Both the paper (§3) and the README state channels 59, 60, 61 were "forced to zero"/"set to zero in the released feature matrices." The data shows they are zero in 98.8 % of samples (73,909 of 74,771 windows are entirely zero) but 862 windows still contain non-zero values (up to 2.56×10⁻⁴). No channel in `X` is fully all-zero. The zeroing is therefore partial, not complete as claimed.

3. **"Ten-day continuous recording" is not continuous.** The campaign spans 10 calendar days (16–25 June 2023), but the recording is not 24/7: 2023-06-22 has only 2,464 windows (≈ 6.8 h) versus ≈ 8,616 for a full day, and the total is 74,771 windows (≈ 8.65 days of 10 s data), well short of 86,400 (10 full days). There are also periodic intra-day gaps (one dropped 10 s window every hour, at minute 6) plus a few off-by-one-second spacings, so the windows are non-overlapping and nominally 10 s but not strictly all exactly 10 s apart.

4. **XGBoost Table 3 not exactly reproducible.** Classification metrics are in the reported ballpark for NC=250, but the below-1,000 m MAE is ≈ 2.5× higher than the paper (421 vs 171 m), and the trend with NC does not match. The paper underspecifies the training protocol (which contiguous channel block, random seed, early stopping, exact day masks), and the released class balance differs from the paper's, so exact reproduction is not possible.

5. **Channel positions not released.** The claimed 14,702–17,255 m location of the 250 channels cannot be verified from the HDF5 file (no channel positions/geography are included, consistent with the paper's confidentiality statement).

## Reading time

Reading the full `X` tensor (74,771 × 250 × 100 float64 ≈ 15 GB) from clio-core took **≈ 9.7 s**. All metadata arrays and companion files (`fbands.csv`, `meteorological_daily_summary.csv`, `README.md`) were read in **well under a second each**. The complete end-to-end verification (including XGBoost) took ≈ 805 s.

## Reproducibility note

`verify.py` is the script that computes every number above from clio-core; it writes `verify_results.json`. It must be run from the run directory with the clio-core environment loaded (`source ./clio_env.sh`) using the venv Python. The XGBoost section uses a documented, stated protocol (first-`NC` contiguous channels averaged, class 0 = near / y < 1000 m) because the paper does not fully specify it.
