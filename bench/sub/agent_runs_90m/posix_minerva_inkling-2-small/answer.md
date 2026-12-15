# Verification of the Marlinks-NS DAS dataset paper against the released data

**Paper verified:** E. E. Ramirez-Torres et al., "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection", arXiv:2607.28306v2 [physics.geo-ph] (2026-07-31), `paper.txt`.
**Data verified:** the four Zenodo files (record 15611778) as present in `data/`: `dataset_sensor_range_1440_1690_0.h5` (14,116,019,082 bytes ≈ 14.1 GB), `README.md`, `misc.zip` (`fbands.csv`, `meteorological_daily_summary.csv`, …), `src.zip`. No external data were downloaded; all checks ran locally with `/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python` (numpy/scipy/pandas/h5py/scikit-learn 1.10.0/xgboost 3.4.1), 104-core node, 1 TB RAM.
**Code:** `verify.py` computes every number below (data checks, fbands/meteo/geometry checks, and the full XGBoost day-wise 10-fold CV) and writes `verify_results.json` and `ml_results.json`. Runtimes: ~13 s to open the file; ~94 s to read all of X (14.1 GB); ~150 s for the whole data stage; ~26 min for the ML stage (6 feature configurations × 10 folds × (classifier + regressor)).

## Bottom line

The release is a real, mostly self-consistent artifact: shapes, dtypes, timestamps, frequency-band construction, class balance, environmental metadata and the headline XGBoost results reproduce well. Two notable exceptions: (1) channels 59–61, documented as "forced to zero", are in fact only ~98.85 % zero; (2) the below-1,000 m MAE of Table 3 does not reproduce (~2.4–4.4× worse than reported). The paper also contains internal inconsistencies (abstract "2,554 m" vs body "2,553 m"; class-count figures in §2.5 that do not match the released labels) and overstates the recording as "continuous": ~13.5 % of the nominal 10-day grid is missing, including one ~20 h outage and roughly one missing window per hour.

## Findings table

| # | Paper claim (section) | What the data show | Verdict |
|---|---|---|---|
| 1 | 74,771 instances; X (74,771, 250, 100); y, datetimes, ship_info each 74,771 (§3, Table 2; Abstract) | X float64 (74,771, 250, 100); y float64 (74,771,); datetimes S26 (74,771,); ship_info/{type S50, length float32, beam float32} each (74,771,); file 14,116,019,082 B ≈ 14.1 GB; Table 2 dtypes all match | Reproduced |
| 2 | Ten days of continuous recording, 16–25 June 2023 (Abstract, §2.1) | 10 unique days, 2023-06-16 … 2023-06-25; first 2023-06-16 02:00:08Z, last 2023-06-25 14:18:24Z (span 9.51 d). Per-day windows: 06-16 7,898; 06-17…06-20 8,616; 06-21 7,577; 06-22 2,464; 06-23/24 8,616; 06-25 5,136. Only 74,771 of 86,400 nominal 10-s slots exist (86.5 %). One ~20.0 h outage (2023-06-21 21:06:18 → 2023-06-22 17:07:40) and ~24 missing windows/day (hourly dropout; visible as 20 s spacings at minute :06/:09, 201 occurrences) | Partially reproduced — 10 calendar days yes, "continuous" no |
| 3 | "Non-overlapped 10-second signal windows" (§2.6, Table 2) | 74,307 of 74,770 consecutive spacings are exactly 10 s; but 126 are 9 s, 126 are 11 s, 3 are 19 s, 201 are 20 s, 3 are 21 s, one 7 s, one 24 s, one 53 s. Spacings of 7–9 s mean those windows overlap if each is 10 s long; 463 spacings deviate from 10 s | Mostly, but not strictly non-overlapping |
| 4 | Segment 250 channels at 14,702–17,255 m, spacing 10.21 m, 2,553 m contiguous; channel 1565 ≈ 16 km mid-fairway (§2.1, §2.5) | File name `sensor_range_1440_1690`; 1440×10.21 = 14,702.4 m; 1690×10.21 = 17,254.9 m; span 2,552.5 m; 1690−1440 = 250 channels; channel 1565 → 15,979 m; 17,255 − 14,702 = 2,553 m | Reproduced (internally consistent) |
| 5 | 100 log-spaced bands from N0 = 104 edges, fmin = 4 Hz, fmax = 100 Hz, Eq. (1); bands overlapping 49–51 Hz discarded, plus the highest band overlapping 98–100 Hz; exact limits in fbands.csv (§2.6) | fbands.csv (100 rows) matches Eq. (1) exactly after dropping the 3 bands overlapping [49,51] and the single top band overlapping [98,100] Hz (104 − 4 = 100; max abs diff 7.1e-14). Retained band edges span 4.0 → 96.9523 Hz | Reproduced exactly |
| 6 | Channels 59, 60, 61 "consistently exhibited high noise … forced to zero"; users told to exclude them (§3, README) | Channels 59/60/61 are **not** all-zero: 862 nonzero windows each (1.153 % of 74,771) × 100 bands = 86,200 nonzero entries each; the three channels are **bit-identical** to each other. First nonzero window 2023-06-16 02:06:38, last 2023-06-25 14:09:44; mostly 2023-06-16/18 (376/318 windows). Zero fraction 0.9885 per channel; all other channels show zero-fraction 0.0 (no zeros at all in sampled channels 55–58, 62–64) | Not reproduced |
| 7 | `X` holds non-negative energy; no missing data | X.min() = 0.0, X.max() = 2.71e-4 (m/m)²; zero NaN/Inf; float64 | Reproduced |
| 8 | Class balance at 1,000 m: "22,347 vs 52,424" (§2.5) | Actual: **24,250** (y ≤ 1,000 m, 32.43 %) vs **50,521** (67.57 %). The paper's 22,347 equals count(y ≤ 909.9) exactly — i.e. a ~910 m threshold, not 1,000 m. Also internally inconsistent with the paper's own Table 3 (see below) | Not reproduced |
| 9 | y = distance to closest vessel in m (§2, §3) | float64; min 13.35 m, max 9,127.7 m, mean 2,135.6 m, median 1,722.4 m; no NaN/negatives. ≤500 m: 17.7 %; ≤1,000 m: 32.4 %; ≤2,000 m: 56.1 %; ≤3,000 m: 73.2 % | Reproduced |
| 10 | datetimes UTC, format `%Y-%m-%d %H:%M:%S%z`, S26 (§3, Table 2) | All 74,771 parse with that exact format; dtype S26; monotonic non-decreasing; all unique. Not on a 10 s grid (seconds ≡ 0/4/7/8 mod 10; phase steps of +19/+21 s with 9/11 s alternating spacings on three occasions) | Reproduced (with clock irregularities noted) |
| 11 | ship_info = type (S50), length (float32), beam (float32), 74,771 rows | Present as documented — but length and beam hold **2,198 NaN each (2.94 %)** (undocumented); 33 unique type strings with casing duplicates ('Fishing vessel' 1,788 vs 'Fishing Vessel' 902); 'Unknown' 2,536 (3.4 %); length 12–601 m (mean 160.9), beam 4–59 m (mean 25.4) | Partly reproduced |
| 12 | Environmental ranges §4.3 (wave height 0.10–1.31 m; period 1.95–5.78 s; wind 0.26–9.46 m/s; water temp 16–21.21 °C; precipitation 0–0.54 mm/h; current 0–1.07 m/s; extremes on 19 Jun and 25 Jun) | `misc/meteorological_daily_summary.csv` matches every one of these numbers exactly, including which days hold the extrema; measurable precipitation on 5 of 10 days | Reproduced |
| 13 | §4.3 Kruskal–Wallis + Holm and PERMANOVA p-values | Only daily min/max are released, not the underlying time series — the statistics cannot be recomputed from the deposit | Not checkable |
| 14 | §4.2 AIS traffic: 4,290 observations, 565 MMSIs, 1,033 passages, 507/526 directional split, fold-boundary analysis | MMSIs and per-passage track data are deliberately not released; nothing to check against | Not checkable |
| 15 | Abstract "28 km buried fiber-optic cable", burial 1.4–7.2 m, Zeebrugge location | Cannot be derived from the released files | Not checkable |
| 16 | Abstract: "…recording along a 2,554 m segment" vs §2.5 "contiguous cable range of 2,553 m" | 250 × 10.21 m = 2,552.5 m; 17,255 − 14,702 = 2,553 m; README says 2,553 m. The abstract's 2,554 m is inconsistent with every other statement | Inconsistent inside the paper |
| 17 | Table 3 XGBoost baseline (see table below) | See ML section: classification reproduced within ~0.5 pp; global MAE reproduced slightly better than reported; below-1,000 m MAE not reproduced | Mostly reproduced; see ML section |
| 18 | README bandwidth note "4 Hz – 98 Hz, excluding 49–51 Hz" vs paper Eq. (1) | Retained bands actually span 4.0 → 96.95 Hz (last kept band 93.998–96.952 Hz); wording is loose but harmless | Minor inconsistency |

## XGBoost baseline vs Table 3 (day-wise 10-fold CV)

Protocol used: features = mean energy per band over the NC contiguous channels **centered** on the segment midpoint (120–129 for NC=10; 100–149 for NC=50; all 250 for NC=250; sensitivity runs used channels 0–9 / 0–49, and 247 channels with 59–61 removed). Class 0 = vessel ≤ 1,000 m away, class 1 = farther (the paper: "class 0 … vessels closer … class 1 … further"). XGBoost: `binary:logistic` / `reg:squarederror`, 500 trees, max_depth 10, learning rate 0.05, `hist`, seed 0; one held-out day per fold. "Global F1" in the paper decodes exactly as the support-weighted mean of the two class F1s (verified below). Values in the table are means over the 10 folds (as the paper states).

| NC | Acc (ours / paper) | weighted F1 (ours / paper) | F1 near (ours / paper) | F1 far (ours / paper) | MAE m (ours / paper) | MAE<1000 m (ours / paper) |
|----|--------------------|-----------------------------|------------------------|------------------------|-----------------------|----------------------------|
| 10  | 0.8723 / 0.8738 | 0.8688 / 0.8701 | 0.7855 / 0.7854 | 0.9077 / 0.9106 | 930.6 / 979.84 | 675.6 / 196.89 |
| 50  | 0.8886 / 0.8923 | 0.8866 / 0.8899 | 0.8186 / 0.8211 | 0.9182 / 0.9229 | 844.8 / 882.79 | 523.7 / 191.33 |
| 250 | 0.8933 / 0.8958 | 0.8919 / 0.8943 | 0.8312 / 0.8310 | 0.9200 / 0.9247 | 799.7 / 829.90 | 421.4 / 171.01 |
| 247 (excl. 59–61) | 0.8933 / – | 0.8919 / – | 0.8313 / – | 0.9199 / – | 800.0 / – | 422.7 / – |
| 50 (first 50 ch)  | 0.8732 / – | 0.8698 / – | 0.8123 / – | 0.8955 / – | 853.4 / – | 457.3 / – |
| 10 (first 10 ch)  | 0.8757 / – | 0.8729 / – | 0.8093 / – | 0.9020 / – | 880.3 / – | 498.0 / – |

Key points:

- **Classification reproduced.** Accuracy, weighted F1 and class-wise F1 are all within ≈ 0.5 percentage points of the paper, and the center-block channel choice matches best (class-0 F1 0.785/0.819/0.831 vs paper 0.785/0.821/0.831). Excluding 59–61 changes nothing (they are 99 % zeros). The trend (better with more channels) reproduces.
- **"Global F1" = support-weighted mean of class F1s, and the released class counts are what the paper used.** Recomputing the paper's global F1 from its class F1s with the released counts (24,250 / 50,521) gives 87.00 / 88.99 / 89.43 for NC = 10/50/250 — identical to the paper's 87.01 / 88.99 / 89.43. Using the counts printed in §2.5 (22,347 / 52,424) gives 87.32 / 89.25 / 89.67, contradicting the paper's own Table 3. So Table 3 is consistent with the released labels; §2.5's 22,347 / 52,424 is the outdated figure.
- **Regression global MAE reproduced**, ours slightly better (800/845/931 m vs 830/883/980 m for NC = 250/50/10).
- **Below-1,000 m MAE not reproduced**: ours 421/524/676 m vs the paper's 171/191/197 m — 2.2–4.4× worse, in every configuration tried (including channel-subset variants). Either the below-1,000 m computation differs (subset definition, aggregation, or sample weighting) or the reported value does not follow from the released data and the stated protocol. Notably, the paper's below-1,000 m MAE barely moves with NC (197 → 191 → 171), whereas ours scales strongly with NC, like global MAE.
- Protocol caveats: the paper does not state which contiguous channels are used for NC = 10/50, the RNG seed, or exact XGBoost internals; results are therefore close-but-not-bitwise, and the absolute values depend slightly on the channel choice (first-channel variants are a bit worse).

## Inconsistencies and anomalies found

1. **"Forced to zero" noisy channels are not zero.** Channels 59/60/61 contain exactly 862 nonzero windows each (all 100 bands), with bit-identical values across the three channels (max magnitude 2.56e-4). 376 on 2023-06-16 and 318 on 2023-06-18; first 2023-06-16 02:06:38, last 2023-06-25 14:09:44. §3 / README promise zeroed channels; the released `X` does not deliver that.
2. **Segment length:** abstract "2,554 m" vs body/README/arithmetic "2,553 m" (2,552.5 m from 250 × 10.21 m).
3. **Class counts in §2.5 (22,347 vs 52,424) do not match the released labels** (24,250 vs 50,521; paper's figures correspond to ≈ 910 m), and contradict the paper's own Table 3 global F1 (see above).
4. **Missing data / coverage:** 74,771 of 86,400 nominal 10-s slots present (86.5 %); ~24 windows/day missing on full days (≈ 1 per hour, mostly at :06/:09 minutes past the hour); one ~20 h outage (2023-06-21 21:06 → 2023-06-22 17:07); first window 02:00:08 on day 1, last 14:18:24 on day 10. "Continuous 10-day recording" is approximate.
5. **Not strictly non-overlapping windows:** 463 spacings ≠ 10 s, including 127 spacings < 10 s (1 × 7 s, 126 × 9 s), so a few windows overlap; plus clock-phase steps (+19/+21 s corrections) visible as interleaved 9/11 s spacing.
6. **Below-1,000 m MAE from Table 3 does not reproduce** (see ML table) — the only quantitative result that fails outright.
7. **Ship-info quality gaps (undocumented):** 2,198 / 74,771 rows (2.94 %) have NaN length and beam; 33 `type` strings with casing duplicates ('Fishing vessel' vs 'Fishing Vessel'); 'Unknown' in 2,536 rows (3.4 %).
8. **README vs data bandwidth wording** ("4–98 Hz") vs actual last retained band edge 96.95 Hz (see #5).
9. **Timestamp grid irregularity:** seconds are not ≡ 8 mod 10 throughout — sections with ≡ 4 and ≡ 7 exist (phase corrections), so "every 10 s on the second" does not hold exactly; unique timestamps, monotonic, S26 format as documented (`+00:00` offset, not `Z`).

## Not checkable from the released data

- AIS-derived claims (745 vessels, 64,417 reports, 88 % reporting 1–3 min, >1.2 M interpolated positions, the interpolation and synchronization procedure, y's provenance) — AIS records are not released.
- §4.2 traffic statistics (4,290 observations / 565 MMSIs / 1,033 passages / 507-vs-526 directions / fold-boundary analysis) — MMSIs withheld by design.
- §4.3 significance tests (Kruskal–Wallis + Holm; PERMANOVA) — only daily min/max are released, not the underlying series.
- The raw strain reconstruction chain (impulse suppression, phase unwrapping, integration), fs = 3,125 Hz, NFFT = 31,250 — raw recordings not released.
- Physical-site claims (28 km cable, 1.4–7.2 m burial, Zeebrugge, fairway crossing).
- Table 1 comparisons with other DAS datasets; the companion GitHub repository contents (out of scope by instruction).

## Time to read the data

- Open H5 + metadata: ~13 s; full read of X for statistics: ~94 s (sequential, ≈ 150 MB/s); whole data stage ≈ 150 s.
- fbands vs Eq. (1): < 1 s. Meteo checks: < 1 s.
- XGBoost day-wise 10-fold CV, all six configurations: ~26 min (120 model fits in total — 6 configs × 10 folds × 2 tasks; single fold ≈ 7–13 s; 96 XGBoost threads).
- Complete `verify.py` (data stage + all six ML configurations): ≈ 28–30 min wall clock; peak RAM ≈ 16 GB.

## Files

- `verify.py` — the single script computing everything above (`--skip-ml` for the data-only stage; `--configs` to subset ML configurations).
- `verify_results.json` — data-stage results; `ml_results.json`, `ml_run.log` — ML results, incl. per-fold metrics.
- `verification_overview.png` — 2×2 summary figure (windows/day, y-distribution, per-channel zero fraction, fbands vs Eq. (1)).
- `verify_run.log`, `ml_run.log` — console logs.
- `verify_ml.py` — stand-alone driver used for the ML stage (logic identical to `verify.py`'s ML stage).
- Intermediates (`features.npz`, `y_labels.npy`) retained for inspection; delete at will.

## Overall assessment

The release is genuine and internally coherent in its core payload: the HDF5 shapes/dtypes, the Eq. (1) band construction, the environmental summaries, the ten calendar days, the 1,000 m class balance used in Table 3, and the headline classification results all reproduce (classification within ~0.5 pp; weighted "global F1" exactly reproduced and decoded). The reporting around it is not fully accurate: the "forced to zero" channels 59–61 are not zero (99 % sparse but nonzero, bit-identical across the three channels), "ten days of continuous recording" hides ~20 h of outage and an hourly missing window plus partial first/last days, §2.5's class counts contradict both the labels and the paper's own Table 3, the below-1,000 m MAE is not reproduced, and two different segment lengths appear (2,553 vs 2,554 m). None of this invalidates the dataset for research use, but consumers should (a) explicitly exclude or handle channels 59–61 (which are nonzero in the release), (b) not assume a contiguous 10-day grid, and (c) treat the paper's §2.5 class counts and below-1,000 m MAE as unsubstantiated by the released data.
