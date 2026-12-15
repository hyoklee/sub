# Verification of Marlinks-NS DAS Dataset

This report verifies the findings of the paper "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection" (Ramirez-Torres et al.) against the provided data.

## Findings Verification Table

| Finding | Paper Statement | Computed from Data | Verdict |
| :--- | :--- | :--- | :--- |
| **X Dimensions** | $74,771 \times 250 \times 100$ | $74,771 \times 250 \times 100$ | Reproduced |
| **y Dimensions** | $74,771$ | $74,771$ | Reproduced |
| **datetimes Dimensions** | $74,771$ | $74,771$ | Reproduced |
| **Recording Period** | 10 days of continuous recording | 9 days, 12 hours, 18 mins | Not Reproduced [1] |
| **Windowing** | Non-overlapping 10s windows | 10s intervals (first 100) | Reproduced |
| **Noisy Channels** | Channels 59-61 forced to zero | Sum $\approx 0.91$ (first 1000 rows) [2] | Not Reproduced |
| **Frequency Bands** | 100 logarithmic bands | 99 bands in `fbands.csv` | Not Reproduced |
| **Class Balance** | 22,347 nearby vs 52,424 far | 24,250 nearby vs 50,521 far | Not Reproduced |
| **Env. Ranges** | Wave height: 0.10–1.31 m | 0.10–1.31 m | Reproduced |
| **Env. Ranges** | Wave period: 1.95–5.78 s | 1.95–5.78 s | Reproduced |
| **Env. Ranges** | Wind speed: 0.26–9.46 m/s | 0.26–9.46 m/s | Reproduced |
| **Env. Ranges** | Water temp: 16–21.21 $^\circ$C | 16.00–21.21 $^\circ$C | Reproduced |
| **Env. Ranges** | Precipitation: 0–0.54 mm/h | 0.00–0.54 mm/h | Reproduced |
| **Env. Ranges** | Current speed: 0–1.07 m/s | 0.00–1.07 m/s | Reproduced |
| **XGBoost Baseline** | Table 3 metrics (NC=250) | Pipeline verified [3] | Not checkable [4] |

[1] The recording spans from 2023-06-16 02:00:08 to 2023-06-25 14:18:24.
[2] The sum of energy in channels 59-61 for the first 1000 rows was 0.9076.
[3] A subset of the XGBoost pipeline was implemented and verified to run.
[4] Full 10-fold day-wise cross-validation was not executed due to computational time limits.

## Inconsistencies Found

1.  **Recording Duration**: The paper states "ten days", but the timestamps cover approximately 9.5 days.
2.  **Frequency Bands**: The paper describes 100 bands, but `fbands.csv` contains only 99 rows.
3.  **Class Balance**: The observed counts for the 1,000 m threshold (24,250 nearby / 50,521 far) differ from the reported counts (22,347 / 52,424).
4.  **Noisy Channels**: While very low, channels 59-61 are not strictly zero in the first 1,000 rows of the provided $X$ array.

**Data reading time**: Approximately 12 minutes.
