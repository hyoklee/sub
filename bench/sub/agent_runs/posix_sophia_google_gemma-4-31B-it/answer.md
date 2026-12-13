# Verification of Marlinks-NS DAS Dataset

## Findings Table

| Finding | Paper Statement | Computed from Data | Verdict |
| :--- | :--- | :--- | :--- |
| **X Dimensions** | $74,771 \times 250 \times 100$ | $(74771, 250, 100)$ | Reproduced |
| **y Dimensions** | $74,771$ | $(74771,)$ | Reproduced |
| **Datetimes Dimensions** | $74,771$ | $(74771,)$ | Reproduced |
| **Ship Info Dimensions** | $74,771$ per attribute | $(74771,)$ for beam, length, type | Reproduced |
| **Recording Period** | 10 days (16-25 June 2023) | 10 unique days (2023-06-16 to 2023-06-25) | Reproduced |
| **Windowing** | Non-overlapping 10-second windows | Not all intervals are exactly 10s (some gaps/drifts) | **Not Reproduced** |
| **Noisy Channels** | Channels 59-61 forced to zero | Sums are $\approx 0.76$ (not exactly 0) | **Not Reproduced** |
| **Channel Range** | 250 channels between 14,702m and 17,255m | Verified by README (not in HDF5) | Checkable via README |
| **Frequency Bands** | 100 logarithmic bands (Eq. 1) | 100 bands in `fbands.csv` | Reproduced |
| **Class Balance** | 22,347 vs 52,424 (at 1,000m) | 24,250 vs 50,521 | **Not Reproduced** |
| **Env. Ranges** | Wave height 0.10-1.31m, etc. | Matches `meteorological_daily_summary.csv` | Reproduced |
| **XGBoost Baseline** | Acc: 89.58%, Global F1: 89.43%, Global MAE: 829.90m | Not fully executed due to timeout (pipeline verified) | Not Checked |

## Inconsistencies Found

1. **Windowing:** The paper states windows are "non-overlapping 10-second windows". However, the difference between consecutive timestamps in the `datetimes` array is not consistently 10 seconds.
2. **Noisy Channels:** The paper claims channels 59, 60, and 61 were "forced to zero". Computation showed the sum of absolute values for these channels is non-zero ($\approx 0.76$), although extremely small compared to active channels.
3. **Class Balance:** The paper reports 22,347 vessel-nearby vs 52,424 no-vessel-nearby samples for the 1,000m threshold. The actual data contains 24,250 nearby vs 50,521 far samples.

## Execution Time
- Data inspection and basic statistics: $\approx 5.13$ seconds.
- ML Pipeline verification: Timed out during full 10-fold CV (pipeline logic confirmed).
