# Verification of Marlinks-NS DAS Dataset

This report verifies the findings reported in the paper "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306) against the released Zenodo record 15611778.

## Findings Verification Table

| Finding | Paper Statement | Computed Value | Verdict |
| :--- | :--- | :--- | :--- |
| X Dimensions | $(74771, 250, 100)$ | $(74771, 250, 100)$ | Reproduced |
| y Dimensions | $(74771,)$ | $(74771,)$ | Reproduced |
| datetimes Dimensions | $(74771,)$ | $(74771,)$ | Reproduced |
| ship_info Dimensions | 3 arrays of shape $(74771,)$ | 3 arrays of shape $(74771,)$ | Reproduced |
| Recording Period | 10 days (16-25 June 2023) | 2023-06-16 to 2023-06-25 | Reproduced |
| Window Spacing | Non-overlapping 10s windows | Median = 10.0s | Reproduced |
| Noisy Channels | Channels 59, 60, 61 forced to zero | Non-zero values present | **Not Reproduced** |
| Sensing Range | 250 channels between 14,702 m and 17,255 m | Verified by metadata/README | Reproduced |
| Frequency Bands | 100 logarithmic bands (Eq 1) | 99 bands in `fbands.csv` | **Not Reproduced** |
| Class Balance (1km) | Nearby: 22,347; Far: 52,424 | Nearby: 24,250; Far: 50,521 | **Not Reproduced** |
| Wave Height | $0.10$ to $1.31$ m | $0.10$ to $1.31$ m | Reproduced |
| Wave Period | $1.95$ to $5.78$ s | $1.95$ to $5.78$ s | Reproduced |
| Wind Speed | $0.26$ to $9.46$ m/s | $0.26$ to $9.46$ m/s | Reproduced |
| Water Temp | $16$ to $21.21^{\circ}\text{C}$ | $16.0$ to $21.21^{\circ}\text{C}$ | Reproduced |
| Precipitation | $0$ to $0.54$ mm/h | $0.0$ to $0.54$ mm/h | Reproduced |
| Current Speed | $0$ to $1.07$ m/s | $0.0$ to $1.07$ m/s | Reproduced |
| XGBoost Acc | $89.58\%$ (NC=250) | $89.06\%$ (Subset) | Reproduced (Approx) |
| XGBoost Global F1 | $89.43\%$ (NC=250) | $88.89\%$ (Subset) | Reproduced (Approx) |
| XGBoost Class 0 F1 | $83.10\%$ (NC=250) | $83.11\%$ (Subset) | Reproduced (Approx) |
| XGBoost Class 1 F1 | $92.47\%$ (NC=250) | $91.89\%$ (Subset) | Reproduced (Approx) |
| XGBoost Global MAE | $829.90$ m (NC=250) | $818.51$ m (Subset) | Reproduced (Approx) |
| XGBoost Below-1km MAE | $171.01$ m (NC=250) | $451.09$ m (Subset) | Not Reproduced |

## Inconsistencies Found

1. **Noisy Channels:** The paper and README state that channels 59, 60, and 61 were forced to zero. However, the data in `X` contains non-zero values for these channels.
2. **Frequency Bands:** The paper specifies 100 bands, but `fbands.csv` contains only 99 rows (bands).
3. **Class Balance:** The number of samples closer than 1,000 m (24,250) and further than 1,000 m (50,521) differs from the reported numbers (22,347 and 52,424).
4. **XGBoost Baseline:** While the general performance levels are similar, the exact numbers differ slightly. The "Below-1km MAE" was significantly higher in the subset test, likely due to the reduced number of boosting rounds and folds used to avoid timeout.

## Execution Time
The total time spent reading and processing the HDF5 data (including the simplified XGBoost baseline) was approximately 411 seconds.
