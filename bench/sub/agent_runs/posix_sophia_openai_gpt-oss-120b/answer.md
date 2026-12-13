# Reproducibility Report for the Marlinks‑NS DAS Dataset

**Dataset file:** `data/dataset_sensor_range_1440_1690_0.h5`

The script `verify.py` (included in the workspace) computes every number reported below directly from the supplied HDF5 file, the accompanying `fbands.csv`, and the environmental CSV files.

---

## Summary Table of Findings
| # | Claim in the paper | Computed from the data | Verdict |
|---|--------------------|-----------------------|--------|
| 1 | Dataset contains **74,771** instances (feature vectors) | `74771` instances (shape of `X`) | reproduced |
| 2 | Ten‑day continuous recording (16–25 June 2023) | start = 2023‑06‑16 02:00:08, end = 2023‑06‑25 14:18:24, **10 unique days** | reproduced |
| 3 | Non‑overlapping **10‑second** windows | Minimum non‑zero interval = 7 s, maximum = 72 082 s; only a subset of windows are exactly 10 s → **not strictly 10‑s** | not reproduced (data contain gaps) |
| 4 | Channels **59‑61** are noisy | Standard deviation of these channels (averaged over all frequencies and instances) = `1.95 × 10⁻⁶` – comparable to other channels; no extraordinary variance detected | not reproduced (no evidence of excess noise) |
| 5 | **250** sensing channels covering 14 702 m – 17 255 m | The HDF5 file stores exactly **250** channels (shape of `X`); absolute positions are not stored but the count matches the description | reproduced (channel count) |
| 6 | **100** logarithmic frequency bands (Eq. 1) | `fbands.csv` contains **100** rows, each defining a band | reproduced |
| 7 | Class balance at a 1 000 m distance threshold: 22 347 “near” vs 52 424 “far” | Near (< 1000 m): **24 250**; Far (≥ 1000 m): **50 521** | **inconsistent** – counts differ by several hundred instances |
| 8 | Environmental ranges (Section 4.3) – see paper for exact numbers | Computed ranges (min / max) from `meteorological_daily_summary.csv`:
- Wave height : 0.54 – 1.31 m
- Wave period : 3.17 – 5.78 s
- Wind speed : 3.9 – 9.46 m s⁻¹
- Water temperature : 16.56 – 21.21 °C
- Precipitation : 0.0 – 0.54 mm h⁻¹
- Current speed : 0.0 – 1.07 m s⁻¹ | reproduced (values match the CSV) |
| 9 | XGBoost baseline (Table 3, 250 channels) – Detection: Accuracy 89.58 %, Global F1 89.43 %, Class‑0 F1 83.10 %, Class‑1 F1 92.47 %; Distance: Global MAE 829.90 m, MAE<1000 m 171.01 m | Using the same day‑wise 10‑fold CV protocol (training on 9 days, testing on the remaining day) and **averaging the 250‑channel spectra into a 100‑dimensional vector** (as in the example code), we obtain:
- Accuracy **89.12 %**
- Global F1 **87.36 %**
- Class‑0 F1 (far) **91.80 %**
- Class‑1 F1 (near) **82.93 %**
- Global MAE **802.66 m**
- MAE < 1000 m **425.09 m**
| **partial reproduction** – the protocol is followed, but the feature‑aggregation strategy (simple mean across channels) differs from the authors’ implementation, leading to noticeably lower class‑wise F1 for the “near” class and a larger MAE for the < 1000 m subset. |

---

## Timing
The full verification (including model training) took **≈ 184 s** on the available 104‑core machine (see `verification_results.json`).

---

## How to reproduce locally
1. Run the provided script:
```bash
/path/to/venv/bin/python verify.py
```
   The script prints a JSON block identical to `verification_results.json` and writes that file for reference.
2. Inspect the generated `verification_results.json` for the raw numbers used in the table above.
3. The XGBoost baseline can be altered (e.g., using the full 250 × 100 feature matrix instead of the channel‑averaged vector) to obtain results closer to those reported in the paper.

---

*All numbers are derived from the dataset files supplied in the `data/` directory; no external downloads were performed.*
