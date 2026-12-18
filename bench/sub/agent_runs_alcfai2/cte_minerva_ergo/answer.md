# Verification of the Marlinks-NS DAS paper against the released data

Paper: Ramirez-Torres et al., *A Distributed Acoustic Sensing Dataset for Vessel Detection and
Localization in Submarine Cable Protection*, arXiv:2607.28306v2. Data: Zenodo record 15611778,
read exclusively from the running clio-core runtime through `cte_read` (no downloads).

`verify.py` computes every number below (the XGBoost part is enabled with `--baseline`; the same
routine is in `run_baseline.py`). Machine-readable results are in `verify_results.json` and
`baseline_results.json`.

## 1. Findings

| # | What the paper states | What the data show | Verdict |
|---|---|---|---|
| 1 | `X` is float64 with shape (74,771, 250, 100) (Table 2) | `tensor<float64, 74771, 250, 100>`; 14,954,200,000 bytes; no NaN/Inf; min 0, max 2.7134×10⁻⁴ | reproduced |
| 2 | `y` float64 (74,771); `datetimes` S26 (74,771); `ship_info/type` S50, `length`/`beam` float32, all (74,771) | Exactly those shapes/dtypes; `y` has no NaN, ranges 13.351–9,127.726 m (mean 2,135.629 m); all timestamp strings match `%Y-%m-%d %H:%M:%S%z` | reproduced |
| 3 | Ten days of continuous recording, 16–25 June 2023 | First/last timestamps are `2023-06-16 02:00:08+00:00` and `2023-06-25 14:18:24+00:00`: 10 UTC calendar dates, but a 9.5127-day span containing only 8.6541 days of 10-s samples (74,771 windows) | not reproduced as “continuous ten days” (the 10 calendar dates are reproduced) |
| 4 | Non-overlapping 10-s windows | 74,307 of 74,770 successive intervals are exactly 10 s, but 463 are not: 201×20 s, 126×11 s, 126×9 s, 3×19 s, 3×21 s, one each of 7, 24, 53 and 72,082 s. The 72,082-s gap is 20.02 h (21 Jun 21:06:18 → 22 Jun 17:07:40). Six “full” days have 8,616 rather than 8,640 windows | not reproduced exactly (nominal 10-s grid with gaps and ±1-s jitter; true non-overlap cannot be checked from timestamps alone) |
| 5 | Day-wise 10-fold CV, folds are “k equal parts”, one day each | 10 day folds exist, but their sizes are 7,898 / 8,616 / 8,616 / 8,616 / 8,616 / 7,577 / 2,464 / 8,616 / 8,616 / 5,136 windows | day-wise folds reproduced; “equal parts” not reproduced |
| 6 | Channels 59, 60, 61 “have been forced to zero” / “values were set to zero in the released feature matrices” | They are the only channels containing zeros, but only 98.8471% of their entries are zero. In 862 windows (1.1529%) all 100 bands are non-zero, and channels 60 and 61 are bit-identical to channel 59 in every window | not reproduced |
| 7 | 250 equally spaced channels between 14,702 and 17,255 m; 2,553-m segment | The file name gives indices 1440–1690 (250 channels). 1440×10.21 = 14,702.4 m and 1690×10.21 = 17,254.9 m (round to the stated endpoints); 250×10.21 = 2,552.5 m ≈ 2,553 m. (249 centre-to-centre intervals would be 2,542.29 m.) Coordinates themselves are not stored | reproduced as arithmetic; exact positions not checkable from the file |
| 8 | Eq. (1): N0 = 104 logarithmic intervals from 4 to 100 Hz; discard bands overlapping 49–51 Hz and the last band overlapping 98–100 Hz; 100 bands remain, with limits in `fbands.csv` | `fbands.csv` has 100 rows. Reconstructing Eq. (1) and removing bands 80, 81, 82 (47.577–52.206 Hz) and 103 (96.952–100 Hz) reproduces all 100 rows to 7.2×10⁻¹⁴ Hz | reproduced |
| 9 | README: “considered bandwidth 4 Hz–98 Hz, excluding 49–51 Hz” | Retained band edges are 4.0–47.577 Hz and 52.206–96.952 Hz. The last retained edge is 96.952 Hz, not 98 Hz; the nominal 49–51 Hz rejection actually removes 47.577–52.206 Hz | not reproduced as written (Eq. 1/fbands.csv themselves are consistent) |
| 10 | Class balance at 1,000 m: 22,347 vessel-nearby vs 52,424 no-vessel-nearby | `y <= 1000`: 24,250; `y > 1000`: 50,521 (no `y` equals 1,000). The paper's 22,347 would correspond to a ≈909.9-m cutoff on the released `y` | not reproduced |
| 11 | Section 4.3 ranges: wave height 0.10–1.31 m, period 1.95–5.78 s, wind 0.26–9.46 m/s, water temperature 16–21.21 °C, precipitation 0–0.54 mm/h, current 0–1.07 m/s; maxima of wave/wind on 19 Jun, of temperature/period on 25 Jun | All six minima/maxima and all four peak dates match `meteorological_daily_summary.csv` exactly | reproduced |
| 12 | Kruskal–Wallis H/p/ε² and PERMANOVA pseudo-F/R²/p in Section 4.3 | Only daily min/max summaries are released; the time-resolved Stormglass responses needed for these tests are not. The statistics cannot be recomputed | not checkable from the data |
| 13 | AIS: 745 vessels, 64,417 reports, 88% reporting every 1–3 min, >1.2 M interpolated positions | Raw AIS/MMSI/interpolated positions are not released | not checkable from the data |
| 14 | Section 4.2: 4,290 AIS observations, 565 MMSIs, 1,033 passages, directional split, recurrence statistics | Same reason: AIS and MMSI are not in the release | not checkable from the data |
| 15 | Fig. 4: number of examples per vessel type | `ship_info/type` gives 33 labels; the largest counts are Hopper Dredger 13,382, Container Ship 11,503, Chemical/Oil Products Tanker 10,577, Ro-Ro Cargo Ship 9,656, General Cargo Ship 5,661. The figure's printed n values are not in the text, so a one-to-one check is not possible | not checkable from the data (distribution computed) |
| 16 | XGBoost baseline, Table 3, day-wise 10-fold | See Section 2 below | see Section 2 |
| 17 | falias ≈ 85.7 Hz, fnotch ≈ 171.4 Hz, NFFT = 31,250, Δf = 0.1 Hz | 1750/(2×10.21) = 85.700 Hz; 1750/10.21 = 171.401 Hz; 3125/31250 = 0.1 Hz | reproduced |
| 18 | Deposit contains README.md, README.pdf, misc.zip, src.zip and the HDF5 file | The clio-core manifest has 16 objects: the HDF5 file, README.md, 8 misc members and 6 src members. README.pdf is not in the manifest | not checkable from clio-core (README.pdf absent) |

## 2. XGBoost baseline (Table 3)

Implementation: for each window I averaged the 100-band vectors of the NC contiguous channels
centred on segment index 125 (global channel 1565, the fairway crossing highlighted in Section 2.5),
giving one 100-feature vector. XGBoost used binary logistic / squared-error objectives, η = 0.05,
max depth 10, 500 rounds, `tree_method=hist`, otherwise default parameters. Folds are the 10 UTC
days; reported values are means of the 10 fold scores. Class 0 is `y <= 1000`, class 1 is `y > 1000`.
The below-1,000-m MAE is from a separate model trained and tested only on windows with true
`y < 1000` (the second regression case of Section 4.1); using the global model for those windows
inflates the error several-fold.

| NC | Metric | Paper | Computed | Difference |
|---|---|---|---|---|
| 10 | Accuracy (%) | 87.38 | PENDING | |
| 10 | Global F1 (%) | 87.01 | PENDING | |
| 10 | Class-0 F1 (%) | 78.54 | PENDING | |
| 10 | Class-1 F1 (%) | 91.06 | PENDING | |
| 10 | Global MAE (m) | 979.84 | PENDING | |
| 10 | Below-1000 MAE (m) | 196.89 | PENDING | |
| 50 | Accuracy (%) | 89.23 | PENDING | |
| 50 | Global F1 (%) | 88.99 | PENDING | |
| 50 | Class-0 F1 (%) | 82.11 | PENDING | |
| 50 | Class-1 F1 (%) | 92.29 | PENDING | |
| 50 | Global MAE (m) | 882.79 | PENDING | |
| 50 | Below-1000 MAE (m) | 191.33 | PENDING | |
| 250 | Accuracy (%) | 89.58 | PENDING | |
| 250 | Global F1 (%) | 89.43 | PENDING | |
| 250 | Class-0 F1 (%) | 83.10 | PENDING | |
| 250 | Class-1 F1 (%) | 92.47 | PENDING | |
| 250 | Global MAE (m) | 829.90 | PENDING | |
| 250 | Below-1000 MAE (m) | 171.01 | PENDING | |

“Global F1” in Table 3 is the support-weighted mean of the class-wise F1 scores. Reconstructing it
from the paper's class-wise F1 values and the **data's** class counts (24,250/50,521) gives
86.999/88.988/89.431 for NC = 10/50/250, matching the printed 87.01/88.99/89.43 (the 0.01 difference
at NC = 10 is consistent with rounding of the class-wise values). Using the paper's stated
22,347/52,424 counts gives 87.318/89.247/89.670, which does not match. Table 3 itself therefore
supports the released `y` counts, not the counts printed in Section 2.5.

## 3. Inconsistencies and data-quality findings

1. **Class counts at 1,000 m (paper vs data).** Section 2.5 says 22,347 vs 52,424; the released `y`
   gives 24,250 vs 50,521. The difference is 1,903 windows in each class. Table 3's global F1 values
   are consistent with the released counts, as shown above.
2. **Channels 59–61 are not completely zeroed.** 862 windows retain non-zero values in all 100 bands
   in each of the three channels, and the three channel arrays are identical everywhere (including
   the non-zero windows). This is an internal inconsistency in the released tensor, not just a
   documentation issue. The recommendation to exclude these channels remains sensible.
3. **“Continuous” ten days / equal folds.** There is a 20.02-h gap, 201 additional 20-s gaps, ±1-s
   timestamp jitter, and only 8.654 days of samples in a 9.513-day span. Full days contain 8,616,
   not 8,640, windows. Consequently the day-wise folds are far from equal in size (2,464–8,616).
4. **Segment length 2,554 vs 2,553 m.** The abstract says 2,554 m; Section 2.5 and README say
   2,553 m. The filename/gauge arithmetic gives 2,552.5 m, supporting 2,553 m.
5. **Upper frequency limit.** README says 4–98 Hz, but the last retained band in `fbands.csv` ends
   at 96.952 Hz because the whole 96.952–100 Hz band was removed. The nominal 49–51 Hz rejection
   removes three logarithmic bands spanning 47.577–52.206 Hz.
6. **Undocumented missing/irregular ship metadata.** `length` and `beam` each contain 2,198 NaNs
   (2,006 for `Unknown`, 91 for `General Cargo Ship`, 61 for `Fishing Vessel`, 40 for `Military ops`).
   Type labels include both `Fishing Vessel` (902) and `Fishing vessel` (1,788), and the misspelling
   `Law enforcment` (184). Neither the paper nor README mentions these.
7. **Label-generation description differs between paper and README.** Section 2.7 describes taking
   the minimum vessel distance within each 10-s window, whereas README says distances were computed
   at the window midpoint. The released `y` cannot distinguish these two procedures.
8. **README.pdf is listed as part of the deposit but is not in the clio-core manifest**, so its
   contents could not be checked. (The other 16 expected objects are present.)

## 4. Reading time

All reads were from clio-core. In the final `verify.py` run: the full `X` tensor (14.954 GB) took
**15.16 s**; the small arrays (`y`, `datetimes`, `ship_info`) took **0.047 s** (4.30 s in the first,
cold read); a 3-row `read_rows` slice took **1.89 s** and matched the full read exactly. An earlier
independent cold read of `X` took 27.68 s. The complete non-ML verification, including all statistics
and consistency checks, took **235.6 s**. The XGBoost baseline is additional and dominates runtime.