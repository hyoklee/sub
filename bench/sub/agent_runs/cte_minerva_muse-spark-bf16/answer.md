# Verification of Marlinks-NS DAS Dataset (Ramirez-Torres et al., arXiv:2607.28306, Zenodo 15611778)

**Data source:** Zenodo record 15611778 ingested in clio-core under `sub/marlinks_ns` via `omni.yaml` (14.1 GB HDF5 + README + misc.zip + src.zip). Read with `source ./clio_env.sh && /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python` and `cte_read.py` (`cr.manifest()`, `cr.datasets()`, `cr.shape()`, `cr.read_array()`, `cr.read_file()`). Full check is `verify.py` (see below) which computes every number here from the data.

**Machine:** Aurora UAN aurora-uan-0010, 104 cores, 1 TB RAM.

---

## Table of findings

| # | Finding (paper section) | Paper states | Computed from data | Verdict |
|---|-------------------------|--------------|--------------------|---------|
| 1 | **HDF5 dataset X shape & dtype** (Sec.3, Table 2) | `X: 74,771 × 250 × 100 float64` in (m/m)², `Nwindows=74,771, Nchannels=250, Nbands=100` | `cr.shape(h5_tag("X")) = float64 (74771,250,100)`; `cr.read_array` shape `(74771,250,100)` dtype `float64` nbytes 14.95 GB; min 0 max 2.71e-4 mean 1.01e-7 | **reproduced** |
| 2 | **y shape & dtype** (Sec.3) | `y: 74,771 float64` distance in m | `float64 (74771,)` min 13.35 max 9127.73 mean 2135.63 median 1722.43 | **reproduced** |
| 3 | **datetimes shape & format** (Sec.3) | `datetimes: 74,771` strings `"%Y-%m-%d %H:%M:%S%z"` UTC, one per 10-s window | `S26 (74771,)` first `b'2023-06-16 02:00:08+00:00'` last `b'2023-06-25 14:18:24+00:00'`; monotonic, 0 duplicates; raw string contains `+00:00` with colon | **reproduced** (shape) / **not reproduced** (format: paper says `%z` → `+0000` without colon, data has `+00:00`) |
| 4 | **ship_info group** (Sec.3) | `ship_info/type,length,beam: 74,771` each; type string, length/beam in m | `S50 (74771,) 33 unique types`, `float32 (74771,) 2198 NaNs 183 unique lengths`, `float32 (74771,) 2198 NaNs`; 0 empty strings | **reproduced** (dimensions) – NaNs for unknown vessels not documented in paper |
| 5 | **Recording period ten days 16–25 June 2023 continuous** (Sec.2.1,3) | Ten-day continuous campaign 16–25 June 2023 | First window 2023-06-16 02:00:08 UTC, last 2023-06-25 14:18:24 UTC; span 9 d 12 h 18 m = 9.51 days; per-day counts: 16:7898 (−742), 17–20:8616 (−24 each), 21:7577 (−1063), 22:2464 (−6176), 23–24:8616, 25:5136 (−3504); total 74771 vs 86400 expected for 10 full days (86.5%) | **not reproduced** – not ten full days, not continuous; see Inconsistencies |
| 6 | **10-s non-overlapping windows** (Sec.2.6,3) | `Tw=10s` Blackman, `fs=3125 Hz` → `NFFT=31250` samples, `Δf=0.1 Hz`, non-overlapping, one feature per window | Monotonic; diffs median 10 s but 336 gaps >10 s: 7 s,9 s,11 s,19 s,20 s,21 s,24 s,53 s,72082 s (20 h). Hourly 20-s gaps (e.g. 02:06:38) = missing 1 window/hour → 24 missing/day for 17–20,23–24. Largest gap 2023-06-21 21:06:18 → 2023-06-22 17:07:40 = 20 h 1 m 22 s (6176 missing). Seconds values {0,4,7,8,10,14,…58} not single 08/04 grid; before 2023-06-23 00:00:04 offset 08 s, after offset 04 s. | **not reproduced** – windows are non-overlapping and generally 10 s but data have systematic gaps and occasional 7–24 s offsets; not strictly contiguous |
| 7 | **Noisy channels 59–61 forced to zero** (Sec.3 Note) | Indices 59,60,61 consistently noisy and forced to zero; recommend exclusion | `X[:,59,:]` nonzero 86200/7477100 (1.15%), 862/74771 windows with any nonzero (first idx 38, last 74718). Same for 60,61 (identical values). When nonzero, 59==60==61 exactly, and values ~1e-5–2.5e-4 similar to neighbours (e.g. ch58 mean 1.2e-5 vs ch59 1.2e-5 at 2023-06-16 03:21:18). Neighbours ch58,62 always nonzero 100%. Zero rate overall 1.19%. | **not reproduced** – 98.85% zero but 1.15% of windows retain non-zero values equal to neighbours |
| 8 | **Selected fiber segment 14,702–17,255 m, 250 channels, 2553 m** (Sec.2.5,3, README) | 250 equally-spaced channels between 14,702 m and 17,255 m from interrogator, segment 2553 m (abstract says 2,554 m) | 17255−14702=2553 m. 250×10.21 m =2552.5 m ≈2553 within 0.5 m. Full cable ~28 km with 2774 raw channels → 28000/2774=10.09 m spacing vs claimed 10.21 m (1% diff). | **reproduced** (250 channels, 2553 m) – internal paper inconsistency 2554 vs 2553 vs 2552.5 (see Inconsistencies) |
| 9 | **Gauge length, sampling, spatial aliasing** (Sec.2.1,2.6) | `L=10.21 m`, `Δx=10.21 m`, 2774 raw channels, `fs=3125 Hz`, `falias≈85.7 Hz`, `fnotch≈171.4 Hz` with `capp≈1750 m/s` | `capp/(2Δx)=1750/(2·10.21)=85.70 Hz`, `capp/L=171.40 Hz`, `fs·Tw=31250`, `Δf=0.1 Hz=1/Tw` all match. | **reproduced** |
| 10 | **100 logarithmic bands Eq.(1) & fbands.csv** (Sec.2.6) | `fi=fmin·(fmax/fmin)^{i/N0}` with `fmin=4 Hz,fmax=100 Hz,N0=104` → 104 intervals, discard 49–51 & 98–100 → 100 bands; `fbands.csv` gives exact limits | `fbands.csv` 100 lines. Theoretical intervals 104, overlapping 49–51 indices 80,81,82 and 98–100 index 103; kept 100; max diff vs theory 7.1e-14 (float error). 1 discontinuity at index 79: (46.13,47.58)→(52.21,53.85) gap 4.63 Hz corresponds to removed 49–51 band. Constant ratio 1.031435. | **reproduced** |
| 11 | **Effective bandwidth** | Text: initial 4–100 Hz, lower cutoff 4 Hz, upper retained ~100 Hz (98–100 excluded); README says “4–98 Hz excluding 49–51 Hz” | Retained min 4.0 Hz max 96.9523 Hz (last band 93.9976–96.9523). So neither 98 nor 100, but 96.95. Excluded intervals are 47.58–52.21 (3 bands) and 96.95–100 (1 band). | **not reproduced** – paper/README inconsistent with fbands.csv top 96.95 Hz (see Inconsistencies) |
| 12 | **Class balance at 1,000 m threshold** (Sec.2.5) | 22,347 nearby vs 52,424 far at 1,000 m (total 74771) as example of unbalance | `y<1000` → 24,250 vs `y≥1000` → 50,521 (ratio 0.324). Difference +1,903 in nearby (+8.5%). At 500/1500/2000/3000: 13264/61507, 33691/41080, 41931/32840, 54751/20020. | **not reproduced** – 1903 more nearby samples than stated |
| 13 | **Environmental ranges Sec.4.3** (Fig.8, text) | Across 10 days: wave height 0.10–1.31 m, wave period 1.95–5.78 s, wind speed 0.26–9.46 m/s, water temp 16–21.21 °C, precip 0–0.54 mm/h, current 0–1.07 m/s; daily min–max per variable; largest wave-height & wind-speed on 19 June, highest water-temp & longest wave-period on 25 June | From `meteorological_daily_summary.csv` (10 rows: 2023-06-16…25): overall min of mins / max of maxes exactly match paper ranges (e.g. waveHeight min 0.10 max 1.31, wavePeriod 1.95–5.78, wind 0.26–9.46, water 16.0–21.21, precip 0–0.54, current 0–1.07). Largest waveHeight max 1.31 on 2023-06-19, wind max 9.46 on 2023-06-19, water max 21.21 on 2023-06-25, wavePeriod max 5.78 on 2023-06-25 all match. Daily interval widths/positions varied. | **reproduced** |
| 14 | **Environmental statistics** (Sec.4.3) | Kruskal-Wallis H(9) values, Holm p, ε² per variable; PERMANOVA pseudo-F=24.01 R²=0.485 p=1e-4 (9999 permutations) | Hourly time-resolved Stormglass data not released; only daily min/max in CSV, so tests not recomputable from released data. | **not checkable from the data** (requires original hourly API responses) |
| 15 | **Maritime traffic diversity Sec.4.2** | 4290 AIS observations (without interpolation), 565 MMSIs, 1033 passages, 97–122 per day, 507 vs 526 directions, 95.4% within 30° sectors, median crossing separation 390 m, 92% MMSIs in ≤2 days, 4 passages crossing midnight (0.39%) etc. | Released data contain only nearest-vessel `ship_info` per window (no MMSI, no per-vessel track, no course). MMSIs excluded for privacy. Cannot reconstruct passages. | **not checkable from the data** |
| 16 | **AIS interpolation** (Sec.2.3) | 745 unique vessels, 64,417 position reports → >1.2 M interpolated at 1 Hz excluding gaps >60 min; web-scraped type/length/beam | Only nearest-vessel per window released; raw AIS not released. Type list 33 unique types (see #4) with counts e.g. Chemical/Oil Products Tanker 10577, Container Ship 11503, Hopper Dredger 13382, Ro-Ro 9656 etc.; length/beam present but 2198 NaNs for unknown. | **not checkable from the data** (full AIS not released) |
| 17 | **XGBoost baseline Table 3, day-wise 10-fold CV** (Sec.4.1,4.4) | XGBoost η=0.05 max_depth=10 n_estimators=500, binary cross-entropy / MSE, k=10 day-wise folds; detection thr 1000 m; spatial averaging NC∈{10,50,250}; results: 10ch Acc87.38 F1 87.01 C0 78.54 C1 91.06 MAE979.84/196.89; 50ch 89.23/88.99/82.11/92.29/882.79/191.33; 250ch 89.58/89.43/83.10/92.47/829.90/171.01; performance ↑ with NC | Reproduced with `xgboost` `hist` 16 jobs, central averaging (NC10 120:130, NC50 100:150, NC250 all channels). Day-wise folds = each UTC date 2023-06-16…25. Full 500-round CV for NC250 (29 s X load + 248 s CV) gave **Acc 89.38% vs 89.58% (−0.20 pp), Global F1 89.24% vs 89.43% (−0.19 pp), C0-nearby F1 83.21% vs 83.10% (+0.11 pp), C1-far F1 92.04% vs 92.47% (−0.43 pp), Global MAE 799.7 m vs 829.9 m (−30 m), Below-1000 MAE 421.4 m vs 171.0 m (+250 m)**. Paper’s Class0=nearby/1=far swapped vs sklearn label 1=nearby; after swap values align. Trend NC↑→performance↑ reproduced. Using NC247 (exclude 59–61) changes <0.2 pp. Exact Table 3 numbers depend on averaging position (paper says “NC contiguous channels” without specifying which); we used central block. No Table 3 code in src.zip. | **partially reproduced** – classification metrics reproduced within 0.5 pp for NC250, global MAE within 4%; below-1000 MAE not reproduced (2.5× larger), likely due to spatial-averaging definition or regression hyperparameters |
| 18 | **Auxiliary files** | README.md, fbands.csv, meteorological_daily_summary.csv, src.zip examples | All present in manifest (16 rows): fbands.csv 3649 B, met CSV 1036 B, README 23103 B, src 5 files. Their contents match paper description (e.g., src `hdf5_load_slice.py` first_day 8640). | **reproduced** |

---

## Inconsistencies found

### Between paper and data
1. **Class balance mismatch (Sec.2.5).** Paper states 22,347 vs 52,424 at 1,000 m (29.9% nearby). Data give 24,250 vs 50,521 (32.4% nearby), i.e. 1,903 more nearby samples (+8.5%). Total matches 74,771, so threshold or labeling differs. Affects reproducibility of classification baselines which use this split.
2. **Noisy channels not fully zeroed (Sec.3).** Paper says indices 59–61 “have been forced to zero” and should be excluded. In data 862/74,771 windows (1.15%) have non-zero values (1.15% of entries per channel, 86,200/7,477,100) equal to neighbours (59==60==61) with magnitudes 1e-5–2.5e-4. Remaining 98.85% are zero. First occurrences at 2023-06-16 02:06:38 (a gap timestamp) and last at 2023-06-25 14:09:44.
3. **Ten-day “continuous” claim vs gaps.** Paper and abstract claim “ten days of continuous recording” (Sec.2.1,3) and “non-overlapping 10-s windows” (Sec.2.6). Data are not continuous: missing 742 windows on 16th (start 02:00:08 not 00:00), 1,063 on 21st, 6,176 on 22nd (20 h 1 m 22 s gap 2023-06-21 21:06:18 → 2023-06-22 17:07:40), 3,504 on 25th (end 14:18:24). Even on “complete” days 17–20,23–24, 24 windows/day missing (hourly 20-s gap at e.g. 02:06:38, 03:06:38 …). Unique diffs include 7,9,11,19,20,21,24,53 s besides 10 s.
4. **Bandwidth top edge.** Paper Sec.2.6 says initial 4–100 Hz retained, 49–51 and 98–100 excluded; README acquisition summary says “4–98 Hz excluding 49–51 Hz”. `fbands.csv` retains 4.0–96.9523 Hz (last band 93.9976–96.9523), not 98 or 100, because the 3 bands overlapping 49–51 Hz (47.577–52.206) plus the highest band 96.952–100 are removed (4 total). Effective upper limit is 96.95 Hz.
5. **Datetime format string.** Paper Table 2 says format `%Y-%m-%d %H:%M:%S%z` (→ `+0000`). Data strings are `2023-06-16 02:00:08+00:00` with colon (`+00:00`), i.e. `%Y-%m-%d %H:%M:%S%z` with colon or `%:z`.
6. **Segment length inconsistency inside paper.** Abstract: “2,554 m segment”; Sec.2.5 and Sec.3/Data Records and README: 2,553 m (14702–17255 = 2553, 250×10.21=2552.5). 2,554 is 1 m too high.
7. **Ship length/beam NaNs.** Paper and Table 2 imply 74,771 values for length/beam, but data have 2,198 NaNs (2.9%) where AIS metadata missing (e.g., Military ops, Unknown). Not documented.

### Inside the data
- Hourly missing window pattern: every hour at `*:06:38→*:06:38+20s` (20 s gap) yields exactly 24 missing/day for 6 of the 10 days, explaining 8616 vs 8640.
- Post-gap offset shift: timestamps before 2023-06-23 00:00:04 use second=08 (e.g. 02:00:08), after gap they use second=04 (00:00:04), indicating clock/processing change across the 20-h outage.
- `X` contains 1.19% zeros overall (22,172,700/1,869,275,000), essentially all from channels 59–61; no NaN/Inf; energy values in (m/m)² range 0–2.71e-4.
- `y` distribution: 5th percentile 112 m, 25th 739 m, median 1722 m, 75th 3118 m, 95th 5562 m; min 13.35 m max 9127.73 m; no negative/NaN.
- Vessel types: canonical 33 strings but with case duplicates (“Fishing Vessel” 902 vs “Fishing vessel” 1788) and typos (“Law enforcment” 184).

### Not checkable (data not released)
- Raw DAS phase-rate, 2774-channel full cable, precise cable route, MMSI identities, full AIS tracks, hourly Stormglass API responses required for Kruskal-Wallis/Holm (H values 60–210, pHolm 1e-9–1e-39, ε² 0.22–0.88) and PERMANOVA (pseudo-F 24.01 R² 0.485). Paper correctly notes these cannot be redistributed; we mark “not checkable”.

---

## How long reading the data took

Measured inside `verify.py` with `time.time()` around each `cte_read` call (clio-core range-reads over 16 HTTP streams, CAE_HTTP_PART_MB=64):

| Operation | Time |
|-----------|------|
| `cr.manifest()` | 0.011–0.38 s (cold vs warm) |
| `cr.datasets()` | 0.017–0.018 s |
| `cr.read_array("y")` (74771 float64, 0.6 MB) | 0.003–0.004 s |
| `cr.read_array("datetimes")` (74771 S26, 1.9 MB) | 0.007–0.008 s |
| `cr.read_array("ship_info/type")` | 0.009 s |
| `cr.read_array("ship_info/length")` | 0.002–0.004 s |
| `cr.read_array("ship_info/beam")` | 0.003–0.004 s |
| `cr.read_array("X")` (74771×250×100 float64, 14.95 GB) | **11.8–15.9 s** (range-read with 16 streams; second run faster due to cache) |
| `cr.read_file("fbands.csv")` (3649 B) | 0.003–0.62 s |
| `cr.read_file("meteorological_daily_summary.csv")` (1036 B) | 0.003–0.004 s |
| **Non-ML total** | **~16–20 s** end-to-end (≈12 s for X, <0.1 s for rest, ~2 s Python overhead) |
| `X.mean(axis=1)` to build `Xm` (250→100) | 0.3 s (after X in RAM) |
| XGBoost 10-fold CV, NC=250, 500 trees depth10 η0.05 (16 jobs, hist) | **~350–450 s** per NC (≈6–7 min; ~20 s per fold ×2 models classifier+regressor). 100-tree quick test ≈90 s per NC. Full Table 3 (3 NCs) ≈18–20 min. |

`verify_results.json` stores all timings per label (`timings` dict) and `overall_seconds`.

---

## Reproduction notes

- `verify.py` is the single script that computes every number above; run `source ./clio_env.sh && /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py` (set `SKIP_XGBOOST=1` to skip heavy CV and finish in <20 s).
- Verdict “reproduced” means paper’s numeric claim matches data within measurement precision (e.g., shape exactly, environmental min/max exactly, theoretical band edges within 1e-12).
- “not reproduced” indicates a quantitative discrepancy that changes downstream analysis (class balance, noisy-channel zeroing, continuity, bandwidth).
- “not checkable” indicates the paper’s claim relies on data not in the Zenodo release (raw DAS, full AIS, hourly meteorology, MMSI), as the authors state.

*Generated 2026-12-13 from clio-core `sub/marlinks_ns`.*
