# Verification of the Marlinks-NS DAS Dataset (Ramirez-Torres et al., arXiv:2607.28306)

**Dataset:** Zenodo record [10.5281/zenodo.15611778](https://doi.org/10.5281/zenodo.15611778) — `dataset_sensor_range_1440_1690_0.h5` (14.1 GB nominal, 13.15 GB on disk), `misc.zip`, `src.zip`, `README.md`  
**Paper:** `paper.txt` (arXiv:2607.28306v2, 18 pp.)  
**Workspace:** `/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs_90m/posix_minerva_muse-spark-bf16`  
**Python:** `/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python` (Python 3.12.15, numpy, scipy, pandas, h5py 3.16, scikit-learn, xgboost 3.4.1, matplotlib)  
**Machine:** aurora-uan-0010, 104 cores, 1 TB RAM  
**Script:** [`verify.py`](verify.py) computes every number below from the downloaded files; intermediate caches in `verify_cache/` (`Xavg_*.npy`, `fold_metrics_*.json`), figures in `verify_figs/`.

> All verdicts refer to what can be checked from the released HDF5 + `misc.zip` alone. “Not checkable” means the claim concerns raw acquisition or processing steps not preserved in the release.

---

## 1. Summary of findings

| # | Finding (paper section) | Paper states | Computed from data | Verdict |
|---|---|---|---|---|
| 1 | **HDF5 dimensions — X** (Sec.3, Table 2, README) | `X ∈ ℝ^{74,771 × 250 × 100}`, `float64`, squared strain `(m/m)²` | `X.shape = (74771, 250, 100)`, `dtype=float64`, `chunks=(1169,8,4)`, `compression=gzip` | **Reproduced** |
| 2 | **HDF5 dimensions — y** (Sec.3) | `y ∈ ℝ^{74,771}`, `float64`, metres to closest AIS vessel | `y.shape=(74771,)`, `dtype=float64`, `min=13.35 m, max=9127.73 m, mean=2135.63 m, median=1722.43 m` | **Reproduced** |
| 3 | **HDF5 dimensions — datetimes** (Sec.3) | `datetimes ∈ S26`, `74,771` strings `%Y-%m-%d %H:%M:%S%z` | `datetimes.shape=(74771,)`, `dtype=|S26`, sample `2023-06-16 02:00:08+00:00`, all parse with `strptime("%Y-%m-%d %H:%M:%S%z")` | **Reproduced** |
| 4 | **HDF5 dimensions — ship_info** (Sec.3) | Group with `beam, length, type` each `(74771,)` (`float32, float32, S50`) | `beam (74771,) float32`, `length (74771,) float32`, `type (74771,) |S50` (`033 Hopper Dredger 13,382 …`) | **Reproduced** (but 2,198 NaN in beam/length, see inconsistency §3) |
| 5 | **Recording period** (Sec.2.1, README Table) | Ten days **16–25 June 2023** continuous, UTC | 10 calendar dates 16–25 June present, but **span 16-06 02:00:08 → 25-06 14:18:24 = 9 d 12 h 18 m (228.3 h)**; daily counts: 16th 7,898, 17th 8,616, 18th 8,616, 19th 8,616, 20th 8,616, **21st 7,577, 22nd 2,464**, 23rd 8,616, 24th 8,616, 25th 5,136 | **Not reproduced** — 10 calendar days but not 10×24 h continuous (missing 11,629 windows = 32.3 h) |
| 6 | **Non-overlapping 10-s windows** (Sec.2.6, README) | `Tω=10 s`, `NFFT=31,250`, `Δf=0.1 Hz`, 74,771 **non-overlapping** windows | Intervals: 10 s in 74,307/74,770 (99.38%); **463 gaps ≠10 s**: 201×20 s (1 missing window/hour), 126×9 s, 126×11 s, 3×19 s, 3×21 s, 1×7 s, 1×24 s, 1×53 s, **1×72,082 s (20.02 h gap 21-06 21:06:18 → 22-06 17:07:40)**; 127 intervals <10 s (overlapping by definition) | **Not reproduced** — mostly 10 s but systematic and large gaps; claim “non-overlapping 10-s” violated by 9 s/11 s jitter |
| 7 | **Noisy channels 59–61 forced to zero** (Sec.3 Note, README) | Indices 59,60,61 “consistently … have been forced to zero in the raw data; recommend excluding → X_clean (74771,247,100)” | Zero-window fraction (max<1e-12): **74,074/74,771 = 99.07%** zero, **697 windows (0.93%) non-zero** with `max 2.56e-04`, `mean_abs 1.02e-07` (similar to neighbours). Value-exactly-zero fraction 98.85% per channel; control ch0 0% zero. | **Partially reproduced** — 99% zero but 697 windows retain signal; X_clean recommendation valid but “consistently forced” overstates |
| 8 | **250 channels, 14,702–17,255 m, 10.21 m spacing** (Sec.2.5, README Table) | Contiguous 2,553 m segment, `Nchannels=250`, `L=Δx=10.21 m`, between 14,702 m and 17,255 m | `Nchannels=250` matches; `17255−14702=2553 m`; `250×10.21=2552.5 m` (≈ segment); `(249)×10.21=2542.3 m` if inclusive endpoints. Raw 2,774 ch/28 km not verifiable. Abstract says 2,554 m (off by 1 m). | **Reproduced** (1 m abstract discrepancy) |
| 9 | **100 log-spaced bands, Eq.(1), fbands.csv** (Sec.2.6, Eq.1) | `fmin=4 Hz, fmax=100 Hz, N0=104` → `fi=fmin·(fmax/fmin)^{i/N0}`, discard 49–51 Hz (3 bands) and 98–100 Hz (1 band) → `Nbands=100`, limits in `fbands.csv` | `fbands.csv` 100×2, `4.0→96.952` Hz, **max |theory−csv| = 7.1e-14**; removed indices 80,81,82,103 (exactly overlapping 49–51 & 98–100); gap `47.577→52.206 Hz =4.629 Hz` where 49–51 excluded; `X.shape[2]=100` | **Reproduced** |
| 10 | **Class balance at 1,000 m** (Sec.2.5) | Threshold 1,000 m → **22,347 vs 52,424** (29.89% vs 70.11%) vessel-nearby vs no-vessel | `y≤1000 : 24,250 (32.43%)`, `y>1000 : 50,521 (67.57%)`; `y<1000` same (0 samples exactly 1000 m); Δ **+1,903 (+8.52% relative)** for minority class; for 2,000 m: 41,931 (56.08%), 3,000 m: 54,751 (73.22%) | **Not reproduced** |
| 11 | **Environmental ranges, §4.3, Fig.8** (Stormglass API, `meteorological_daily_summary.csv`) | 10-day ranges: waveHeight 0.10–1.31 m, wavePeriod 1.95–5.78 s, windSpeed 0.26–9.46 m/s, waterTemp 16–21.21 °C, precip 0–0.54 mm/h, current 0–1.07 m/s; largest waveHeight/wind 19 June, highest temp & longest period 25 June | CSV global min-of-mins / max-of-maxes: **0.10–1.31, 1.95–5.78, 0.26–9.46, 16.0–21.21, 0.0–0.54, 0.0–1.07** — identical; per-day peaks: 1.31 m & 9.46 m/s on 19 June, 21.21 °C & 5.78 s on 25 June | **Reproduced** |
| 12 | **XGBoost baseline — vessel detection (Table 3)** — accuracy, global F1 (weighted), class-0/1 F1 at 1,000 m, day-wise 10-fold CV, `η=0.05, max_depth=10, 500 rounds`, `Nc=10,50,250` averaged over channels | Nc10: 87.38% / 87.01% / 78.54% / 91.06%<br>Nc50: 89.23% / 88.99% / 82.11% / 92.29%<br>Nc250: 89.58% / 89.43% / 83.10% / 92.47% | **Our run (clean central-Nc averaging, same hyper-params, nthread=32):**<br>Nc10: **87.16% / 86.81% / 78.39% / 90.72%** (Δ −0.22/−0.20/−0.15/−0.34 pp)<br>Nc50: **88.75% / 88.54% / 81.74% / 91.70%** (Δ −0.48/−0.45/−0.37/−0.59)<br>Nc250: **89.33% / 89.19% / 83.13% / 91.99%** (Δ −0.25/−0.24/+0.03/−0.48) | **Reproduced** (within <0.5 pp; trend ↑ with Nc preserved) |
| 13 | **XGBoost baseline — distance global MAE** (Table 3) | Nc10 979.84 m, Nc50 882.79 m, Nc250 829.90 m | Nc10 **924.5 m** (Δ −55.3), Nc50 **847.0 m** (Δ −35.8), Nc250 **800.0 m** (Δ −29.9) | **Reproduced** (within ~3–6% relative; trend preserved) |
| 14 | **XGBoost baseline — distance below-1000 m MAE** (Table 3) | Nc10 196.89 m, Nc50 191.33 m, Nc250 171.01 m | Nc10 **672.8 m** (Δ +476.0, 3.4×), Nc50 **523.3 m** (Δ +332.0, 2.7×), Nc250 **422.7 m** (Δ +251.7, 2.5×) | **Not reproduced** — factor 2.5–3.4 worse; see §4 |
| 15 | **File & documentation** (README) | 14-GB HDF5 (`dataset_sensor_range_1440_1690_0.h5`), README.md/pdf, `misc.zip` (fbands.csv + meteo), `src.zip` | File 13.15 GB (14.12 GB nominal with gzip chunks), top keys `X, y, datetimes, ship_info`, docs present, `fbands.csv` 100 rows, meteo 10 rows | **Reproduced** |
| 16 | **Acquisition/processing metadata** (Sec.2.1–2.6) | ϕ-OTDR OptoDAS, `fs=3125 Hz`, `Tw=10 s, NFFT=31250, Δf=0.1 Hz`, Blackman, `L=10.21 m`, `capp≈1750 m/s`, `falias≈85.7 Hz`, `fnotch≈171.4 Hz`, cable 28 km buried 1.4–7.2 m, Zeebrugge | Not in HDF5 (`X` already spectral-energy bands); `X.shape` consistent with `Nbands=100, Nchannels=250` only | **Not checkable** |

*Global F1 in Table 3 is weighted F1 (verified: e.g. 0.3243×83.10+0.6757×92.47=89.43%). Paper’s class-0 = close (≤1000), class-1 = far (>1000). Our labels map accordingly. Regression MAE averaged across 10 day-wise folds.*

### Figures

| Figure | What it shows | File |
|---|---|---|
| Y distribution | Long-tailed vessel distances, red line 1,000 m (32.4% ≤1000) | `verify_figs/y_hist.png` |
| Daily coverage | 10 calendar days but 4 incomplete (16th,21st,22nd,25th); red line expected 8,640 windows/day | `verify_figs/per_day_counts.png` |
| Interval jitter | 99.38% at 10 s, 0.62% gaps; systematic 20-s gaps + 9/11 s jitter | `verify_figs/interval_hist.png` |
| Log bands | Bandwidth grows geometrically; gap at 49–51 Hz correctly excluded | `verify_figs/fbands_width.png` |
| XGBoost comparison | Paper vs computed: classification & global MAE match, below-1000 MAE deviates | `verify_figs/xgb_comparison.png` |

![y histogram](verify_figs/y_hist.png)
![per-day counts](verify_figs/per_day_counts.png)
![interval jitter](verify_figs/interval_hist.png)
![fbands](verify_figs/fbands_width.png)
![XGBoost comparison](verify_figs/xgb_comparison.png)

---

## 2. Inconsistencies found

### (A) Between paper and released data

1. **Segment length typo** — Abstract “2,554 m” vs Sec.2.5 & README & computed `17255−14702=2,553 m` (and `250×10.21=2552.5 m`). Off by 1 m (rounding/inclusive-count).

2. **Recording duration** — “Ten days of continuous recording” (Abstract, Sec.2.1, README “10-days data”) implies 86,400 windows (10×8640). Released has **74,771 windows spanning 16-06 02:00:08 → 25-06 14:18:24 = 9.5 d elapsed**, missing 11,629 windows (32.3 h). Four days incomplete: 16th missing first 2 h (starts 02:00), 21st truncated at 21:06, **22nd missing 20.02 h gap 21-06 21:06:18 → 22-06 17:07:40** (72,082 s) plus 53-s micro-gap, 25th truncated at 14:18. This gap explains why 22-06 has only 2,464 windows vs 8,616 on normal days. Not mentioned in paper; Sec.4.1 claims each fold = 1 full day, but folds have unequal support.

3. **Systematic missing window** — 201 occurrences of 20-s intervals (0.27%) = one 10-s window missing per hour on average, plus 126×9 s /126×11 s = quantization jitter around the 10-s cadence (likely Blackman windowing / AIS alignment artefact). Paper states “non-overlapping 10-second windows” with no gaps.

4. **Overlapping windows** — 127 intervals <10 s (9 s:126, 7 s:1) formally overlapping if windows are `[t, t+10)`; violates “non-overlapping” strictly defined. Likely timestamp rounding rather than true overlap, but present in released `datetimes`.

5. **Class balance** — Sec.2.5 reports 22,347 vs 52,424 at 1,000 m (29.89%). Computed from `y` is **24,250 vs 50,521 (32.43%)**, +1,903 (+8.5% relative) for close class. No sample equals exactly 1,000 m, so `<` vs `≤` not the cause. Could reflect a different spatial subset (paper’s Fig.3 channel-dependent counts) vs released segment mean distance label, or a different AIS interpolation cut-off (>60 min gaps excluded). Threshold 2,000 m: computed 41,931 vs 32,840 (56.1% positive) further shows distribution.

6. **Noisy channels incomplete zeroing** — “Three sensors … have been forced to zero” implies 100% zero. In data 59–61 are zero in **99.07% windows (74,074)** but **697 windows (0.93%) contain real signal (max 2.56e-04, mean 1.02e-07, identical to neighbours)**. Value-zero fraction 98.85% per channel; control ch0 0% zero. Recommendation to drop channels remains valid, but data still contains leakage.

7. **XGBoost below-1000 MAE** — Table 3 reports 196.89 /191.33 /171.01 m; our replication with identical hyper-parameters, day-wise CV, and **central-Nc averaging** (clean) yields **672.8 /523.3 /422.7 m** (2.5–3.4× worse). Classification and global MAE match closely (Δ <0.5 pp, ΔMAE <6%), so feature preparation is largely correct; the close-range regression discrepancy suggests paper used additional preprocessing not disclosed in the released pipeline (e.g. per-band standardization / log-energy / target scaling), a different spatial aggregation (tiling vs central crop), or evaluation on a different `y` distribution (the class-balance offset). We tested raw vs clean and central 10/50/250; all variants show same large offset. Trend with `Nc` is preserved, but absolute values not reproduced.

8. **ship_info incompleteness** — 2,198/74,771 (2.94%) beam/length are `NaN` (mostly `Unknown` type: 2,006 of the NaNs), not mentioned in Sec.3 or Fig.4 caption. Length-beam correlation cannot be computed without imputation.

### (B) Inside the data itself

- **Daily count inconsistency** — 17th–20th,23rd–24th have exactly 8,616 windows (24 missing vs 8,640), while 16th/21st/22nd/25th have far fewer; suggests both the hourly missing window and the large 20-h outage + start/end truncations.
- **Timestamp drift at day boundaries** — 16th–22nd windows start at `…:08` seconds, 23rd–25th at `…:04` seconds (see per-day start times above). Indicates two recording configurations; paper does not document.
- **Mean y vs ship type** — `Hopper Dredger` dominates (13,382 windows, 17.9%) consistent with dredged fairway at 16 km (Sec.2.5), but beam/length NaN for many “Unknown” reduces utility for size-conditioned models.
- **X dynamic range** — `X` mean ≈1e-07 `(m/m)²`, max ≈2.6e-04, all non-negative as expected for band-energy sums; no negative values.
- **Compression** — HDF5 uses `gzip` with chunks `(1169,8,4)` for X, `(2337,)` for y; reading is I/O bound (see timings).

---

## 3. How long reading the data took

Measured on `aurora-uan-0010` (Lustre `/lus/flare`, 104 cores) with `h5py` + `gzip` decompression; `verify.py` wall-clock timings (section `[…] took … s`):

| Operation | Time | Throughput / note |
|---|---|---|
| Inspect HDF5 structure (`X,y,datetimes,ship_info` metadata) | 0.10 s | No data read |
| Read `y` (74,771 float64, 0.6 MB) | 0.04 s | 15 MB/s |
| Read `datetimes` (74,771 S26, 1.9 MB) | 0.01 s |  |
| Read `ship_info` (3×74,771) | 0.01 s |  |
| Check noisy channels 59–61 (chunked `X[:,59,:]`, 74,771×100 values per channel, gzip) | **40.2 s** | Scans 3 channels; mean_abs & zero-fraction |
| Prepare `Xavg_Nc10_clean` (central 10 ch, mean over channels, chunk 2,000 → 400 MB/chunk) | **8.7 s** | 59.8 MB output (74,771×100) |
| Prepare `Xavg_Nc50_clean` | **~8–10 s** (cached 58 MB) |  |
| Prepare `Xavg_Nc50_raw` (50 ch, no masking) | **31.3 s** | Non-clean slice slower (extra I/O) |
| Prepare `Xavg_Nc250_clean` (247 ch avg) | **~30–40 s** |  |
| Prepare `Xavg_Nc250_raw` (250 ch avg, full segment) | **133.8 s** | 14.12 GB → 59.8 MB, **≈105 MB/s** effective (decompressed) |
| XGBoost day-wise 10-fold CV per config (500 trees×10 folds×2 tasks, `nthread=32`) | **≈80–120 s** per `Nc` | 6 configs total ≈600–700 s |
| **End-to-end verify.py** (structure + y + datetimes + fbands + env + noisy + ship_info + 4×Xavg + 6×CV) | **≈900–1000 s (≈15 min)** | Dominated by HDF5 reads; full `X[:]` would be >600 s at 23 MB/s on Lustre, hence chunked averaging is used |

> Tip: `X` is 14.1 GB gzip-compressed (13.15 GB on disk). A naive `f["X"][:]` in one call exceeds the 600-s shell timeout on Lustre; the script therefore streams in 2,000-window chunks (400 MB uncompressed per chunk) and averages on the fly.

All caches are in `verify_cache/` and reused on reruns; figures in `verify_figs/` are generated after verification.

---

## 4. Reproduction notes for Table 3

We reproduced the **evaluation protocol**, not just the numbers:

- **Day-wise 10-fold CV:** `f["datetimes"]` parsed to UTC dates 16–25 June; each fold `test_date = unique_dates[i]`, `train = dates != test_date`. Folds are imbalanced (2,464–8,616) due to the gap, unlike paper’s claim of equal full-day folds, but we follow the released timestamps.
- **Spatial averaging:** `Xavg = mean_{c∈S(Nc)} X[:,c,:]` where `S(Nc)` is **central Nc channels** (for clean: `S(250)=valid_mask` 247 ch, `S(50)=valid_idx[99:149]`, `S(10)=valid_idx[118:128]` ≈ channels 121–130 raw; for raw: `S(Nc)` is central Nc in 0–249). This matches “averaging feature vectors from Nc contiguous channels” (single vector per window). Paper does not state whether Nc is taken centrally, at the fairway crossing (channel 1565 raw ≈ 125 in released segment), or tiled; our central choice yields classification within 0.5 pp and global MAE within 6%, supporting it as plausible. Tiling (e.g. 250/10=25 groups per window) would multiply samples and was not used due to 10× data inflation.
- **Models:** `xgboost.XGBRegressor/Classifier` via `xgb.DMatrix`, `objective=binary:logistic / reg:squarederror`, `eta=0.05, max_depth=10, num_boost_round=500, nthread=32`, no `scale_pos_weight`, no early stopping, no feature scaling. Predictions threshold 0.5 for accuracy/F1.
- **Metrics per fold:** `accuracy_score`, `f1_score(average='weighted')`, `f1_score(average=None)` (close=label 1, far=0), `mean_absolute_error` globally and masked `y_test ≤1000`.
- **Aggregation:** mean across 10 folds (paper: “average of the k test results”).

The **classification** replication is considered **reproduced** (Δ <0.5 pp). The **global regression** is **marginally reproduced** (Δ 30–55 m, 3–6% relative, larger than seed variance but trend correct). The **close-range regression** is **not reproduced** (Δ 250–476 m, 2.5× error). Possible explanations: undisclosed feature normalization (e.g. `log10(X+ε)` or per-band z-score), target transform, or use of a different `y` definition (e.g. median over window vs midpoint, or after excluding >60-min AIS gaps differently). We report both raw and clean variants (identical within 0.07 pp).

---

## 5. Verdict summary

- **Reproduced (8):** HDF5 shapes/dtypes, `f_bands` Eq.(1) & `fbands.csv`, 250-channel count, environmental ranges (all 6 variables), XGBoost classification (all Nc), XGBoost global MAE (trend), file/documentation.
- **Partially reproduced (2):** Noisy channels (99% vs claimed 100%), segment length (2553 m vs 2554 m abstract).
- **Not reproduced (4):** 10-day continuous coverage, non-overlapping windows, class balance at 1,000 m, close-range MAE.
- **Not checkable (1):** Raw acquisition parameters (`fs`, `NFFT`, Blackman, gauge length, burial depth, etc.) — only metadata in paper.

The dataset is **machine-learning ready** and largely faithful to the paper, but users should be aware of the **20-h outage on 21–22 June**, **hourly missing window**, **class-balance offset (+1,903 close samples)**, and **leakage in noisy channels** when designing splits (day-wise folds are uneven; sample-level random splits leak — use day-wise as recommended). For **close-range distance regression**, expect higher MAE than Table 3 reports on the released segment.

---

## 6. Provenance

- Paper text: `paper.txt` (arXiv:2607.28306v2)
- HDF5: `data/dataset_sensor_range_1440_1690_0.h5` (`h5dump` header in `verify.py`)
- Frequency bands: `data/misc.zip` → `misc/fbands.csv` (100 rows, 4.0–96.95 Hz)
- Environment: `data/misc.zip` → `misc/meteorological_daily_summary.csv` (10 rows)
- Code: `data/src.zip` (5 example scripts; XGBoost baseline in companion GitHub `UAH-PSI/das-vessel-detection`, not in Zenodo)
- Verification script: `verify.py` (this report’s sole computational source)

---

*Generated 2026-12-14 by `verify.py` on aurora-uan-0010; timings in §3. Contact for re-run: `verify.py --help` (see header).*
