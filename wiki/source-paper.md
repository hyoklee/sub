# Source: the paper (arXiv:2607.28306v2)

**Origin.** Ramirez-Torres, Macias-Guarasa, Pizarro, Tejedor,
Palazuelos-Cagigas, Vidal-Moreno, Fernández-Ruiz, Martin-Lopez,
Gonzalez-Herraez, Vanthillo, "A Distributed Acoustic Sensing Dataset for
Vessel Detection and Localization in Submarine Cable Protection",
arXiv:2607.28306v2 [physics.geo-ph], 31 Jul 2026. It was submitted as a Data
Descriptor to *Scientific Data*. Copy: [../doc/sub.pdf](../doc/sub.pdf)
(18 pages). The companion application paper is IEEE JSTARS,
doi:10.1109/JSTARS.2026.3716768 (ref. [22]).

**What it describes.** The Marlinks-NS DAS dataset
([source-zenodo-record.md](source-zenodo-record.md)).
- **Acquisition:** ten days, 16–25 June 2023, on a 28 km buried power cable
  offshore Zeebrugge (Belgium). The interrogator is an Alcatel OptoDAS:
  φ-OTDR with pulse compression, gauge length L = 10.21 m, 2,774 raw
  channels, fs = 3,125 Hz.
- **Processing:**
  - raw phase rate → spike removal → unwrap → strain;
  - non-overlapping 10 s Blackman windows (N_FFT = 31,250, Δf = 0.1 Hz);
  - energy in 100 log-spaced bands (Eq. 1, N0 = 104 edges over 4–100 Hz,
    minus bands overlapping 49–51 Hz and 98–100 Hz).
- **Labels:** AIS from 745 vessels and 64,417 reports, linearly
  interpolated to 1 Hz (88% of vessels report every 1–3 min). The label is
  the minimum 3D chord distance (WGS 84 → ECEF) between the closest vessel
  and the cable sensing points.
- **Segment:** 250 channels, 14,702–17,255 m from the interrogator, around
  the dredged fairway crossing at channel 1565 (about 16 km).

## Claims checked against the data

Each claim is a check in [../src/ref/sub_verify.py](../src/ref/sub_verify.py).
The verdicts are in [concept-paper-vs-data.md](concept-paper-vs-data.md).

| § | Claim |
|---|---|
| Abstract, §3 | 74,771 labeled instances; X is N_windows × 250 × 100 |
| Abstract | a 2,554 m segment (§2.5: 2,553 m) |
| §2.1 | "ten-day continuous recording", 16 to 25 June 2023 |
| §2.5 | 22,347 vessel-nearby vs 52,424 not, at 1,000 m |
| §2.6 | 4 Hz lower cutoff; 100 Hz upper limit of the analysis range |
| §2.6 | bands overlapping the nominal 49–51 Hz and 98–100 Hz are excluded |
| §2.6 | Eq. 1: f_i = 4·(100/4)^(i/104); exact limits in fbands.csv |
| §3 | ~14 GB HDF5 `dataset_sensor_range_1440_1690_0.h5`; X, y, datetimes, ship_info |
| §3 | channels 59, 60, 61 "consistently exhibited high noise levels and have been forced to zero" |
| §4.1 | day-wise 10-fold CV; "the dataset is divided into k equal parts" |
| §4.3 | daily environmental ranges (wave height 0.10–1.31 m, …, current 0–1.07 m/s) |
| §4.4, Table 3 | XGBoost (η = 0.05, depth 10, 500 rounds), NC ∈ {10, 50, 250} |

## Not checkable from the released data

- The raw DAS, the full AIS records, MMSI and the cable route are withheld
  (§3, "critical-infrastructure restrictions").
- §4.2's passage statistics (1,033 passages, 565 MMSIs, 95.4% in two
  heading sectors) need MMSIs and headings, which are not released.
- Fig. 3's per-channel counts and Fig. 4's per-type boxplots cover the
  whole 28 km cable. Only the 250-channel segment is released.
- §4.3's Kruskal–Wallis and PERMANOVA statistics need the hourly
  Stormglass data. Only daily min/max is released, as
  `meteorological_daily_summary.csv`.

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md),
[concept-frequency-bands.md](concept-frequency-bands.md),
[concept-xgboost-baseline.md](concept-xgboost-baseline.md).
