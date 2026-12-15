# Marlinks-NS DAS: the paper against its data

Paper: Ramirez-Torres et al., "A Distributed Acoustic Sensing Dataset for
Vessel Detection and Localization in Submarine Cable Protection",
arXiv:2607.28306v2 ([sub.pdf](sub.pdf)).
Data: Zenodo record 15611778, v1.0.0, every file. The HDF5 file is
`dataset_sensor_range_1440_1690_0.h5`, 14.1 GB, md5 checked.

Every number below comes from [../src/ref/sub_verify.py](../src/ref/sub_verify.py),
recorded in [../bench/sub/results/reference_verify.json](../bench/sub/results/reference_verify.json).
- The script reads either the files (`sub_verify.py <dir>`, h5py) or
  clio-core (`--cte`, after `clio-cae omni/marlinks_ns_das.omni.yaml`).
- Its JSON is identical either way.
- The XGBoost baseline takes 940 s on 64 threads.

## Reproduced

| Paper | Data | Verdict |
|---|---|---|
| X is N_windows × 250 × 100; 74,771 windows; y, datetimes, ship_info aligned (§3, Table 2) | 74,771 × 250 × 100 float64; y float64; datetimes S26; type S50; length and beam float32; all length 74,771 | reproduced |
| Recording 16–25 June 2023 (§2.1) | first window 2023-06-16 02:00:08, last 2023-06-25 14:18:24 UTC | dates reproduced (but see I-3) |
| 250 channels from 14,702 m to 17,255 m (§2.5) | (1440 + c)·10.21 m → 14,702.4 m to 17,254.9 m (exclusive end) | reproduced |
| Eq. 1 bands, exact limits in fbands.csv (§2.6) | fbands.csv = Eq. 1 with N0 = 104, minus intervals 80–82 and 103 | reproduced |
| X is energy in (m/m)² (§3) | ≥ 0 everywhere, max 2.7e-4; no NaN or Inf | reproduced |
| Environmental ranges (§4.3): wave height 0.10–1.31 m, period 1.95–5.78 s, wind 0.26–9.46 m/s, water 16–21.21 °C, rain 0–0.54 mm/h, current 0–1.07 m/s; maxima of wave height and wind on 19 June, of water temperature and wave period on 25 June | `meteorological_daily_summary.csv`: all six ranges and all four days | reproduced |
| Table 3, vessel detection at 1,000 m, NC = 10 / 50 / 250 | accuracy 87.23 / 88.86 / 89.33 (paper 87.38 / 89.23 / 89.58); global F1 86.88 / 88.66 / 89.19 (87.01 / 88.99 / 89.43); class-0 F1 78.55 / 81.86 / 83.12 (78.54 / 82.11 / 83.10) | reproduced within 0.5 points (class-1 F1 90.77 / 91.82 / 92.00 vs 91.06 / 92.29 / 92.47) |
| Table 3, global MAE | 930.6 / 844.8 / 799.7 m (paper 979.8 / 882.8 / 829.9) | reproduced; 3.6–5.0% lower here |
| Table 3, below-1,000 m MAE | 191.6 / 186.3 / 158.3 m (paper 196.9 / 191.3 / 171.0), with a model trained only on windows under 1,000 m | reproduced (see I-9) |
| "Performance improved consistently as the number of spatial channels … increased" | every metric improves from NC 10 → 50 → 250 | reproduced |

The Table 3 setup is in [../wiki/concept-xgboost-baseline.md](../wiki/concept-xgboost-baseline.md):
- day-wise 10-fold CV (one UTC day per fold);
- XGBoost hist, η 0.05, depth 10, 500 rounds;
- features are the mean of NC contiguous channels centred on index 125
  (channel 1565, the fairway crossing);
- metrics are means over the 10 folds; "global F1" is the support-weighted
  F1.

## Inconsistencies

**I-1. Class balance at 1,000 m.**
- §2.5 states 22,347 "vessel-nearby" vs 52,424. The data has **24,250 vs
  50,521**, with `<=` or `<` alike.
- The paper's total of 74,771 matches. Its 22,347 is what a threshold of
  **~910 m** gives.
- Table 3 still reproduces with the data's labels. The text's counts are
  probably from another threshold or an earlier label version.

**I-2. The noisy channels are not always zero.**
- §3 and the README say channels 59–61 "have been forced to zero". They are
  zero in 73,909 windows, but **not in 862** (1.15%). There they hold
  ordinary energy, 1.0004× their neighbours.
- 161 of the 862 are isolated windows at the hourly file rollover (6:38 or
  9:44 past the hour). The rest are 5 runs of 13–298 windows on 16, 17, 18
  and 21 June.
- A check for an all-zero channel finds none.

**I-3. Not ten days, and not continuous.**
- The abstract and §2.1 say "ten days of continuous recording". The data
  spans **228.3 h**: 16 June from 02:00 to 25 June 14:18.
- It has a **20.0 h hole**, 2023-06-21 21:06:18 → 06-22 17:07:40. So
  22 June holds **2,464** windows.
- The day-wise folds therefore range from 2,464 to 8,616 windows. That
  contradicts §4.1's "k equal parts".

**I-4. 359 windows per hour; 8,616 per day.**
- 207 of the 210 hours hold exactly 359 windows. Each loses one window at
  minute :06 (139 times) or :09 (68 times): one 19–21 s step per hour.
- So a full day has **8,616** windows, not the README's "up to 8640". The
  window phase also drifts: 126 steps of 9 s and 126 of 11 s.

**I-5. The upper band edge is 96.95 Hz.**
- The paper's analysis range is 4–100 Hz and the README's is 4–98 Hz.
- The retained bands end at **96.952 Hz**: the dropped top Eq. 1 interval
  is 96.95–100 Hz.

**I-6. The notch is 47.58–52.21 Hz, not 49–51 Hz.**
- Removing every Eq. 1 interval that overlaps 49–51 Hz excludes
  **4.63 Hz**, more than twice the "nominal" 2 Hz stated in both the paper
  and the README.

**I-7. Segment length.**
- The abstract says 2,554 m and §2.5 says 2,553 m. 250 channels × 10.21 m
  is **2,552.5 m**.
- 17,255 m is the start of channel 1690, the first channel *after* the
  segment. The file name's "1440_1690" is half-open.

**I-8. ship_info quality.**
- "Fishing vessel" (1,788) and "Fishing Vessel" (902) are separate
  categories, and "Law enforcment" is misspelled.
- Length and beam are NaN in the same 2,198 windows. One vessel is 601 m
  long, longer than any ship.

**I-9. Table 3's "below-1,000 m MAE" assumes the answer.**
- The paper's 171.0–196.9 m is reproduced only by a regressor trained and
  tested on windows already known to be under 1,000 m (158.3–191.6 m
  here).
- The unrestricted model's error on those windows is **421–676 m**.
- The paper's "two cases" sentence (§4.1) admits this reading, but Table 3
  does not say so.

**I-10. The labels leave out recreational vessels (checked against open AIS).**
- Raw AIS for the campaign is not public, so the paper's vessel counts
  cannot be redone. The vessel *mix* can be checked against VLIZ OpenAIS
  vessel density for June 2023 (`src/ref/sub_ais_check.py` →
  `bench/sub/results/ais_check.json`).
- Sailing and pleasure craft are 28–33% of vessel time offshore Zeebrugge
  (known AIS types; 24–28% with "Unknown"), but 0.1% of the dataset's
  near-cable windows: "Pleasure Craft" never occurs and "Sailing vessel"
  occurs in 28 of 74,771 windows. Fishing is 1.9% against 4–13%.
- The paper describes no such filter. `y` therefore behaves like the
  distance to the nearest commercial or other large vessel.
- Limits: the cable route is withheld, so the OpenAIS cells are a proxy;
  OpenAIS covers all of June, the campaign 16–25 June.
- Details: [../wiki/concept-ais-check.md](../wiki/concept-ais-check.md).

## Not in the paper

- **Trivial baseline:** always predicting "no vessel within 1,000 m" scores
  67.6% accuracy. XGBoost's 87–89% is 20 points above it.
- **The packaging costs more than it saves:**
  - `X` is gzip-4 in chunks of 1169 × 8 × 4. That saves 5.6% (14.11 of
    14.95 GB) but costs 88–95 s of single-threaded inflate on every full
    read.
  - One 10 s window touches 800 chunks.
  - Timings and the clio-core comparison are in
    [20261211_sub_clio_cae_alcf_models.md](20261211_sub_clio_cae_alcf_models.md).
- **Six bands hold a single 0.1 Hz FFT bin** (bands 1, 2, 4, 6, 8 and 11,
  between 4.13 and 5.80 Hz, counting bins in [low, high)). Each of these
  features is one squared FFT coefficient.

## Not checkable from the data

- AIS interpolation accuracy, the 745 vessels and 64,417 reports (§2.3);
- the passage statistics of §4.2 (MMSIs are withheld);
- Fig. 3 and 4 over the whole cable;
- the Kruskal–Wallis and PERMANOVA tests (§4.3, hourly data withheld);
- the raw strain processing (§2.2).
