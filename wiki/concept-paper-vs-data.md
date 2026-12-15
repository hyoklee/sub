# Concept: paper vs data (running list)

The full report is [../doc/sub_key_findings.md](../doc/sub_key_findings.md).
Every number comes from [../src/ref/sub_verify.py](../src/ref/sub_verify.py)
→ [../bench/sub/results/reference_verify.json](../bench/sub/results/reference_verify.json),
and is identical when read from the files or from clio-core.

## Reproduced

- **Shapes and dtypes:** X 74,771 × 250 × 100 float64; y float64;
  datetimes S26; ship_info S50 / float32 / float32. All are aligned on
  74,771.
- **Dates:** 16–25 June 2023 UTC.
- **Segment:** 14,702.4 → 17,254.9 m.
- **Eq. 1 bands:** they equal fbands.csv.
- **Values:** X ≥ 0, with no NaN or Inf.
- **§4.3 ranges:** all six environmental ranges and the four "maximum on
  day" statements.
- **Table 3:** classification within 0.5 points; global MAE 3.6–5.0% lower;
  the NC trend holds
  ([concept-xgboost-baseline.md](concept-xgboost-baseline.md)).

## Inconsistencies

| # | Claim | Data | Page |
|---|---|---|---|
| I-1 | 22,347 vs 52,424 at 1,000 m (§2.5) | **24,250 vs 50,521**; the paper's count matches ~910 m | [labels](concept-labels-and-ship-info.md) |
| I-2 | channels 59–61 "forced to zero" (§3, README) | not zero in **862** windows: 161 at hourly rollovers + 5 runs | [noisy channels](concept-noisy-channels.md) |
| I-3 | "ten days of continuous recording"; folds are "k equal parts" | **228.3 h**, **20.0 h hole** on 21–22 June; folds 2,464–8,616 windows | [time and folds](concept-time-and-folds.md) |
| I-4 | up to 8,640 windows per day (README) | **359 per hour**, **8,616 per day**; 9/11 s jitter in 252 steps | [time and folds](concept-time-and-folds.md) |
| I-5 | analysis range 4–100 Hz (paper) / 4–98 Hz (README) | bands end at **96.95 Hz** | [bands](concept-frequency-bands.md) |
| I-6 | 49–51 Hz excluded | **47.58–52.21 Hz** excluded (4.63 Hz) | [bands](concept-frequency-bands.md) |
| I-7 | 2,554 m (abstract) / 2,553 m (§2.5) | 250 × 10.21 = **2,552.5 m**; 17,255 m is the start of channel 1690 | [Zenodo record](source-zenodo-record.md) |
| I-8 | ship_info: type, length, beam | "Fishing vessel" / "Fishing Vessel" split; "Law enforcment"; **2,198** NaN; a 601 m vessel | [labels](concept-labels-and-ship-info.md) |
| I-9 | Table 3 "below-1000 m MAE" | reproduced only by a regressor trained on < 1 km windows; the unrestricted model errs by **421–676 m** there | [XGBoost](concept-xgboost-baseline.md) |
| I-10 | vessel labels (§2.3) | recreational craft are 0.1% of near-cable windows ("Pleasure Craft" never occurs) but 24–33% of June 2023 vessel time offshore Zeebrugge in VLIZ OpenAIS; fishing 1.9% vs 4–13%. `y` behaves like distance to the nearest *commercial or large* vessel | [AIS check](concept-ais-check.md) |

## Not in the paper

- **Trivial classifier:** constant "no vessel" scores 67.6% accuracy.
- **Packaging:** gzip saves 5.6% of X but costs about 90 s per full read.
  The chunks are 1169 × 8 × 4.
- **Single-bin bands:** six bands hold one FFT bin.
- **Hardest fold:** 22 June, the short day after the hole, is the worst
  fold at every NC.

## Not checkable

AIS interpolation, §4.2 passages (MMSI withheld), Fig. 3 and 4 over the
whole cable, §4.3 hypothesis tests (hourly data withheld), and raw strain.

## Found by agents

13 of 50 agent runs scored
([concept-alcf-models.md](concept-alcf-models.md)). Independently, from the
data:
- I-1, class counts 24,250 / 50,521: 11 runs;
- I-2, channels 59–61 non-zero, and I-3, the 20 h hole: 7 runs each;
- I-4, steps or 8,616 per day, and I-5, 96.95 Hz: 6 each;
- I-8, ship_info: 3 runs;
- I-6, the notch: 2 runs;
- Table 3 reproduced, not quoted: 8 runs.

Only muse-spark-bf16 on Minerva (with clio-core) found all eight. The
answers were scored by regex against this list. They were not read in
full for findings beyond it.
