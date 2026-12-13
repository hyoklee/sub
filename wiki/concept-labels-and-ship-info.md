# Concept: distance labels, class balance and ship_info

**Paper.**
- `y` is the closest-vessel distance in metres (§2.7, §3).
- §2.5: at the 1,000 m threshold the segment has 22,347 "vessel-nearby" vs
  52,424 "no-vessel-nearby" windows.
- §3: `ship_info` holds each window's vessel type, length and beam.

**Data** ([../src/ref/sub_verify.py](../src/ref/sub_verify.py) `labels`,
`ship_info`):
- `y` ranges over 13.35–9,127.73 m, median 1,722.43 m, with no NaN.
- **At 1,000 m: 24,250 nearby vs 50,521 far.** The result is the same with
  `<=` and `<`, since no `y` equals 1,000.
  - That is 1,903 more nearby windows than the paper says.
  - The paper's 22,347 is what a threshold of **~910 m** gives.
  - Its sum, 22,347 + 52,424 = 74,771, matches the data, so the paper's
    split is of these windows, under another threshold or an earlier label
    version.
- The majority class, "far", is 67.57% of windows. A constant "no vessel"
  classifier has 67.6% accuracy.
- **`ship_info/type`** has 33 strings:
  - "Fishing vessel" (1,788) and "Fishing Vessel" (902) are separate
    categories that differ only in case;
  - "Law enforcment" is misspelled;
  - "Unknown" (2,536) and "Other type" (311) are placeholders.
- **`length` and `beam`** are NaN in the same 2,198 windows (2.9%).
  Otherwise length is 12–601 m and beam 4–59 m. A 601 m length is longer
  than any ship, so it is probably an AIS error.

**Verdicts:**
- class counts: **not reproduced** (24,250 / 50,521, not 22,347 / 52,424);
- ship_info alignment and shape: reproduced, with the data-quality notes
  above.

Related: [concept-xgboost-baseline.md](concept-xgboost-baseline.md),
[concept-paper-vs-data.md](concept-paper-vs-data.md).
