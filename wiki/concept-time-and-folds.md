# Concept: time coverage, the 10 s grid and the day-wise folds

**Paper.**
- §2.1 and the abstract describe a "ten-day continuous recording",
  16–25 June 2023.
- Windows are non-overlapping 10 s windows (§2.6).
- §4.1 uses day-wise 10-fold CV, saying "the dataset is divided into k
  equal parts (folds)".
- The README says up to 8,640 windows per complete day.

**Data** ([../src/ref/sub_verify.py](../src/ref/sub_verify.py) `time` →
[../bench/sub/results/reference_verify.json](../bench/sub/results/reference_verify.json)):
- **Span:** `2023-06-16 02:00:08` to `2023-06-25 14:18:24` UTC, 228.3 h,
  not 240.
  - Day 1 starts at 02:00 and the last day ends at 14:18.
- **A 20.0 h hole:** no window from 2023-06-21 21:06:18 to
  2023-06-22 17:07:40 (a 72,082 s step).
  - 22 June has only **2,464** windows.
- **One window lost every hour:** 207 of the 210 recorded hours hold
  exactly **359** windows, never 360.
  - So a complete day has **8,616** windows, not 8,640.
  - The loss is a single 19–21 s step at minute :06 (139 times) or :09
    (68 times) of the hour, never at the hour boundary itself. The raw data
    apparently came in hourly files that rolled over at ~:06 or ~:09, and
    one window was lost at each rollover.
- **Steps:**
  - 74,307 of the 74,770 steps are 10 s;
  - 207 are 19–21 s, the hourly losses above;
  - 126 are 9 s and 126 are 11 s (the window phase drifts by ±1 s);
  - plus 7, 24 and 53 s, and the 20 h hole.
  - 7,419 windows are missing in all: 7,207 in the hole, 207 hourly and 5
    elsewhere.
- **Phase:** seconds mod 10 is 8 for 49,008 windows, 4 for 24,465, 7 for
  938 and 0 for 360. The grid restarts at a different phase after some
  gaps.

**Folds (windows per UTC day):**

| 06-16 | 06-17 | 06-18 | 06-19 | 06-20 | 06-21 | 06-22 | 06-23 | 06-24 | 06-25 |
|---|---|---|---|---|---|---|---|---|---|
| 7,898 | 8,616 | 8,616 | 8,616 | 8,616 | 7,577 | **2,464** | 8,616 | 8,616 | 5,136 |

The folds are not "k equal parts": the smallest is 29% of the largest. A
per-fold average weights 22 June's 2,464 windows the same as a full day's
8,616.

**Verdict:** "ten-day continuous recording" is **not reproduced**. The data
holds 9.5 calendar days with a 20 h hole. The README's 8,640 per day is also
**not reproduced**: the maximum is 8,616.

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md),
[concept-xgboost-baseline.md](concept-xgboost-baseline.md),
[concept-noisy-channels.md](concept-noisy-channels.md) (it shares the
hourly-file structure).
