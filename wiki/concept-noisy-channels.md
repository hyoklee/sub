# Concept: the noisy channels 59, 60, 61

**Paper (§3) and README.** Three sensors, indices 59, 60 and 61 of `X`,
"consistently exhibited high noise levels and have been forced to zero in
the raw data". The README recommends `np.delete(X, [59, 60, 61], axis=1)`.

**Data** ([../src/ref/sub_verify.py](../src/ref/sub_verify.py) `values`):
- `X` holds 22,172,700 zeros, all in channels 59–61. Every other channel is
  non-zero everywhere.
- Channels 59–61 are zero in **73,909** windows (98.85%), but **not in
  862** (1.15%).
  - In those 862 windows they carry ordinary energy: their mean is 1.0004×
    that of channels 56–58 and 62–64.
  - Nothing marks those windows as different.
- **Structure of the 862 windows:**
  - **161 isolated windows**, nearly all at the hourly file rollover: 6:38
    past the hour (109 times) or 9:44 past (52 times). These are the same
    minutes where one window per hour is lost
    ([concept-time-and-folds.md](concept-time-and-folds.md)). The first
    window after a rollover escaped the zeroing;
  - **5 runs:** 272 windows from 2023-06-16 03:21:18, 87 from 06-16
    07:51:58, 29 from 06-17 07:01:48, 298 from 06-18 10:16:58 and 13 from
    06-21 06:04:18.
- So the zeroing ran per hourly raw file. It missed the first window of
  many files, and five longer stretches.

**Consequences.**
- Dropping 59–61, as the README advises, is safe.
- A model that keeps them sees a feature that is zero 98.85% of the time
  and normal otherwise, which is a spurious cue.
- An `all-zero channel` check (`not X[:, c].any()`) finds **no** zero
  channel. That is how this was first noticed.

**Verdict:** "forced to zero" is **not reproduced** for 862 windows.

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md).
