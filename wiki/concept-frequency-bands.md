# Concept: the 100 frequency bands (Eq. 1, fbands.csv)

**Paper (§2.6).**
- Analysis range 4–100 Hz.
- N0 = 104 log-spaced intervals with f_i = 4·(100/4)^(i/104).
- Bands overlapping the "nominal 49–51 Hz" interval are dropped, plus "the
  highest-frequency band overlapping the nominal 98–100 Hz interval",
  leaving 100.
- The README says "the analyzed frequency range extends from 4 Hz to 98 Hz",
  with 49–51 Hz excluded.

**Data** (`misc.zip/misc/fbands.csv`, 100 rows of [low, high] Hz;
[../src/ref/sub_verify.py](../src/ref/sub_verify.py) `bands`):
- `fbands.csv` equals Eq. 1 exactly once Eq. 1's intervals 80, 81 and 82 and
  interval 103 are dropped. **Eq. 1 is reproduced.**
- **The notch is 4.6 Hz wide:** the bands jump from 47.577 Hz to 52.206 Hz.
  - Dropping every interval that *overlaps* 49–51 removes 47.58–52.21 Hz,
    not 49–51 Hz.
- **The top edge is 96.95 Hz**, so the bands cover 4–96.95 Hz.
  - The dropped top interval is 96.95–100 Hz.
  - Neither the paper's 100 Hz nor the README's 98 Hz is the actual upper
    limit.
- **Resolution:** at Δf = 0.1 Hz, the bands hold 1–30 FFT bins (half-open).
  Six low bands (1, 2, 4, 6, 8 and 11, 4.13–5.80 Hz) hold a single bin,
  so those features are one squared FFT coefficient each.

**Verdicts:**
- Eq. 1 and fbands.csv: reproduced;
- "4–100 Hz" (paper) and "4–98 Hz" (README): **not reproduced** (4–96.95 Hz);
- "49–51 Hz excluded": **understated** (47.58–52.21 Hz excluded).

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md).
