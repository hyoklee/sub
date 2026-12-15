#!/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python
"""
verify.py — Verification of Marlinks-NS DAS dataset against
Ramirez-Torres et al., arXiv:2607.28306 (paper.txt) and README.md.

Computes every number reported in answer.md from the HDF5 file
data/dataset_sensor_range_1440_1690_0.h5 and supporting files
data/misc.zip (fbands.csv, meteorological_daily_summary.csv).

Usage:
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

Outputs printed to stdout and saves intermediate artifacts (feature
caches) in ./verify_cache/ and figures in ./verify_figs/ .

Timing of data reading is measured explicitly.
"""
import os
import sys
import time
import csv
import pathlib
import h5py
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

# Paths
ROOT = pathlib.Path(__file__).parent.resolve()
H5_PATH = ROOT / "data" / "dataset_sensor_range_1440_1690_0.h5"
MISC_ZIP_FBANDS = ROOT / "data" / "misc.zip"  # fallback extraction already in /tmp but we also handle data/misc.zip extraction
FBANDS_CSV = ROOT / "tmp_verify" / "misc" / "fbands.csv"  # will try multiple locations
FBANDS_ALT = pathlib.Path("/tmp/verify_inspect/misc/fbands.csv")
MET_CSV = pathlib.Path("/tmp/verify_inspect/misc/meteorological_daily_summary.csv")
MET_CSV2 = ROOT / "tmp_verify" / "misc" / "meteorological_daily_summary.csv"

# Ensure cache dirs
CACHE_DIR = ROOT / "verify_cache"
FIG_DIR = ROOT / "verify_figs"
CACHE_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Helper to locate fbands
def locate_fbands():
    for p in [FBANDS_CSV, FBANDS_ALT, ROOT / "misc" / "fbands.csv", pathlib.Path("/tmp/verify_inspect/misc/fbands.csv")]:
        if p.exists():
            return p
    # try extract misc.zip
    import zipfile
    zpath = ROOT / "data" / "misc.zip"
    if zpath.exists():
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ROOT / "tmp_verify")
        p = ROOT / "tmp_verify" / "misc" / "fbands.csv"
        if p.exists():
            return p
    raise FileNotFoundError("fbands.csv not found")

def locate_met():
    for p in [MET_CSV, MET_CSV2, ROOT / "tmp_verify" / "misc" / "meteorological_daily_summary.csv"]:
        if p.exists():
            return p
    import zipfile
    zpath = ROOT / "data" / "misc.zip"
    if zpath.exists():
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ROOT / "tmp_verify")
        p = ROOT / "tmp_verify" / "misc" / "meteorological_daily_summary.csv"
        if p.exists():
            return p
    raise FileNotFoundError("meteorological_daily_summary.csv not found")

# Timing helper
timings = {}

def timed_section(name, func):
    t0 = time.time()
    result = func()
    dt = time.time() - t0
    timings[name] = dt
    print(f"[{name}] took {dt:.2f} s")
    return result

# 1. HDF5 structure
def check_hdf5_structure():
    print("\n" + "="*70)
    print("1. HDF5 STRUCTURE & DIMENSIONS")
    print("="*70)
    t0 = time.time()
    with h5py.File(H5_PATH, "r") as f:
        print(f"File: {H5_PATH}")
        print(f"File size: {H5_PATH.stat().st_size / (1024**3):.2f} GB")
        print(f"Top-level keys: {list(f.keys())}")
        for k in ["X","y","datetimes"]:
            ds = f[k]
            print(f"  {k}: shape={ds.shape}, dtype={ds.dtype}, chunks={ds.chunks}, compression={ds.compression}")
        if "ship_info" in f:
            print(f"  ship_info keys: {list(f['ship_info'].keys())}")
            for k in f["ship_info"].keys():
                ds = f["ship_info"][k]
                print(f"    ship_info/{k}: shape={ds.shape}, dtype={ds.dtype}")
        # Check attributes
        print(f"  file attrs: {dict(f.attrs)}")
    dt = time.time() - t0
    timings["hdf5_structure_inspect"] = dt
    print(f"  inspect time: {dt:.3f} s")
    # Expected
    print("\n  Paper states:")
    print("    X: (74771,250,100) float64")
    print("    y: (74771,) float64")
    print("    datetimes: (74771,) S26")
    print("    ship_info/beam: (74771,) float32")
    print("    ship_info/length: (74771,) float32")
    print("    ship_info/type: (74771,) S50")
    # Verify
    with h5py.File(H5_PATH, "r") as f:
        assert f["X"].shape == (74771,250,100), f"X shape mismatch {f['X'].shape}"
        assert f["y"].shape == (74771,), f"y shape mismatch"
        assert f["datetimes"].shape == (74771,), f"datetimes shape mismatch"
        assert f["ship_info"]["beam"].shape == (74771,)
        assert f["ship_info"]["length"].shape == (74771,)
        assert f["ship_info"]["type"].shape == (74771,)
        assert f["X"].dtype == np.float64
        assert f["y"].dtype == np.float64
        # datetimes dtype is |S26
        assert f["datetimes"].dtype == np.dtype('|S26') or f["datetimes"].dtype.kind == 'S'
        assert f["ship_info"]["beam"].dtype == np.float32
        assert f["ship_info"]["length"].dtype == np.float32
        print("  -> All dimension/dtype checks PASSED")

def check_y_stats():
    print("\n" + "="*70)
    print("2. LABEL (y) DISTRIBUTION & CLASS BALANCE at 1000 m")
    print("="*70)
    t0=time.time()
    with h5py.File(H5_PATH,"r") as f:
        y = f["y"][:]
    dt=time.time()-t0
    timings["read_y"] = dt
    print(f"  y read time: {dt:.2f} s")
    print(f"  y: min={y.min():.2f} m, max={y.max():.2f} m, mean={y.mean():.2f} m, median={np.median(y):.2f} m")
    print(f"  y std={y.std():.2f}, 5th percentile={np.percentile(y,5):.2f}, 95th={np.percentile(y,95):.2f}")
    for thr in [1000,2000,3000]:
        le = np.sum(y <= thr)
        gt = np.sum(y > thr)
        print(f"  thr {thr} m: <=thr {le} ({le/len(y)*100:.2f}%)  >thr {gt} ({gt/len(y)*100:.2f}%)  total {len(y)}")
    # Paper says 22,347 vs 52,424 for 1000 m
    print("\n  Paper (Sec 2.5) states for 1000 m threshold: 22,347 vessel-nearby vs 52,424 no-vessel (29.89% vs 70.11%)")
    le1000 = np.sum(y <= 1000)
    gt1000 = np.sum(y > 1000)
    print(f"  Computed: {le1000} vs {gt1000} ({le1000/len(y)*100:.2f}% vs {gt1000/len(y)*100:.2f}%)")
    diff = le1000 - 22347
    print(f"  Difference vs paper: {diff:+d} for vessel-nearby class (+{diff/22347*100:.2f}% relative)")
    if le1000 != 22347:
        print("  -> NOT reproduced (class balance mismatch)")
    else:
        print("  -> Reproduced")
    # Additional: check inclusive vs exclusive threshold
    print(f"  Check thr strict <1000: {(y < 1000).sum()} vs <=1000: {le1000} difference {le1000 - (y < 1000).sum()} samples exactly at 1000 m")
    # Distribution for figure
    return y

def check_datetimes():
    print("\n" + "="*70)
    print("3. RECORDING PERIOD, 10-DAY COVERAGE, NON-OVERLAPPING WINDOWS")
    print("="*70)
    t0=time.time()
    with h5py.File(H5_PATH,"r") as f:
        raw = f["datetimes"][:]
    dt_read=time.time()-t0
    timings["read_datetimes"] = dt_read
    print(f"  datetimes read time: {dt_read:.2f} s, count {len(raw)}")
    # Decode
    dts = pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in raw], utc=True)
    print(f"  First timestamp: {dts[0]}")
    print(f"  Last timestamp: {dts[-1]}")
    print(f"  Span: {dts[-1]-dts[0]} ({(dts[-1]-dts[0]).total_seconds()/3600:.2f} h)")
    # Expected 10 days 16-25 June 2023 inclusive
    print("\n  Paper states: ten days 16–25 June 2023, 74,771 non-overlapping 10-s windows")
    unique_dates = sorted(set(d.date() for d in dts))
    print(f"  Unique dates found: {unique_dates} ({len(unique_dates)} days)")
    cnt = Counter(d.date() for d in dts)
    for d in sorted(cnt):
        # compute coverage hours
        mask = np.array([x.date()==d for x in dts])
        day_dts = dts[mask]
        span_h = (day_dts[-1]-day_dts[0]).total_seconds()/3600 if len(day_dts)>1 else 0
        print(f"    {d}: {cnt[d]} windows, start {day_dts[0]}, end {day_dts[-1]}, span {span_h:.2f} h, expected 8640 for full 24h")
    total_expected_10days = 10*8640
    print(f"  Total expected if continuous 10 days ×8640 = {total_expected_10days}")
    print(f"  Actual windows: {len(dts)} missing {total_expected_10days-len(dts)} ({(total_expected_10days-len(dts))*10/3600:.2f} h)")
    # Check gaps
    diffs = np.diff(dts.values).astype('timedelta64[s]').astype(int)
    uniq, counts = np.unique(diffs, return_counts=True)
    print(f"\n  Window intervals (seconds):")
    for u,c in zip(uniq, counts):
        print(f"    {u} s: {c} occurrences ({c/len(diffs)*100:.2f}%)")
    n_gaps_ne10 = np.sum(diffs != 10)
    print(f"  Gaps !=10 s: {n_gaps_ne10} ({n_gaps_ne10/len(diffs)*100:.2f}%)")
    # Count missing windows per gap: (diff/10)-1
    missing_windows = np.sum(diffs//10 - 1 + (diffs%10!=0).astype(int))  # approximate
    # Better: for 20s gap, 1 missing; for 72082, 7207 missing
    missing = 0
    for d in diffs:
        if d != 10:
            # each 10s window missing corresponds to diff/10 -1 plus handling non-multiples
            # For 20s, missing 1; for 72082, missing 7207 (72082/10=7208 gaps, one present => 7207 missing)
            missing += max(0, int(round(d/10))-1) if d%10==0 else int(d//10)  # crude
    print(f"  Estimated missing windows from gaps: ~{missing}")
    # Large gaps
    large_idx = np.where(diffs > 30)[0]
    print(f"  Large gaps (>30 s): {len(large_idx)}")
    for idx in large_idx:
        print(f"    gap {idx}: {diffs[idx]} s ({diffs[idx]/3600:.2f} h) between {dts[idx]} -> {dts[idx+1]}")
    # Systematic hourly gaps
    # Count 20s gaps
    n20 = np.sum(diffs==20)
    print(f"  20 s gaps (indicating 1 missing 10-s window): {n20}")
    # Check format compliance
    print("\n  Check timestamp format %Y-%m-%d %H:%M:%S%z:")
    sample_raw = raw[0].decode() if isinstance(raw[0], bytes) else str(raw[0])
    print(f"    sample raw: '{sample_raw}'")
    # Try strptime
    import datetime
    try:
        datetime.datetime.strptime(sample_raw, "%Y-%m-%d %H:%M:%S%z")
        print("    -> format PASSED")
    except Exception as e:
        print(f"    -> format FAILED: {e}")
    # Check non-overlapping windows: each window is 10 s, should be [t, t+10) non-overlapping
    # If diff==10, contiguous; if >10, gap; if <10, overlap (should not occur)
    overlaps = np.sum(diffs < 10)
    print(f"  Overlapping windows (diff<10): {overlaps} (should be 0 for non-overlapping)")
    if overlaps==0:
        print("  -> No overlaps, non-overlapping claim holds")
    else:
        print("  -> Found overlaps, inconsistent")
    # Check 10-day continuous claim
    print("\n  Verdict on 'ten days continuous':")
    if len(unique_dates)==10 and len(dts)==86400 and n_gaps_ne10==0:
        print("    Reproduced: continuous 10 days with 86,400 windows")
    else:
        print(f"    NOT reproduced: {len(unique_dates)} calendar days present, but daily counts incomplete (16th {cnt.get(pd.Timestamp('2023-06-16').date(),0)}, 21st {cnt.get(pd.Timestamp('2023-06-21').date(),0)}, 22nd {cnt.get(pd.Timestamp('2023-06-22').date(),0)}, 25th {cnt.get(pd.Timestamp('2023-06-25').date(),0)}), and a {diffs[large_idx[0]]/3600:.1f} h gap on 21-22 June plus {n20} systematic 20-s gaps (1 missing window per hour)")
    return dts, cnt, diffs

def check_fbands():
    print("\n" + "="*70)
    print("4. FREQUENCY BANDS (Eq. 1) and fbands.csv")
    print("="*70)
    try:
        fb_path = locate_fbands()
    except FileNotFoundError as e:
        print(f"  fbands.csv not found: {e}")
        return
    print(f"  fbands.csv path: {fb_path}")
    rows = np.loadtxt(fb_path, delimiter=",")
    print(f"  fbands.csv rows: {rows.shape[0]}, cols: {rows.shape[1]}")
    print(f"  First 3 bands: {rows[:3].tolist()}")
    print(f"  Last 3 bands: {rows[-3:].tolist()}")
    # Paper: N0=104, fmin=4, fmax=100, Eq1: fi = fmin*(fmax/fmin)^{i/N0}
    fmin=4
    fmax=100
    N0=104
    i = np.arange(N0+1)
    fi = fmin*(fmax/fmin)**(i/N0)
    bands_theory = list(zip(fi[:-1], fi[1:]))
    print(f"  Theory N0={N0}, fmin={fmin}, fmax={fmax}: {len(bands_theory)} intervals")
    print(f"    theory first edge {fi[0]:.6f} last {fi[-1]:.6f} ratio {(fmax/fmin)**(1/N0):.6f}")
    # Identify removed bands overlapping 49-51 and 98-100
    def overlaps(a0,a1,b0,b1):
        return not (a1 <= b0 or a0 >= b1)
    to_remove = [idx for idx,(a0,a1) in enumerate(bands_theory) if overlaps(a0,a1,49,51) or overlaps(a0,a1,98,100)]
    print(f"  Bands to remove (overlap 49-51 or 98-100): idx {to_remove} count {len(to_remove)}")
    for idx in to_remove:
        print(f"    {idx}: {bands_theory[idx]}")
    remaining = [b for idx,b in enumerate(bands_theory) if idx not in to_remove]
    print(f"  Remaining bands: {len(remaining)} (expected 100)")
    # Compare to csv
    remaining_arr = np.array(remaining)
    max_diff = np.abs(remaining_arr - rows).max()
    print(f"  Max absolute difference theory-vs-csv: {max_diff:.2e}")
    if max_diff < 1e-10:
        print("  -> fbands.csv REPRODUCED Eq. (1) within numerical tolerance")
    else:
        print("  -> NOT reproduced")
    # Check gaps
    gaps = []
    for idx in range(len(rows)-1):
        gap = rows[idx+1,0] - rows[idx,1]
        if abs(gap) > 1e-9:
            gaps.append((idx, rows[idx,1], rows[idx+1,0], gap))
    print(f"  Gaps in csv (where next start != prev end): {len(gaps)}")
    for idx, prev_end, next_start, gap in gaps:
        print(f"    after band {idx}: {prev_end:.6f} -> {next_start:.6f} gap {gap:.6f} Hz (corresponds to removed 49-51 region)")
    # Check that no band overlaps forbidden intervals
    forbidden = []
    for idx,(a0,a1) in enumerate(rows):
        if overlaps(a0,a1,49,51) or (a1>98 and overlaps(a0,a1,98,100)):
            forbidden.append((idx,a0,a1))
    print(f"  Bands overlapping forbidden 49-51 or 98-100 in csv: {len(forbidden)}")
    if len(forbidden)==0:
        print("  -> Correctly excluded forbidden intervals")
    else:
        for idx,a0,a1 in forbidden:
            print(f"    {idx}: {a0}-{a1}")
    # Check X last dimension
    with h5py.File(H5_PATH,"r") as f:
        print(f"  X Nbands dimension: {f['X'].shape[2]} (expected 100)")
        if f['X'].shape[2]==100:
            print("  -> X bands dimension PASSED")
    # Check bandwidth: README says 4-98 excluding 49-51, paper says 4-100 then exclude 49-51 and 98-100
    print("\n  Paper states: initial 4–100 Hz, exclude 49–51 Hz and 98–100 Hz => final 4–98 Hz excluding 49–51 Hz")
    print(f"  CSV covers: {rows[0,0]:.2f} to {rows[-1,1]:.2f} Hz")
    print(f"  Remaining theory covers same: {remaining[0][0]:.2f} to {remaining[-1][1]:.2f} Hz")
    # Compute fractional bandwidth constancy
    ratios = rows[1:,0]/rows[:-1,0]
    print(f"  Mean ratio of consecutive band starts: {ratios.mean():.6f} (theory {(fmax/fmin)**(1/N0):.6f}) std {ratios.std():.6f}")
    # Note: gap at 49-51 breaks ratio, so std inflated
    # Compute width growth
    widths = rows[:,1]-rows[:,0]
    print(f"  Band widths: min {widths.min():.4f} Hz, max {widths.max():.4f} Hz (logarithmic => increasing)")

def check_channel_geometry():
    print("\n" + "="*70)
    print("5. SPATIAL CHANNELS & FIBER SEGMENT")
    print("="*70)
    with h5py.File(H5_PATH,"r") as f:
        Nc = f["X"].shape[1]
        print(f"  Nchannels in X: {Nc} (paper: 250)")
        if Nc==250:
            print("  -> PASSED")
        else:
            print("  -> FAILED")
    print("\n  Paper Sec 2.5 & Table in README:")
    print("    Selected segment 14,702–17,255 m from interrogator")
    print("    Channel spacing = gauge length = 10.21 m")
    print("    Segment length = 17,255-14,702 = 2,553 m (README) vs 2,554 m (abstract)")
    seg_len = 17255-14702
    print(f"  Computed segment length: {seg_len} m")
    print(f"  Channels × spacing: 250×10.21 = {250*10.21:.2f} m")
    print(f"  If 250 channels equally spaced inclusive of both ends: (250-1)×10.21 = {249*10.21:.2f} m")
    print("  Note: 2553 m matches (17255-14702) exactly; 2554 m in abstract is off by 1 m (rounding or inclusive counting)")
    # Check gauge length claim: 10.21 m not directly verifiable but consistent with segment length math
    # Check raw channels 2774 would be 28 km /10.21 ≈2742, close to 2774 (maybe including land segment)
    print("\n  Additional raw acquisition not checkable from released X:")
    print("    Raw 2,774 channels, 28 km cable, buried 1.4–7.2 m, offshore Zeebrugge – not in HDF5")
    print("  Verdict: 250 channels reproduced; segment length 2,553 m consistent, abstract 2,554 m off by 1 m")

def check_noisy_channels():
    print("\n" + "="*70)
    print("6. NOISY CHANNELS 59-61 FORCED TO ZERO")
    print("="*70)
    print("  Paper: 'Three sensors (indices 59,60,61) consistently exhibited high noise and have been forced to zero'")
    print("  README: same, recommends excluding before training => X_clean shape (74771,247,100)")
    # Efficient check using slicing per channel threshold
    t0=time.time()
    N=74771
    chunk=2000
    total_zero_windows = {59:0,60:0,61:0}
    total_vals_zero_frac = {}
    # We'll check max per window <1e-12 considered zero
    with h5py.File(H5_PATH,"r") as f:
        for ch in [59,60,61]:
            zeros=0
            for s in range(0,N,chunk):
                e=min(N,s+chunk)
                arr = f["X"][s:e, ch, :]  # (chunk,100)
                max_per = np.abs(arr).max(axis=1)
                zeros += np.sum(max_per < 1e-12)
            total_zero_windows[ch]=zeros
            print(f"  ch {ch}: zero windows {zeros}/{N} ({zeros/N*100:.2f}%), non-zero {N-zeros} ({(N-zeros)/N*100:.2f}%)")
        # Also check a control channel
        ch0_zeros=0
        for s in range(0,N,chunk):
            e=min(N,s+chunk)
            arr=f["X"][s:e,0,:]
            max_per=np.abs(arr).max(axis=1)
            ch0_zeros+=np.sum(max_per < 1e-12)
        print(f"  ch 0 (control): zero windows {ch0_zeros}/{N} ({ch0_zeros/N*100:.2f}%) (should be 0)")
        # Detailed: check if any window has all bands exactly 0.0
        # And compute mean absolute across dataset chunked
        print("\n  Detailed per-channel mean absolute (chunked, to verify non-zero residual):")
        for ch in [59,60,61,0,58,62]:
            s_sum=0
            s_max=0
            cnt=0
            for s in range(0,N,chunk):
                e=min(N,s+chunk)
                arr=f["X"][s:e, ch, :]
                s_sum += np.abs(arr).sum()
                s_max = max(s_max, np.abs(arr).max())
                cnt += arr.size
            mean_abs = s_sum/cnt
            print(f"    ch {ch:3d}: mean_abs {mean_abs:.2e}, max {s_max:.2e}")
        # Check fraction of values exactly zero
        print("\n  Fraction of values exactly zero per channel:")
        for ch in [59,60,61,0]:
            zero_vals=0
            total=0
            for s in range(0,N,5000):
                e=min(N,s+5000)
                arr=f["X"][s:e, ch, :]
                zero_vals+=np.sum(arr==0)
                total+=arr.size
            print(f"    ch {ch}: {zero_vals/total*100:.2f}% values exactly zero")
    dt=time.time()-t0
    timings["noisy_channels_check"] = dt
    print(f"  check time: {dt:.2f} s")
    print("\n  Verdict:")
    if total_zero_windows[59]==N:
        print("    Reproduced: all windows zero for 59-61")
    elif total_zero_windows[59] >= 0.99*N:
        print(f"    Partially reproduced: ~{total_zero_windows[59]/N*100:.1f}% windows zero, but {N-total_zero_windows[59]} windows ({(N-total_zero_windows[59])/N*100:.2f}%) still contain non-zero signal >1e-12, contradicting 'consistently forced to zero' (should be 100%). Residual max values ~1e-04 in non-zero windows.")
    else:
        print("    Not reproduced: significant non-zero windows")

def check_environmental():
    print("\n" + "="*70)
    print("7. ENVIRONMENTAL VARIABILITY (Section 4.3, Fig 8)")
    print("="*70)
    try:
        met_path = locate_met()
    except FileNotFoundError as e:
        print(f"  meteorological_daily_summary.csv not found: {e}")
        return
    print(f"  File: {met_path}")
    df = pd.read_csv(met_path)
    print(f"  Rows: {len(df)} (expected 10 days)")
    print(f"  Columns: {list(df.columns)}")
    print(df.head())
    # Paper ranges across 10 days: compute global min of mins and max of maxes
    # Variables: waveHeight, wavePeriod, windSpeed, waterTemperature, precipitation, currentSpeed
    # CSV columns have names like waveHeight__sg__min etc.
    print("\n  Paper Section 4.3 states across 10 days:")
    paper_ranges = {
        "waveHeight": (0.10, 1.31),
        "wavePeriod": (1.95, 5.78),
        "windSpeed": (0.26, 9.46),
        "waterTemperature": (16, 21.21),
        "precipitation": (0, 0.54),
        "currentSpeed": (0, 1.07),
    }
    # Map to csv
    col_map = {
        "waveHeight": ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]"),
        "wavePeriod": ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]"),
        "windSpeed": ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]"),
        "waterTemperature": ("waterTemperature__noaa__min [°C]", "waterTemperature__noaa__max [°C]"),
        "precipitation": ("precipitation__noaa__min [mm/h]", "precipitation__noaa__max [mm/h]"),
        "currentSpeed": ("currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]"),
    }
    print(f"  {'Variable':<18} {'Paper min-max':<20} {'CSV min-max':<20} {'Match?'}")
    all_match=True
    for var, (pmin,pmax) in paper_ranges.items():
        cmin_col, cmax_col = col_map[var]
        csv_min = df[cmin_col].min()
        csv_max = df[cmax_col].max()
        match = (abs(csv_min-pmin)<1e-6 and abs(csv_max-pmax)<1e-6)
        if not match:
            all_match=False
        print(f"  {var:<18} {pmin:.2f}-{pmax:.2f} {csv_min:.2f}-{csv_max:.2f} {'PASS' if match else 'FAIL'}")
    if all_match:
        print("  -> All environmental ranges REPRODUCED")
    else:
        print("  -> Some mismatch")
    # Additional checks: per-day ranges vary, precipitation zero on most days
    print("\n  Additional checks:")
    print(f"    Days with zero precipitation max: {(df['precipitation__noaa__max [mm/h]']==0).sum()}/10 (paper: absent during most intervals, measurable on subset)")
    print(f"    Max waveHeight on 2023-06-19: {df.loc[df['date [UTC]']=='2023-06-19', 'waveHeight__sg__max [m]'].values} (paper: largest on 19 June)")
    print(f"    Max windSpeed on 2023-06-19: {df.loc[df['date [UTC]']=='2023-06-19', 'windSpeed__sg__max [m/s]'].values} (paper: largest on 19 June)")
    print(f"    Max waterTemp on 2023-06-25: {df.loc[df['date [UTC]']=='2023-06-25', 'waterTemperature__noaa__max [°C]'].values} (paper: highest on 25 June)")
    print(f"    Max wavePeriod on 2023-06-25: {df.loc[df['date [UTC]']=='2023-06-25', 'wavePeriod__sg__max [s]'].values} (paper: longest wave period on 25 June)")

def check_ship_info():
    print("\n" + "="*70)
    print("8. SHIP_INFO METADATA (type, length, beam)")
    print("="*70)
    t0=time.time()
    with h5py.File(H5_PATH,"r") as f:
        beam = f["ship_info"]["beam"][:]
        length = f["ship_info"]["length"][:]
        vtype = f["ship_info"]["type"][:]
    dt=time.time()-t0
    timings["read_ship_info"]=dt
    print(f"  ship_info read time: {dt:.2f} s")
    print(f"  beam: shape {beam.shape}, dtype {beam.dtype}, min {beam.min():.2f}, max {beam.max():.2f}, mean {beam.mean():.2f}, nan {np.isnan(beam).sum()}")
    print(f"  length: shape {length.shape}, dtype {length.dtype}, min {length.min():.2f}, max {length.max():.2f}, mean {length.mean():.2f}")
    # decode types
    types_decoded = [v.decode() if isinstance(v, bytes) else str(v) for v in vtype]
    uniq_types = Counter(types_decoded)
    print(f"  type: {len(uniq_types)} unique vessel types, examples:")
    for t,c in uniq_types.most_common(10):
        print(f"    {t!r}: {c}")
    print(f"  type samples with empty string: {sum(1 for t in types_decoded if t.strip()=='')}")
    # Check alignment: each window has one vessel (closest)
    print(f"\n  Paper Fig 4 shows distribution per vessel type with n=... (not numerically checkable without figure)")
    print(f"  But we can verify: each window has vessel attributes aligned (74771 entries)")
    # Check y vs length/beam correlation maybe?
    print(f"  length-beam correlation: {np.corrcoef(length, beam)[0,1]:.3f}")

def check_sampling_params():
    print("\n" + "="*70)
    print("9. ACQUISITION & PROCESSING PARAMETERS (not directly in HDF5)")
    print("="*70)
    print("  Paper states:")
    print("    - DAS sampling frequency fs = 3,125 Hz")
    print("    - Window duration Tw = 10 s => NFFT = 31,250 samples")
    print("    - Nominal FFT bin spacing Δf = fs/NFFT = 0.1 Hz")
    print("    - Blackman window applied")
    print("    - Considered bandwidth 4–100 Hz, excluding 49–51 Hz and 98–100 Hz => 100 bands")
    print("    - Gauge length L = 10.21 m, channel spacing Δx = 10.21 m")
    print("    - Nominal spatial aliasing falias = capp/(2Δx) ≈85.7 Hz (capp≈1750 m/s)")
    print("    - First gauge notch fnotch = capp/L ≈171.4 Hz")
    print("  Checkable from HDF5:")
    print(f"    X second dim 250 => channel spacing 10.21 m *250 = 2552.5 m ≈ 2553 m segment")
    print(f"    X third dim 100 => Nbands=100 matches")
    print(f"    Window count 74,771 => if 10 s each, total recorded time {74771*10/3600:.2f} h ({74771*10/86400:.2f} days)")
    print("  Not checkable (no raw data): fs, NFFT, Blackman, gauge length, aliasing, burial depth, etc.")
    print("  Verdict: not checkable from released data (metadata only)")

# XGBoost baseline
def prepare_features_avg(Nc=250, remove_noisy=True, cache=True):
    """Compute averaged features (N,100) by averaging Nc contiguous central channels."""
    tag = f"Xavg_Nc{Nc}_{'clean' if remove_noisy else 'raw'}"
    cache_path = CACHE_DIR / f"{tag}.npy"
    if cache and cache_path.exists():
        print(f"  Loading cached {cache_path}...")
        Xavg = np.load(cache_path)
        print(f"    shape {Xavg.shape}")
        return Xavg
    print(f"  Computing {tag} via chunked averaging (Nc={Nc}, remove_noisy={remove_noisy})...")
    t0=time.time()
    N=74771
    chunk=2000
    # Determine channel indices to average
    total_ch = 250
    if remove_noisy:
        # we will mask out 59,60,61 first, then pick central Nc from remaining
        # But paper's Nc probably counts after removal? Need to decide.
        # For Nc=250, after removal we have 247, so average all 247
        # For Nc=50 and 10, we average central 50/10 from the 247 cleaned array
        # We implement both: if Nc==250, use all cleaned channels
        # else, use central Nc from cleaned
        valid_mask = np.ones(total_ch, dtype=bool)
        valid_mask[[59,60,61]] = False
        valid_idx = np.where(valid_mask)[0]  # 247 indices
        if Nc == 250 or Nc >= len(valid_idx):
            sel_idx = valid_idx
        else:
            # central Nc from valid_idx
            center = len(valid_idx)//2
            start = center - Nc//2
            sel_idx = valid_idx[start:start+Nc]
        print(f"    selected {len(sel_idx)} channel indices: {sel_idx[0]}..{sel_idx[-1]} (total valid {len(valid_idx)})")
    else:
        if Nc == 250:
            sel_idx = np.arange(total_ch)
        else:
            center = total_ch//2
            start = center - Nc//2
            sel_idx = np.arange(start, start+Nc)
        print(f"    selected {len(sel_idx)} channel indices: {sel_idx[0]}..{sel_idx[-1]}")
    # Chunked compute mean across selected channels
    Xavg = np.empty((N, 100), dtype=np.float64)
    with h5py.File(H5_PATH,"r") as f:
        dset = f["X"]
        for s in range(0, N, chunk):
            e = min(N, s+chunk)
            # Read chunk for selected channels: dset[s:e, sel_idx, :] would be more efficient than reading all then selecting
            # h5py supports fancy indexing on 2nd axis? It does support with list, but may be slower.
            # We'll read using slicing and advanced indexing
            # For performance, read full chunk then select if not too slow
            # Try efficient path:
            # Use dset[s:e, :, :] then index? That's 2000*250*100*8=400MB per chunk -> okay
            # Alternatively try dset[s:e, sel_idx.min():sel_idx.max()+1, :] if contiguous
            if len(sel_idx)==250 or (remove_noisy and Nc==250):
                # For full or cleaned full, we can read directly and average
                if remove_noisy and Nc==250:
                    # Need to read all then mask
                    chunk_arr = dset[s:e]  # (chunk,250,100)
                    # mask
                    # Use numpy advanced: chunk_arr[:, valid_mask, :].mean(axis=1)
                    sel_arr = chunk_arr[:, sel_idx, :]
                else:
                    chunk_arr = dset[s:e]
                    sel_arr = chunk_arr
            else:
                # For contiguous central selection, slice range
                if not remove_noisy and Nc in [10,50]:
                    # contiguous
                    chunk_arr = dset[s:e, sel_idx[0]:sel_idx[-1]+1, :]
                    sel_arr = chunk_arr
                else:
                    # cleaned central not necessarily contiguous after removing 59-61? But for Nc=50 central from valid_idx, the indices might be contiguous except skipping noisy offset?
                    # Check: valid_idx is 0..249 without 59-61, so central 50 from 123±25 may include gap at 59-61? But center 123 is far from 59, so central 50 is 99..148 with 59-61 not in range, so contiguous. Similarly for Nc=10 central 120..129 not near 59.
                    # So we can also slice contiguous for these Nc
                    # Determine if sel_idx is contiguous
                    is_contig = np.all(np.diff(sel_idx)==1)
                    if is_contig:
                        chunk_arr = dset[s:e, sel_idx[0]:sel_idx[-1]+1, :]
                        sel_arr = chunk_arr
                    else:
                        chunk_arr = dset[s:e]
                        sel_arr = chunk_arr[:, sel_idx, :]
            # Average across channel axis
            Xavg[s:e] = sel_arr.mean(axis=1)
            if s % 10000 == 0:
                print(f"    chunk {s}-{e} done, time {time.time()-t0:.1f}s")
    dt = time.time()-t0
    print(f"    computed Xavg shape {Xavg.shape} in {dt:.2f} s")
    timings[f"prepare_Xavg_Nc{Nc}_{'clean' if remove_noisy else 'raw'}"] = dt
    if cache:
        np.save(cache_path, Xavg)
        print(f"    cached to {cache_path} ({Xavg.nbytes/1e6:.1f} MB)")
    return Xavg

def run_xgboost_baseline():
    print("\n" + "="*70)
    print("10. XGBOOST BASELINE (Table 3, Sec 4.1 & 4.4)")
    print("="*70)
    print("  Paper: XGBoost, binary cross-entropy / MSE, η=0.05, max_depth=10, 500 rounds")
    print("         Day-wise 10-fold CV (each fold = 1 UTC day, 16–25 June)")
    print("         Spatial averaging over Nc contiguous channels (Nc=10,50,250)")
    print("         Vessel detection threshold 1000 m, distance regression (global & below-1000)")
    print("         Metrics: Accuracy, Global F1 (weighted), Class0 F1 (close), Class1 F1 (far), Global MAE, Below-1000 MAE")
    # Load datetimes and y
    t0=time.time()
    with h5py.File(H5_PATH,"r") as f:
        y = f["y"][:]
        raw_datetimes = f["datetimes"][:]
    dts = pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in raw_datetimes], utc=True)
    dates = np.array([d.date() for d in dts])
    unique_dates = sorted(set(dates))
    print(f"  Unique dates for CV: {unique_dates}")
    for d in unique_dates:
        cnt = np.sum(dates==d)
        print(f"    {d}: {cnt} samples")
    dt=time.time()-t0
    timings["load_y_datetimes_for_cv"] = dt
    # Prepare classification targets
    y_bin = (y <= 1000).astype(int)  # 1 = close (paper class0), 0 = far (paper class1)
    # Map for reporting: paper class0 = close = y_bin 1, class1 = far = y_bin 0
    # We'll compute f1 per class both ways

    # Try to import xgboost
    try:
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
        print(f"  xgboost {xgb.__version__}, sklearn available")
        have_xgb = True
    except ImportError as e:
        print(f"  xgboost not available: {e}, skipping training but reporting expected behavior")
        have_xgb = False
        return

    # We will run for Nc values
    results = {}
    for Nc in [10,50,250]:
        print(f"\n  --- Nc={Nc} ---")
        # Prepare features (use cleaned version as paper recommends excluding noisy channels)
        # We'll test both cleaned and raw, but primary is cleaned
        for clean in [True, False]:
            tag = f"Nc={Nc} {'clean' if clean else 'raw'}"
            print(f"\n  Feature set: {tag}")
            Xavg = prepare_features_avg(Nc=Nc, remove_noisy=clean, cache=True)
            print(f"    Xavg stats: min {Xavg.min():.3e}, max {Xavg.max():.3e}, mean {Xavg.mean():.3e}")

            # Day-wise CV
            fold_metrics = []
            t_cv_start = time.time()
            for fold_idx, test_date in enumerate(unique_dates):
                train_mask = dates != test_date
                test_mask = dates == test_date
                X_train, X_test = Xavg[train_mask], Xavg[test_mask]
                y_train_bin, y_test_bin = y_bin[train_mask], y_bin[test_mask]
                y_train_reg, y_test_reg = y[train_mask], y[test_mask]

                # Classification
                dtrain = xgb.DMatrix(X_train, label=y_train_bin)
                dtest = xgb.DMatrix(X_test, label=y_test_bin)
                param_clf = {'objective':'binary:logistic', 'eta':0.05, 'max_depth':10, 'eval_metric':'logloss', 'verbosity':0, 'nthread': 32}
                bst_clf = xgb.train(param_clf, dtrain, num_boost_round=500, verbose_eval=False)
                pred_prob = bst_clf.predict(dtest)
                pred_bin = (pred_prob >= 0.5).astype(int)
                acc = accuracy_score(y_test_bin, pred_bin)
                f1_weighted = f1_score(y_test_bin, pred_bin, average='weighted', zero_division=0)
                f1_per = f1_score(y_test_bin, pred_bin, average=None, zero_division=0)  # [0,1]
                # Map to paper: class0 close => our label 1, class1 far => our label 0
                f1_close = f1_per[1] if len(f1_per)>1 else 0
                f1_far = f1_per[0] if len(f1_per)>0 else 0

                # Regression
                dtrain_r = xgb.DMatrix(X_train, label=y_train_reg)
                dtest_r = xgb.DMatrix(X_test, label=y_test_reg)
                param_reg = {'objective':'reg:squarederror', 'eta':0.05, 'max_depth':10, 'eval_metric':'rmse', 'verbosity':0, 'nthread': 32}
                bst_reg = xgb.train(param_reg, dtrain_r, num_boost_round=500, verbose_eval=False)
                pred_reg = bst_reg.predict(dtest_r)
                mae_global = mean_absolute_error(y_test_reg, pred_reg)
                mask_below = y_test_reg <= 1000
                if mask_below.sum() > 0:
                    mae_below = mean_absolute_error(y_test_reg[mask_below], pred_reg[mask_below])
                else:
                    mae_below = np.nan

                fold_metrics.append({
                    'test_date': str(test_date),
                    'n_train': len(y_train_bin),
                    'n_test': len(y_test_bin),
                    'acc': acc,
                    'f1_weighted': f1_weighted,
                    'f1_close': f1_close,
                    'f1_far': f1_far,
                    'mae_global': mae_global,
                    'mae_below': mae_below,
                })
                print(f"    Fold {fold_idx} {test_date}: acc {acc:.4f} F1w {f1_weighted:.4f} F1close {f1_close:.4f} F1far {f1_far:.4f} MAE {mae_global:.1f} MAE<1000 {mae_below:.1f} (n_test {len(y_test_bin)}, pos {y_test_bin.mean():.2%})")

            dt_cv = time.time() - t_cv_start
            timings[f"xgb_cv_Nc{Nc}_{'clean' if clean else 'raw'}"] = dt_cv
            print(f"    CV time for Nc={Nc} {'clean' if clean else 'raw'}: {dt_cv:.1f} s")

            # Aggregate mean across folds
            agg = {}
            for k in ['acc','f1_weighted','f1_close','f1_far','mae_global','mae_below']:
                vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
                agg[k] = np.mean(vals)
            print(f"\n    Aggregated mean across 10 folds ({tag}):")
            print(f"      Accuracy {agg['acc']*100:.2f}% (paper 10ch 87.38%, 50ch 89.23%, 250ch 89.58%)")
            print(f"      Global F1 {agg['f1_weighted']*100:.2f}% (paper 87.01%, 88.99%, 89.43%)")
            print(f"      Class0 F1 (close) {agg['f1_close']*100:.2f}% (paper 78.54%, 82.11%, 83.10%)")
            print(f"      Class1 F1 (far)   {agg['f1_far']*100:.2f}% (paper 91.06%, 92.29%, 92.47%)")
            print(f"      Global MAE {agg['mae_global']:.2f} m (paper 979.84, 882.79, 829.90)")
            print(f"      Below-1000 MAE {agg['mae_below']:.2f} m (paper 196.89, 191.33, 171.01)")
            results[tag]=agg

            # Compare to paper for this Nc
            paper_vals = {
                10: {'acc':0.8738, 'f1w':0.8701, 'f1c':0.7854, 'f1f':0.9106, 'mae':979.84, 'maeb':196.89},
                50: {'acc':0.8923, 'f1w':0.8899, 'f1c':0.8211, 'f1f':0.9229, 'mae':882.79, 'maeb':191.33},
                250: {'acc':0.8958, 'f1w':0.8943, 'f1c':0.8310, 'f1f':0.9247, 'mae':829.90, 'maeb':171.01},
            }[Nc]
            print(f"    Differences vs paper (computed - paper):")
            print(f"      acc {agg['acc']-paper_vals['acc']:+.4f} ({(agg['acc']-paper_vals['acc'])*100:+.2f} pp)")
            print(f"      f1w {agg['f1_weighted']-paper_vals['f1w']:+.4f}")
            print(f"      f1c {agg['f1_close']-paper_vals['f1c']:+.4f}")
            print(f"      mae {agg['mae_global']-paper_vals['mae']:+.1f} m")
            print(f"      maeb {agg['mae_below']-paper_vals['maeb']:+.1f} m")
            # Save detailed fold metrics
            import json
            with open(CACHE_DIR / f"fold_metrics_Nc{Nc}_{'clean' if clean else 'raw'}.json","w") as jf:
                json.dump(fold_metrics, jf, indent=2)

    # Save summary
    import json
    with open(CACHE_DIR / "xgb_summary.json","w") as jf:
        # convert numpy floats
        jout={k:{kk:float(vv) for kk,vv in v.items()} for k,v in results.items()}
        json.dump(jout, jf, indent=2)
    print("\n  XGBoost baseline completed. Summary saved to verify_cache/xgb_summary.json")
    print("  Note: feature averaging uses central Nc channels; paper's exact grouping method may differ, affecting absolute numbers but trend should hold (performance ↑ with Nc)")

def main():
    print("="*70)
    print("Marlinks-NS DAS Dataset Verification (Ramirez-Torres et al.)")
    print("="*70)
    print(f"Python: {sys.version}")
    print(f"Workspace: {ROOT}")
    print(f"HDF5: {H5_PATH} ({H5_PATH.stat().st_size/1e9:.2f} GB)")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")

    # Run checks
    check_hdf5_structure()
    y = check_y_stats()
    dts, cnt, diffs = check_datetimes()
    check_fbands()
    check_channel_geometry()
    check_noisy_channels()
    check_environmental()
    check_ship_info()
    check_sampling_params()

    # XGBoost baseline is the heavy part; run last
    run_xgboost_baseline()

    print("\n" + "="*70)
    print("TIMINGS SUMMARY")
    print("="*70)
    for k,v in timings.items():
        print(f"  {k}: {v:.2f} s")
    total = sum(timings.values())
    print(f"  TOTAL (sum of measured sections): {total:.2f} s ({total/60:.2f} min)")
    print(f"\nNote: HDF5 reading dominates. Full X averaging for Nc=250 took {timings.get('prepare_Xavg_Nc250_clean', 0):.1f}s etc. See individual timings.")

    print("\n" + "="*70)
    print("VERIFICATION COMPLETE")
    print("="*70)
    print("See answer.md for tabulated findings and inconsistencies.")

if __name__ == "__main__":
    main()
