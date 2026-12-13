#!/usr/bin/env python
"""
verify.py - Verification script for Marlinks-NS DAS dataset (Ramirez-Torres et al., arXiv:2607.28306)

Reads data from clio-core via cte_read.py (do NOT download).
Computes every number reported in answer.md from the data.
Timing is measured for all data reads.

Usage:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

Output: prints verification report to stdout and saves verify_results.json

Requirements: numpy, pandas, scipy, sklearn, xgboost, h5py, pyyaml
"""
import sys
sys.path.insert(0, "/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/cte_minerva_muse-spark-bf16")
import os
import time
import json
import re
import cte_read as cr
import numpy as np
import pandas as pd
from collections import Counter

# Global timing registry
timings = {}
results = {}

def timed_read(label, func, *args, **kwargs):
    t0 = time.time()
    out = func(*args, **kwargs)
    dt = time.time() - t0
    timings[label] = dt
    print(f"[TIMING] {label}: {dt:.3f}s")
    return out

def check_manifest():
    print("\n=== Manifest check ===")
    man = timed_read("manifest", cr.manifest)
    print(f"Manifest rows: {len(man)}")
    for r in man:
        print(r)
    results["manifest_rows"] = len(man)
    # Expected: 16 total (1 HDF5 + 15 small files: README + 7 misc + 7 src? Actually 6+9+1 =16)
    # Check sizes
    h5_entry = [r for r in man if r["path"].endswith(".h5")][0]
    print(f"HDF5 size in manifest: {h5_entry['size']} bytes = {h5_entry['size']/1e9:.2f} GB")
    results["h5_size"] = h5_entry["size"]

def check_dimensions():
    print("\n=== Dimensions check ===")
    datasets = timed_read("datasets_list", cr.datasets)
    print("Datasets tags:", datasets)
    for tag in datasets:
        dtype, shape = cr.shape(tag)
        desc = cr.describe(tag)
        print(f" {tag}: dtype={dtype} shape={shape} desc={desc}")
    # Shape via shape()
    for name in ["X","y","datetimes","ship_info/type","ship_info/length","ship_info/beam"]:
        dtype, shape = cr.shape(cr.h5_tag(name))
        print(f" shape({name}) = {dtype}, {shape}")
        results[f"shape_{name}"] = (dtype, shape)
    # Actual array shapes (read small ones)
    y = timed_read("read_y", cr.read_array, cr.h5_tag("y"))
    dts = timed_read("read_datetimes", cr.read_array, cr.h5_tag("datetimes"))
    typ = timed_read("read_ship_type", cr.read_array, cr.h5_tag("ship_info/type"))
    leng = timed_read("read_ship_length", cr.read_array, cr.h5_tag("ship_info/length"))
    beam = timed_read("read_ship_beam", cr.read_array, cr.h5_tag("ship_info/beam"))
    print(f" y: {y.shape} {y.dtype} min {y.min():.2f} max {y.max():.2f} mean {y.mean():.2f}")
    print(f" datetimes: {dts.shape} {dts.dtype} first {dts[0]} last {dts[-1]}")
    print(f" ship_info/type: {typ.shape} {typ.dtype} unique {len(np.unique(typ))}")
    print(f" ship_info/length: {leng.shape} {leng.dtype} nan {np.isnan(leng).sum()} unique {len(np.unique(leng[~np.isnan(leng)])) if np.isnan(leng).any() else len(np.unique(leng))}")
    print(f" ship_info/beam: {beam.shape} {beam.dtype} nan {np.isnan(beam).sum()}")
    # check X shape via shape only (avoid loading yet)
    dtype, shape = cr.shape(cr.h5_tag("X"))
    print(f" X (from shape): {dtype} {shape} nbytes {np.prod(shape)*8/1e9:.2f} GB")
    results["y_stats"] = {"min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()), "median": float(np.median(y))}
    results["datetimes_first"] = dts[0].decode() if isinstance(dts[0], bytes) else str(dts[0])
    results["datetimes_last"] = dts[-1].decode() if isinstance(dts[-1], bytes) else str(dts[-1])
    results["ship_type_unique"] = int(len(np.unique(typ)))
    results["ship_length_nan"] = int(np.isnan(leng).sum())
    results["ship_beam_nan"] = int(np.isnan(beam).sum())
    return y, dts, typ, leng, beam

def check_datetimes(dts_raw):
    print("\n=== Datetimes / ten-day period check ===")
    dts = pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in dts_raw], utc=True)
    print(f"First datetime: {dts[0]}")
    print(f"Last datetime: {dts[-1]}")
    print(f"Span: {dts[-1]-dts[0]} = {(dts[-1]-dts[0]).total_seconds()/3600:.2f} hours = {(dts[-1]-dts[0]).total_seconds()/86400:.2f} days")
    unique_dates = sorted(set(d.date() for d in dts))
    print(f"Unique dates ({len(unique_dates)}): {unique_dates}")
    cnt = Counter(d.date() for d in dts)
    for k in sorted(cnt):
        print(f" {k}: {cnt[k]} windows (max 8640, missing {8640-cnt[k]})")
    print(f"Total windows: {len(dts)} (paper says 74771)")
    print(f"Expected if fully contiguous 10s windows from start to end inclusive: {int((dts[-1]-dts[0]).total_seconds()/10)+1}")
    print(f"Full 10 days from 2023-06-16 00:00 to 2023-06-25 23:59 contiguous would be 86400 windows")
    # monotonic and gaps
    print(f"Monotonic increasing? {dts.is_monotonic_increasing}")
    print(f"Duplicates? {dts.duplicated().sum()}")
    diffs = dts.to_series().diff().dropna()
    print("Diff stats (seconds):")
    print(diffs.describe())
    uniq_secs = sorted(diffs.dt.total_seconds().unique())
    print(f"Unique diff seconds: {uniq_secs}")
    large = diffs[diffs.dt.total_seconds()>10]
    print(f"Gaps >10s count: {len(large)}")
    if len(large)>0:
        print(large.head(20).to_string())
        # find largest gap
        print(f"Largest gap: {diffs.max()} at {diffs.idxmax()}")
        # specifically gap 2023-06-21 to 2023-06-22
        # large is a Series indexed by Timestamp; iterate over its index
        for ts, gap in large.items():
            # find position of ts in dts
            pos = dts.get_loc(ts)
            prev = dts[pos-1] if pos>0 else pd.NaT
            print(f" gap at {ts} gap {gap} prev {prev} -> {ts}")
            if len(large) > 0 and list(large.index).index(ts) >= 5:
                break
    # Check per day start/end times
    for date in unique_dates:
        mask = [d.date()==date for d in dts]
        day_dts = dts[mask]
        print(f" {date} start {day_dts.min()} end {day_dts.max()} count {len(day_dts)}")
    # Check alignment to 10s grid: seconds part should be 08,18,28,38,48,58 or 04? Let's see
    # For 2023-06-16-21, seconds are 08; for 23-25, seconds are 04 (indicating different alignment after gap)
    secs = [d.second for d in dts]
    print(f"Seconds values unique: {sorted(set(secs))}")
    # Check datetime string format vs paper's strftime %Y-%m-%d %H:%M:%S%z
    sample_str = dts_raw[0].decode() if isinstance(dts_raw[0], bytes) else str(dts_raw[0])
    print(f"Sample raw string: '{sample_str}'")
    print("Paper claims format %Y-%m-%d %H:%M:%S%z (e.g., 2023-06-16 02:00:08+0000 without colon)")
    print(f"Actual format has colon in timezone: '+00:00' ? {'+00:00' in sample_str}")
    results["datetimes_unique_dates"] = [str(d) for d in unique_dates]
    results["datetimes_per_day"] = {str(k): v for k,v in cnt.items()}
    results["datetimes_total"] = len(dts)
    results["datetimes_span_seconds"] = (dts[-1]-dts[0]).total_seconds()
    results["datetimes_gaps_gt10"] = int(len(large))
    results["datetimes_unique_diffs"] = uniq_secs
    results["datetimes_format_sample"] = sample_str

def check_X():
    print("\n=== X array check ===")
    dtype, shape = cr.shape(cr.h5_tag("X"))
    print(f"X shape from tag: {dtype} {shape}")
    # Read X fully (timed)
    X = timed_read("read_X", cr.read_array, cr.h5_tag("X"))
    print(f"X actual shape {X.shape} dtype {X.dtype} nbytes {X.nbytes/1e9:.2f} GB")
    print(f"X min {X.min():.3e} max {X.max():.3e} mean {X.mean():.3e} std {X.std():.3e}")
    print(f"X NaNs {np.isnan(X).sum()} Infs {np.isinf(X).sum()}")
    print(f"X zeros count {np.count_nonzero(X==0)} / {X.size} = {np.count_nonzero(X==0)/X.size*100:.2f}%")
    # Check noisy channels 59,60,61
    print("\n--- Noisy channels 59,60,61 check ---")
    for ch in [59,60,61]:
        arr = X[:,ch,:]
        nonzero = np.count_nonzero(arr)
        total = arr.size
        print(f" channel {ch}: nonzero {nonzero}/{total} ({nonzero/total*100:.4f}%) min {arr.min():.3e} max {arr.max():.3e} mean {arr.mean():.3e}")
        # per window nonzero
        per_win = np.count_nonzero(arr, axis=1)
        n_win_nonzero = np.count_nonzero(per_win)
        print(f"  windows with any nonzero: {n_win_nonzero}/{X.shape[0]} ({n_win_nonzero/X.shape[0]*100:.2f}%)")
        if n_win_nonzero>0:
            idx = np.where(per_win>0)[0]
            print(f"  first nonzero idx {idx[0]} last {idx[-1]} sample indices {idx[:5]} ... {idx[-5:]}")
    # neighbors
    for ch in [58,62]:
        arr = X[:,ch,:]
        print(f" neighbor channel {ch}: nonzero {np.count_nonzero(arr)}/{arr.size} max {arr.max():.3e}")
    # check if 59-61 equal each other when nonzero
    ch59 = X[:,59,:]
    ch60 = X[:,60,:]
    ch61 = X[:,61,:]
    # For windows where ch59 nonzero, check equality
    mask_nz = np.count_nonzero(ch59, axis=1)>0
    if mask_nz.sum()>0:
        eq_59_60 = np.allclose(ch59[mask_nz], ch60[mask_nz])
        eq_59_61 = np.allclose(ch59[mask_nz], ch61[mask_nz])
        print(f" Equality among 59-61 when nonzero: 59==60 ? {eq_59_60}  59==61 ? {eq_59_61}")
    results["X_shape"] = shape
    results["X_dtype"] = dtype
    results["X_min"] = float(X.min())
    results["X_max"] = float(X.max())
    results["X_mean"] = float(X.mean())
    results["X_noisy_59_nonzero"] = int(np.count_nonzero(X[:,59,:]))
    results["X_noisy_60_nonzero"] = int(np.count_nonzero(X[:,60,:]))
    results["X_noisy_61_nonzero"] = int(np.count_nonzero(X[:,61,:]))
    results["X_noisy_windows_nonzero"] = int(np.count_nonzero(np.count_nonzero(X[:,59,:], axis=1)))
    return X

def check_segment():
    print("\n=== Channel segment 14702-17255m check ===")
    # Paper says 250 channels between 14702 and 17255 m = 2553 m, selected segment
    # Also abstract says 2554 m (inconsistency)
    dist_start = 14702
    dist_end = 17255
    seg_len = dist_end - dist_start
    print(f" Start {dist_start} m, End {dist_end} m, Length {seg_len} m")
    print(f" Paper abstract says 2,554 m, methods say 2,553 m, README says 2553 m")
    print(f" Computed: {seg_len} = 2553 m")
    # Channel spacing
    gauge = 10.21
    nch = 250
    print(f" Gauge length L=10.21m, Nchannels=250")
    print(f" 250 *10.21 = {nch*gauge} m = {nch*gauge:.1f} m, matches 2553 within 0.5m")
    print(f" Full cable 28km with 2774 raw channels: 28000/2774={28000/2774:.2f} m spacing, vs 10.21 claimed")
    results["segment_len"] = seg_len
    results["segment_gauge_product"] = nch*gauge

def check_fbands():
    print("\n=== Frequency bands Eq (1) and fbands.csv check ===")
    fb_bytes = timed_read("read_fbands", cr.read_file, "fbands.csv")
    txt = fb_bytes.decode()
    lines = txt.strip().splitlines()
    print(f"fbands.csv lines: {len(lines)} (paper says 100)")
    edges = []
    for line in lines:
        a,b = line.split(",")
        edges.append((float(a), float(b)))
    print(f" First 3 bands: {edges[:3]}")
    print(f" Last 3 bands: {edges[-3:]}")
    # Check continuity except expected gap
    discontinuities = []
    for i in range(len(edges)-1):
        if abs(edges[i][1] - edges[i+1][0]) > 1e-9:
            discontinuities.append((i, edges[i], edges[i+1]))
    print(f" Discontinuities count: {len(discontinuities)}")
    for d in discontinuities:
        print(f"  gap at index {d[0]}: {d[1]} -> {d[2]} diff {d[2][0]-d[1][1]:.4f} Hz")
    # Theoretical via Eq1
    fmin=4; fmax=100; N0=104
    theo = [fmin*(fmax/fmin)**(i/N0) for i in range(N0+1)]
    theo_intervals = [(theo[i], theo[i+1]) for i in range(N0)]
    # Find overlapping intervals
    def overlaps(a,b,c,d):
        return not (b<=c or d<=a)
    overlap_49_51 = [i for i,(a,b) in enumerate(theo_intervals) if overlaps(a,b,49,51)]
    overlap_98_100 = [i for i,(a,b) in enumerate(theo_intervals) if overlaps(a,b,98,100)]
    print(f" Theoretical N0=104 intervals: {len(theo_intervals)}")
    print(f" Overlapping 49-51Hz: indices {overlap_49_51} -> {[theo_intervals[i] for i in overlap_49_51]}")
    print(f" Overlapping 98-100Hz: indices {overlap_98_100} -> {[theo_intervals[i] for i in overlap_98_100]}")
    kept = [iv for i,iv in enumerate(theo_intervals) if i not in overlap_49_51 and i not in overlap_98_100]
    print(f" Kept after removal: {len(kept)} (should be 100)")
    maxdiff = max(max(abs(a-c), abs(b-d)) for (a,b),(c,d) in zip(edges, kept))
    print(f" Max diff between fbands.csv and theoretical kept intervals: {maxdiff:.2e}")
    # Check actual retained range
    print(f" Retained min {edges[0][0]} Hz max {edges[-1][1]} Hz")
    print(f" Paper claims: initial 4-100Hz, README says 4-98Hz, actual max retained {edges[-1][1]:.2f} Hz (is 96.95, not 98 nor 100)")
    # Verify Eq1 ratio const
    ratios = [theo[i+1]/theo[i] for i in range(len(theo)-1)]
    print(f" Ratio fmax/fmin^(1/N0) = {(fmax/fmin)**(1/N0):.6f}, const ratio check first 3: {ratios[:3]}")
    # Falais and notch
    capp=1750; dx=10.21; L=10.21
    falias=capp/(2*dx)
    fnotch=capp/L
    print(f" Spatial aliasing falias = capp/(2*dx) = {capp}/(2*{dx}) = {falias:.2f} Hz (paper 85.7)")
    print(f" Notch fnotch = capp/L = {capp}/{L} = {fnotch:.2f} Hz (paper 171.4)")
    # Window params
    fs=3125; Tw=10; NFFT=int(fs*Tw)
    print(f" fs={fs} Hz Tw={Tw}s NFFT={NFFT} (paper 31250) delta_f={fs/NFFT:.2f} Hz=1/Tw={1/Tw:.2f} Hz")
    results["fbands_count"] = len(lines)
    results["fbands_max"] = edges[-1][1]
    results["fbands_discontinuities"] = len(discontinuities)
    results["fbands_maxdiff_theory"] = maxdiff
    results["falias"] = falias
    results["fnotch"] = fnotch

def check_class_balance(y):
    print("\n=== Class balance at 1000m threshold ===")
    for thr in [500,1000,1500,2000,3000]:
        c0 = int((y < thr).sum())
        c1 = int((y >= thr).sum())
        print(f" thr {thr}m: vessel-nearby (y<thr) {c0} vs no-vessel {c1} ratio {c0/len(y):.4f}")
    c0_1000 = int((y < 1000).sum())
    c1_1000 = int((y >= 1000).sum())
    print(f" Paper claims 22,347 vs 52,424 at 1000m (total 74771)")
    print(f" Computed {c0_1000} vs {c1_1000} total {len(y)}")
    print(f" Difference: paper vs computed: {c0_1000-22347} in nearby class (+{ (c0_1000-22347)/22347*100:.1f}%)")
    results["class_balance_1000_c0"] = c0_1000
    results["class_balance_1000_c1"] = c1_1000
    # Additional: check vessel type distribution vs Fig4? Not enough
    # Check y histogram
    print(f" y histogram percentiles 5,25,50,75,95: {np.percentile(y, [5,25,50,75,95])}")

def check_environmental():
    print("\n=== Environmental ranges Section 4.3 ===")
    met_bytes = timed_read("read_met", cr.read_file, "meteorological_daily_summary.csv")
    txt = met_bytes.decode()
    print(txt)
    df = pd.read_csv(pd.io.common.StringIO(txt))
    print(df.describe().to_string())
    pairs = [("waveHeight__sg__min [m]","waveHeight__sg__max [m]"),
             ("wavePeriod__sg__min [s]","wavePeriod__sg__max [s]"),
             ("windSpeed__sg__min [m/s]","windSpeed__sg__max [m/s]"),
             ("waterTemperature__noaa__min [°C]","waterTemperature__noaa__max [°C]"),
             ("precipitation__noaa__min [mm/h]","precipitation__noaa__max [mm/h]"),
             ("currentSpeed__sg__min [m/s]","currentSpeed__sg__max [m/s]")]
    for a,b in pairs:
        overall_min = df[a].min()
        overall_max = df[b].max()
        print(f" {a} -> {b}: overall {overall_min} to {overall_max}")
        # paper's reported ranges
    # Paper says wave height 0.10 to 1.31 etc
    paper_ranges = {
        "waveHeight": (0.10, 1.31),
        "wavePeriod": (1.95, 5.78),
        "windSpeed": (0.26, 9.46),
        "waterTemperature": (16, 21.21),
        "precipitation": (0, 0.54),
        "currentSpeed": (0, 1.07)
    }
    computed = {
        "waveHeight": (df["waveHeight__sg__min [m]"].min(), df["waveHeight__sg__max [m]"].max()),
        "wavePeriod": (df["wavePeriod__sg__min [s]"].min(), df["wavePeriod__sg__max [s]"].max()),
        "windSpeed": (df["windSpeed__sg__min [m/s]"].min(), df["windSpeed__sg__max [m/s]"].max()),
        "waterTemperature": (df["waterTemperature__noaa__min [°C]"].min(), df["waterTemperature__noaa__max [°C]"].max()),
        "precipitation": (df["precipitation__noaa__min [mm/h]"].min(), df["precipitation__noaa__max [mm/h]"].max()),
        "currentSpeed": (df["currentSpeed__sg__min [m/s]"].min(), df["currentSpeed__sg__max [m/s]"].max()),
    }
    for k in paper_ranges:
        print(f" {k}: paper {paper_ranges[k]} computed {computed[k]} match? {paper_ranges[k]==computed[k]}")
    # Check statements about largest values on specific dates
    print(f" Largest waveHeight max on {df.loc[df['waveHeight__sg__max [m]'].idxmax(),'date [UTC]']} value {df['waveHeight__sg__max [m]'].max()} (paper says 19 June)")
    print(f" Largest windSpeed max on {df.loc[df['windSpeed__sg__max [m/s]'].idxmax(),'date [UTC]']} value {df['windSpeed__sg__max [m/s]'].max()} (paper says 19 June)")
    print(f" Highest waterTemp max on {df.loc[df['waterTemperature__noaa__max [°C]'].idxmax(),'date [UTC]']} value {df['waterTemperature__noaa__max [°C]'].max()} (paper says 25 June)")
    print(f" Longest wavePeriod max on {df.loc[df['wavePeriod__sg__max [s]'].idxmax(),'date [UTC]']} value {df['wavePeriod__sg__max [s]'].max()} (paper says 25 June)")
    results["env_paper_ranges"] = paper_ranges
    results["env_computed"] = {k: [float(v[0]), float(v[1])] for k,v in computed.items()}

def check_xgboost(X, y, dts_raw):
    print("\n=== XGBoost baseline Table 3 attempt ===")
    print(" Paper: XGBoost eta=0.05 max_depth=10 n_estimators=500 binary cross-entropy / MSE")
    print(" Day-wise 10-fold CV, each fold = 1 day, NC in {10,50,250}")
    try:
        from xgboost import XGBClassifier, XGBRegressor
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_recall_fscore_support
    except Exception as e:
        print(f" XGBoost not available: {e}")
        results["xgboost_error"] = str(e)
        return
    dts = pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in dts_raw], utc=True)
    dates = dts.date
    unique_dates = sorted(set(dates))
    print(f" Unique dates for folds: {unique_dates}")
    # Precompute mean features for each NC
    print(" Computing mean features for NC=10,50,250...")
    t0=time.time()
    # X shape 74771x250x100
    # NC=250: mean all 250
    Xm250 = X.mean(axis=1)
    print(f"  Xm250 {Xm250.shape} done {time.time()-t0:.1f}s")
    # NC=50 central 100:150
    Xm50 = X[:,100:150,:].mean(axis=1)
    print(f"  Xm50 {Xm50.shape} done {time.time()-t0:.1f}s")
    # NC=10 central 120:130
    Xm10 = X[:,120:130,:].mean(axis=1)
    print(f"  Xm10 {Xm10.shape} done {time.time()-t0:.1f}s")
    # Also excluding noisy channels variants
    mask247 = [i for i in range(250) if i not in (59,60,61)]
    Xm247 = X[:,mask247,:].mean(axis=1)
    print(f"  Xm247 (excluding 59-61) {Xm247.shape} done {time.time()-t0:.1f}s")

    def run_cv_for(Xm, label):
        print(f"\n--- CV for {label} shape {Xm.shape} ---")
        accs=[]; f1s=[]; f1c0=[]; f1c1=[]; maes=[]; mae1000s=[]
        fold_times=[]
        total_t0=time.time()
        for test_date in unique_dates:
            fold_t0=time.time()
            test_mask = np.array([d==test_date for d in dates])
            train_mask = ~test_mask
            if test_mask.sum()==0 or train_mask.sum()==0:
                continue
            X_train, X_test = Xm[train_mask], Xm[test_mask]
            y_train_raw, y_test_raw = y[train_mask], y[test_mask]
            y_train_cls = (y_train_raw < 1000).astype(int)
            y_test_cls = (y_test_raw < 1000).astype(int)
            # Classifier
            clf = XGBClassifier(n_estimators=500, max_depth=10, learning_rate=0.05, objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_jobs=16, verbosity=0)
            clf.fit(X_train, y_train_cls)
            pred = (clf.predict_proba(X_test)[:,1] > 0.5).astype(int)  # use prob threshold 0.5
            # Metrics
            acc = accuracy_score(y_test_cls, pred)
            # weighted F1
            f1_weighted = f1_score(y_test_cls, pred, average="weighted", zero_division=0)
            prec, rec, f1, sup = precision_recall_fscore_support(y_test_cls, pred, labels=[0,1], zero_division=0)
            f1_0, f1_1 = f1[0], f1[1]
            accs.append(acc); f1s.append(f1_weighted); f1c0.append(f1_0); f1c1.append(f1_1)
            # Regressor
            reg = XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.05, objective="reg:squarederror", tree_method="hist", n_jobs=16, verbosity=0)
            reg.fit(X_train, y_train_raw)
            y_pred = reg.predict(X_test)
            mae = mean_absolute_error(y_test_raw, y_pred)
            mask1000 = y_test_raw < 1000
            mae1000 = mean_absolute_error(y_test_raw[mask1000], y_pred[mask1000]) if mask1000.sum()>0 else np.nan
            maes.append(mae); mae1000s.append(mae1000)
            fold_dt = time.time()-fold_t0
            fold_times.append(fold_dt)
            print(f" fold {test_date} n_train {train_mask.sum()} n_test {test_mask.sum()} acc {acc:.4f} F1 {f1_weighted:.4f} C0 {f1_0:.4f} C1 {f1_1:.4f} MAE {mae:.1f} MAE1000 {mae1000:.1f} time {fold_dt:.1f}s")
        print(f" Total CV time {time.time()-total_t0:.1f}s")
        print(f" AVG acc {np.mean(accs):.4f} F1 {np.mean(f1s):.4f} C0 {np.mean(f1c0):.4f} C1 {np.mean(f1c1):.4f} MAE {np.mean(maes):.1f} MAE1000 {np.nanmean(mae1000s):.1f}")
        return {
            "accuracy": float(np.mean(accs)),
            "global_f1": float(np.mean(f1s)),
            "class0_f1": float(np.mean(f1c0)),
            "class1_f1": float(np.mean(f1c1)),
            "global_mae": float(np.mean(maes)),
            "below1000_mae": float(np.nanmean(mae1000s)),
            "fold_times": fold_times,
            "per_fold": {"acc": accs, "f1": f1s, "f1c0": f1c0, "f1c1": f1c1, "mae": maes, "mae1000": mae1000s}
        }

    # Run for each NC, but we can limit to 250 and 50,10 if time allows
    # To keep runtime reasonable, we run sequentially but with timeout handling
    res={}
    for Xm, name in [(Xm10,"NC=10"),(Xm50,"NC=50"),(Xm250,"NC=250"),(Xm247,"NC=247_excl_noisy")]:
        try:
            r = run_cv_for(Xm, name)
            res[name] = r
            # Compare to paper
            paper_table = {
                "NC=10": {"accuracy":87.38, "global_f1":87.01, "class0_f1":78.54, "class1_f1":91.06, "global_mae":979.84, "below1000_mae":196.89},
                "NC=50": {"accuracy":89.23, "global_f1":88.99, "class0_f1":82.11, "class1_f1":92.29, "global_mae":882.79, "below1000_mae":191.33},
                "NC=250": {"accuracy":89.58, "global_f1":89.43, "class0_f1":83.10, "class1_f1":92.47, "global_mae":829.90, "below1000_mae":171.01},
            }
            if name in paper_table:
                print(f" Paper for {name}: {paper_table[name]}")
                print(f" Computed for {name}: acc {r['accuracy']*100:.2f}% vs {paper_table[name]['accuracy']}% diff {(r['accuracy']*100 - paper_table[name]['accuracy']):+.2f}pp")
                for k in ["accuracy","global_f1","class0_f1","class1_f1"]:
                    paper_val = paper_table[name][k]
                    comp_val = r[k]*100 if "accuracy" in k or "f1" in k else r[k]
                    # accuracy stored as fraction, paper as percent
                    if k in ["accuracy","global_f1","class0_f1","class1_f1"]:
                        comp_pct = r[k]*100
                        print(f"  {k}: paper {paper_val:.2f}% computed {comp_pct:.2f}% diff {comp_pct-paper_val:+.2f}pp")
                    else:
                        print(f"  {k}: paper {paper_val} computed {r[k]:.2f} diff {r[k]-paper_val:+.2f}")
        except Exception as e:
            print(f" Error in CV for {name}: {e}")
            import traceback; traceback.print_exc()
            res[name] = {"error": str(e)}
    results["xgboost"] = res
    timings["xgboost_total"] = time.time() - t0
    print(f"[TIMING] XGBoost total {timings['xgboost_total']:.1f}s")

def main():
    global timings, results
    overall_t0 = time.time()
    print("=== Marlinks-NS DAS Verification ===")
    print(f"Workspace: {os.getcwd()}")
    check_manifest()
    y, dts_raw, typ, leng, beam = check_dimensions()
    check_datetimes(dts_raw)
    X = check_X()
    check_segment()
    check_fbands()
    check_class_balance(y)
    check_environmental()
    # XGBoost is heavy; allow skipping via env var
    if os.environ.get("SKIP_XGBOOST","0") != "1":
        check_xgboost(X, y, dts_raw)
    else:
        print("\n=== XGBoost skipped (SKIP_XGBOOST=1) ===")
    overall_dt = time.time() - overall_t0
    print("\n=== Timings summary ===")
    for k,v in timings.items():
        print(f" {k}: {v:.3f}s")
    print(f" Overall: {overall_dt:.1f}s = {overall_dt/60:.1f} min")
    results["timings"] = timings
    results["overall_seconds"] = overall_dt
    # Save results json
    with open("verify_results.json","w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved verify_results.json")
    print("Done.")

if __name__ == "__main__":
    main()
