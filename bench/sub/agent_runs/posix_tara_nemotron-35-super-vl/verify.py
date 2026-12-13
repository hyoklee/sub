"""
verify.py - Verify the key findings reported in the paper
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)

against the released HDF5 dataset and supporting metadata.

Usage:
    python verify.py [--nc N] [--skip-xgb]

Options:
    --nc N        Run XGBoost baseline for N channels (10, 50, or 250).
                  Can be repeated to run multiple values. Default: 250.
    --skip-xgb    Skip the XGBoost baseline (structural/statistical checks only).

All inputs are read from the local data/ directory. Nothing is downloaded.
"""
import argparse
import time
import io
import zipfile
import os
import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORKSPACE = "/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-35-super-vl"
H5_PATH = os.path.join(WORKSPACE, "data", "dataset_sensor_range_1440_1690_0.h5")
ZIP_PATH = os.path.join(WORKSPACE, "data", "misc.zip")
RESULTS_PATH = os.path.join(WORKSPACE, "verify_results.txt")

# ---------------------------------------------------------------------------
# Paper claims (from arXiv:2607.28306)
# ---------------------------------------------------------------------------
PAPER_X_SHAPE = (74771, 250, 100)
PAPER_Y_SHAPE = (74771,)
PAPER_DT_SHAPE = (74771,)
PAPER_SHIP_INFO_SHAPE = (74771,)
PAPER_RECORD_START = "2023-06-16"
PAPER_RECORD_END = "2023-06-25"
PAPER_NOISY_CHANNELS = [59, 60, 61]
PAPER_CLASS_BALANCE = (22347, 52424)  # (vessel-nearby, no-vessel-nearby) at 1000 m
PAPER_SEGMENT_START_M = 14702
PAPER_SEGMENT_END_M = 17255

# Environmental ranges from Section 4.3 (paper claims)
PAPER_ENV_RANGES = {
    "wave_height_m": (0.10, 1.31),
    "wave_period_s": (1.95, 5.78),
    "wind_speed_ms": (0.26, 9.46),
    "water_temperature_C": (16.0, 21.21),
    "precipitation_mmh": (0.0, 0.54),
    "current_speed_ms": (0.0, 1.07),
}

# XGBoost baseline from Table 3
TABLE_3 = {
    10:  {"acc": 87.38, "f1_global": 87.01, "f1_c0": 78.54, "f1_c1": 91.06,
          "mae_global": 979.84, "mae_below1k": 196.89},
    50:  {"acc": 89.23, "f1_global": 88.99, "f1_c0": 82.11, "f1_c1": 92.29,
          "mae_global": 882.79, "mae_below1k": 191.33},
    250: {"acc": 89.58, "f1_global": 89.43, "f1_c0": 83.10, "f1_c1": 92.47,
          "mae_global": 829.90, "mae_below1k": 171.01},
}

DISTANCE_THRESHOLD = 1000.0  # meters
# n_jobs=16 works better than -1 on this shared-memory system
XGB_PARAMS_CLF = {"learning_rate": 0.05, "max_depth": 10, "n_estimators": 500,
                  "objective": "binary:logistic", "n_jobs": 16, "random_state": 42,
                  "verbosity": 0}
XGB_PARAMS_REG = {"learning_rate": 0.05, "max_depth": 10, "n_estimators": 500,
                  "objective": "reg:squarederror", "n_jobs": 16, "random_state": 42,
                  "verbosity": 0}


def log(msg, fh=None):
    print(msg, flush=True)
    if fh:
        fh.write(msg + "\n")
        fh.flush()


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data(fh=None):
    log("=" * 70, fh)
    log("LOADING DATA", fh)
    log("=" * 70, fh)
    t0 = time.time()

    with h5py.File(H5_PATH, "r") as f:
        X = f["X"][:]
        y = f["y"][:]
        raw_dt = f["datetimes"][:]
        dt_strings = [v.decode("utf-8") if isinstance(v, bytes) else str(v)
                      for v in raw_dt]
        datetimes = pd.to_datetime(dt_strings, utc=True)
        ship_info = {key: f["ship_info"][key][:] for key in f["ship_info"].keys()}

    t_load = time.time() - t0
    log(f"Data loading took {t_load:.2f} seconds", fh)
    log(f"X.shape = {X.shape}, dtype = {X.dtype}", fh)
    log(f"y.shape = {y.shape}, dtype = {y.dtype}", fh)
    log(f"datetimes.shape = {datetimes.shape}", fh)
    for key in ship_info:
        log(f"ship_info/{key}: shape = {ship_info[key].shape}, dtype = {ship_info[key].dtype}", fh)
    log(f"HDF5 file size: {os.path.getsize(H5_PATH) / 1e9:.2f} GB", fh)

    return X, y, datetimes, ship_info, t_load


# ---------------------------------------------------------------------------
# 2. Verify dimensions
# ---------------------------------------------------------------------------
def verify_dimensions(X, y, datetimes, ship_info, fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: Dimensions of X, y, datetimes, ship_info", fh)
    log("=" * 70, fh)

    results = {}
    checks = [
        ("X_shape", X.shape, PAPER_X_SHAPE),
        ("y_shape", y.shape, PAPER_Y_SHAPE),
        ("datetimes_shape", datetimes.shape, PAPER_DT_SHAPE),
    ]
    for name, actual, paper in checks:
        match = actual == tuple(paper)
        results[name] = {"actual": actual, "paper": paper, "match": match}
        status = "REPRODUCED" if match else "MISMATCH"
        log(f"  {name}: actual={actual}, paper={paper} -> {status}", fh)

    for key in ("beam", "length", "type"):
        actual = ship_info[key].shape
        match = actual == PAPER_SHIP_INFO_SHAPE
        results[f"ship_info/{key}_shape"] = {"actual": actual,
                                              "paper": PAPER_SHIP_INFO_SHAPE,
                                              "match": match}
        status = "REPRODUCED" if match else "MISMATCH"
        log(f"  ship_info/{key}_shape: actual={actual}, paper={PAPER_SHIP_INFO_SHAPE} -> {status}", fh)

    return results


# ---------------------------------------------------------------------------
# 3. Verify recording period and windows
# ---------------------------------------------------------------------------
def verify_datetime(datetimes, fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: Ten-day recording period and 10-second windows", fh)
    log("=" * 70, fh)

    first_dt = datetimes[0]
    last_dt = datetimes[-1]
    n_unique = datetimes.nunique()
    n_total = len(datetimes)
    dates = datetimes.date
    unique_dates = np.unique(dates)
    n_days = len(unique_dates)

    log(f"  First datetime: {first_dt}", fh)
    log(f"  Last datetime:  {last_dt}", fh)
    log(f"  Number of unique datetimes: {n_unique} (total: {n_total})", fh)
    log(f"  Number of unique dates: {n_days}", fh)
    log(f"  Dates: {unique_dates}", fh)

    period_ok = (str(unique_dates[0]) == PAPER_RECORD_START and
                 str(unique_dates[-1]) == PAPER_RECORD_END and
                 n_days == 10)
    log(f"  Period 16-25 June 2023 with 10 days: {'REPRODUCED' if period_ok else 'MISMATCH'}", fh)

    diffs = datetimes.to_series().diff().dropna()
    all_10s = (diffs == pd.Timedelta(seconds=10)).all()
    n_10s = int((diffs == pd.Timedelta(seconds=10)).sum())
    n_not_10s = int((diffs != pd.Timedelta(seconds=10)).sum())
    max_gap = diffs.max()
    log(f"  Consecutive diffs: {n_10s} are exactly 10s, {n_not_10s} are not", fh)
    log(f"  Max gap between consecutive windows: {max_gap}", fh)
    log(f"  All diffs == 10s: {all_10s}", fh)

    seconds_span = (last_dt - first_dt).total_seconds()
    expected_windows = int(seconds_span / 10) + 1
    log(f"  Time span: {seconds_span:.0f} seconds", fh)
    log(f"  Expected windows if perfectly continuous: {expected_windows}", fh)
    log(f"  Actual windows: {n_total}", fh)
    log(f"  Missing windows: {expected_windows - n_total}", fh)

    windows_per_day = pd.Series(dates).value_counts().sort_index()
    log(f"  Windows per day:", fh)
    for d, c in windows_per_day.items():
        log(f"    {d}: {c}", fh)

    return {
        "first_datetime": str(first_dt),
        "last_datetime": str(last_dt),
        "n_unique": n_unique,
        "n_days": n_days,
        "period_matches": period_ok,
        "all_diffs_10s": all_10s,
        "n_diffs_10s": n_10s,
        "n_diffs_not_10s": n_not_10s,
        "max_gap": str(max_gap),
        "expected_windows_continuous": expected_windows,
        "actual_windows": n_total,
        "missing_windows": expected_windows - n_total,
        "windows_per_day": windows_per_day.to_dict(),
    }


# ---------------------------------------------------------------------------
# 4. Verify noisy channels
# ---------------------------------------------------------------------------
def verify_noisy_channels(X, fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: Noisy channels 59, 60, 61 set to zero", fh)
    log("=" * 70, fh)

    results = {}
    for ch in PAPER_NOISY_CHANNELS:
        chunk = 10000
        all_zero = True
        n_nonzero = 0
        total = 0
        max_val = 0.0
        for i in range(0, len(X), chunk):
            xs = X[i:i + chunk, ch, :]
            all_zero &= bool(np.all(xs == 0))
            n_nonzero += int(np.count_nonzero(xs))
            total += xs.size
            max_val = max(max_val, float(np.max(np.abs(xs))))
        results[ch] = {"all_zero": all_zero, "n_nonzero": n_nonzero,
                       "total": total, "max_abs": max_val,
                       "frac_nonzero": n_nonzero / total if total > 0 else 0.0}
        log(f"  Channel {ch}: all_zero={all_zero}, "
            f"non-zero={n_nonzero}/{total} ({100 * n_nonzero / total:.4f}%), "
            f"max_abs={max_val:.3e}", fh)

    for ch in [0, 249]:
        xs = X[0:1000, ch, :]
        log(f"  Channel {ch} (reference): max_abs={float(np.max(np.abs(xs))):.3e}, "
            f"all_zero={bool(np.all(xs == 0))}", fh)

    all_noisy_zero = all(results[ch]["all_zero"] for ch in PAPER_NOISY_CHANNELS)
    log(f"  All noisy channels exactly zero: {all_noisy_zero}", fh)
    results["all_exactly_zero"] = all_noisy_zero
    return results


# ---------------------------------------------------------------------------
# 5. Verify frequency bands (Eq. 1 and fbands.csv)
# ---------------------------------------------------------------------------
def verify_frequency_bands(fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: 100 logarithmic frequency bands (Eq. 1 and fbands.csv)", fh)
    log("=" * 70, fh)

    fmin = 4.0
    fmax = 100.0
    N0 = 104

    i = np.arange(N0 + 1)
    edges = fmin * (fmax / fmin) ** (i / N0)
    n_theoretical_intervals = len(edges) - 1

    remove_bands = set()
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if lo < 51 and hi > 49:
            remove_bands.add(b)
        if lo < 100 and hi > 98:
            remove_bands.add(b)

    kept = [(edges[b], edges[b + 1]) for b in range(len(edges) - 1)
            if b not in remove_bands]
    n_kept = len(kept)

    log(f"  Theoretical intervals (N0={N0}): {n_theoretical_intervals}", fh)
    log(f"  Bands removed (overlap 49-51 Hz or 98-100 Hz): {len(remove_bands)}", fh)
    log(f"  Bands kept: {n_kept}", fh)
    log(f"  Kept bands range: {kept[0][0]:.4f} to {kept[-1][1]:.4f} Hz", fh)

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        with z.open("misc/fbands.csv") as fh_zip:
            content = fh_zip.read().decode("utf-8")
    fbands_df = pd.read_csv(io.BytesIO(content.encode()), header=None)
    fbands_lower = fbands_df[0].values
    fbands_upper = fbands_df[1].values

    log(f"  fbands.csv: {len(fbands_df)} bands, {fbands_lower[0]:.4f} to {fbands_upper[-1]:.4f} Hz", fh)

    match = True
    for b in range(len(fbands_df)):
        if b < len(kept):
            if (abs(fbands_lower[b] - kept[b][0]) > 1e-6 or
                    abs(fbands_upper[b] - kept[b][1]) > 1e-6):
                match = False
                log(f"  MISMATCH at band {b}: "
                    f"csv=({fbands_lower[b]:.6f}, {fbands_upper[b]:.6f}) vs "
                    f"theory=({kept[b][0]:.6f}, {kept[b][1]:.6f})", fh)

    overlaps_49_51 = []
    for b in range(len(fbands_df)):
        lo, hi = fbands_lower[b], fbands_upper[b]
        if lo < 51 and hi > 49:
            overlaps_49_51.append((b, lo, hi))

    log(f"  fbands.csv matches theoretical (after removing overlaps): {match}", fh)
    log(f"  fbands.csv bands overlapping 49-51 Hz: {len(overlaps_49_51)}", fh)

    return {
        "n_theoretical_intervals": n_theoretical_intervals,
        "n_bands_removed": len(remove_bands),
        "n_bands_kept": n_kept,
        "n_fbands_csv": len(fbands_df),
        "fbands_matches_theory": match,
        "fbands_range": (float(fbands_lower[0]), float(fbands_upper[-1])),
        "n_overlaps_49_51": len(overlaps_49_51),
    }


# ---------------------------------------------------------------------------
# 6. Verify class balance at 1000 m
# ---------------------------------------------------------------------------
def verify_class_balance(y, fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: Class balance at 1,000 m distance threshold", fh)
    log("=" * 70, fh)

    n_le = int(np.sum(y <= DISTANCE_THRESHOLD))
    n_gt = int(np.sum(y > DISTANCE_THRESHOLD))
    n_lt = int(np.sum(y < DISTANCE_THRESHOLD))
    n_ge = int(np.sum(y >= DISTANCE_THRESHOLD))
    n_eq = int(np.sum(y == DISTANCE_THRESHOLD))

    log(f"  y <= 1000 m: {n_le}", fh)
    log(f"  y > 1000 m:  {n_gt}", fh)
    log(f"  y < 1000 m:  {n_lt}", fh)
    log(f"  y >= 1000 m: {n_ge}", fh)
    log(f"  y == 1000 m: {n_eq}", fh)
    log(f"  Paper claims: 22,347 vs 52,424 (total 74,771)", fh)
    log(f"  Data total: {n_le + n_gt}", fh)

    match_le = (n_le == PAPER_CLASS_BALANCE[0] and n_gt == PAPER_CLASS_BALANCE[1])
    log(f"  Matches paper (y <= 1000): {match_le}", fh)

    return {
        "n_le_1000": n_le,
        "n_gt_1000": n_gt,
        "n_lt_1000": n_lt,
        "n_ge_1000": n_ge,
        "n_eq_1000": n_eq,
        "paper_near": PAPER_CLASS_BALANCE[0],
        "paper_far": PAPER_CLASS_BALANCE[1],
        "matches_paper": match_le,
    }


# ---------------------------------------------------------------------------
# 7. Verify environmental ranges
# ---------------------------------------------------------------------------
def verify_environmental_ranges(fh=None):
    log("\n" + "=" * 70, fh)
    log("VERIFY: Environmental ranges (Section 4.3)", fh)
    log("=" * 70, fh)

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        with z.open("misc/meteorological_daily_summary.csv") as fh_zip:
            meteo_df = pd.read_csv(fh_zip)

    log(f"  meteorological_daily_summary.csv: {meteo_df.shape}", fh)

    var_map = {
        "wave_height_m": ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]"),
        "wave_period_s": ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]"),
        "wind_speed_ms": ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]"),
        "water_temperature_C": ("waterTemperature__noaa__min [°C]",
                                "waterTemperature__noaa__max [°C]"),
        "precipitation_mmh": ("precipitation__noaa__min [mm/h]",
                              "precipitation__noaa__max [mm/h]"),
        "current_speed_ms": ("currentSpeed__sg__min [m/s]",
                             "currentSpeed__sg__max [m/s]"),
    }

    results = {}
    for var, (min_col, max_col) in var_map.items():
        data_min = float(meteo_df[min_col].min())
        data_max = float(meteo_df[max_col].max())
        paper_min, paper_max = PAPER_ENV_RANGES[var]
        match = (abs(data_min - paper_min) < 0.01 and
                 abs(data_max - paper_max) < 0.01)
        results[var] = {"data_min": data_min, "data_max": data_max,
                        "paper_min": paper_min, "paper_max": paper_max,
                        "match": match}
        status = "REPRODUCED" if match else "MISMATCH"
        log(f"  {var}: data=[{data_min}, {data_max}], paper=[{paper_min}, {paper_max}] -> {status}", fh)

    return results


# ---------------------------------------------------------------------------
# 8. XGBoost baseline (Table 3)
# ---------------------------------------------------------------------------
def average_channels(X, NC):
    n_samples, n_channels, n_bands = X.shape
    n_groups = n_channels // NC
    X_reshaped = X[:, :n_groups * NC, :].reshape(n_samples, n_groups, NC, n_bands)
    X_avg = X_reshaped.mean(axis=2)
    return X_avg.reshape(n_samples, n_groups * n_bands)


def run_xgboost_baseline(X, y, datetimes, NC, fh=None):
    log("\n" + "=" * 70, fh)
    log(f"RUN: XGBoost baseline with day-wise 10-fold CV (NC={NC})", fh)
    log("=" * 70, fh)

    dates = datetimes.date
    unique_dates = sorted(np.unique(dates))
    n_folds = len(unique_dates)
    log(f"  Number of folds (days): {n_folds}", fh)
    log(f"  Distance threshold: {DISTANCE_THRESHOLD} m", fh)
    log(f"  XGBoost params: lr=0.05, max_depth=10, n_estimators=500, n_jobs=16", fh)

    y_bin = (y > DISTANCE_THRESHOLD).astype(int)

    fold_masks = []
    for test_date in unique_dates:
        test_mask = dates == test_date
        train_mask = ~test_mask
        fold_masks.append((train_mask, test_mask))

    X_flat = average_channels(X, NC)
    n_features = X_flat.shape[1]
    log(f"  Feature matrix: {X_flat.shape} ({n_features} features)", fh)

    clf_accs, clf_f1_global, clf_f1_c0, clf_f1_c1 = [], [], [], []
    reg_mae_global, reg_mae_below1k = [], []

    for fold_idx, (train_mask, test_mask) in enumerate(fold_masks):
        X_train = X_flat[train_mask]
        X_test = X_flat[test_mask]
        y_train_bin = y_bin[train_mask]
        y_test_bin = y_bin[test_mask]
        y_train_reg = y[train_mask]
        y_test_reg = y[test_mask]

        # Classification
        clf = XGBClassifier(**XGB_PARAMS_CLF)
        clf.fit(X_train, y_train_bin)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test_bin, y_pred)
        f1_g = f1_score(y_test_bin, y_pred, average="weighted")
        f1_0 = f1_score(y_test_bin, y_pred, pos_label=0)
        f1_1 = f1_score(y_test_bin, y_pred, pos_label=1)

        clf_accs.append(acc)
        clf_f1_global.append(f1_g)
        clf_f1_c0.append(f1_0)
        clf_f1_c1.append(f1_1)

        # Regression
        reg = XGBRegressor(**XGB_PARAMS_REG)
        reg.fit(X_train, y_train_reg)
        y_pred_reg = reg.predict(X_test)

        mae_g = mean_absolute_error(y_test_reg, y_pred_reg)
        below_mask = y_test_reg < DISTANCE_THRESHOLD
        if below_mask.sum() > 0:
            mae_b = mean_absolute_error(y_test_reg[below_mask],
                                        y_pred_reg[below_mask])
        else:
            mae_b = float("nan")

        reg_mae_global.append(mae_g)
        reg_mae_below1k.append(mae_b)

        log(f"    Fold {fold_idx} ({unique_dates[fold_idx]}): "
            f"acc={acc:.4f}, f1_w={f1_g:.4f}, f1_c0={f1_0:.4f}, f1_c1={f1_1:.4f}, "
            f"mae={mae_g:.2f}, mae_below1k={mae_b:.2f}", fh)

    mean_acc = np.mean(clf_accs)
    mean_f1_g = np.mean(clf_f1_global)
    mean_f1_0 = np.mean(clf_f1_c0)
    mean_f1_1 = np.mean(clf_f1_c1)
    mean_mae_g = np.mean(reg_mae_global)
    mean_mae_b = np.nanmean(reg_mae_below1k)

    paper = TABLE_3[NC]
    log(f"\n  NC={NC} AVERAGED RESULTS:", fh)
    log(f"    Accuracy: {100 * mean_acc:.2f}% (paper: {paper['acc']}%)", fh)
    log(f"    Global F1: {100 * mean_f1_g:.2f}% (paper: {paper['f1_global']}%)", fh)
    log(f"    Class 0 F1: {100 * mean_f1_0:.2f}% (paper: {paper['f1_c0']}%)", fh)
    log(f"    Class 1 F1: {100 * mean_f1_1:.2f}% (paper: {paper['f1_c1']}%)", fh)
    log(f"    Global MAE: {mean_mae_g:.2f} m (paper: {paper['mae_global']} m)", fh)
    log(f"    Below-1000 m MAE: {mean_mae_b:.2f} m (paper: {paper['mae_below1k']} m)", fh)

    return {
        "n_features": n_features,
        "accuracy": 100 * mean_acc,
        "f1_global": 100 * mean_f1_g,
        "f1_class0": 100 * mean_f1_0,
        "f1_class1": 100 * mean_f1_1,
        "mae_global": mean_mae_g,
        "mae_below1k": mean_mae_b,
        "paper": paper,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Verify Marlinks-NS DAS dataset findings")
    parser.add_argument("--nc", type=int, action="append", default=[250],
                        choices=[10, 50, 250],
                        help="Run XGBoost baseline for N channels (default: 250)")
    parser.add_argument("--skip-xgb", action="store_true",
                        help="Skip the XGBoost baseline (structural checks only)")
    args = parser.parse_args()

    with open(RESULTS_PATH, "w") as fh:
        log("=" * 70, fh)
        log("MARLINKS-NS DAS DATASET VERIFICATION", fh)
        log("Paper: arXiv:2607.28306 (Ramirez-Torres et al.)", fh)
        log("=" * 70, fh)

        # Load data
        X, y, datetimes, ship_info, t_load = load_data(fh)

        # Verify dimensions
        dim_results = verify_dimensions(X, y, datetimes, ship_info, fh)

        # Verify datetime
        dt_results = verify_datetime(datetimes, fh)

        # Verify noisy channels
        noise_results = verify_noisy_channels(X, fh)

        # Verify frequency bands
        band_results = verify_frequency_bands(fh)

        # Verify class balance
        cb_results = verify_class_balance(y, fh)

        # Verify environmental ranges
        env_results = verify_environmental_ranges(fh)

        # Run XGBoost baseline
        xgb_results = {}
        if not args.skip_xgb:
            for NC in args.nc:
                res = run_xgboost_baseline(X, y, datetimes, NC, fh)
                xgb_results[NC] = res

        # Summary
        log("\n" + "=" * 70, fh)
        log("SUMMARY", fh)
        log("=" * 70, fh)
        log(f"Data loading time: {t_load:.2f} seconds", fh)
        log(f"X shape: {X.shape} (paper: {PAPER_X_SHAPE}) -> "
            f"{'REPRODUCED' if X.shape == PAPER_X_SHAPE else 'MISMATCH'}", fh)
        log(f"y shape: {y.shape} (paper: {PAPER_Y_SHAPE}) -> "
            f"{'REPRODUCED' if y.shape == PAPER_Y_SHAPE else 'MISMATCH'}", fh)
        log(f"Datetimes span: {dt_results['first_datetime']} to {dt_results['last_datetime']}", fh)
        log(f"10-day period: {'REPRODUCED' if dt_results['period_matches'] else 'MISMATCH'}", fh)
        log(f"All 10-second spacing: {dt_results['all_diffs_10s']} "
            f"({dt_results['n_diffs_not_10s']} non-10s diffs, max gap {dt_results['max_gap']})", fh)
        log(f"Noisy channels 59-61 exactly zero: {noise_results['all_exactly_zero']}", fh)
        log(f"Class balance (y<=1000): {cb_results['n_le_1000']} vs {cb_results['n_gt_1000']} "
            f"(paper: {PAPER_CLASS_BALANCE[0]} vs {PAPER_CLASS_BALANCE[1]}) -> "
            f"{'REPRODUCED' if cb_results['matches_paper'] else 'MISMATCH'}", fh)
        log(f"Frequency bands (fbands.csv): {band_results['n_fbands_csv']} bands, "
            f"matches theory: {band_results['fbands_matches_theory']}", fh)

        for NC, res in xgb_results.items():
            p = res["paper"]
            log(f"  XGBoost NC={NC}: acc={res['accuracy']:.2f}% (paper {p['acc']}%), "
                f"f1_w={res['f1_global']:.2f}% (paper {p['f1_global']}%), "
                f"f1_c0={res['f1_class0']:.2f}% (paper {p['f1_c0']}%), "
                f"f1_c1={res['f1_class1']:.2f}% (paper {p['f1_c1']}%), "
                f"mae={res['mae_global']:.2f}m (paper {p['mae_global']}m), "
                f"mae_b1k={res['mae_below1k']:.2f}m (paper {p['mae_below1k']}m)", fh)

    log(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
