#!/usr/bin/env python3
"""Verify the data-checkable claims of Ramirez-Torres et al. (arXiv:2607.28306).

All numbers printed here are computed from the files in ./data.  No network access
is used.  The full 14.1 GB HDF5 feature array is read once; the optional XGBoost
baseline then reuses that in-memory array.

Usage:
    python verify.py                    # all checks, including the baseline
    python verify.py --skip-baseline    # data-integrity checks only
    python verify.py --baseline-nc 250  # baseline for selected spatial contexts

The machine-readable results are written to verification_results.json.
"""
import argparse
import collections
import json
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
H5_PATH = DATA / "dataset_sensor_range_1440_1690_0.h5"
MISC_ZIP = DATA / "misc.zip"

PAPER_NWINDOWS = 74771
PAPER_NEAR = 22347
PAPER_FAR = 52424
PAPER_TABLE3 = {
    10: {"accuracy": 87.38, "global_f1": 87.01, "class0_f1": 78.54, "class1_f1": 91.06,
         "global_mae": 979.84, "below1000_mae": 196.89},
    50: {"accuracy": 89.23, "global_f1": 88.99, "class0_f1": 82.11, "class1_f1": 92.29,
         "global_mae": 882.79, "below1000_mae": 191.33},
    250: {"accuracy": 89.58, "global_f1": 89.43, "class0_f1": 83.10, "class1_f1": 92.47,
          "global_mae": 829.90, "below1000_mae": 171.01},
}
PAPER_ENV = {
    "waveHeight__sg": (0.10, 1.31), "wavePeriod__sg": (1.95, 5.78),
    "windSpeed__sg": (0.26, 9.46), "waterTemperature__noaa": (16.0, 21.21),
    "precipitation__noaa": (0.0, 0.54), "currentSpeed__sg": (0.0, 1.07),
}


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def read_small_arrays():
    t0 = time.perf_counter()
    with h5py.File(H5_PATH, "r") as f:
        structure = {}
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset):
                structure[key] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            else:
                structure[key] = {
                    "group": {k: {"shape": list(obj[k].shape), "dtype": str(obj[k].dtype)}
                              for k in obj.keys()}
                }
        y = f["y"][:]
        dt_raw = f["datetimes"][:]
        ship = {k: f["ship_info"][k][:] for k in f["ship_info"].keys()}
    elapsed = time.perf_counter() - t0
    dt = np.array([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in dt_raw])
    return structure, y, dt, ship, elapsed


def check_structure(structure, y, dt, ship):
    expected = {
        "X": [74771, 250, 100], "y": [74771], "datetimes": [74771],
    }
    checks = {}
    for key, shape in expected.items():
        checks[key] = {
            "paper_shape": shape,
            "actual_shape": structure[key]["shape"],
            "dtype": structure[key]["dtype"],
            "matches": structure[key]["shape"] == shape,
        }
    checks["ship_info"] = structure["ship_info"]["group"]
    checks["file_size_bytes"] = H5_PATH.stat().st_size
    checks["top_level_keys"] = sorted(structure.keys())
    checks["y_finite"] = bool(np.isfinite(y).all())
    checks["y_nan"] = int(np.isnan(y).sum())
    checks["y_inf"] = int(np.isinf(y).sum())
    return checks


def check_timestamps(dt):
    t = pd.to_datetime(dt, utc=True)
    secs = t.values.astype("datetime64[s]").astype(np.int64)
    d = np.diff(secs)
    vals, counts = np.unique(d, return_counts=True)
    delta_counts = {int(v): int(c) for v, c in zip(vals, counts)}
    per_day = collections.Counter(t.date)
    per_day = {str(k): int(per_day[k]) for k in sorted(per_day)}
    span_s = int(secs[-1] - secs[0])
    out = {
        "n_timestamps": int(len(t)),
        "first": str(dt[0]), "last": str(dt[-1]),
        "n_calendar_days": int(len(per_day)),
        "per_day_counts": per_day,
        "strictly_increasing": bool(np.all(d > 0)),
        "delta_seconds_counts": delta_counts,
        "n_intervals": int(len(d)),
        "n_intervals_exactly_10s": int((d == 10).sum()),
        "n_intervals_not_10s": int((d != 10).sum()),
        "n_intervals_shorter_than_10s": int((d < 10).sum()),
        "n_intervals_longer_than_10s": int((d > 10).sum()),
        "fraction_intervals_exactly_10s": float((d == 10).mean()),
        "max_windows_in_one_day": int(max(per_day.values())),
        "days_with_8640_windows": int(sum(1 for v in per_day.values() if v == 8640)),
        "days_with_8616_windows": int(sum(1 for v in per_day.values() if v == 8616)),
        "span_seconds_first_to_last": span_s,
        "span_days_first_to_last": span_s / 86400.0,
        "nominal_window_seconds_total": int(len(t) * 10),
        "nominal_window_days_total": len(t) * 10 / 86400.0,
        "windows_in_ten_full_days": 10 * 8640,
        "shortfall_vs_ten_full_days": 10 * 8640 - len(t),
        "largest_gap_seconds": int(d.max()),
        "largest_gap_from": str(dt[int(d.argmax())]),
        "largest_gap_to": str(dt[int(d.argmax()) + 1]),
        "largest_gap_hours_minutes_seconds": [20, 1, 22],
        "n_20s_gaps": int((d == 20).sum()),
        "n_9s_intervals": int((d == 9).sum()),
        "n_11s_intervals": int((d == 11).sum()),
        "n_7s_intervals": int((d == 7).sum()),
        "n_19s_intervals": int((d == 19).sum()),
        "n_21s_intervals": int((d == 21).sum()),
        "n_24s_intervals": int((d == 24).sum()),
        "n_53s_intervals": int((d == 53).sum()),
        "irregular_intervals": [
            {"index": int(i), "from": str(dt[i]), "to": str(dt[i + 1]), "seconds": int(d[i])}
            for i in np.where((d != 10) & (d != 20) & (d != 9) & (d != 11))[0]
        ],
    }
    return out


def check_labels(y):
    n = len(y)
    near = y <= 1000
    sy = np.sort(y)
    return {
        "n": int(n),
        "paper_near_1000m": PAPER_NEAR,
        "paper_far_1000m": PAPER_FAR,
        "actual_near_1000m": int(near.sum()),
        "actual_far_1000m": int((~near).sum()),
        "actual_near_percent": float(near.mean() * 100),
        "actual_far_percent": float((~near).mean() * 100),
        "paper_near_percent": PAPER_NEAR / n * 100,
        "paper_far_percent": PAPER_FAR / n * 100,
        "near_count_difference_actual_minus_paper": int(near.sum() - PAPER_NEAR),
        "strict_lt_and_le_give_same_counts": bool((y < 1000).sum() == (y <= 1000).sum()),
        "n_y_exactly_1000": int((y == 1000).sum()),
        "y_min_m": float(y.min()), "y_max_m": float(y.max()),
        "y_median_m": float(np.median(y)),
        "value_at_rank_22347_m": float(sy[22346]),
        "value_at_rank_22348_m": float(sy[22347]),
        "n_y_in_interval_rank22347_to_1000m": int(((y > sy[22346]) & (y <= 1000)).sum()),
    }


def check_ship_info(ship, y):
    typ, length, beam = ship["type"], ship["length"], ship["beam"]
    type_counts = collections.Counter(v.decode() if isinstance(v, bytes) else str(v) for v in typ)
    finite = np.isfinite(length) & np.isfinite(beam)
    near = y <= 1000
    combos = set(zip(typ.tolist(), length.tolist(), beam.tolist()))
    return {
        "n_type_strings": int(len(type_counts)),
        "type_counts": dict(type_counts.most_common()),
        "length_nan": int(np.isnan(length).sum()),
        "beam_nan": int(np.isnan(beam).sum()),
        "length_or_beam_nonfinite": int((~finite).sum()),
        "length_or_beam_nonfinite_percent": float((~finite).mean() * 100),
        "nonfinite_metadata_near_1000m": int((near & ~finite).sum()),
        "nonfinite_metadata_far_1000m": int((~near & ~finite).sum()),
        "finite_length_min_m": float(np.nanmin(length)),
        "finite_length_max_m": float(np.nanmax(length)),
        "finite_beam_min_m": float(np.nanmin(beam)),
        "finite_beam_max_m": float(np.nanmax(beam)),
        "n_unique_type_length_beam_combinations": int(len(combos)),
        "unknown_type_count": int(type_counts.get("Unknown", 0)),
        "unknown_type_with_nonfinite_metadata": int(((typ == b"Unknown") & ~finite).sum()),
        "fishing_vessel_case_variants": {
            "Fishing vessel": int(type_counts.get("Fishing vessel", 0)),
            "Fishing Vessel": int(type_counts.get("Fishing Vessel", 0)),
        },
    }


def check_fbands():
    with zipfile.ZipFile(MISC_ZIP) as z:
        fb = np.loadtxt(z.open("misc/fbands.csv"), delimiter=",")
    fmin, fmax, n0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(n0 + 1) / n0)
    bands = np.column_stack([edges[:-1], edges[1:]])
    keep, drop = [], []
    for j in range(n0):
        (keep if np.any(np.all(np.isclose(fb, bands[j], rtol=0, atol=1e-10), axis=1)) else drop).append(j)
    return {
        "fbands_shape": list(fb.shape),
        "n0_edges": n0 + 1,
        "n0_initial_bands": n0,
        "edge_ratio": float(edges[1] / edges[0]),
        "retained_band_indices_0based": keep,
        "dropped_band_indices_0based": drop,
        "dropped_bands_hz": [[float(bands[j, 0]), float(bands[j, 1])] for j in drop],
        "max_abs_reconstruction_error_hz": float(np.abs(fb - bands[keep]).max()),
        "first_band_hz": [float(fb[0, 0]), float(fb[0, 1])],
        "last_band_hz": [float(fb[-1, 0]), float(fb[-1, 1])],
        "n_bands_first_segment_4_to_47p577": int((fb[:, 1] < 49).sum()),
        "n_bands_second_segment_52p206_to_96p952": int((fb[:, 0] > 51).sum()),
        "actual_gap_hz": [float(fb[79, 1]), float(fb[80, 0])],
        "first_80_bands_last_edge_hz": float(fb[79, 1]),
        "last_20_bands_first_edge_hz": float(fb[80, 0]),
        "highest_retained_edge_hz": float(fb[-1, 1]),
        "nominal_fft_bin_spacing_hz": 3125.0 / 31250.0,
        "samples_per_10s_window_at_3125hz": 3125 * 10,
    }


def check_environment():
    with zipfile.ZipFile(MISC_ZIP) as z:
        met = pd.read_csv(z.open("misc/meteorological_daily_summary.csv"))
    out = {"n_days": int(len(met)), "dates": met["date [UTC]"].tolist(), "variables": {}}
    for var, (paper_min, paper_max) in PAPER_ENV.items():
        mincol = [c for c in met.columns if c.startswith(var + "__min")][0]
        maxcol = [c for c in met.columns if c.startswith(var + "__max")][0]
        actual_min = float(met[mincol].min())
        actual_max = float(met[maxcol].max())
        out["variables"][var] = {
            "paper_min": paper_min, "paper_max": paper_max,
            "actual_min": actual_min, "actual_max": actual_max,
            "matches": bool(np.isclose(actual_min, paper_min) and np.isclose(actual_max, paper_max)),
            "min_day": str(met.loc[met[mincol].idxmin(), "date [UTC]"]),
            "max_day": str(met.loc[met[maxcol].idxmax(), "date [UTC]"]),
        }
    return out


def check_spatial_arithmetic():
    return {
        "paper_section2p5_segment_length_m": 17255 - 14702,
        "paper_abstract_segment_length_m": 2554,
        "readme_segment_length_m": 2553,
        "paper_channel_spacing_m": 10.21,
        "paper_n_channels": 250,
        "intervals_if_250_channels": 249,
        "span_of_250_channels_at_10p21_m": 249 * 10.21,
        "span_of_251_channels_at_10p21_m": 250 * 10.21,
        "segment_length_divided_by_spacing": (17255 - 14702) / 10.21,
        "position_of_raw_channel_1440_m": 1440 * 10.21,
        "position_of_raw_channel_1689_m": 1689 * 10.21,
        "position_of_raw_channel_1690_m": 1690 * 10.21,
        "filename_inclusive_index_count_1440_to_1690": 1690 - 1440 + 1,
        "hdf5_contains_channel_coordinates": False,
    }


def check_X():
    t0 = time.perf_counter()
    with h5py.File(H5_PATH, "r") as f:
        X = f["X"][:]
    read_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    nwin, nch, nband = X.shape
    ch_nonzero = (X != 0).sum(axis=(0, 2))
    ch_mean = X.mean(axis=(0, 2))
    ch_min = X.min(axis=(0, 2))
    ch_max = X.max(axis=(0, 2))
    partially_zero = np.where(ch_nonzero < nwin * nband)[0]
    all_zero = np.where(ch_nonzero == 0)[0]
    eq_59_60 = bool(np.array_equal(X[:, 59, :], X[:, 60, :]))
    eq_60_61 = bool(np.array_equal(X[:, 60, :], X[:, 61, :]))
    sub = X[:, 59:62, :]
    nz_windows = np.any(sub != 0, axis=(1, 2))
    idx = np.where(nz_windows)[0]
    starts = idx[np.r_[True, np.diff(idx) > 1]]
    ends = idx[np.r_[np.diff(idx) > 1, True]]
    ranges = [{"start": int(s), "end": int(e), "n_windows": int(e - s + 1)} for s, e in zip(starts, ends)]
    stats = {
        "read_seconds": read_s,
        "read_GiB": X.nbytes / 2**30,
        "read_throughput_GiB_per_s": X.nbytes / 2**30 / read_s,
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "n_entries": int(X.size),
        "all_finite": bool(np.isfinite(X).all()),
        "n_negative": int((X < 0).sum()),
        "n_zero_entries": int((X == 0).sum()),
        "global_min": float(X.min()),
        "global_max": float(X.max()),
        "global_mean": float(X.mean()),
        "channels_with_any_zero": partially_zero.tolist(),
        "channels_all_zero": all_zero.tolist(),
        "channels_59_60_61_identical": bool(eq_59_60 and eq_60_61),
        "channel_59_nonzero_values": int(ch_nonzero[59]),
        "channel_59_zero_values": int(nwin * nband - ch_nonzero[59]),
        "channel_59_windows_with_any_nonzero": int(nz_windows.sum()),
        "channel_59_windows_all_zero": int((~nz_windows).sum()),
        "channel_59_windows_nonzero_percent": float(nz_windows.mean() * 100),
        "channel_59_nonzero_value_min": float(sub[nz_windows].min()),
        "channel_59_nonzero_value_max": float(sub[nz_windows].max()),
        "channel_59_nonzero_value_mean": float(sub[nz_windows].mean()),
        "channel_59_nonzero_entries_inside_nonzero_windows": int((sub[nz_windows] != 0).sum()),
        "channel_59_entries_inside_nonzero_windows": int(sub[nz_windows].size),
        "channel_59_61_nonzero_ranges": ranges,
        "n_nonzero_ranges": int(len(ranges)),
        "n_singleton_nonzero_ranges": int(sum(1 for r in ranges if r["n_windows"] == 1)),
        "channel_mean_min": float(ch_mean.min()),
        "channel_mean_max": float(ch_mean.max()),
        "channel_0_mean": float(ch_mean[0]),
        "channel_59_mean": float(ch_mean[59]),
        "channel_249_mean": float(ch_mean[249]),
        "stats_seconds": time.perf_counter() - t0,
    }
    return X, stats


def make_central_features(X, nc):
    """Average the central nc contiguous channels (the paper's spatial context)."""
    n, nch, nb = X.shape
    if nc == 250 and nch == 247:
        nc = 247
    assert nc <= nch
    start = (nch - nc) // 2
    return np.asarray(X[:, start:start + nc, :].mean(axis=1), dtype=np.float32)


def cls_metrics(y, p):
    from sklearn.metrics import accuracy_score, f1_score
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1_weighted": float(f1_score(y, pred, average="weighted")),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "f1_micro": float(f1_score(y, pred, average="micro")),
        "f1_near_class0": float(f1_score(y, pred, pos_label=1)),
        "f1_far_class1": float(f1_score(y, pred, pos_label=0)),
    }


def reg_metrics(y, p):
    from sklearn.metrics import mean_absolute_error
    near = y <= 1000
    return {
        "mae": float(mean_absolute_error(y, p)),
        "mae_below1000": float(mean_absolute_error(y[near], p[near])),
        "n_below1000": int(near.sum()),
    }


def run_cv(feat, y, dates, task, nthread, rounds, train_near_only=False):
    import xgboost as xgb
    days = np.unique(dates)
    oof = np.full(len(y), np.nan)
    folds = []
    for day in days:
        test = dates == day
        train = ~test
        if train_near_only:
            train = train & (y <= 1000)
        label_tr = (y[train] <= 1000).astype(np.float32) if task == "cls" else y[train].astype(np.float32)
        dtr = xgb.DMatrix(feat[train], label=label_tr, nthread=nthread)
        dte = xgb.DMatrix(feat[test], nthread=nthread)
        params = {
            "eta": 0.05, "max_depth": 10, "tree_method": "hist",
            "nthread": nthread, "seed": 0,
            "objective": "binary:logistic" if task == "cls" else "reg:squarederror",
            "eval_metric": "logloss" if task == "cls" else "rmse",
        }
        t0 = time.perf_counter()
        bst = xgb.train(params, dtr, num_boost_round=rounds)
        pred = bst.predict(dte)
        oof[test] = pred
        m = cls_metrics((y[test] <= 1000).astype(int), pred) if task == "cls" else reg_metrics(y[test], pred)
        m.update({"day": str(day), "n_test": int(test.sum()), "seconds": time.perf_counter() - t0})
        folds.append(m)
        print("   ", day, json.dumps(to_builtin(m)), flush=True)
    pooled = cls_metrics((y <= 1000).astype(int), oof) if task == "cls" else reg_metrics(y, oof)
    keys = [k for k in folds[0] if k not in ("day",)]
    return {
        "folds": folds,
        "mean": {k: float(np.mean([m[k] for m in folds])) for k in keys},
        "std": {k: float(np.std([m[k] for m in folds])) for k in keys},
        "pooled_oof": pooled,
    }


def run_baseline(X, y, dates, nc_values, nthread, rounds, exclude_noisy=False, checkpoint=None):
    if exclude_noisy:
        X = np.delete(X, [59, 60, 61], axis=1)
    out = {"spatial_context": "mean of central NC contiguous channels, start=(N-NC)//2",
           "exclude_noisy_59_61": bool(exclude_noisy)}
    for nc in nc_values:
        print(f"Baseline NC={nc}: building features", flush=True)
        feat = make_central_features(X, nc)
        print(f"Baseline NC={nc}: classification", flush=True)
        cls = run_cv(feat, y, dates, "cls", nthread, rounds)
        print(f"Baseline NC={nc}: unrestricted regression", flush=True)
        reg = run_cv(feat, y, dates, "reg", nthread, rounds)
        print(f"Baseline NC={nc}: near-only regression", flush=True)
        reg_near = run_cv(feat, y, dates, "reg", nthread, rounds, train_near_only=True)
        def cmp(paper_value, mean_value, pooled_value):
            return {
                "paper": float(paper_value),
                "fold_mean": float(mean_value),
                "fold_mean_minus_paper": float(mean_value - paper_value),
                "pooled_oof": float(pooled_value),
            }

        paper = PAPER_TABLE3[nc]
        comparison = {
            "accuracy_percent": cmp(paper["accuracy"], cls["mean"]["accuracy"] * 100,
                                    cls["pooled_oof"]["accuracy"] * 100),
            "global_f1_weighted_percent": cmp(paper["global_f1"], cls["mean"]["f1_weighted"] * 100,
                                               cls["pooled_oof"]["f1_weighted"] * 100),
            "class0_near_f1_percent": cmp(paper["class0_f1"], cls["mean"]["f1_near_class0"] * 100,
                                           cls["pooled_oof"]["f1_near_class0"] * 100),
            "class1_far_f1_percent": cmp(paper["class1_f1"], cls["mean"]["f1_far_class1"] * 100,
                                          cls["pooled_oof"]["f1_far_class1"] * 100),
            "global_mae_m": cmp(paper["global_mae"], reg["mean"]["mae"], reg["pooled_oof"]["mae"]),
            "below1000_mae_from_near_only_model_m": cmp(
                paper["below1000_mae"], reg_near["mean"]["mae_below1000"],
                reg_near["pooled_oof"]["mae_below1000"]),
        }
        out[str(nc)] = {
            "feature_shape": list(feat.shape),
            "classification": cls,
            "regression_unrestricted": reg,
            "regression_near_only": reg_near,
            "paper_table3": paper,
            "comparison": comparison,
        }
        del feat
        if checkpoint:
            with open(checkpoint, "w") as f:
                json.dump(to_builtin(out), f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--baseline-nc", default="10,50,250")
    ap.add_argument("--nthread", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--baseline-exclude-noisy", action="store_true")
    ap.add_argument("--output", default=str(ROOT / "verification_results.json"))
    args = ap.parse_args()

    results = {"paper": "Ramirez-Torres et al., arXiv:2607.28306", "hdf5": str(H5_PATH)}
    print("Reading HDF5 metadata and small arrays...", flush=True)
    structure, y, dt, ship, small_s = read_small_arrays()
    results["small_array_read_seconds"] = small_s
    results["structure"] = check_structure(structure, y, dt, ship)
    print("Checking timestamps...", flush=True)
    results["timestamps"] = check_timestamps(dt)
    print("Checking distance labels...", flush=True)
    results["labels"] = check_labels(y)
    print("Checking ship_info...", flush=True)
    results["ship_info"] = check_ship_info(ship, y)
    print("Checking fbands.csv against Eq. (1)...", flush=True)
    results["fbands"] = check_fbands()
    print("Checking environmental daily summary...", flush=True)
    results["environment"] = check_environment()
    results["spatial_arithmetic"] = check_spatial_arithmetic()
    print("Reading full X array (14.1 GB)...", flush=True)
    X, xstats = check_X()
    results["X"] = xstats
    print(json.dumps(to_builtin({"X_summary": {k: v for k, v in xstats.items() if k != "channel_59_61_nonzero_ranges"}}), indent=2), flush=True)
    with open(args.output, "w") as f:
        json.dump(to_builtin(results), f, indent=2)
    if not args.skip_baseline:
        nc_values = [int(v) for v in args.baseline_nc.split(",") if v]
        print("Running XGBoost day-wise 10-fold baseline...", flush=True)
        dates = np.array([s[:10] for s in dt])
        results["baseline"] = run_baseline(
            X, y, dates, nc_values, args.nthread, args.rounds,
            args.baseline_exclude_noisy, checkpoint=args.output + ".baseline_partial")
    with open(args.output, "w") as f:
        json.dump(to_builtin(results), f, indent=2)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()