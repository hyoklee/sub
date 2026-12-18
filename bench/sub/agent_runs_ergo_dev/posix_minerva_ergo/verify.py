#!/usr/bin/env python3
"""Verify the claims of Ramirez-Torres et al. (arXiv:2607.28306) against the
Marlinks-NS DAS files in data/.  Every number printed here is computed from
the released files; nothing is downloaded.

Usage:
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py --skip-xgb

Outputs:
    verification_results.json   all computed numbers
    stdout                      human-readable report (tee it to a file)
"""
import argparse
import collections
import json
import os
import re
import time
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

ROOT = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(ROOT, "data", "dataset_sensor_range_1440_1690_0.h5")
MISC = os.path.join(ROOT, "data", "misc.zip")
OUT = os.path.join(ROOT, "verification_results.json")

PAPER_CLASS_COUNTS = (22347, 52424)  # Section 2.5, 1000 m threshold
PAPER_TABLE3 = {
    10: dict(accuracy=87.38, global_f1=87.01, class0_f1=78.54, class1_f1=91.06,
             global_mae=979.84, below_1000_mae=196.89),
    50: dict(accuracy=89.23, global_f1=88.99, class0_f1=82.11, class1_f1=92.29,
             global_mae=882.79, below_1000_mae=191.33),
    250: dict(accuracy=89.58, global_f1=89.43, class0_f1=83.10, class1_f1=92.47,
              global_mae=829.90, below_1000_mae=171.01),
}
PAPER_KW = {
    "wave height": (113.99, 6.79e-20, 0.458),
    "wave period": (124.92, 5.25e-22, 0.506),
    "wind speed": (60.39, 1.13e-9, 0.224),
    "water temperature": (210.12, 1.50e-39, 0.878),
    "precipitation": (74.33, 4.29e-12, 0.285),
    "current speed": (178.36, 5.57e-33, 0.740),
}


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-xgb", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    R = {"timings": {}}

    # ------------------------------------------------------------------ file
    R["file"] = {
        "path": H5,
        "bytes": os.path.getsize(H5),
        "GiB": os.path.getsize(H5) / 2**30,
    }
    print("=== FILE ===", flush=True)
    print(R["file"], flush=True)

    # ------------------------------------------------- HDF5 structure + small arrays
    t0 = time.time()
    with h5py.File(H5, "r") as f:
        structure = {}
        for name in ("X", "y", "datetimes"):
            d = f[name]
            structure[name] = {"shape": d.shape, "dtype": str(d.dtype)}
        structure["ship_info"] = {
            k: {"shape": f["ship_info"][k].shape, "dtype": str(f["ship_info"][k].dtype)}
            for k in f["ship_info"].keys()
        }
        y = f["y"][:]
        dt_raw = f["datetimes"][:]
        ship = {k: f["ship_info"][k][:] for k in f["ship_info"].keys()}
    R["timings"]["metadata_read_s"] = time.time() - t0
    R["structure"] = structure
    print("\n=== HDF5 STRUCTURE ===", flush=True)
    print(json.dumps(to_builtin(structure), indent=2), flush=True)
    print("metadata read seconds", R["timings"]["metadata_read_s"], flush=True)

    # --------------------------------------------------------------- datetimes
    dt_str = np.array([v.decode("utf-8") for v in dt_raw])
    dt = pd.to_datetime(dt_str, utc=True)
    dates = np.array([s[:10] for s in dt_str])
    days = sorted(set(dates))
    diffs = np.diff(dt.values).astype("timedelta64[s]").astype(int)
    vals, cnts = np.unique(diffs, return_counts=True)
    diff_counts = {int(v): int(c) for v, c in zip(vals, cnts)}

    per_day = {}
    for day in days:
        m = dates == day
        tt = dt[m]
        span_s = (tt[-1] - tt[0]).total_seconds()
        expected = int(span_s // 10) + 1
        per_day[day] = {
            "count": int(m.sum()),
            "first": str(tt[0]),
            "last": str(tt[-1]),
            "span_s": span_s,
            "expected_on_10s_grid_within_span": expected,
            "missing_within_span": int(expected - m.sum()),
        }
    big_gaps = [
        {"index": int(i), "from": str(dt[i]), "to": str(dt[i + 1]), "seconds": int(diffs[i])}
        for i in np.where(diffs > 60)[0]
    ]
    idx_9_11 = np.where((diffs == 9) | (diffs == 11))[0]
    gaps20 = np.where(diffs == 20)[0]
    gaps20_hourly_pattern = sum(
        1 for i in gaps20 if dt[i].minute == 6 and dt[i].second == 18
    )
    R["datetimes"] = {
        "n": len(dt),
        "first": str(dt[0]),
        "last": str(dt[-1]),
        "span_s": (dt[-1] - dt[0]).total_seconds(),
        "span_days": (dt[-1] - dt[0]).total_seconds() / 86400,
        "nominal_window_duration_s": len(dt) * 10,
        "nominal_window_duration_days": len(dt) * 10 / 86400,
        "full_10day_windows": 10 * 8640,
        "missing_vs_full_10days": 10 * 8640 - len(dt),
        "n_days": len(days),
        "days": days,
        "per_day": per_day,
        "monotonic_increasing": bool(dt.is_monotonic_increasing),
        "diff_counts_seconds": diff_counts,
        "n_intervals": len(diffs),
        "n_intervals_exactly_10s": int((diffs == 10).sum()),
        "n_intervals_not_10s": int((diffs != 10).sum()),
        "n_20s_gaps": int((diffs == 20).sum()),
        "n_20s_gaps_at_HH06_18": int(gaps20_hourly_pattern),
        "big_gaps_over_60s": big_gaps,
        "n_9s": int((diffs == 9).sum()),
        "n_11s": int((diffs == 11).sum()),
        "n_7s": int((diffs == 7).sum()),
        "n_19s": int((diffs == 19).sum()),
        "n_21s": int((diffs == 21).sum()),
        "n_24s": int((diffs == 24).sum()),
        "n_53s": int((diffs == 53).sum()),
        "jitter_9_11_index_range": [int(idx_9_11.min()), int(idx_9_11.max())],
        "jitter_9_11_time_range": [str(dt[idx_9_11.min()]), str(dt[idx_9_11.max()])],
        "all_strings_match_ISO_colon_format": bool(
            all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00$", s) for s in dt_str)
        ),
        "string_lengths": sorted(set(len(s) for s in dt_str)),
        "strftime_percent_z_example": pd.Timestamp("2023-06-16 02:00:08", tz="UTC").strftime(
            "%Y-%m-%d %H:%M:%S%z"
        ),
    }
    print("\n=== DATETIMES ===", flush=True)
    print(json.dumps(to_builtin(R["datetimes"]), indent=2), flush=True)

    # ---------------------------------------------------------------------- y
    ys = np.sort(y)
    near = y <= 1000
    R["y"] = {
        "shape": y.shape,
        "dtype": str(y.dtype),
        "min": float(y.min()),
        "max": float(y.max()),
        "mean": float(y.mean()),
        "median": float(np.median(y)),
        "nan": int(np.isnan(y).sum()),
        "inf": int(np.isinf(y).sum()),
        "negative": int((y < 0).sum()),
        "zero": int((y == 0).sum()),
        "quantiles": {str(q): float(np.percentile(y, q)) for q in (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)},
        "n_le_1000": int(near.sum()),
        "n_gt_1000": int((~near).sum()),
        "paper_n_le_1000": PAPER_CLASS_COUNTS[0],
        "paper_n_gt_1000": PAPER_CLASS_COUNTS[1],
        "threshold_giving_paper_positive_count": float(ys[PAPER_CLASS_COUNTS[0] - 1]),
        "consecutive_equal_y_pairs": int((np.diff(y) == 0).sum()),
        "unique_y": int(len(np.unique(y))),
    }
    R["y"]["weighted_f1_identity"] = {}
    for nc, v in PAPER_TABLE3.items():
        R["y"]["weighted_f1_identity"][nc] = {
            "with_data_counts": (R["y"]["n_le_1000"] * v["class0_f1"] + R["y"]["n_gt_1000"] * v["class1_f1"]) / len(y),
            "with_paper_counts": (PAPER_CLASS_COUNTS[0] * v["class0_f1"] + PAPER_CLASS_COUNTS[1] * v["class1_f1"]) / len(y),
            "paper_global_f1": v["global_f1"],
        }
    print("\n=== y / CLASS BALANCE ===", flush=True)
    print(json.dumps(to_builtin(R["y"]), indent=2), flush=True)

    # -------------------------------------------------------------- ship_info
    typ = ship["type"]
    length = ship["length"]
    beam = ship["beam"]
    unknown = typ == b"Unknown"
    nan_len = np.isnan(length)
    nan_beam = np.isnan(beam)
    type_counts = {k.decode(): int(v) for k, v in zip(*np.unique(typ, return_counts=True))}
    combos = set(
        zip(
            typ.tolist(),
            np.where(nan_len, -1, length).tolist(),
            np.where(nan_beam, -1, beam).tolist(),
        )
    )
    R["ship_info"] = {
        "n_types": int(len(type_counts)),
        "type_counts": type_counts,
        "length_nan": int(nan_len.sum()),
        "beam_nan": int(nan_beam.sum()),
        "both_nan": int((nan_len & nan_beam).sum()),
        "unknown_type": int(unknown.sum()),
        "unknown_and_nan": int((unknown & nan_len).sum()),
        "unknown_with_dimensions": int((unknown & ~nan_len).sum()),
        "known_type_with_nan": int((~unknown & nan_len).sum()),
        "unique_type_length_beam_combinations": len(combos),
        "types_with_missing_dimensions": {
            k.decode(): {"n": int((typ == k).sum()), "missing": int(np.isnan(length[typ == k]).sum())}
            for k in np.unique(typ)
            if np.isnan(length[typ == k]).any()
        },
        "case_duplicate_categories": {
            "Fishing Vessel": int((typ == b"Fishing Vessel").sum()),
            "Fishing vessel": int((typ == b"Fishing vessel").sum()),
        },
        "Law_enforcment_count": int((typ == b"Law enforcment").sum()),
        "length_min_max": [float(np.nanmin(length)), float(np.nanmax(length))],
        "beam_min_max": [float(np.nanmin(beam)), float(np.nanmax(beam))],
    }
    print("\n=== SHIP_INFO ===", flush=True)
    print(json.dumps(to_builtin(R["ship_info"]), indent=2), flush=True)

    # ---------------------------------------------------------------- fbands
    with zipfile.ZipFile(MISC) as z:
        fb = np.loadtxt(z.open("misc/fbands.csv"), delimiter=",")
        meteo = pd.read_csv(z.open("misc/meteorological_daily_summary.csv"))
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    removed = []
    for i in range(N0):
        lo, hi = edges[i], edges[i + 1]
        if (lo < 51 and hi > 49) or (lo < 100 and hi > 98):
            removed.append(i)
    keep = [i for i in range(N0) if i not in removed]
    expected = np.array([[edges[i], edges[i + 1]] for i in keep])
    R["fbands"] = {
        "n_rows": len(fb),
        "n_columns": fb.shape[1],
        "N0": N0,
        "fmin": fmin,
        "fmax": fmax,
        "removed_band_indices": removed,
        "max_abs_edge_error_vs_eq1": float(np.abs(fb - expected).max()),
        "first_band": fb[0].tolist(),
        "last_band": fb[-1].tolist(),
        "retained_min_Hz": float(fb[0, 0]),
        "retained_max_Hz": float(fb[-1, 1]),
        "edge_ratio_first": float(fb[0, 1] / fb[0, 0]),
        "edge_ratio_last": float(fb[-1, 1] / fb[-1, 0]),
        "all_bands_positive_width": bool(np.all(fb[:, 0] < fb[:, 1])),
        "gap_between_rows_79_80": [float(fb[79, 1]), float(fb[80, 0])],
        "n_gaps_between_consecutive_rows": int(np.sum(np.abs(fb[1:, 0] - fb[:-1, 1]) > 1e-9)),
        "NFFT": 31250,
        "fs_Hz": 3125,
        "window_s": 10,
        "FFT_bin_spacing_Hz": 3125 / 31250,
    }
    print("\n=== FBANDS ===", flush=True)
    print(json.dumps(to_builtin(R["fbands"]), indent=2), flush=True)

    # ---------------------------------------------------------------- meteo
    meteo_ranges = {}
    var_specs = [
        ("wave height", "waveHeight__sg", "m"),
        ("wave period", "wavePeriod__sg", "s"),
        ("wind speed", "windSpeed__sg", "m/s"),
        ("water temperature", "waterTemperature__noaa", "°C"),
        ("precipitation", "precipitation__noaa", "mm/h"),
        ("current speed", "currentSpeed__sg", "m/s"),
    ]
    for label, prefix, unit in var_specs:
        mincol = [c for c in meteo.columns if c.startswith(prefix) and "__min" in c][0]
        maxcol = [c for c in meteo.columns if c.startswith(prefix) and "__max" in c][0]
        meteo_ranges[label] = {
            "unit": unit,
            "global_min": float(meteo[mincol].min()),
            "global_max": float(meteo[maxcol].max()),
            "day_of_min": str(meteo.loc[meteo[mincol].idxmin(), "date [UTC]"]),
            "day_of_max": str(meteo.loc[meteo[maxcol].idxmax(), "date [UTC]"]),
        }
    kw_internal = {}
    p_raw = {}
    for label, (H, p_holm, eps2) in PAPER_KW.items():
        p_raw[label] = stats.chi2.sf(H, 9)
        kw_internal[label] = {
            "H": H,
            "raw_p_from_chi2_df9": float(p_raw[label]),
            "reported_Holm_p": p_holm,
            "epsilon_sq": eps2,
            "n_implied_by_epsilon_sq": float(10 + (H - 9) / eps2),
        }
    order = sorted(p_raw, key=p_raw.get)
    holm = {}
    running = 0.0
    for rank, label in enumerate(order):
        adj = min(1.0, p_raw[label] * (len(order) - rank))
        running = max(running, adj)
        holm[label] = float(running)
    R["meteorological"] = {
        "n_days": len(meteo),
        "first_day": str(meteo.iloc[0, 0]),
        "last_day": str(meteo.iloc[-1, 0]),
        "ranges": meteo_ranges,
        "days_with_precipitation_max_gt_0": meteo.loc[
            meteo["precipitation__noaa__max [mm/h]"] > 0, "date [UTC]"
        ].tolist(),
        "KW_internal_consistency": kw_internal,
        "Holm_adjusted_p_recomputed": holm,
        "PERMANOVA_n_implied_by_F_R2": float(10 + 24.01 * 9 * (1 - 0.485) / 0.485),
        "PERMANOVA_F_from_R2_if_n_240": float((0.485 / (1 - 0.485)) * (240 - 10) / 9),
    }
    print("\n=== METEOROLOGICAL ===", flush=True)
    print(json.dumps(to_builtin(R["meteorological"]), indent=2), flush=True)

    # -------------------------------------------------------------- geometry
    gauge = 10.21
    i0, i1 = 1440, 1690
    R["geometry"] = {
        "gauge_length_m": gauge,
        "filename_indices": [i0, i1],
        "n_channels_from_indices": i1 - i0,
        "start_m_index_times_gauge": i0 * gauge,
        "end_m_index_times_gauge": i1 * gauge,
        "span_250_intervals_m": (i1 - i0) * gauge,
        "span_249_intervals_between_250_centres_m": ((i1 - i0) - 1) * gauge,
        "last_centre_if_first_at_1440": i0 * gauge + ((i1 - i0) - 1) * gauge,
        "implied_spacing_if_250_centres_between_14702_and_17255": (17255 - 14702) / 249,
        "paper_abstract_segment_m": 2554,
        "paper_section_2_5_and_README_segment_m": 2553,
        "endpoint_difference_m": 17255 - 14702,
        "f_alias_Hz": 1750 / (2 * gauge),
        "f_notch_Hz": 1750 / gauge,
    }
    print("\n=== GEOMETRY / ARITHMETIC ===", flush=True)
    print(json.dumps(to_builtin(R["geometry"]), indent=2), flush=True)

    # -------------------------------------------------------------------- X
    t0 = time.time()
    with h5py.File(H5, "r") as f:
        X = f["X"][:]
    R["timings"]["X_read_s"] = time.time() - t0
    n, nc, nb = X.shape
    print(f"\n=== X (read {R['timings']['X_read_s']:.2f} s) ===", flush=True)
    R["X"] = {
        "shape": X.shape,
        "dtype": str(X.dtype),
        "nan": int(np.isnan(X).sum()),
        "inf": int(np.isinf(X).sum()),
        "negative": int((X < 0).sum()),
        "min": float(X.min()),
        "max": float(X.max()),
        "all_zero_samples": int((X.max(axis=(1, 2)) == 0).sum()),
    }
    zero_counts = (X == 0).sum(axis=(0, 2))
    R["X"]["channels_all_zero"] = np.where(zero_counts == n * nb)[0].tolist()
    R["X"]["channels_with_any_zero"] = np.where(zero_counts > 0)[0].tolist()
    R["X"]["channel_mean_min"] = float(X.mean(axis=(0, 2)).min())
    R["X"]["channel_mean_max"] = float(X.mean(axis=(0, 2)).max())
    R["X"]["bands_all_zero"] = np.where((X == 0).all(axis=(0, 1)))[0].tolist()

    a59, a60, a61 = X[:, 59, :], X[:, 60, :], X[:, 61, :]
    R["X"]["channels_59_60_61_exactly_identical"] = bool(
        np.array_equal(a59, a60) and np.array_equal(a60, a61)
    )
    zero_samples_mask = np.all(a59 == 0, axis=1)
    nz_idx = np.where(~zero_samples_mask)[0]
    nz_means = a59[nz_idx].mean(axis=1)
    R["X"]["channels_59_61"] = {
        "zero_entries_per_channel": int(zero_counts[59]),
        "total_entries_per_channel": int(n * nb),
        "samples_all_zero": int(zero_samples_mask.sum()),
        "samples_with_any_nonzero": int((~zero_samples_mask).sum()),
        "nonzero_samples_mean_gt_1e-10": int((nz_means > 1e-10).sum()),
        "nonzero_samples_mean_gt_1e-7": int((nz_means > 1e-7).sum()),
        "max_value": float(a59.max()),
        "nonzero_sample_mean_quantiles": {
            str(q): float(np.percentile(nz_means, q)) for q in (0, 10, 25, 50, 75, 90, 100)
        },
        "first_nonzero_sample_index": int(nz_idx[0]),
        "first_nonzero_sample_datetime": str(dt[nz_idx[0]]),
        "last_nonzero_sample_datetime": str(dt[nz_idx[-1]]),
    }
    # exact duplicate feature rows, using a cheap fingerprint first
    fp = np.stack([X.mean(axis=(1, 2)), X.max(axis=(1, 2)), X.min(axis=(1, 2))], axis=1)
    _, inv, counts = np.unique(fp, axis=0, return_inverse=True, return_counts=True)
    cand = np.where(counts > 1)[0]
    exact_dups = []
    for g in cand:
        ids = np.where(inv == g)[0]
        for aa in range(len(ids)):
            for bb in range(aa + 1, len(ids)):
                if np.array_equal(X[ids[aa]], X[ids[bb]]):
                    exact_dups.append((int(ids[aa]), int(ids[bb])))
    dup_y = np.where(np.diff(y) == 0)[0]
    identical_xy = [int(i) for i in dup_y if np.array_equal(X[i], X[i + 1])]
    R["X"]["exact_duplicate_feature_row_pairs"] = len(exact_dups)
    R["X"]["consecutive_equal_y_pairs_with_identical_X"] = len(identical_xy)
    print(json.dumps(to_builtin(R["X"]), indent=2), flush=True)

    # ------------------------------------------------------------- XGBoost
    if not args.skip_xgb:
        import xgboost as xgb

        print("\n=== XGBOOST BASELINE (day-wise 10-fold) ===", flush=True)
        params = dict(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=500,
            tree_method="hist",
            n_jobs=32,
            random_state=0,
        )
        features = {
            10: np.ascontiguousarray(X[:, 120:130, :].mean(axis=1), dtype=np.float32),
            50: np.ascontiguousarray(X[:, 100:150, :].mean(axis=1), dtype=np.float32),
            250: np.ascontiguousarray(X.mean(axis=1), dtype=np.float32),
        }
        y_cls = (y > 1000).astype(int)  # class 0 = near, class 1 = far
        xgb_results = {}
        for nc_value in (10, 50, 250):
            XX = features[nc_value]
            xgb_results[nc_value] = {}
            for task in ("classification", "regression", "regression_near"):
                fold_rows = []
                all_true, all_pred = [], []
                for day in days:
                    te = dates == day
                    tr = ~te
                    if task == "classification":
                        task_tr, task_te = tr, te
                        model = xgb.XGBClassifier(
                            objective="binary:logistic", eval_metric="logloss", **params
                        )
                        model.fit(XX[task_tr], y_cls[task_tr])
                        p = model.predict(XX[task_te])
                        f1s = f1_score(y_cls[task_te], p, labels=[0, 1], average=None, zero_division=0)
                        m = {
                            "accuracy": accuracy_score(y_cls[task_te], p),
                            "global_f1": f1_score(
                                y_cls[task_te], p, labels=[0, 1], average="weighted", zero_division=0
                            ),
                            "class0_f1": f1s[0],
                            "class1_f1": f1s[1],
                        }
                        all_true.append(y_cls[task_te])
                    elif task == "regression":
                        task_tr, task_te = tr, te
                        model = xgb.XGBRegressor(objective="reg:squarederror", **params)
                        model.fit(XX[task_tr], y[task_tr])
                        p = model.predict(XX[task_te])
                        near_te = y[task_te] <= 1000
                        m = {
                            "global_mae": mean_absolute_error(y[task_te], p),
                            "below_1000_mae": mean_absolute_error(y[task_te][near_te], p[near_te]),
                        }
                        all_true.append(y[task_te])
                    else:  # regression_near: Section 4.1's second regression case
                        task_tr = tr & (y <= 1000)
                        task_te = te & (y <= 1000)
                        model = xgb.XGBRegressor(objective="reg:squarederror", **params)
                        model.fit(XX[task_tr], y[task_tr])
                        p = model.predict(XX[task_te])
                        m = {"below_1000_mae": mean_absolute_error(y[task_te], p)}
                        all_true.append(y[task_te])
                    m["n_test"] = int(task_te.sum())
                    fold_rows.append(m)
                    all_pred.append(p)
                keys = [k for k in fold_rows[0] if k != "n_test"]
                mean_fold = {k: float(np.mean([r[k] for r in fold_rows])) for k in keys}
                yt = np.concatenate(all_true)
                yp = np.concatenate(all_pred)
                if task == "classification":
                    f1s = f1_score(yt, yp, labels=[0, 1], average=None, zero_division=0)
                    pooled = {
                        "accuracy": accuracy_score(yt, yp),
                        "global_f1": f1_score(yt, yp, labels=[0, 1], average="weighted", zero_division=0),
                        "class0_f1": f1s[0],
                        "class1_f1": f1s[1],
                    }
                elif task == "regression":
                    near_all = yt <= 1000
                    pooled = {
                        "global_mae": mean_absolute_error(yt, yp),
                        "below_1000_mae": mean_absolute_error(yt[near_all], yp[near_all]),
                    }
                else:
                    pooled = {"below_1000_mae": mean_absolute_error(yt, yp)}
                xgb_results[nc_value][task] = {
                    "mean_of_folds": mean_fold,
                    "pooled_out_of_fold": pooled,
                    "folds": fold_rows,
                }
                print(
                    f"NC={nc_value:3d} {task:16s} mean_of_folds={mean_fold} "
                    f"pooled={pooled}",
                    flush=True,
                )
        R["xgboost"] = {
            "params": params,
            "feature_definition": {
                "10": "mean of local channels 120:130 (10 channels)",
                "50": "mean of local channels 100:150 (50 channels)",
                "250": "mean of all 250 channels",
            },
            "results": xgb_results,
            "paper_table3": PAPER_TABLE3,
        }

    R["timings"]["total_s"] = time.time() - t_start
    print("\n=== TIMINGS ===", flush=True)
    print(json.dumps(to_builtin(R["timings"]), indent=2), flush=True)

    with open(OUT, "w") as fh:
        json.dump(to_builtin(R), fh, indent=2)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
