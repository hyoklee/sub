#!/usr/bin/env python3
"""Verify the checkable claims in Ramirez-Torres et al. against clio-core.

Run from this directory after ``source ./clio_env.sh``:

    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

The script never reads the Zenodo files directly.  All arrays and companion
files are obtained through cte_read from the already-running clio-core runtime.
It writes verification_output/results.json, CSV summaries, model predictions,
and diagnostic PNG figures.  Use --skip-xgb for the structural checks only.
"""

import os

# Avoid OpenBLAS oversubscription; XGBoost's n_jobs controls its own threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "32")

import argparse
import io
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER_CLASS_COUNTS = {"near": 22347, "far": 52424}
PAPER_TABLE3 = {
    10: {"accuracy": 87.38, "f1_weighted": 87.01, "f1_class0": 78.54, "f1_class1": 91.06, "global_mae": 979.84, "near_mae": 196.89},
    50: {"accuracy": 89.23, "f1_weighted": 88.99, "f1_class0": 82.11, "f1_class1": 92.29, "global_mae": 882.79, "near_mae": 191.33},
    250: {"accuracy": 89.58, "f1_weighted": 89.43, "f1_class0": 83.10, "f1_class1": 92.47, "global_mae": 829.90, "near_mae": 171.01},
}


def jsonable(value):
    """Convert numpy scalars/arrays to strict JSON values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def runs_of_consecutive(indices):
    """Inclusive runs for a sorted integer index array."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return []
    parts = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    return [{"start": int(p[0]), "stop": int(p[-1]), "count": int(len(p))} for p in parts]


def f1_for_label(y_true, y_pred, label):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=[label], average="macro"))


def run_classification(X, y, dates, nc, transform, n_jobs):
    from sklearn.metrics import accuracy_score, f1_score
    from xgboost import XGBClassifier

    if transform == "log10":
        features = np.log10(X + 1e-15)
    elif transform == "raw":
        features = X
    else:
        raise ValueError(transform)
    target = (y >= 1000).astype(np.int8)  # paper: class 0 near, class 1 far
    days = np.array(sorted(set(dates)))
    rows = []
    oof_pred = np.empty(len(y), dtype=np.int8)
    oof_prob = np.empty(len(y), dtype=np.float64)
    started = time.perf_counter()
    for day in days:
        train = dates != day
        test = ~train
        fold_started = time.perf_counter()
        model = XGBClassifier(
            n_estimators=500, max_depth=10, learning_rate=0.05,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=n_jobs, random_state=42,
        )
        model.fit(features[train], target[train], verbose=False)
        pred = model.predict(features[test])
        prob = model.predict_proba(features[test])[:, 1]
        oof_pred[test] = pred
        oof_prob[test] = prob
        rows.append({
            "day": day, "n": int(test.sum()),
            "near": int((target[test] == 0).sum()),
            "far": int((target[test] == 1).sum()),
            "accuracy": float(accuracy_score(target[test], pred)),
            "f1_weighted": float(f1_score(target[test], pred, average="weighted")),
            "f1_class0": f1_for_label(target[test], pred, 0),
            "f1_class1": f1_for_label(target[test], pred, 1),
            "seconds": time.perf_counter() - fold_started,
        })
        print("classification", transform, nc, rows[-1], flush=True)
    metric_names = ["accuracy", "f1_weighted", "f1_class0", "f1_class1"]
    macro = {m: float(np.mean([r[m] for r in rows])) for m in metric_names}
    pooled = {
        "accuracy": float(accuracy_score(target, oof_pred)),
        "f1_weighted": float(f1_score(target, oof_pred, average="weighted")),
        "f1_class0": f1_for_label(target, oof_pred, 0),
        "f1_class1": f1_for_label(target, oof_pred, 1),
    }
    return {
        "nc": nc, "transform": transform, "folds": rows,
        "macro_over_folds": macro, "pooled_oof": pooled,
        "seconds": time.perf_counter() - started,
    }, oof_pred, oof_prob


def run_regression(X, y, dates, nc, transform, n_jobs):
    from sklearn.metrics import mean_absolute_error
    from xgboost import XGBRegressor

    if transform == "log10":
        features = np.log10(X + 1e-15)
    elif transform == "raw":
        features = X
    else:
        raise ValueError(transform)
    days = np.array(sorted(set(dates)))
    rows = []
    oof_global = np.empty(len(y), dtype=np.float64)
    oof_near_model = np.full(len(y), np.nan, dtype=np.float64)
    started = time.perf_counter()
    for day in days:
        train = dates != day
        test = ~train
        near_train = train & (y < 1000)
        near_test = test & (y < 1000)
        common = dict(
            n_estimators=500, max_depth=10, learning_rate=0.05,
            objective="reg:squarederror", eval_metric="rmse",
            tree_method="hist", n_jobs=n_jobs, random_state=42,
        )
        fold_started = time.perf_counter()
        global_model = XGBRegressor(**common)
        global_model.fit(features[train], y[train], verbose=False)
        pred = global_model.predict(features[test])
        oof_global[test] = pred
        global_seconds = time.perf_counter() - fold_started

        near_started = time.perf_counter()
        near_model = XGBRegressor(**common)
        near_model.fit(features[near_train], y[near_train], verbose=False)
        near_pred = near_model.predict(features[near_test])
        oof_near_model[near_test] = near_pred
        rows.append({
            "day": day, "n": int(test.sum()), "near": int(near_test.sum()),
            "global_mae": float(mean_absolute_error(y[test], pred)),
            "global_model_near_mae": float(mean_absolute_error(y[near_test], pred[y[test] < 1000])),
            "near_model_near_mae": float(mean_absolute_error(y[near_test], near_pred)),
            "global_seconds": global_seconds,
            "near_seconds": time.perf_counter() - near_started,
        })
        print("regression", transform, nc, rows[-1], flush=True)
    metric_names = ["global_mae", "global_model_near_mae", "near_model_near_mae"]
    macro = {m: float(np.mean([r[m] for r in rows])) for m in metric_names}
    near = y < 1000
    pooled = {
        "global_mae": float(mean_absolute_error(y, oof_global)),
        "global_model_near_mae": float(mean_absolute_error(y[near], oof_global[near])),
        "near_model_near_mae": float(mean_absolute_error(y[near], oof_near_model[near])),
    }
    return {
        "nc": nc, "transform": transform, "folds": rows,
        "macro_over_folds": macro, "pooled_oof": pooled,
        "seconds": time.perf_counter() - started,
    }, oof_global, oof_near_model


def make_figures(out_dir, results, y, dates, fbands, met, noisy_zero_vectors, type_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = []
    daily = results["temporal"]["daily_counts"]
    day_labels = list(daily)
    x = np.arange(len(day_labels))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.bar(x, [daily[d] for d in day_labels], color="#3274a1")
    ax.axhline(8640, color="#c44e52", linestyle="--", label="8,640 = full UTC day")
    ax.set_xticks(x, [d[5:] for d in day_labels], rotation=45)
    ax.set_ylabel("10-s windows")
    ax.set_title("Released windows per UTC date")
    ax.legend()

    ax = axes[0, 1]
    ax.hist(y, bins=100, color="#55a868")
    ax.axvline(1000, color="#c44e52", linestyle="--", label="1,000 m threshold")
    ax.set_xlabel("Closest-vessel distance y (m)")
    ax.set_ylabel("Windows")
    ax.set_title(f"Labels: {(y < 1000).sum():,} near / {(y >= 1000).sum():,} far")
    ax.legend()

    ax = axes[1, 0]
    for i, (lo, hi) in enumerate(fbands):
        ax.plot([lo, hi], [i, i], color="#3274a1", linewidth=1)
    ax.axvspan(49, 51, color="#c44e52", alpha=0.25, label="excluded 49–51 Hz")
    ax.axvspan(98, 100, color="#dd8452", alpha=0.25, label="excluded 98–100 Hz")
    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Retained band index")
    ax.set_title("fbands.csv: 100 bands from the 104-interval construction")
    ax.legend()

    ax = axes[1, 1]
    zero_counts = noisy_zero_vectors.sum(axis=0)
    colors = ["#c44e52" if i in (59, 60, 61) else "#8172b3" for i in range(250)]
    ax.bar(np.arange(250), zero_counts, color=colors, width=1.0)
    ax.set_xlabel("Channel index in X")
    ax.set_ylabel("All-zero feature vectors")
    ax.set_title("Channels 59–61: mostly zero, but 862 nonzero windows each")
    fig.tight_layout()
    path = out_dir / "dataset_overview.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(path)

    # Daily environmental ranges, directly from the released min/max CSV.
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    env_specs = [
        ("waveHeight__sg", "Wave height (m)"),
        ("wavePeriod__sg", "Wave period (s)"),
        ("windSpeed__sg", "Wind speed (m/s)"),
        ("waterTemperature__noaa", "Water temperature (°C)"),
        ("precipitation__noaa", "Precipitation (mm/h)"),
        ("currentSpeed__sg", "Current speed (m/s)"),
    ]
    for ax, (prefix, label) in zip(axes.flat, env_specs):
        min_col = next(c for c in met.columns if c.startswith(prefix + "__min"))
        max_col = next(c for c in met.columns if c.startswith(prefix + "__max"))
        lo = met[min_col].to_numpy()
        hi = met[max_col].to_numpy()
        ax.vlines(x, lo, hi, color="#3274a1", linewidth=5, alpha=0.75)
        ax.scatter(x, lo, s=15, color="#3274a1")
        ax.scatter(x, hi, s=15, color="#3274a1")
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[-1]:
        ax.set_xticks(x, [d[5:] for d in day_labels], rotation=45)
    fig.suptitle("Released daily environmental minima and maxima, 16–25 June 2023")
    fig.tight_layout()
    path = out_dir / "environmental_ranges.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(path)

    # Sample-level distance distributions by the released type strings.
    plot_df = type_summary.sort_values("median_y", ascending=True)
    fig, ax = plt.subplots(figsize=(12, max(8, 0.3 * len(plot_df))))
    data = [plot_df["values"].iloc[i] for i in range(len(plot_df))]
    ax.boxplot(data, vert=False, showfliers=False, tick_labels=plot_df["type"].tolist())
    ax.axvline(1000, color="#c44e52", linestyle="--")
    ax.set_xlabel("Closest-vessel distance y (m); outliers hidden")
    ax.set_title("Distance distributions by released ship_info/type string")
    for i, n in enumerate(plot_df["n"], start=1):
        ax.text(0.99, i, f"n={n:,}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, color="#444444")
    fig.tight_layout()
    path = out_dir / "vessel_type_distances.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(path)

    if "baseline" in results and results["baseline"].get("classification"):
        baseline = results["baseline"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        ncs = [10, 50, 250]
        for metric, label in [("accuracy", "Accuracy"), ("f1_weighted", "Global F1"),
                              ("f1_class0", "Class 0 F1 (near)"), ("f1_class1", "Class 1 F1 (far)")]:
            paper = [PAPER_TABLE3[nc][metric] for nc in ncs]
            computed = [100 * next(r for r in baseline["classification"] if r["nc"] == nc and r["transform"] == "raw")["pooled_oof"][metric] for nc in ncs]
            axes[0].plot(ncs, paper, marker="o", linestyle="--", label=f"paper {label}")
            axes[0].plot(ncs, computed, marker="x", linestyle="-", label=f"computed {label}")
        axes[0].set_xscale("log")
        axes[0].set_xticks(ncs, ncs)
        axes[0].set_ylim(75, 95)
        axes[0].set_xlabel("Averaged contiguous channels")
        axes[0].set_ylabel("Percent")
        axes[0].set_title("Classification: paper vs pooled day-wise OOF")
        axes[0].legend(fontsize=7, ncol=2)
        for metric, label in [("global_mae", "Global MAE"), ("near_model_near_mae", "Below-1,000 m model MAE")]:
            paper = [PAPER_TABLE3[nc]["near_mae" if metric == "near_model_near_mae" else "global_mae"] for nc in ncs]
            computed = [next(r for r in baseline["regression"] if r["nc"] == nc and r["transform"] == "raw")["pooled_oof"][metric] for nc in ncs]
            axes[1].plot(ncs, paper, marker="o", linestyle="--", label=f"paper {label}")
            axes[1].plot(ncs, computed, marker="x", linestyle="-", label=f"computed {label}")
        axes[1].set_xscale("log")
        axes[1].set_xticks(ncs, ncs)
        axes[1].set_xlabel("Averaged contiguous channels")
        axes[1].set_ylabel("MAE (m)")
        axes[1].set_title("Regression: paper vs pooled day-wise OOF")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / "baseline_comparison.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figures.append(path)
    return [str(p) for p in figures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "verification_output")
    parser.add_argument("--skip-xgb", action="store_true")
    parser.add_argument("--xgb-threads", type=int, default=32)
    parser.add_argument("--log-sensitivity", action="store_true",
                        help="Also run 250-channel log10(X+1e-15) classification and regression")
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    import cte_read as cr

    results = {"source": "clio-core via cte_read; no direct Zenodo/HDF5 access", "read_timing": {}}
    timed_reads = []

    def read_array(name):
        started = time.perf_counter()
        value = cr.read_array(cr.h5_tag(name))
        elapsed = time.perf_counter() - started
        results["read_timing"][name] = elapsed
        timed_reads.append(elapsed)
        return value

    def read_file(name):
        started = time.perf_counter()
        value = cr.read_file(name)
        elapsed = time.perf_counter() - started
        results["read_timing"][name] = elapsed
        timed_reads.append(elapsed)
        if value is None:
            raise RuntimeError(f"{name} not found in clio-core")
        return value

    started_all = time.perf_counter()
    results["manifest"] = cr.manifest()
    results["schemas"] = {tag: {"dtype": cr.shape(tag)[0], "shape": cr.shape(tag)[1]} for tag in cr.datasets()}
    h5_manifest = next(r for r in results["manifest"] if r["path"].endswith(".h5"))
    results["hdf5_file_bytes"] = h5_manifest["size"]

    y = read_array("y")
    raw_datetimes = read_array("datetimes")
    ship_type_raw = read_array("ship_info/type")
    ship_length = read_array("ship_info/length")
    ship_beam = read_array("ship_info/beam")
    fbands_bytes = read_file("fbands.csv")
    met_bytes = read_file("meteorological_daily_summary.csv")

    datetime_strings = np.array([v.decode("utf-8") for v in raw_datetimes])
    dt = pd.to_datetime(datetime_strings, utc=True)
    dates = np.array([s[:10] for s in datetime_strings])
    ship_type = ship_type_raw.astype(str)
    fbands_df = pd.read_csv(io.BytesIO(fbands_bytes), header=None, names=["lower_hz", "upper_hz"])
    fbands = fbands_df[["lower_hz", "upper_hz"]].to_numpy()
    met = pd.read_csv(io.BytesIO(met_bytes))

    # Structural, label, and metadata checks that do not need X.
    results["array_checks"] = {
        "X_expected": {"dtype": "float64", "shape": [74771, 250, 100]},
        "X_actual": results["schemas"][cr.h5_tag("X")],
        "y_shape": list(y.shape), "y_dtype": str(y.dtype),
        "datetimes_shape": list(raw_datetimes.shape), "datetimes_dtype": str(raw_datetimes.dtype),
        "ship_info": {k: results["schemas"][cr.h5_tag("ship_info/" + k)] for k in ["type", "length", "beam"]},
        "first_timestamp": datetime_strings[0], "last_timestamp": datetime_strings[-1],
        "all_datetime_strings_iso_utc": bool(all(re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00", s) for s in datetime_strings)),
        "n_unique_datetimes": int(len(np.unique(datetime_strings))),
        "timestamps_monotonic": bool(dt.is_monotonic_increasing),
    }

    delta_s = np.diff(dt.asi8) // 1_000_000_000
    gap_counts = Counter(int(v) for v in delta_s)
    daily_counts = {d: int((dates == d).sum()) for d in sorted(set(dates))}
    unique_days = sorted(daily_counts)
    results["temporal"] = {
        "n_windows": int(len(y)), "n_intervals": int(len(delta_s)),
        "first": datetime_strings[0], "last": datetime_strings[-1],
        "unique_utc_dates": unique_days, "n_dates": len(unique_days),
        "daily_counts": daily_counts,
        "elapsed_first_to_last_seconds": int((dt[-1] - dt[0]).total_seconds()),
        "nominal_window_seconds": 10,
        "released_windows_duration_hours": float(len(y) * 10 / 3600),
        "intervals_exactly_10s": int((delta_s == 10).sum()),
        "intervals_not_10s": int((delta_s != 10).sum()),
        "intervals_less_than_10s": int((delta_s < 10).sum()),
        "intervals_greater_than_10s": int((delta_s > 10).sum()),
        "gap_seconds_counts": dict(sorted(gap_counts.items())),
        "max_gap_seconds": int(delta_s.max()),
        "max_gap_from": datetime_strings[int(np.argmax(delta_s))],
        "max_gap_to": datetime_strings[int(np.argmax(delta_s) + 1)],
        "expected_windows_in_10_full_utc_days": 86400,
        "missing_vs_10_full_utc_days": int(86400 - len(y)),
        "expected_10s_grid_first_to_last_inclusive": int((dt[-1] - dt[0]).total_seconds() // 10 + 1),
        "fewer_than_10s_grid_first_to_last": int((dt[-1] - dt[0]).total_seconds() // 10 + 1 - len(y)),
        "days_with_8616_windows": int(sum(v == 8616 for v in daily_counts.values())),
        "days_with_8640_windows": int(sum(v == 8640 for v in daily_counts.values())),
    }

    near = y < 1000
    results["labels"] = {
        "n": int(len(y)), "finite": int(np.isfinite(y).sum()),
        "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
        "min_m": float(y.min()), "median_m": float(np.median(y)), "max_m": float(y.max()),
        "mean_m": float(y.mean()), "exactly_1000m": int((y == 1000).sum()),
        "near_lt_1000m": int(near.sum()), "far_ge_1000m": int((~near).sum()),
        "near_percent": float(100 * near.mean()),
        "paper_near": PAPER_CLASS_COUNTS["near"], "paper_far": PAPER_CLASS_COUNTS["far"],
        "near_minus_paper": int(near.sum() - PAPER_CLASS_COUNTS["near"]),
        "far_minus_paper": int((~near).sum() - PAPER_CLASS_COUNTS["far"]),
        "paper_weighted_f1_using_released_counts_percent": float(100 * (near.sum() * 83.10 + (~near).sum() * 92.47) / len(y)),
        "paper_weighted_f1_using_paper_counts_percent": float(100 * (22347 * 83.10 + 52424 * 92.47) / len(y)),
    }

    # Eq. (1): 104 intervals; remove intervals overlapping [49,51] or [98,100].
    edges = 4.0 * (100.0 / 4.0) ** (np.arange(105) / 104)
    keep = [i for i in range(104)
            if not (edges[i] < 51 and edges[i + 1] > 49)
            and not (edges[i] < 100 and edges[i + 1] > 98)]
    expected_bands = np.array([[edges[i], edges[i + 1]] for i in keep])
    dropped = sorted(set(range(104)) - set(keep))
    results["frequency_bands"] = {
        "csv_shape": list(fbands_df.shape), "n_bands": int(len(fbands)),
        "n0_intervals": 104, "n0_edges": 105,
        "edge_ratio": float((100 / 4) ** (1 / 104)),
        "first_band_hz": fbands[0].tolist(), "last_band_hz": fbands[-1].tolist(),
        "dropped_zero_based_indices": dropped,
        "dropped_intervals_hz": [[float(edges[i]), float(edges[i + 1])] for i in dropped],
        "max_abs_difference_from_eq1_hz": float(np.max(np.abs(expected_bands - fbands))),
        "all_lower_below_upper": bool(np.all(fbands[:, 0] < fbands[:, 1])),
        "any_retained_band_overlaps_49_51": bool(np.any((fbands[:, 0] < 51) & (fbands[:, 1] > 49))),
        "any_retained_band_overlaps_98_100": bool(np.any((fbands[:, 0] < 100) & (fbands[:, 1] > 98))),
        "max_log_edge_spacing_error": float(np.max(np.abs(np.diff(np.log(edges)) - np.log(25) / 104))),
        "fft_samples_at_3125Hz_10s": 31250, "nominal_fft_bin_spacing_hz": 0.1,
        "f_alias_hz": float(1750 / (2 * 10.21)), "f_notch_hz": float(1750 / 10.21),
    }

    results["spatial_metadata"] = {
        "n_channels_in_X": int(results["schemas"][cr.h5_tag("X")]["shape"][1]),
        "position_datasets_in_release": [t for t in results["schemas"] if any(k in t.lower() for k in ["position", "distance", "latitude", "longitude", "depth"])],
        "file_name": cr.H5,
        "gauge_length_m_from_paper": 10.21,
        "channel_1440_position_m": float(1440 * 10.21),
        "channel_1690_position_m": float(1690 * 10.21),
        "endpoint_difference_m": float(1690 * 10.21 - 1440 * 10.21),
        "249_intervals_m": float(249 * 10.21),
        "paper_endpoint_difference_m": 17255 - 14702,
    }

    # ship_info summaries, including a case-insensitive duplicate check.
    type_df = pd.DataFrame({"type": ship_type, "y": y})
    grouped = type_df.groupby("type")["y"]
    type_summary = grouped.agg(n="size", min_y="min", q1_y=lambda s: s.quantile(0.25),
                               median_y="median", q3_y=lambda s: s.quantile(0.75), max_y="max").reset_index()
    values_by_type = {name: group.to_numpy() for name, group in grouped}
    type_summary["values"] = type_summary["type"].map(values_by_type)
    type_summary.drop(columns=["values"]).to_csv(out_dir / "vessel_type_summary.csv", index=False)
    lower_to_exact = {}
    for name in sorted(set(ship_type)):
        lower_to_exact.setdefault(name.lower(), []).append(name)
    duplicate_case_labels = {k: v for k, v in lower_to_exact.items() if len(v) > 1}
    missing_length = np.isnan(ship_length)
    missing_beam = np.isnan(ship_beam)
    results["ship_info_checks"] = {
        "n_exact_type_strings": int(type_summary.shape[0]),
        "n_case_insensitive_type_strings": int(len(lower_to_exact)),
        "case_duplicate_labels": duplicate_case_labels,
        "type_counts": {str(k): int(v) for k, v in zip(*np.unique(ship_type, return_counts=True))},
        "length_nan": int(missing_length.sum()), "beam_nan": int(missing_beam.sum()),
        "length_beam_nan_masks_identical": bool(np.array_equal(missing_length, missing_beam)),
        "length_nan_percent": float(100 * missing_length.mean()),
        "known_type_with_missing_dimensions": int(((ship_type != "Unknown") & missing_length).sum()),
        "unknown_type_with_missing_dimensions": int(((ship_type == "Unknown") & missing_length).sum()),
        "unknown_type_with_finite_dimensions": int(((ship_type == "Unknown") & ~missing_length).sum()),
        "length_min_m": float(np.nanmin(ship_length)), "length_max_m": float(np.nanmax(ship_length)),
        "beam_min_m": float(np.nanmin(ship_beam)), "beam_max_m": float(np.nanmax(ship_beam)),
        "beam_greater_than_length_count": int((ship_beam > ship_length).sum()),
        "empty_type_count": int((ship_type == "").sum()),
    }

    # Environmental ranges are checkable; time-resolved inferential tests are not.
    env_specs = [
        ("wave height", "waveHeight__sg", "m"),
        ("wave period", "wavePeriod__sg", "s"),
        ("wind speed", "windSpeed__sg", "m/s"),
        ("water temperature", "waterTemperature__noaa", "°C"),
        ("precipitation", "precipitation__noaa", "mm/h"),
        ("current speed", "currentSpeed__sg", "m/s"),
    ]
    env_results = {"n_daily_rows": int(len(met)), "dates": met["date [UTC]"].tolist(), "variables": {}}
    for label, prefix, unit in env_specs:
        min_col = next(c for c in met.columns if c.startswith(prefix + "__min"))
        max_col = next(c for c in met.columns if c.startswith(prefix + "__max"))
        lo = met[min_col].to_numpy()
        hi = met[max_col].to_numpy()
        env_results["variables"][label] = {
            "unit": unit, "overall_min": float(lo.min()), "overall_max": float(hi.max()),
            "dates_at_overall_min": met.loc[lo == lo.min(), "date [UTC]"].tolist(),
            "dates_at_overall_max": met.loc[hi == hi.max(), "date [UTC]"].tolist(),
            "daily_min_range": [float(lo.min()), float(lo.max())],
            "daily_max_range": [float(hi.min()), float(hi.max())],
            "days_with_max_above_zero": int((hi > 0).sum()),
        }
    env_results["dates_match_datetime_dates"] = env_results["dates"] == unique_days
    env_results["inferential_tests"] = "Not checkable: only daily min/max are released; time-resolved Stormglass responses are absent."
    results["environment"] = env_results

    # Read X exactly once here and derive all X-dependent structural checks and
    # the centered contiguous-channel averages used by the baseline experiment.
    started_x = time.perf_counter()
    X = cr.read_array(cr.h5_tag("X"))
    x_read_seconds = time.perf_counter() - started_x
    results["read_timing"]["X"] = x_read_seconds
    timed_reads.append(x_read_seconds)
    print("X read", X.shape, X.dtype, "seconds", x_read_seconds, flush=True)

    finite_all = bool(np.isfinite(X).all())
    global_min = float(X.min())
    global_max = float(X.max())
    global_mean = float(X.mean(dtype=np.float64))
    min_over_bands = X.min(axis=2)
    zero_vectors = min_over_bands == 0
    noisy_zero_vectors = zero_vectors[:, 59:62]
    noisy = X[:, 59:62, :]
    noisy_nonzero_window_mask = np.any(noisy != 0, axis=2)
    noisy_nonzero_counts = np.count_nonzero(noisy, axis=2)
    nonzero_union = np.any(noisy_nonzero_window_mask, axis=1)
    nonzero_indices = np.where(nonzero_union)[0]
    nonzero_runs = runs_of_consecutive(nonzero_indices)
    results["X_checks"] = {
        "shape": list(X.shape), "dtype": str(X.dtype), "n_values": int(X.size),
        "payload_bytes": int(X.nbytes), "all_finite": finite_all,
        "global_min": global_min, "global_max": global_max, "global_mean": global_mean,
        "total_all_zero_channel_vectors": int(zero_vectors.sum()),
        "all_zero_vectors_per_channel": zero_vectors.sum(axis=0).astype(int).tolist(),
        "channels_other_than_59_61_with_any_all_zero_vector": [int(i) for i in range(250) if i not in (59, 60, 61) and zero_vectors[:, i].any()],
        "noisy_indices": [59, 60, 61],
        "noisy_all_zero_windows_per_channel": noisy_zero_vectors.sum(axis=0).astype(int).tolist(),
        "noisy_nonzero_windows_per_channel": noisy_nonzero_window_mask.sum(axis=0).astype(int).tolist(),
        "noisy_nonzero_values_per_channel": noisy_nonzero_counts.sum(axis=0).astype(int).tolist(),
        "noisy_nonzero_window_masks_identical": bool(np.all(noisy_nonzero_window_mask == noisy_nonzero_window_mask[:, [0]])),
        "noisy_nonzero_window_count_union": int(nonzero_union.sum()),
        "noisy_nonzero_window_percent": float(100 * nonzero_union.mean()),
        "noisy_nonzero_indices_first_10": nonzero_indices[:10].astype(int).tolist(),
        "noisy_nonzero_indices_last_10": nonzero_indices[-10:].astype(int).tolist(),
        "noisy_nonzero_n_runs": len(nonzero_runs),
        "noisy_nonzero_longest_run": max(r["count"] for r in nonzero_runs),
        "noisy_nonzero_runs": nonzero_runs,
        "noisy_nonzero_daily_counts": {d: int((nonzero_union & (dates == d)).sum()) for d in unique_days},
        "channel_59_equals_60_all_values": bool(np.array_equal(noisy[:, 0, :], noisy[:, 1, :])),
        "channel_59_equals_61_all_values": bool(np.array_equal(noisy[:, 0, :], noisy[:, 2, :])),
        "noisy_nonzero_min": float(noisy[nonzero_union].min()),
        "noisy_nonzero_median": float(np.median(noisy[nonzero_union])),
        "noisy_nonzero_max": float(noisy[nonzero_union].max()),
        "all_nonzero_vectors_have_100_nonzero_bands": bool(np.all(noisy_nonzero_counts[nonzero_union] == 100)),
    }

    # Central contiguous blocks straddle the fairway near the middle of the
    # released segment (index 125, corresponding to the paper's ~16 km region).
    central_features = {}
    for nc in (10, 50, 250):
        start = (250 - nc) // 2
        stop = start + nc
        central_features[nc] = X[:, start:stop, :].mean(axis=1)
        results["X_checks"][f"central_{nc}_channels"] = [start, stop - 1]
    del noisy, min_over_bands, zero_vectors

    if not args.skip_xgb:
        baseline = {"protocol": {
            "folds": "10 held-out UTC dates; train on the other dates",
            "spatial_aggregation": "mean of central NC contiguous channels (10: 120–129, 50: 100–149, 250: 0–249)",
            "classification_target": "class 0: y < 1000 m; class 1: y >= 1000 m",
            "xgboost": {"n_estimators": 500, "max_depth": 10, "learning_rate": 0.05, "tree_method": "hist", "random_state": 42},
            "classification_global_f1": "support-weighted F1; both macro-over-folds and pooled OOF are reported",
            "regression": "one unrestricted MSE model; a separate model trained only on y < 1000 m for the proximity case",
        }, "paper_table3": PAPERTABLE3, "classification": [], "regression": []}
        prediction_arrays = {}
        configs = [("raw", 10), ("raw", 50), ("raw", 250)]
        if args.log_sensitivity:
            configs.append(("log10", 250))
        for transform, nc in configs:
            result, pred, prob = run_classification(central_features[nc], y, dates, nc, transform, args.xgb_threads)
            baseline["classification"].append(result)
            prediction_arrays[f"class_{transform}_{nc}_pred"] = pred
            prediction_arrays[f"class_{transform}_{nc}_prob"] = prob
        for transform, nc in configs:
            result, global_pred, near_pred = run_regression(central_features[nc], y, dates, nc, transform, args.xgb_threads)
            baseline["regression"].append(result)
            prediction_arrays[f"reg_{transform}_{nc}_global_pred"] = global_pred
            prediction_arrays[f"reg_{transform}_{nc}_near_pred"] = near_pred
        results["baseline"] = baseline
        np.savez(out_dir / "baseline_predictions.npz", **prediction_arrays)
    else:
        results["baseline"] = {"skipped": True}

    results["read_timing"]["total_payload_read_seconds"] = float(sum(timed_reads))
    results["read_timing"]["total_script_seconds_before_figures"] = float(time.perf_counter() - started_all)
    results["figures"] = make_figures(out_dir, results, y, dates, fbands, met, noisy_zero_vectors, type_summary)
    results["read_timing"]["total_script_seconds"] = float(time.perf_counter() - started_all)
    with open(out_dir / "results.json", "w") as f:
        json.dump(jsonable(results), f, indent=2, allow_nan=False)
    print("WROTE", out_dir / "results.json", flush=True)
    print("READ_TIMING", results["read_timing"], flush=True)


if __name__ == "__main__":
    main()
