#!/usr/bin/env python3
"""Verify the Marlinks-NS DAS paper's key findings against the clio-core data.

Run from the run directory with the clio-core environment loaded, e.g.:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

It reads ONLY from clio-core (via cte_read). It writes verify_results.json
and prints a human-readable summary. Every reported number is timed.
"""
import os
import sys
import time
import json
from io import StringIO

import numpy as np
import pandas as pd

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import cte_read as cr

RESULTS = {"checks": {}, "timings": {}}
t_all = time.time()


def clock(name):
    t = time.time()

    def elapsed():
        return time.time() - t

    RESULTS["timings"][name] = 0.0
    return elapsed


# ------------------------------------------------------------------ shapes
for ds in ["X", "y", "datetimes", "ship_info/type",
           "ship_info/length", "ship_info/beam"]:
    kind, shp = cr.shape(cr.h5_tag(ds))
    RESULTS["checks"][ds] = {"dtype": kind, "shape": list(shp)}

# ------------------------------------------------------------------ small arrays
y = cr.read_array(cr.h5_tag("y"))
dt_raw = cr.read_array(cr.h5_tag("datetimes"))
st = cr.read_array(cr.h5_tag("ship_info/type"))
le = cr.read_array(cr.h5_tag("ship_info/length"))
be = cr.read_array(cr.h5_tag("ship_info/beam"))

dts = np.array([x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)
                for x in dt_raw])
td = pd.Series(pd.to_datetime(dts, utc=True))

RESULTS["checks"]["datetime_first"] = str(td.iloc[0])
RESULTS["checks"]["datetime_last"] = str(td.iloc[-1])
RESULTS["checks"]["n_distinct_dates"] = int(td.dt.date.nunique())
date_counts = td.dt.date.value_counts().sort_index()
RESULTS["checks"]["date_counts"] = {str(k): int(v) for k, v in date_counts.items()}
RESULTS["checks"]["total_windows"] = int(len(y))

# non-overlapping 10-second windows?
diffs = np.diff(td.values.astype("datetime64[s]").astype(np.int64))
RESULTS["checks"]["dt_min_diff_s"] = float(diffs.min())
RESULTS["checks"]["dt_max_diff_s"] = float(diffs.max())
RESULTS["checks"]["dt_non_10s_count"] = int((diffs != 10).sum())

# y stats
RESULTS["checks"]["y_min"] = float(y.min())
RESULTS["checks"]["y_max"] = float(y.max())
RESULTS["checks"]["y_nan"] = int(np.isnan(y).sum())

# class balance at 1000 m (paper: class 0 = closer/near, class 1 = further/far)
near = int((y < 1000).sum())
far = int((y >= 1000).sum())
RESULTS["checks"]["class_balance_1000m"] = {
    "class0_near_y_lt_1000": near,
    "class1_far_y_ge_1000": far,
    "paper_stated": [22347, 52424],
}

# ship_info
RESULTS["checks"]["ship_types_n_distinct"] = int(
    pd.Series([x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)
               for x in st]).nunique())
RESULTS["checks"]["length_min_max_nan"] = [
    float(np.nanmin(le)), float(np.nanmax(le)), int(np.isnan(le).sum())]
RESULTS["checks"]["beam_min_max_nan"] = [
    float(np.nanmin(be)), float(np.nanmax(be)), int(np.isnan(be).sum())]

# ------------------------------------------------------------------ read X (timed)
tX = clock("read_X")
X = cr.read_array(cr.h5_tag("X"))
RESULTS["timings"]["read_X"] = tX()
RESULTS["checks"]["X_shape"] = list(X.shape)
RESULTS["checks"]["X_dtype"] = str(X.dtype)
RESULTS["checks"]["X_min"] = float(X.min())
RESULTS["checks"]["X_max"] = float(X.max())
RESULTS["checks"]["X_mean"] = float(X.mean())

# noisy channels 59, 60, 61
noisy = [59, 60, 61]
allzero = [c for c in range(X.shape[1]) if bool((X[:, c, :] == 0).all())]
RESULTS["checks"]["noisy_channels_all_zero"] = {
    c: bool((X[:, c, :] == 0).all()) for c in noisy}
RESULTS["checks"]["all_zero_channels"] = allzero
RESULTS["checks"]["n_all_zero_channels"] = len(allzero)
RESULTS["checks"]["n_nonzero_channels"] = X.shape[1] - len(allzero)

# ------------------------------------------------------------------ fbands.csv
tfb = clock("read_fbands")
fb_text = cr.read_file("fbands.csv").decode()
RESULTS["timings"]["read_fbands"] = tfb()
lines = [l for l in fb_text.strip().splitlines() if l.strip()]
bands = []
for l in lines:
    a, b = l.split(",")
    bands.append((float(a), float(b)))
edges = [bands[0][0]] + [band[1] for band in bands]
RESULTS["checks"]["fbands_nrows"] = len(bands)
RESULTS["checks"]["fbands_min_edge"] = edges[0]
RESULTS["checks"]["fbands_max_edge"] = edges[-1]
RESULTS["checks"]["fbands_contiguous"] = bool(
    all(abs(bands[i][1] - bands[i + 1][0]) < 1e-9 for i in range(len(bands) - 1)))
ratios = [edges[i + 1] / edges[i] for i in range(len(edges) - 1)]
RESULTS["checks"]["fbands_ratio_min"] = float(min(ratios))
RESULTS["checks"]["fbands_ratio_max"] = float(max(ratios))

# theoretical geometric edges from Eq (1): fmin=4, fmax=100, N0=104
fmin, fmax, N0 = 4.0, 100.0, 104
theo = [fmin * (fmax / fmin) ** (i / N0) for i in range(N0 + 1)]
# each fbands band should equal [theo[i], theo[i+1]] for a retained i
matched = []
for (a, b) in bands:
    hit = [i for i in range(N0) if abs(theo[i] - a) < 1e-6 and abs(theo[i + 1] - b) < 1e-6]
    matched.append(hit)
RESULTS["checks"]["fbands_all_match_theoretical_edges"] = bool(
    all(len(h) == 1 for h in matched))
retained_idx = [h[0] for h in matched]
RESULTS["checks"]["fbands_retained_edge_indices"] = retained_idx
RESULTS["checks"]["fbands_bands_overlapping_49_51"] = [
    i for i, (a, b) in enumerate(bands) if not (b <= 49 or a >= 51)]
RESULTS["checks"]["fbands_bands_overlapping_98_100"] = [
    i for i, (a, b) in enumerate(bands) if not (b <= 98 or a >= 100)]

# ------------------------------------------------------------------ environmental ranges
tmet = clock("read_meteo")
met_text = cr.read_file("meteorological_daily_summary.csv").decode()
RESULTS["timings"]["read_meteo"] = tmet()
dfm = pd.read_csv(StringIO(met_text))
env = {}
for var, pmin, pmax in [
    ("waveHeight", "waveHeight__sg__min [m]", "waveHeight__sg__max [m]"),
    ("wavePeriod", "wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]"),
    ("windSpeed", "windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]"),
    ("waterTemperature", "waterTemperature__noaa__min [\u00b0C]",
     "waterTemperature__noaa__max [\u00b0C]"),
    ("precipitation", "precipitation__noaa__min [mm/h]",
     "precipitation__noaa__max [mm/h]"),
    ("currentSpeed", "currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]"),
]:
    env[var] = {
        "paper": None,  # filled below
        "computed_min_of_min": float(dfm[pmin].min()),
        "computed_max_of_max": float(dfm[pmax].max()),
    }
PAPER_ENV = {
    "waveHeight": (0.10, 1.31),
    "wavePeriod": (1.95, 5.78),
    "windSpeed": (0.26, 9.46),
    "waterTemperature": (16.0, 21.21),
    "precipitation": (0.0, 0.54),
    "currentSpeed": (0.0, 1.07),
}
for var in env:
    env[var]["paper"] = list(PAPER_ENV[var])
RESULTS["checks"]["environmental_ranges"] = env

# ------------------------------------------------------------------ XGBoost baseline (Table 3)
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

RESULTS["checks"]["xgboost"] = {"note": ""}

def day_folds(td):
    days = sorted(td.dt.date.unique())
    return days, {d: (td.dt.date == d).to_numpy() for d in days}

days, masks = day_folds(td)
RESULTS["checks"]["xgboost"]["n_folds"] = len(days)
RESULTS["checks"]["xgboost"]["fold_days"] = [str(d) for d in days]
RESULTS["checks"]["xgboost"]["fold_sizes"] = {str(d): int(masks[d].sum())
                                              for d in days}

# paper protocol: class 0 = closer (y<1000), class 1 = further (y>=1000)
det_label = (y >= 1000).astype(int)   # 0 = near, 1 = far

def avg_channels(X, nc):
    # average nc contiguous channels (first nc channels, channels 0..nc-1)
    return X[:, :nc, :].mean(axis=1)

def run_xgb(nc):
    Xf = avg_channels(X, nc)                      # (nwindows, 100)
    res = {"nc": nc, "n_features": int(Xf.shape[1]),
           "folds": [], "classification": {}, "regression": {}}
    clf_scores = {"acc": [], "f1_w": [], "f1_c0": [], "f1_c1": []}
    reg_scores = {"mae_global": [], "mae_below1000": []}
    for d in days:
        test = masks[d]
        train = ~test
        # --- classification ---
        clf = xgb.XGBClassifier(objective="binary:logistic",
                                learning_rate=0.05, max_depth=10,
                                n_estimators=500, n_jobs=16,
                                tree_method="hist", verbosity=0)
        print(f"  NC={nc} fold {d} classification", flush=True)
        clf.fit(Xf[train], det_label[train])
        pred = clf.predict(Xf[test])
        clf_scores["acc"].append(accuracy_score(det_label[test], pred))
        clf_scores["f1_w"].append(f1_score(det_label[test], pred,
                                           average="weighted"))
        clf_scores["f1_c0"].append(f1_score(det_label[test], pred,
                                            pos_label=0))
        clf_scores["f1_c1"].append(f1_score(det_label[test], pred,
                                            pos_label=1))
        # --- regression ---
        reg = xgb.XGBRegressor(objective="reg:squarederror",
                               learning_rate=0.05, max_depth=10,
                               n_estimators=500, n_jobs=16,
                               tree_method="hist", verbosity=0)
        reg.fit(Xf[train], y[train])
        pred_r = reg.predict(Xf[test])
        reg_scores["mae_global"].append(mean_absolute_error(y[test], pred_r))
        m = y[test] < 1000
        reg_scores["mae_below1000"].append(
            mean_absolute_error(y[test][m], pred_r[m]) if m.any() else float("nan"))
    res["classification"] = {
        "accuracy_mean": float(np.mean(clf_scores["acc"])),
        "f1_weighted_mean": float(np.mean(clf_scores["f1_w"])),
        "f1_class0_mean": float(np.mean(clf_scores["f1_c0"])),
        "f1_class1_mean": float(np.mean(clf_scores["f1_c1"])),
    }
    res["regression"] = {
        "mae_global_mean": float(np.mean(reg_scores["mae_global"])),
        "mae_below1000_mean": float(np.mean(reg_scores["mae_below1000"])),
    }
    res["folds"] = [str(d) for d in days]
    return res

for nc in [10, 50, 250]:
    tx = clock(f"xgb_nc{nc}")
    RESULTS["checks"]["xgboost"][f"NC={nc}"] = run_xgb(nc)
    RESULTS["timings"][f"xgb_nc{nc}"] = tx()

RESULTS["timings"]["total_seconds"] = time.time() - t_all

out_path = os.path.join(RUN, "verify_results.json")
with open(out_path, "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print("WROTE", out_path)
print("TOTAL TIME: %.1f s" % RESULTS["timings"]["total_seconds"])
print(json.dumps(RESULTS["checks"], indent=2, default=str)[:6000])
