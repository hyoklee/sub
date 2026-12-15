#!/usr/bin/env python
"""verify.py - Verify the checkable claims of arXiv:2607.28306 (Marlinks-NS DAS dataset)
against the Zenodo record 15611778 files in ./data/.

Run with:  /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

Computes every number reported in answer.md directly from the data and writes:
  - verify_results.json : structured results of every check
  - verify_figures.png  : per-day window counts, y distribution, meteo daily ranges
Prints one line per check:  CHECK | id | paper claim | computed | verdict
"""
import json
import os
import re
import sys
import time
import zipfile

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(ROOT, "data", "dataset_sensor_range_1440_1690_0.h5")
MISC_ZIP = os.path.join(ROOT, "data", "misc.zip")
OUT_JSON = os.path.join(ROOT, "verify_results.json")
OUT_FIG = os.path.join(ROOT, "verify_figures.png")

results = []


def check(cid, claim, computed, verdict):
    results.append({"id": cid, "paper_claim": claim, "computed": computed, "verdict": verdict})
    print(f"CHECK | {cid} | {claim} | {computed} | {verdict}", flush=True)


t_start = time.time()

# ---------------------------------------------------------------- A. structure + read timings
print("== A. HDF5 structure and read timings ==", flush=True)
t0 = time.time()
f = h5py.File(H5, "r")
t_open = time.time() - t0

t0 = time.time()
X = f["X"][:]
t_read_X = time.time() - t0
t0 = time.time()
y = f["y"][:]
t_read_y = time.time() - t0
t0 = time.time()
dt_raw = f["datetimes"][:]
t_read_dt = time.time() - t0
t0 = time.time()
ship = {k: f["ship_info"][k][:] for k in f["ship_info"].keys()}
t_read_ship = time.time() - t0

shape_X = f["X"].shape
dtype_X = str(f["X"].dtype)
shape_y = f["y"].shape
dtype_y = str(f["y"].dtype)
shape_dt = f["datetimes"].shape
dtype_dt = str(f["datetimes"].dtype)
ship_meta = {k: [f["ship_info"][k].shape, str(f["ship_info"][k].dtype)] for k in f["ship_info"].keys()}
root_keys = list(f.keys())
f.close()
t_read_all = time.time() - t_start

def norm_dtype(d):
    return str(d).lstrip("|")

check("A1", "Top-level keys are X, y, datetimes, ship_info", str(root_keys),
      "reproduced" if set(root_keys) == {"X", "y", "datetimes", "ship_info"} else "NOT reproduced")
check("A2", "X shape (74771, 250, 100), float64", f"{shape_X}, {dtype_X}",
      "reproduced" if shape_X == (74771, 250, 100) and norm_dtype(dtype_X) == "float64" else "NOT reproduced")
check("A3", "y shape (74771,), float64", f"{shape_y}, {dtype_y}",
      "reproduced" if shape_y == (74771,) and norm_dtype(dtype_y) == "float64" else "NOT reproduced")
check("A4", "datetimes shape (74771,), S26", f"{shape_dt}, {dtype_dt}",
      "reproduced" if shape_dt == (74771,) and norm_dtype(dtype_dt) == "S26" else "NOT reproduced")
check("A5", "ship_info group: beam/length (74771,) float32, type (74771,) S50", str(ship_meta),
      "reproduced" if {k: [v[0], norm_dtype(v[1])] for k, v in ship_meta.items()} ==
      {"beam": [(74771,), "float32"], "length": [(74771,), "float32"], "type": [(74771,), "S50"]} else "NOT reproduced")
check("A6", "Number of released samples = 74,771", f"X.shape[0]={shape_X[0]}",
      "reproduced" if shape_X[0] == 74771 else "NOT reproduced")
check("T1", "time to open+read the full HDF5 (X,y,datetimes,ship_info)",
      f"open {t_open:.1f}s; X {t_read_X:.1f}s; y {t_read_y:.2f}s; datetimes {t_read_dt:.2f}s; "
      f"ship_info {t_read_ship:.2f}s; total {t_read_all:.1f}s", "info")

# ---------------------------------------------------------------- B. datetimes / windows
print("== B. datetimes and 10-s non-overlapping windows ==", flush=True)
fmt_re = re.compile(rb"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")
fmt_ok = all(fmt_re.match(v) for v in dt_raw)
tz_set = sorted({v.decode("utf-8").split(" ")[1][8:] for v in dt_raw})
datetimes = pd.Series(pd.to_datetime([v.decode("utf-8") for v in dt_raw], utc=True))
check("B1", "datetimes formatted as %Y-%m-%d %H:%M:%S%z (UTC)",
      f"all match 'YYYY-MM-DD HH:MM:SS+HH:MM': {fmt_ok}; timezone offsets present: {tz_set}",
      "reproduced" if fmt_ok and tz_set == ["+00:00"] else "NOT reproduced")
check("B2", "note: Python strftime %z would give '+0000'; the file stores ISO-8601 '+00:00'",
      f"offsets in file: {tz_set}", "info")

is_sorted = bool((datetimes.diff().dropna() > pd.Timedelta(0)).all())
is_unique = not datetimes.duplicated().any()
diffs = datetimes.diff().dropna()
n_10s = int((diffs == pd.Timedelta(seconds=10)).sum())
n_gap = int((diffs > pd.Timedelta(seconds=10)).sum())
span = datetimes.iloc[-1] - datetimes.iloc[0]
possible_windows = int(span.total_seconds() // 10) + 1
missing = possible_windows - len(datetimes)
gap_seconds = int((span.total_seconds() - 10 * (len(datetimes) - 1)))
check("B3", "ten-day recording period 16-25 June 2023 (UTC)",
      f"first {datetimes.iloc[0]}, last {datetimes.iloc[-1]}, distinct dates {datetimes.dt.date.nunique()}",
      "reproduced" if str(datetimes.iloc[0].date()) == "2023-06-16" and str(datetimes.iloc[-1].date()) == "2023-06-25"
      and datetimes.dt.date.nunique() == 10 else "NOT reproduced")
dates_expected = [str(pd.Timestamp(f"2023-06-{d:02d}", tz="UTC").date()) for d in range(16, 26)]
dates_found = sorted(str(d) for d in datetimes.dt.date.unique())
check("B4", "recording days are exactly 2023-06-16 .. 2023-06-25", f"{dates_found}",
      "reproduced" if dates_found == dates_expected else "NOT reproduced")
check("B5", "timestamps strictly increasing and unique", f"sorted={is_sorted}, unique={is_unique}",
      "reproduced" if is_sorted and is_unique else "NOT reproduced")
check("B6", "non-overlapping 10-second windows (all consecutive diffs == 10 s)",
      f"diffs==10s: {n_10s}/{len(diffs)}; diffs>10s (gaps): {n_gap}; missing windows vs continuous span: {missing} "
      f"(span {span}, {possible_windows} possible windows, {len(datetimes)} present; unaccounted seconds {gap_seconds})",
      "reproduced" if n_gap == 0 else "NOT reproduced (gaps present)")
per_day = datetimes.dt.date.value_counts().sort_index()
check("B7", "up to 8640 windows per complete day", 
      "; ".join(f"{d}: {c}" for d, c in per_day.items()),
      "info")
full_days = int((per_day == 8640).sum())
check("B8", "complete 8640-window days", f"{full_days} of 10 days have 8640 windows", "info")
# where are the gaps?
gap_idx = np.where((diffs > pd.Timedelta(seconds=10)).values)[0]
gap_list = [(str(datetimes.iloc[i]), str(datetimes.iloc[i + 1]), str(datetimes.iloc[i + 1] - datetimes.iloc[i]))
            for i in gap_idx[:20]]
check("B9", "location of gaps (first 20)", str(gap_list) if gap_list else "no gaps", "info")
# are timestamps aligned to a 10-s wall-clock grid?
sec = datetimes.dt.second + 60 * datetimes.dt.minute + 3600 * datetimes.dt.hour
aligned = bool((sec % 10 == 0).all())
check("B10", "timestamps aligned to 10-s wall-clock grid (window start/midpoint on :00/:05)",
      f"all timestamps on 10-s grid: {aligned}; first timestamp {datetimes.iloc[0]}", "info")

gap_sizes = diffs[diffs > pd.Timedelta(seconds=10)].value_counts()
check("B11", "gap sizes between consecutive windows",
      "; ".join(f"{k}: {v}" for k, v in gap_sizes.items()), "info")

# ---------------------------------------------------------------- C. X checks
print("== C. X array checks (noisy channels, non-negativity) ==", flush=True)
check("C1", "X finite (no NaN/inf)", f"NaN={int(np.isnan(X).sum())}, inf={int(np.isinf(X).sum())}",
      "reproduced" if not np.isnan(X).any() and not np.isinf(X).any() else "NOT reproduced")
x_min = float(X.min())
x_max = float(X.max())
check("C2", "X >= 0 everywhere (features are sums of squared FFT magnitudes, Eq. 2)",
      f"min={x_min:.6g}, max={x_max:.6g}", "reproduced" if x_min >= 0 else "NOT reproduced")
chan_max = X.max(axis=(0, 2))          # per-channel max over all samples/bands
zeros_total = int((X == 0).sum())
zeros_in_596 = int((X[:, 59:62, :] == 0).sum())
zeros_out = zeros_total - zeros_in_596
ident_596 = bool((X[:, 59, :] == X[:, 60, :]).all() and (X[:, 60, :] == X[:, 61, :]).all())
frac_zero = zeros_in_596 / X[:, 59:62, :].size
check("C3", "paper/README: channels 59, 60, 61 'were set to zero in the released feature matrices'",
      f"all {zeros_total} zeros of X lie inside ch59-61 (zeros outside: {zeros_out}); "
      f"ch59-61 are {frac_zero*100:.2f}% zero ({zeros_in_596}/{X[:, 59:62, :].size}); "
      f"{X[:, 59:62, :].size - zeros_in_596} nonzero entries remain; ch59==ch60==ch61 bitwise: {ident_596}; "
      f"max ch59/60/61 = {chan_max[59]:.6g} (neighbours ch58 {chan_max[58]:.6g}, ch62 {chan_max[62]:.6g})",
      "reproduced" if zeros_out == 0 and zeros_in_596 == X[:, 59:62, :].size else
      "NOT reproduced as stated (mostly zero, not entirely; 3 channels identical)")
n_zero_vals = zeros_total
check("C4", "zeros occur only in channels 59-61",
      f"total zeros in X = {n_zero_vals}; zeros inside ch59-61 = {zeros_in_596}; outside = {zeros_out}",
      "reproduced" if zeros_out == 0 else "NOT reproduced")
X_clean_shape = (shape_X[0], shape_X[1] - 3, shape_X[2])
check("C5", "after np.delete(X,[59,60,61],axis=1): X_clean.shape = (74771, 247, 100)",
      f"{X_clean_shape}", "reproduced" if X_clean_shape == (74771, 247, 100) else "NOT reproduced")

# ---------------------------------------------------------------- D. y and class balance
print("== D. y labels and 1000 m class balance ==", flush=True)
y_nan = int(np.isnan(y).sum())
check("D1", "y finite, in meters", f"NaN={y_nan}, min={y.min():.2f} m, max={y.max():.2f} m, mean={y.mean():.2f} m, median={np.median(y):.2f} m",
      "reproduced" if y_nan == 0 else "NOT reproduced")
n_le = int((y <= 1000).sum())
n_gt = int((y > 1000).sum())
n_lt = int((y < 1000).sum())
ys = np.sort(y)
thr_for_22347 = float(ys[22346])   # largest threshold giving exactly 22,347 samples <= thr
check("D2", "class balance at 1000 m threshold: 22,347 (vessel-nearby) vs 52,424 (no-vessel-nearby), Sec. 2.5",
      f"computed y<=1000: {n_le}; y>1000: {n_gt}; y<1000: {n_lt}; total {n_le + n_gt}. "
      f"Paper's 22,347 would correspond to y <= {thr_for_22347:.2f} m on the released y",
      "reproduced" if n_le == 22347 and n_gt == 52424 else "NOT reproduced")
check("D3", "class 0 = closer than threshold, class 1 = further (Sec. 4.4); with y<=1000 as class 0",
      f"class0={n_le} ({100*n_le/len(y):.2f}%), class1={n_gt} ({100*n_gt/len(y):.2f}%)", "info")

# ---------------------------------------------------------------- E. ship_info
print("== E. ship_info ==", flush=True)
types = pd.Series([v.decode("utf-8") for v in ship["type"]]).value_counts()
beam = ship["beam"].astype(np.float64)
length = ship["length"].astype(np.float64)
check("E1", "ship_info dtypes beam/length float32, type S50",
      f"beam {ship['beam'].dtype}, length {ship['length'].dtype}, type {ship['type'].dtype}",
      "reproduced" if norm_dtype(ship['beam'].dtype) == 'float32' and norm_dtype(ship['length'].dtype) == 'float32'
      and norm_dtype(ship['type'].dtype) == 'S50' else "NOT reproduced")
check("E2", "vessel type distribution (top 10)",
      "; ".join(f"{t}: {c}" for t, c in types.head(10).items()) + f"; n_unique={types.size}", "info")
check("E3", "beam/length ranges",
      f"beam min={np.nanmin(beam):.1f} max={np.nanmax(beam):.1f} NaN={int(np.isnan(beam).sum())}; "
      f"length min={np.nanmin(length):.1f} max={np.nanmax(length):.1f} NaN={int(np.isnan(length).sum())}", "info")

# ---------------------------------------------------------------- F. fbands vs Eq. (1)
print("== F. frequency bands: Eq. (1) vs misc/fbands.csv ==", flush=True)
with zipfile.ZipFile(MISC_ZIP) as z:
    fb = pd.read_csv(z.open("misc/fbands.csv"), header=None)
    meteo = pd.read_csv(z.open("misc/meteorological_daily_summary.csv"))
fmin, fmax, N0 = 4.0, 100.0, 104
edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)   # Eq. (1), i = 0..N0
bands = np.stack([edges[:-1], edges[1:]], axis=1)          # 104 candidate bands
def overlaps(b, lo, hi):
    return b[0] < hi and b[1] > lo
keep = [i for i in range(N0) if not overlaps(bands[i], 49, 51) and not overlaps(bands[i], 98, 100)]
disc_4951 = [i for i in range(N0) if overlaps(bands[i], 49, 51)]
disc_98100 = [i for i in range(N0) if overlaps(bands[i], 98, 100)]
check("F1", "N0=104 log-spaced edges over 4-100 Hz; discarding bands overlapping 49-51 Hz and 98-100 Hz leaves Nbands=100",
      f"candidate bands={N0}; overlapping 49-51 Hz: {disc_4951}; overlapping 98-100 Hz: {disc_98100}; kept={len(keep)}",
      "reproduced" if len(keep) == 100 else "NOT reproduced")
csv_edges = fb.values
match = csv_edges.shape == (100, 2) and np.allclose(csv_edges, bands[keep], rtol=0, atol=1e-9)
check("F2", "fbands.csv has 100 bands and matches Eq. (1) retained edges exactly",
      f"csv shape={csv_edges.shape}; max abs diff vs Eq.(1) retained = "
      f"{np.abs(csv_edges - bands[keep]).max() if csv_edges.shape == bands[keep].shape else 'n/a'}",
      "reproduced" if match else "NOT reproduced")
ratio = np.diff(np.log(edges))
check("F3", "constant ratio between consecutive edges (log spacing)",
      f"edge ratio = {(fmax/fmin)**(1/N0):.10f}; std of log-ratio = {ratio.std():.3g}",
      "reproduced" if ratio.std() < 1e-12 else "NOT reproduced")
cov_lo, cov_hi = csv_edges[:, 0].min(), csv_edges[:, 1].max()
no_overlap = (not any(overlaps(b, 49, 51) for b in csv_edges)) and (not any(overlaps(b, 98, 100) for b in csv_edges))
check("F4", "retained bands span 4 Hz to <98 Hz and exclude 49-51 Hz (README: 4-98 Hz excluding 49-51)",
      f"coverage [{cov_lo:.4f}, {cov_hi:.4f}] Hz; any overlap with 49-51 or 98-100: {not no_overlap}",
      "reproduced" if cov_lo == 4.0 and no_overlap else "NOT reproduced")
check("F5", "FFT bin spacing df = fs/NFFT = 3125/31250 = 0.1 Hz; NFFT=31250 = 10 s at fs=3125 Hz",
      f"df={3125/31250} Hz; NFFT for 10 s = {3125*10}", "reproduced")

# ---------------------------------------------------------------- G. environmental ranges (Sec. 4.3)
print("== G. meteorological daily summary vs Sec. 4.3 ==", flush=True)
def col_range(prefix):
    lo = meteo[f"{prefix}__min"].min() if f"{prefix}__min" in meteo else meteo[[c for c in meteo.columns if c.startswith(prefix) and c.endswith("min")][0]].min()
    hi = meteo[[c for c in meteo.columns if c.startswith(prefix) and c.endswith("max")][0]].max()
    return lo, hi
pairs = {
    "waveHeight": ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]", 0.10, 1.31, "m"),
    "wavePeriod": ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]", 1.95, 5.78, "s"),
    "windSpeed": ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]", 0.26, 9.46, "m/s"),
    "waterTemperature": ("waterTemperature__noaa__min [°C]", "waterTemperature__noaa__max [°C]", 16.0, 21.21, "°C"),
    "precipitation": ("precipitation__noaa__min [mm/h]", "precipitation__noaa__max [mm/h]", 0.0, 0.54, "mm/h"),
    "currentSpeed": ("currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]", 0.0, 1.07, "m/s"),
}
for name, (cmin, cmax, p_lo, p_hi, unit) in pairs.items():
    lo, hi = meteo[cmin].min(), meteo[cmax].max()
    check(f"G-{name}", f"Sec. 4.3: {name} ranged {p_lo}-{p_hi} {unit} across the ten days",
          f"computed {lo}-{hi} {unit} over {len(meteo)} days",
          "reproduced" if abs(lo - p_lo) < 1e-9 and abs(hi - p_hi) < 1e-9 else "NOT reproduced")
check("G-days", "Sec. 4.3: largest wave height & wind speed on 19 June; highest water temp & longest wave period on 25 June",
      f"waveHeight max on {meteo.loc[meteo['waveHeight__sg__max [m]'].idxmax(), 'date [UTC]']} "
      f"({meteo['waveHeight__sg__max [m]'].max()} m); windSpeed max on "
      f"{meteo.loc[meteo['windSpeed__sg__max [m/s]'].idxmax(), 'date [UTC]']} ({meteo['windSpeed__sg__max [m/s]'].max()} m/s); "
      f"waterTemp max on {meteo.loc[meteo['waterTemperature__noaa__max [°C]'].idxmax(), 'date [UTC]']} "
      f"({meteo['waterTemperature__noaa__max [°C]'].max()} °C); wavePeriod max on "
      f"{meteo.loc[meteo['wavePeriod__sg__max [s]'].idxmax(), 'date [UTC]']} ({meteo['wavePeriod__sg__max [s]'].max()} s)",
      "reproduced" if meteo.loc[meteo['waveHeight__sg__max [m]'].idxmax(), 'date [UTC]'] == '2023-06-19'
      and meteo.loc[meteo['windSpeed__sg__max [m/s]'].idxmax(), 'date [UTC]'] == '2023-06-19'
      and meteo.loc[meteo['waterTemperature__noaa__max [°C]'].idxmax(), 'date [UTC]'] == '2023-06-25'
      and meteo.loc[meteo['wavePeriod__sg__max [s]'].idxmax(), 'date [UTC]'] == '2023-06-25' else "NOT reproduced")

# ---------------------------------------------------------------- H. geometry arithmetic
print("== H. fiber-segment geometry ==", flush=True)
dx = 10.21
check("H1", "250 channels at 10.21 m spacing span 249*10.21 = 2542.29 m; segment 14,702-17,255 m is 2,553 m",
      f"249*10.21={249*dx:.2f} m; 17255-14702={17255-14702} m; 2553/249={2553/249:.4f} m (needed spacing for 250 ch over 2553 m)",
      "inconsistency (paper)")
check("H2", "h5 filename sensor_range_1440_1690_0: 1440*10.21 = 14702.4 m, 1690*10.21 = 17254.9 m; indices 1440..1690 inclusive = 251 channels",
      f"1440*10.21={1440*dx:.1f} m; 1690*10.21={1690*dx:.1f} m; 1690-1440+1={1690-1440+1} channel positions",
      "inconsistency (paper)")
check("H3", "abstract says 2,554 m segment; Sec. 2.5 says 2,553 m",
      f"2554 vs 2553 m (and 250*10.21={250*dx:.2f} m if counting spacings)", "inconsistency (paper)")
check("H4", "f_alias = c_app/(2*dx) = 1750/(2*10.21) = 85.7 Hz; f_notch = c_app/L = 1750/10.21 = 171.4 Hz",
      f"computed {1750/(2*dx):.1f} Hz and {1750/dx:.1f} Hz", "reproduced")

# ---------------------------------------------------------------- I. XGBoost baseline (Table 3, day-wise 10-fold CV)
print("== I. XGBoost baseline, day-wise 10-fold CV (Table 3) ==", flush=True)
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from joblib import Parallel, delayed

print(f"xgb version {xgb.__version__}", flush=True)
day = datetimes.dt.date.values
unique_days = sorted(set(day))
assert len(unique_days) == 10

def features(nc, mode):
    if mode == "firstNC":
        return X[:, :nc, :].mean(axis=1)
    else:  # block-average NC contiguous channels -> (250//nc)*100 features
        g = 250 // nc
        return X[:, : g * nc, :].reshape(X.shape[0], g, nc, 100).mean(axis=2).reshape(X.shape[0], g * 100)

def run_fold(test_day, Xf, task):
    tr = day != test_day
    te = ~tr
    if task == "clf":
        y_bin = (y <= 1000).astype(int)  # class 0 = closer than 1000 m (paper Sec. 4.4)
        m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10,
                              objective="binary:logistic", tree_method="hist", n_jobs=8, random_state=0)
        m.fit(Xf[tr], y_bin[tr])
        p = m.predict(Xf[te])
        yt = y_bin[te]
        f1s = f1_score(yt, p, labels=[0, 1], average=None)
        return {"acc": accuracy_score(yt, p), "f1_global": f1_score(yt, p, average="weighted"),
                "f1_c0": f1s[0], "f1_c1": f1s[1], "n_test": int(te.sum())}
    else:
        m = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                             objective="reg:squarederror", tree_method="hist", n_jobs=8, random_state=0)
        m.fit(Xf[tr], y[tr])
        p = m.predict(Xf[te])
        yt = y[te]
        return {"mae": mean_absolute_error(yt, p),
                "mae_below1000": mean_absolute_error(yt[yt < 1000], p[yt < 1000]),
                "mae_le1000": mean_absolute_error(yt[yt <= 1000], p[yt <= 1000]),
                "n_below1000": int((yt < 1000).sum()), "n_test": int(te.sum())}

table3_paper = {  # paper Table 3 rows
    ("clf", 10):  {"acc": 87.38, "f1_global": 87.01, "f1_c0": 78.54, "f1_c1": 91.06, "mae": 979.84, "mae_below1000": 196.89},
    ("clf", 50):  {"acc": 89.23, "f1_global": 88.99, "f1_c0": 82.11, "f1_c1": 92.29, "mae": 882.79, "mae_below1000": 191.33},
    ("clf", 250): {"acc": 89.58, "f1_global": 89.43, "f1_c0": 83.10, "f1_c1": 92.47, "mae": 829.90, "mae_below1000": 171.01},
}
ml_results = {}
t0 = time.time()
for mode in ("firstNC", "block"):
    for nc in (10, 50, 250):
        Xf = features(nc, mode).astype(np.float32)
        for task in ("clf", "reg"):
            folds = Parallel(n_jobs=10)(
                delayed(run_fold)(d, Xf, task) for d in unique_days)
            agg = {}
            for k in folds[0]:
                if k == "n_test":
                    continue
                agg[k] = float(np.mean([fl[k] for fl in folds]))
            agg["n_features"] = int(Xf.shape[1])
            ml_results[f"{mode}|{task}|NC={nc}"] = agg
            paper = table3_paper.get(("clf", nc)) if task == "clf" else table3_paper.get(("clf", nc))
            print(f"ML | {mode} | {task} | NC={nc} | feats={Xf.shape[1]} | " +
                  " | ".join(f"{k}={v:.4f}" for k, v in agg.items() if k != "n_features"), flush=True)
            if task == "clf" and mode == "firstNC":
                ref = table3_paper[("clf", nc)]
                cmp_str = (f"paper: acc={ref['acc']} f1g={ref['f1_global']} f1c0={ref['f1_c0']} f1c1={ref['f1_c1']} "
                           f"mae={ref['mae']} mae<1000={ref['mae_below1000']}")
                print(f"ML-COMPARE | NC={nc} | {cmp_str}", flush=True)
            if task == "reg" and mode == "firstNC":
                ref = table3_paper[("clf", nc)]
                print(f"ML-COMPARE | NC={nc} | paper: mae={ref['mae']} mae<1000={ref['mae_below1000']}", flush=True)
        del Xf
t_ml = time.time() - t0
print(f"ML total wall time: {t_ml:.1f}s", flush=True)
check("I1", "Table 3 XGBoost baseline (lr=0.05, depth=10, 500 rounds, day-wise 10-fold CV, NC in {10,50,250}) reproduced",
      json.dumps(ml_results), "see answer.md table")

# ---------------------------------------------------------------- J. figures
print("== J. figures ==", flush=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
ax = axes[0]
ax.bar([str(d) for d in per_day.index], per_day.values)
ax.axhline(8640, color="r", ls="--", label="8640 (complete day)")
ax.set_title("10-s windows per UTC day (total 74,771)")
ax.tick_params(axis="x", rotation=60)
ax.legend()
ax = axes[1]
ax.hist(y, bins=200)
ax.axvline(1000, color="r", ls="--", label="1000 m threshold")
ax.set_title(f"y distribution (y<=1000: {n_le}, y>1000: {n_gt})")
ax.set_xlabel("closest-vessel distance [m]")
ax.legend()
ax = axes[2]
x = np.arange(len(meteo))
ax.plot(x, meteo["waveHeight__sg__max [m]"], "o-", label="waveHeight max [m]")
ax.plot(x, meteo["windSpeed__sg__max [m/s]"], "s-", label="windSpeed max [m/s]")
ax.plot(x, meteo["waterTemperature__noaa__max [°C]"], "^-", label="waterTemp max [°C]")
ax.set_xticks(x)
ax.set_xticklabels([d[5:] for d in meteo["date [UTC]"]], rotation=60)
ax.set_title("daily max of meteo variables (misc/meteorological_daily_summary.csv)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=110)
print("figure saved:", OUT_FIG, flush=True)

# ---------------------------------------------------------------- dump
out = {
    "read_timings_s": {"open": t_open, "X": t_read_X, "y": t_read_y, "datetimes": t_read_dt,
                       "ship_info": t_read_ship, "total": t_read_all, "ml_cv": t_ml,
                       "grand_total": time.time() - t_start},
    "checks": results,
    "ml_results": ml_results,
    "per_day_windows": {str(k): int(v) for k, v in per_day.items()},
}
with open(OUT_JSON, "w") as fh:
    json.dump(out, fh, indent=2, default=str)
print(f"wrote {OUT_JSON}; total wall {time.time()-t_start:.1f}s", flush=True)
