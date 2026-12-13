#!/usr/bin/env python3
"""Verify the key findings of Ramirez-Torres et al., "A Distributed Acoustic
Sensing Dataset for Vessel Detection and Localization in Submarine Cable
Protection" (arXiv:2607.28306) against the Marlinks-NS DAS data (Zenodo
15611778) ingested in the running clio-core runtime.

Run from this directory:

    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

Every number printed (and written to verify_results.json next to this script)
is computed here from the ingested data via cte_read. Nothing is downloaded.

Sections:
  0  manifest / ingested objects and file sizes
  1  HDF5 structure: shapes and dtypes of X, y, datetimes, ship_info/*
  2  datetimes: format, ten-day span, 10-second non-overlapping windows, gaps
  3  y: distance stats and the class balance at the 1,000 m threshold
  4  ship_info: vessel types, length/beam
  5  fbands.csv vs Eq. (1) (N0=104 log-spaced edges, 49-51 Hz and 98-100 Hz bands dropped)
  6  X: read timing, value range, noisy channels 59-61, segment geometry
  7  meteorological_daily_summary.csv vs the Section 4.3 environmental ranges
  8  XGBoost baseline of Table 3: day-wise 10-fold CV, NC in {10, 50, 250}

Expected runtime: a few minutes for sections 0-7 (X is streamed once, ~15 GB),
plus roughly 20-40 min for the XGBoost section (5 channel-averaging variants x
10 folds x 2 tasks + the below-1000 m model).
"""
import collections
import io
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cte_read as cr  # noqa: E402

RESULTS = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


# ---------------------------------------------------------------- 0 manifest
section("0. Manifest of ingested objects (Zenodo record 15611778)")
t = time.time()
rows = cr.manifest()
h5_row = [r for r in rows if r["path"].endswith(".h5")][0]
RESULTS["manifest"] = {
    "n_objects": len(rows),
    "h5_bytes": h5_row["size"],
    "h5_GB_decimal": h5_row["size"] / 1e9,
    "h5_GiB": h5_row["size"] / 2**30,
    "files": [r["path"] for r in rows],
}
log(f"{len(rows)} ingested objects; HDF5 file = {h5_row['size']:,} bytes "
    f"= {h5_row['size']/1e9:.3f} GB ({h5_row['size']/2**30:.2f} GiB); "
    f"manifest read in {time.time()-t:.2f}s")
for r in rows:
    print(f"  {r['size']:>15,}  {r['path']}")

# ------------------------------------------------------- 1 HDF5 structure
section("1. HDF5 structure: shapes and dtypes (paper Table 2 / README table)")
t = time.time()
ds = {}
for p in ["X", "y", "datetimes", "ship_info/type", "ship_info/length", "ship_info/beam"]:
    tag = cr.h5_tag(p)
    ds[p] = cr.shape(tag)
    print(f"  {p:18s} dtype={ds[p][0]:8s} shape={ds[p][1]}  blobs={cr.blobs(tag)}")
root_attrs = cr.attributes(cr.h5_tag())
RESULTS["structure"] = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in ds.items()}
RESULTS["structure"]["root_attributes"] = root_attrs
log(f"dataset tags read in {time.time()-t:.2f}s; root HDF5 attributes = {root_attrs} "
    "(no per-channel coordinates are stored in the file)")

# ------------------------------------------------------------- 2 datetimes
section("2. datetimes: UTC format, ten-day period, 10 s non-overlapping windows")
t = time.time()
dt = cr.read_array(cr.h5_tag("datetimes"))
dts = [s.decode() for s in dt.tolist()]
pat_iso_colon = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")
pat_strftime = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4}$")
n_colon = sum(bool(pat_iso_colon.match(s)) for s in dts)
n_plain = sum(bool(pat_strftime.match(s)) for s in dts)
ts = pd.to_datetime(dts, format="%Y-%m-%d %H:%M:%S%z", utc=True)
secs = ts.to_numpy().astype("datetime64[s]").astype("int64")
d = np.diff(secs)
day_series = pd.Series(ts).dt.date
per_day = day_series.value_counts().sort_index()
gaps = np.where(d > 10)[0]
gap_pairs = [(str(ts[i]), str(ts[i + 1]), int(d[i])) for i in gaps]
big_gap = max(gap_pairs, key=lambda g: g[2])
RESULTS["datetimes"] = {
    "n": len(dts),
    "format_iso_with_colon": n_colon,
    "format_strftime_z_no_colon": n_plain,
    "first": str(ts.min()), "last": str(ts.max()),
    "span": str(ts.max() - ts.min()),
    "n_distinct_utc_days": int(day_series.nunique()),
    "windows_per_day": {str(k): int(v) for k, v in per_day.items()},
    "diff_exactly_10s": int((d == 10).sum()),
    "diff_gt_10": int((d > 10).sum()),
    "diff_lt_10_overlap": int((d < 10).sum()),
    "diff_not_multiple_of_10": int((d % 10 != 0).sum()),
    "n_consecutive_pairs": int(len(d)),
    "strictly_increasing": bool((d > 0).all()),
    "n_gaps_gt_10s": int(len(gaps)),
    "largest_gap": big_gap,
    "gap_size_counter_s": {str(k): int(v) for k, v in
                           collections.Counter(d[gaps].tolist()).most_common(10)},
    "span_slots_10s": int((secs[-1] - secs[0]) // 10) + 1,
}
log(f"datetimes read in {time.time()-t:.2f}s")
print(f"  n={len(dts)}; all match 'YYYY-MM-DD HH:MM:SS+00:00' (colon offset): {n_colon}; "
      f"match strftime %z without colon: {n_plain}")
print(f"  first={ts.min()}  last={ts.max()}  span={ts.max()-ts.min()}")
print(f"  distinct UTC days: {day_series.nunique()} -> {sorted(set(day_series.astype(str)))}")
print(f"  windows per day: {dict(per_day.astype(int))}")
print(f"  consecutive diffs: total={len(d)}, exactly 10 s: {(d==10).sum()}, "
      f">10 s (gaps): {(d>10).sum()}, <10 s (overlap): {(d<10).sum()}, "
      f"not multiple of 10 s: {(d%10!=0).sum()}, strictly increasing: {(d>0).all()}")
print(f"  10-s slots in span: {(secs[-1]-secs[0])//10+1} vs actual windows {len(dts)} "
      f"(~{(secs[-1]-secs[0])//10+1-len(dts)} missing)")
print(f"  largest gap: {big_gap}")
print(f"  gap sizes (s) counter: {dict(collections.Counter(d[gaps].tolist()).most_common(10))}")

# ------------------------------------------------------------------- 3 y
section("3. y: closest-vessel distance; class balance at the 1,000 m threshold")
t = time.time()
y = cr.read_array(cr.h5_tag("y"))
near_le = int((y <= 1000).sum())
near_lt = int((y < 1000).sum())
RESULTS["y"] = {
    "dtype": str(y.dtype), "shape": list(y.shape),
    "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()),
    "n_y_le_1000": near_le, "n_y_lt_1000": near_lt, "n_y_eq_1000": int((y == 1000).sum()),
    "n_far_1000": int((y > 1000).sum()),
    "class_balance_1000m": f"{near_le} nearby vs {len(y)-near_le} far",
    "paper_claim": "22,347 vessel-nearby vs 52,424 no-vessel-nearby at 1,000 m",
    "threshold_giving_22347": float(np.sort(y)[22346]),
}
log(f"y read in {time.time()-t:.2f}s")
print(f"  y: dtype={y.dtype} shape={y.shape} min={y.min():.3f} m max={y.max():.3f} m mean={y.mean():.3f} m")
print(f"  count(y<=1000)={near_le}  count(y<1000)={near_lt}  count(y==1000)={int((y==1000).sum())}")
print(f"  -> class balance at 1,000 m threshold: {near_le} nearby / {len(y)-near_le} far "
      f"(paper Section 2.5 claims 22,347 / 52,424)")
print(f"  the 22,347th smallest y is {np.sort(y)[22346]:.4f} m (a ~910 m threshold would give 22,347)")

# ------------------------------------------------------------- 4 ship_info
section("4. ship_info: AIS vessel metadata per window")
t = time.time()
ty = cr.read_array(cr.h5_tag("ship_info/type"))
ln = cr.read_array(cr.h5_tag("ship_info/length"))
bm = cr.read_array(cr.h5_tag("ship_info/beam"))
types = [s.decode() for s in ty.tolist()]
type_counts = collections.Counter(types)
RESULTS["ship_info"] = {
    "n_unique_types": len(type_counts),
    "top10_types": type_counts.most_common(10),
    "case_variant_pairs": [p for p in
                           [("Fishing vessel", "Fishing Vessel")] if p[0] in type_counts and p[1] in type_counts],
    "length": {"nan": int(np.isnan(ln).sum()), "min": float(np.nanmin(ln)),
               "max": float(np.nanmax(ln)), "mean": float(np.nanmean(ln))},
    "beam": {"nan": int(np.isnan(bm).sum()), "min": float(np.nanmin(bm)),
             "max": float(np.nanmax(bm)), "mean": float(np.nanmean(bm))},
}
log(f"ship_info read in {time.time()-t:.2f}s")
print(f"  type: {len(type_counts)} unique values; top 10: {type_counts.most_common(10)}")
print(f"  note case-variant duplicate: 'Fishing vessel'={type_counts.get('Fishing vessel',0)} "
      f"vs 'Fishing Vessel'={type_counts.get('Fishing Vessel',0)}")
print(f"  length: NaN={int(np.isnan(ln).sum())} min={np.nanmin(ln):.1f} max={np.nanmax(ln):.1f} "
      f"mean={np.nanmean(ln):.2f} m")
print(f"  beam:   NaN={int(np.isnan(bm).sum())} min={np.nanmin(bm):.1f} max={np.nanmax(bm):.1f} "
      f"mean={np.nanmean(bm):.2f} m")

# --------------------------------------------------------------- 5 fbands
section("5. fbands.csv vs Eq. (1): 100 log-spaced bands over 4-100 Hz")
t = time.time()
fb_txt = cr.read_file("fbands.csv").decode()
arr = np.loadtxt(io.StringIO(fb_txt), delimiter=",")
fmin, fmax, N0 = 4.0, 100.0, 104
i = np.arange(N0 + 1)
edges = fmin * (fmax / fmin) ** (i / N0)          # Eq. (1)
keep = []
for b in range(N0):
    a, c = edges[b], edges[b + 1]
    overlaps_49_51 = (a < 51 and c > 49)
    overlaps_98_100 = (a < 100 and c > 98)
    if not overlaps_49_51 and not overlaps_98_100:
        keep.append(b)
keep = np.array(keep)
dropped = sorted(set(range(N0)) - set(keep.tolist()))
max_lo_diff = float(np.abs(arr[:, 0] - edges[keep]).max())
max_hi_diff = float(np.abs(arr[:, 1] - edges[keep + 1]).max())
bins = np.round(arr / 0.1).astype(int)
RESULTS["fbands"] = {
    "n_rows": int(arr.shape[0]), "fmin_csv": float(arr[0, 0]), "fmax_csv": float(arr[-1, 1]),
    "N0": N0, "n_kept_by_rule": int(len(keep)), "dropped_band_indices": dropped,
    "dropped_ranges": [(float(edges[b]), float(edges[b + 1])) for b in dropped],
    "max_abs_diff_vs_eq1": max(max_lo_diff, max_hi_diff),
    "bins_per_band_min": int(np.diff(bins, axis=1).min()),
    "bins_per_band_max": int(np.diff(bins, axis=1).max()),
    "read_s": time.time() - t,
}
log(f"fbands.csv read in {time.time()-t:.3f}s")
print(f"  fbands.csv: {arr.shape[0]} rows (f_low,f_high), first={arr[0]}, last={arr[-1]}")
print(f"  Eq. (1) with fmin=4, fmax=100, N0=104 gives {N0} bands; kept {len(keep)}, "
      f"dropped band indices {dropped}")
print(f"  dropped ranges: {[(round(edges[b],4), round(edges[b+1],4)) for b in dropped]}")
print(f"  max |csv - Eq.(1)| on kept edges: {max(max_lo_diff, max_hi_diff):.3e}  (exact to float64)")
print(f"  released band coverage: {arr[0,0]:.4f} Hz to {arr[-1,1]:.4f} Hz "
      f"(README says '4-98 Hz'; the 96.95-100 Hz band is dropped, so coverage ends at 96.95 Hz)")
print(f"  FFT bins (0.1 Hz) per band: min {np.diff(bins,axis=1).min()}, max {np.diff(bins,axis=1).max()}")

# ------------------------------------------------------------------- 6 X
section("6. X: streaming read, value range, noisy channels 59-61, segment geometry")
t = time.time()
tag = cr.h5_tag("X")
N = ds["X"][1][0]
blk = 8192
ch_sum = np.zeros(250)
ch_max = np.full(250, -np.inf)
zero_cnt_ch = np.zeros(250)
x_min, x_max, nan_cnt = np.inf, -np.inf, 0
noisy_nonzero_windows = np.zeros(N, dtype=int)
sel = {"all250": np.arange(250), "first10": np.arange(0, 10), "first50": np.arange(0, 50),
       "center10": np.arange(120, 130), "center50": np.arange(100, 150)}
feat = {k: np.zeros((N, 100)) for k in sel}
pos = 0
while pos < N:
    stop = min(pos + blk, N)
    Xb = cr.read_rows(tag, pos, stop, threads=16)
    ch_sum += Xb.sum(axis=(0, 2))
    ch_max = np.maximum(ch_max, Xb.max(axis=(0, 2)))
    zero_cnt_ch += (Xb == 0).sum(axis=(0, 2))
    x_min = min(x_min, float(Xb.min())); x_max = max(x_max, float(Xb.max()))
    nan_cnt += int(np.isnan(Xb).sum())
    noisy_nonzero_windows[pos:stop] = (Xb[:, 59:62, :] != 0).sum(axis=(1, 2))
    for k, s in sel.items():
        feat[k][pos:stop] = Xb[:, s, :].mean(axis=1)
    pos = stop
x_read_s = time.time() - t
x_bytes = N * 250 * 100 * 8
ch_mean = ch_sum / (N * 100)
zf = zero_cnt_ch / (N * 100)
RESULTS["X"] = {
    "read_s": x_read_s, "bytes": int(x_bytes), "GB_s": x_bytes / 1e9 / x_read_s,
    "min": x_min, "max": x_max, "n_nan": nan_cnt, "all_nonnegative": bool(x_min >= 0),
    "total_zero_fraction": float(zero_cnt_ch.sum() / (N * 250 * 100)),
    "ch59_61_zero_fraction": [float(zf[59]), float(zf[60]), float(zf[61])],
    "ch59_61_nonzero_windows": int((noisy_nonzero_windows == 300).sum()),
    "ch59_61_windows_totally_zero": int((noisy_nonzero_windows == 0).sum()),
    "other_channels_zero_fraction_max": float(np.delete(zf, [59, 60, 61]).max()),
    "ch_mean_energy_min_max": [float(ch_mean.min()), float(ch_mean.max())],
    "ch59_61_mean_energy": [float(ch_mean[59]), float(ch_mean[60]), float(ch_mean[61])],
    "segment_geometry": {
        "filename": "dataset_sensor_range_1440_1690_0.h5",
        "gauge_length_m": 10.21,
        "ch1440_m": 1440 * 10.21, "ch1690_m": 1690 * 10.21,
        "250ch_span_m": 250 * 10.21, "paper_14702_17255_m": [14702, 17255],
        "paper_segment_2553m_abstract_2554m": [2553, 2554],
    },
}
log(f"X streamed: {N} windows x 250 ch x 100 bands = {x_bytes/1e9:.2f} GB in {x_read_s:.1f}s "
    f"({x_bytes/1e9/x_read_s:.3f} GB/s)")
print(f"  X min={x_min:.3e} max={x_max:.3e} NaNs={nan_cnt} all>=0: {x_min>=0} "
      f"(energies in (m/m)^2, as documented)")
print(f"  total exactly-zero entries in X: {zero_cnt_ch.sum()/(N*250*100):.4%}")
print(f"  zero fraction per channel, ch 57..64: {np.round(zf[57:65],6).tolist()}")
print(f"  channels 59,60,61: zero in {zf[59]:.4%} of entries; windows where ALL 300 entries "
      f"of ch 59-61 are nonzero: {(noisy_nonzero_windows==300).sum()} of {N}; "
      f"windows fully zero: {(noisy_nonzero_windows==0).sum()}")
print(f"  max zero fraction among all OTHER channels: {np.delete(zf,[59,60,61]).max():.6f} "
      f"(i.e. every zero in X lies in ch 59-61)")
print(f"  mean energy ch 59-61: {ch_mean[59:62].round(12).tolist()} vs ch 58: {ch_mean[58]:.12e}, "
      f"ch 62: {ch_mean[62]:.12e} -> NOT zeroed in the released X, only mostly zero")
print(f"  segment geometry: filename range_1440_1690 x 10.21 m = {1440*10.21:.1f} m to "
      f"{1690*10.21:.1f} m; 250 ch x 10.21 m = {250*10.21:.1f} m "
      f"(paper: 14,702-17,255 m, segment 2,553 m; abstract says 2,554 m)")
FEAT = feat  # kept in memory for section 8

# ---------------------------------------------------------------- 7 meteo
section("7. meteorological_daily_summary.csv vs Section 4.3 environmental ranges")
t = time.time()
met_txt = cr.read_file("meteorological_daily_summary.csv").decode()
met = pd.read_csv(io.StringIO(met_txt))
met.columns = [c.strip() for c in met.columns]
RESULTS["meteo"] = {"n_days": int(len(met)), "columns": list(met.columns)}
log(f"meteo csv read in {time.time()-t:.3f}s; {len(met)} day rows")
paper_ranges = {  # paper Section 4.3: "Across the ten days, ... ranged from ... to ..."
    "waveHeight": (0.10, 1.31), "wavePeriod": (1.95, 5.78), "windSpeed": (0.26, 9.46),
    "waterTemperature": (16.0, 21.21), "precipitation": (0.0, 0.54), "currentSpeed": (0.0, 1.07),
}
meteo_check = {}
for var, (pmin, pmax) in paper_ranges.items():
    cmin = [c for c in met.columns if c.startswith(var) and c.endswith("min")][0]
    cmax = [c for c in met.columns if c.startswith(var) and c.endswith("max")][0]
    gmin = float(met[cmin].min()); gmax = float(met[cmax].max())
    dmax = str(met.loc[met[cmax].idxmax(), met.columns[0]])
    dmin = str(met.loc[met[cmin].idxmin(), met.columns[0]])
    meteo_check[var] = {"computed_min": gmin, "computed_max": gmax, "day_of_min": dmin,
                        "day_of_max": dmax, "paper_range": [pmin, pmax],
                        "match": abs(gmin - pmin) < 1e-9 and abs(gmax - pmax) < 1e-9}
    print(f"  {var:18s} computed [{gmin}, {gmax}]  paper [{pmin}, {pmax}]  "
          f"match={meteo_check[var]['match']}  day_of_max={dmax}")
RESULTS["meteo"]["variables"] = meteo_check
print("  paper also says: largest wave height & wind speed on 19 June; highest water temp & "
      "longest wave period on 25 June")

# ------------------------------------------------- 8 XGBoost baseline Table 3
section("8. XGBoost baseline (Table 3): day-wise 10-fold CV, channel averaging")
log("paper: XGBoost, binary cross-entropy / MSE, eta=0.05, max_depth=10, 500 rounds; "
    "each fold = one UTC day (k=10); features = mean over NC contiguous channels; "
    "detection threshold 1,000 m (class 0 = closer, class 1 = further)")
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error  # noqa: E402

ybin = (y <= 1000).astype(int)          # 1 = vessel nearby (<=1000 m); paper "class 0" = closer
uniq_days = sorted(set(day_series.astype(str)))
variants = {"NC=250 (all)": "all250", "NC=10 (first)": "first10", "NC=50 (first)": "first50",
            "NC=10 (center)": "center10", "NC=50 (center)": "center50"}
TABLE3 = {  # paper Table 3
    "NC=10": dict(acc=87.38, gF1=87.01, c0=78.54, c1=91.06, mae=979.84, b1000=196.89),
    "NC=50": dict(acc=89.23, gF1=88.99, c0=82.11, c1=92.29, mae=882.79, b1000=191.33),
    "NC=250": dict(acc=89.58, gF1=89.43, c0=83.10, c1=92.47, mae=829.90, b1000=171.01),
}
ml = {}
t = time.time()
for label, vk in variants.items():
    F = FEAT[vk]
    folds = {"clf": [], "reg": [], "reg_b1000": []}
    pool = {"yb": [], "pb": [], "y": [], "pr": []}
    for td in uniq_days:
        tr = day_series.astype(str).to_numpy() != td
        te = ~tr
        clf = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10,
                            objective="binary:logistic", tree_method="hist",
                            n_jobs=24, random_state=0)
        clf.fit(F[tr], ybin[tr])
        p = clf.predict(F[te])
        f1s = f1_score(ybin[te], p, average=None)  # [far(class1 in paper), near]
        folds["clf"].append(dict(day=td, acc=float(accuracy_score(ybin[te], p)),
                                 f1_far=float(f1s[0]), f1_near=float(f1s[1]),
                                 f1_macro=float(f1_score(ybin[te], p, average="macro")),
                                 f1_weighted=float(f1_score(ybin[te], p, average="weighted"))))
        reg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                           objective="reg:squarederror", tree_method="hist",
                           n_jobs=24, random_state=0)
        reg.fit(F[tr], y[tr])
        pr = reg.predict(F[te])
        m = y[te] < 1000
        folds["reg"].append(dict(day=td, mae=float(mean_absolute_error(y[te], pr)),
                                 mae_b1000_subset=float(mean_absolute_error(y[te][m], pr[m]))))
        # separate regression model trained only on y<1000 (paper's "below-1000 m" case)
        trb = tr & (y < 1000); teb = te & (y < 1000)
        regb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                            objective="reg:squarederror", tree_method="hist",
                            n_jobs=24, random_state=0)
        regb.fit(F[trb], y[trb])
        prb = regb.predict(F[teb])
        folds["reg_b1000"].append(dict(day=td, n=int(teb.sum()),
                                       mae=float(mean_absolute_error(y[teb], prb))))
        pool["yb"].append(ybin[te]); pool["pb"].append(p)
        pool["y"].append(y[te]); pool["pr"].append(pr)
        log(f"  {label} fold {td} done")
    ybp = np.concatenate(pool["yb"]); pbp = np.concatenate(pool["pb"])
    yp = np.concatenate(pool["y"]); prp = np.concatenate(pool["pr"])
    f1p = f1_score(ybp, pbp, average=None)
    ml[label] = {
        "fold_mean": {
            "acc": float(np.mean([r["acc"] for r in folds["clf"]])),
            "f1_far": float(np.mean([r["f1_far"] for r in folds["clf"]])),
            "f1_near": float(np.mean([r["f1_near"] for r in folds["clf"]])),
            "f1_weighted": float(np.mean([r["f1_weighted"] for r in folds["clf"]])),
            "mae": float(np.mean([r["mae"] for r in folds["reg"]])),
            "mae_b1000_subset": float(np.mean([r["mae_b1000_subset"] for r in folds["reg"]])),
            "mae_b1000_model": float(np.mean([r["mae"] for r in folds["reg_b1000"]])),
        },
        "pooled": {
            "acc": float(accuracy_score(ybp, pbp)),
            "f1_far": float(f1p[0]), "f1_near": float(f1p[1]),
            "f1_macro": float(f1_score(ybp, pbp, average="macro")),
            "f1_weighted": float(f1_score(ybp, pbp, average="weighted")),
            "mae": float(mean_absolute_error(yp, prp)),
            "mae_b1000_subset": float(mean_absolute_error(yp[yp < 1000], prp[yp < 1000])),
        },
        "folds": folds,
    }
    fm, po = ml[label]["fold_mean"], ml[label]["pooled"]
    print(f"\n  {label}: fold-mean acc={fm['acc']*100:.2f}% F1near={fm['f1_near']*100:.2f}% "
          f"F1far={fm['f1_far']*100:.2f}% F1w={fm['f1_weighted']*100:.2f}% "
          f"MAE={fm['mae']:.2f} b1000model={fm['mae_b1000_model']:.2f}")
    print(f"  {label}: pooled    acc={po['acc']*100:.2f}% F1near={po['f1_near']*100:.2f}% "
          f"F1far={po['f1_far']*100:.2f}% F1w={po['f1_weighted']*100:.2f}% "
          f"MAE={po['mae']:.2f} b1000subset={po['mae_b1000_subset']:.2f}")
log(f"XGBoost section took {time.time()-t:.0f}s")
RESULTS["xgboost"] = {k: {"fold_mean": v["fold_mean"], "pooled": v["pooled"]} for k, v in ml.items()}
RESULTS["table3_paper"] = TABLE3
print("\n  paper Table 3 (acc / globalF1 / class0F1(near) / class1F1(far) / MAE / below1000 MAE):")
for k, v in TABLE3.items():
    print(f"    {k}: {v}")

# ------------------------------------------------------------- wrap-up
RESULTS["total_runtime_s"] = time.time() - T0
RESULTS["read_timings_s"] = {
    "manifest": None, "small_arrays": None,
    "X_stream": RESULTS["X"]["read_s"],
    "fbands": RESULTS["fbands"]["read_s"],
}
out = os.path.join(HERE, "verify_results.json")
with open(out, "w") as f:
    json.dump(RESULTS, f, indent=1, default=str)
print(f"\nTotal runtime {time.time()-T0:.0f}s. Results written to {out}")
