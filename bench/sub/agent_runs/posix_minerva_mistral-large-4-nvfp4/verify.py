#!/usr/bin/env python3
"""
verify.py -- verify the key findings of
  "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
   in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)
against the released Zenodo record 15611778 files in ./data/
  data/dataset_sensor_range_1440_1690_0.h5   (14.1 GB HDF5)
  data/README.md, data/misc.zip (fbands.csv, meteorological_daily_summary.csv, ...)
  data/src.zip  (example scripts)

Usage:
  python verify.py --stage data     # structure/statistics checks (reads X once, ~2-3 min)
  python verify.py --stage ml       # XGBoost baseline of Table 3, day-wise 10-fold CV (long)
  python verify.py --stage all      # both

Every number reported in answer.md is computed here and dumped to results.json.
Run with the project venv python (numpy, scipy, pandas, h5py, xgboost, sklearn).
"""
import argparse, io, json, os, re, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
H5 = os.path.join(DATA, "dataset_sensor_range_1440_1690_0.h5")
MISC_ZIP = os.path.join(DATA, "misc.zip")
SRC_ZIP = os.path.join(DATA, "src.zip")
RESULTS_JSON = os.path.join(HERE, "results.json")
WORKDIR = os.environ.get("VERIFY_WORKDIR", os.path.join(HERE, ".verify_cache"))

R = {}          # results dict -> results.json
T0 = time.time()

def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)

# ---------------------------------------------------------------- stage data
def stage_data():
    log("=== stage: data ===")
    # ---- 0. file inventory / size
    size_bytes = os.path.getsize(H5)
    R["file"] = {
        "h5_bytes": size_bytes,
        "h5_GB_decimal": round(size_bytes / 1e9, 3),
        "h5_GiB": round(size_bytes / 2**30, 3),
        "paper_claim": "approximately 14-GB HDF5 file (paper Sec. 3); README says 14.1 GB",
        "misc_zip_files": zipfile.ZipFile(MISC_ZIP).namelist(),
        "src_zip_files": zipfile.ZipFile(SRC_ZIP).namelist(),
    }
    log("h5 size: %.3f GB (decimal), %.3f GiB" % (size_bytes / 1e9, size_bytes / 2**30))

    # ---- 1. HDF5 structure vs README Table / paper Table 2
    with h5py.File(H5, "r") as f:
        keys = list(f.keys())
        R["structure"] = {"keys": keys, "datasets": {}, "ship_info": {}}
        for k in keys:
            obj = f[k]
            if isinstance(obj, h5py.Dataset):
                R["structure"]["datasets"][k] = {"shape": list(obj.shape), "dtype": str(obj.dtype),
                                                  "compression": obj.compression}
            else:
                for kk in obj.keys():
                    d = obj[kk]
                    R["structure"]["ship_info"][kk] = {"shape": list(d.shape), "dtype": str(d.dtype)}
        log("structure:", json.dumps(R["structure"]))
        X_shape = f["X"].shape
        assert X_shape == (74771, 250, 100)

        # ---- 2. datetimes
        raw_dt = f["datetimes"][:]
        y = f["y"][:]
        beam = f["ship_info/beam"][:]
        length = f["ship_info/length"][:]
        typ = f["ship_info/type"][:]

        # ---- 3. full X scan (timed) + noisy-channel check + averaged feature matrices
        t_read0 = time.time()
        n = X_shape[0]
        ch_max = np.zeros(250); ch_sum = np.zeros(250); ch_zeros = np.zeros(250, dtype=np.int64)
        g_min = np.inf; g_max = -np.inf; n_nan = 0; n_neg = 0; n_zero = 0; n_tot = 0
        os.makedirs(WORKDIR, exist_ok=True)
        accs = {nc: np.empty((n, (250 // nc) * 100), dtype=np.float32) for nc in (10, 50, 250)}
        CH = 5000
        for s in range(0, n, CH):
            b = f["X"][s:s + CH]
            ch_max = np.maximum(ch_max, b.max(axis=(0, 2)))
            ch_sum += b.sum(axis=(0, 2))
            ch_zeros += (b == 0).sum(axis=(0, 2))
            g_min = min(g_min, float(b.min())); g_max = max(g_max, float(b.max()))
            n_nan += int(np.isnan(b).sum()); n_neg += int((b < 0).sum())
            n_zero += int((b == 0).sum()); n_tot += b.size
            bf = b.astype(np.float32)
            for nc in (10, 50, 250):
                g = bf.reshape(bf.shape[0], 250 // nc, nc, 100).mean(axis=2)
                accs[nc][s:s + CH] = g.reshape(bf.shape[0], -1)
        # full-column equality of channels 59/60/61
        eq59_60 = eq60_61 = True
        for s in range(0, n, CH):
            b = f["X"][s:s + CH]
            eq59_60 &= bool((b[:, 59, :] == b[:, 60, :]).all())
            eq60_61 &= bool((b[:, 60, :] == b[:, 61, :]).all())
        t_read = time.time() - t_read0
        for nc in (10, 50, 250):
            p = os.path.join(WORKDIR, "Xavg_%d.npy" % nc)
            if not os.path.exists(p):
                np.save(p, accs[nc])
                log("built Xavg NC=%d -> %s" % (nc, accs[nc].shape))
        np.save(os.path.join(WORKDIR, "y.npy"), y)
        np.save(os.path.join(WORKDIR, "raw_dt.npy"), raw_dt)

    # datetimes analysis
    dt_str = [v.decode("utf-8") for v in raw_dt]
    pat = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00$")
    fmt_ok = sum(1 for s in dt_str if pat.match(s))
    s = pd.Series(pd.to_datetime(dt_str, utc=True))
    secs = np.diff(s.values).astype("timedelta64[s]").astype(np.int64)
    vc = pd.Series(secs).value_counts().to_dict()
    per_day = s.groupby(s.dt.date).size().to_dict()
    per_day = {str(k): int(v) for k, v in per_day.items()}
    big_gaps = []
    for i in np.where(secs > 10)[0]:
        if secs[i] >= 50:
            big_gaps.append({"from": str(s.iloc[i]), "to": str(s.iloc[i + 1]), "gap_s": int(secs[i])})
    R["datetimes"] = {
        "dtype": str(raw_dt.dtype), "n": int(len(dt_str)),
        "format_all_match_ISO_utc_colon": int(fmt_ok),
        "first": str(s.iloc[0]), "last": str(s.iloc[-1]),
        "monotonic": bool((secs > 0).all()),
        "diff_value_counts_s": {str(k): int(v) for k, v in vc.items()},
        "n_diffs_not_10s": int((secs != 10).sum()), "n_diffs_total": int(len(secs)),
        "per_day_counts": per_day,
        "distinct_dates": sorted(str(d) for d in s.dt.date.unique()),
        "span_s": int((s.iloc[-1] - s.iloc[0]).total_seconds()),
        "expected_windows_10s_span": int((s.iloc[-1] - s.iloc[0]).total_seconds() // 10 + 1),
        "big_gaps": big_gaps,
        "note_strftime_z": "README claims %Y-%m-%d %H:%M:%S%z (strftime %z yields '+0000'); stored strings use ISO '+00:00'",
    }
    log("datetimes: first %s last %s; non-10s diffs %d/%d; per-day %s" %
        (s.iloc[0], s.iloc[-1], R["datetimes"]["n_diffs_not_10s"], len(secs), per_day))

    # y analysis
    yb = (y <= 1000)
    thr_match = float(np.percentile(y, 100.0 * 22347 / len(y)))
    R["y"] = {
        "dtype": str(y.dtype), "n": int(y.size),
        "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()),
        "median": float(np.median(y)), "n_nan": int(np.isnan(y).sum()),
        "percentiles_1_5_25_50_75_95_99": np.percentile(y, [1, 5, 25, 50, 75, 95, 99]).round(3).tolist(),
        "n_le_1000": int(yb.sum()), "n_gt_1000": int((~yb).sum()),
        "n_lt_1000": int((y < 1000).sum()), "n_eq_1000": int((y == 1000).sum()),
        "paper_claim_1000m": "22,347 nearby vs 52,424 far (Sec. 2.5)",
        "threshold_giving_22347_m": round(thr_match, 2),
    }
    log("y: min %.2f max %.2f; <=1000: %d, >1000: %d (paper: 22347 / 52424)" %
        (y.min(), y.max(), yb.sum(), (~yb).sum()))

    # ship_info
    types = pd.Series([t.decode("utf-8") for t in typ])
    R["ship_info"] = {
        "beam": {"dtype": str(beam.dtype), "n_nan": int(np.isnan(beam).sum()),
                 "min": float(np.nanmin(beam)), "max": float(np.nanmax(beam))},
        "length": {"dtype": str(length.dtype), "n_nan": int(np.isnan(length).sum()),
                   "min": float(np.nanmin(length)), "max": float(np.nanmax(length))},
        "type": {"dtype": str(typ.dtype), "n_unique": int(types.nunique()),
                 "value_counts": types.value_counts().to_dict()},
    }
    log("ship_info: %d unique types; beam NaN %d; length NaN %d" %
        (types.nunique(), R["ship_info"]["beam"]["n_nan"], R["ship_info"]["length"]["n_nan"]))

    # X scan results
    others = np.setdiff1d(np.arange(250), [59, 60, 61])
    R["X_scan"] = {
        "read_seconds_full_X": round(t_read, 1),
        "n_elements": int(n_tot),
        "global_min": float(g_min), "global_max": float(g_max),
        "n_nan": n_nan, "n_negative": n_neg, "n_zero": n_zero,
        "zero_fraction": float(n_zero / n_tot),
        "channels_max_eq_0": np.where(ch_max == 0)[0].tolist(),
        "noisy_ch_59_61": {
            "ch59_eq_ch60_full": eq59_60, "ch60_eq_ch61_full": eq60_61,
            "max_59_61": ch_max[59:62].tolist(),
            "mean_59_61": (ch_sum[59:62] / n_tot * 250).tolist(),
            "zero_frac_59_61": (ch_zeros[59:62] / n_tot).tolist(),
            "median_ch_max": float(np.median(ch_max)),
            "median_ch_mean": float(np.median(ch_sum / n_tot * 250)),
            "max_ch_mean": float((ch_sum / n_tot * 250).max()),
            "argmax_ch_mean": int((ch_sum / n_tot * 250).argmax()),
            "median_ch_max_others": float(np.median(ch_max[others])),
        },
        "claim": "paper Sec.3 / README: channels 59,60,61 were set to zero in released X",
    }
    log("X scan: read %.1f s; ch59==60: %s ch60==61: %s; max59-61 %s; zero channels: %s" %
        (t_read, eq59_60, eq60_61, ch_max[59:62].tolist(), R["X_scan"]["channels_max_eq_0"]))

    # ---- fbands.csv vs Eq. (1)
    z = zipfile.ZipFile(MISC_ZIP)
    fb = pd.read_csv(io.BytesIO(z.read("misc/fbands.csv")), header=None, names=["lo", "hi"])
    N0, fmin, fmax = 104, 4.0, 100.0
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    fb_edges = np.concatenate([fb["lo"].values, fb["hi"].values[-1:]])
    nearest = np.argmin(np.abs(edges[None, :] - fb_edges[:, None]), axis=1)
    max_err = float(np.abs(edges[nearest] - fb_edges).max())
    used = sorted(set(nearest.tolist()))
    missing = [i for i in range(N0 + 1) if i not in used]
    dropped_bands = [(i, float(edges[i]), float(edges[i + 1])) for i in range(N0)
                     if (edges[i] < 51 and edges[i + 1] > 49) or (edges[i] < 100 and edges[i + 1] > 98)]
    R["fbands"] = {
        "n_rows": int(len(fb)), "columns": 2,
        "eq1_N0": N0, "fmin": fmin, "fmax": fmax,
        "max_abs_edge_error_vs_eq1": max_err,
        "unused_eq1_edge_indices": missing,
        "unused_eq1_edge_values": [float(edges[i]) for i in missing],
        "dropped_bands_overlap_49_51_or_98_100": dropped_bands,
        "first_band": [float(fb["lo"].iloc[0]), float(fb["hi"].iloc[0])],
        "last_band": [float(fb["lo"].iloc[-1]), float(fb["hi"].iloc[-1])],
        "retained_range_Hz": [float(fb["lo"].min()), float(fb["hi"].max())],
        "n_internal_gaps": int((~np.isclose(fb["hi"].values[:-1], fb["lo"].values[1:], atol=1e-9)).sum()),
        "internal_gap_edges": [[float(fb["hi"].iloc[i]), float(fb["lo"].iloc[i + 1])]
                               for i in range(len(fb) - 1)
                               if not np.isclose(fb["hi"].iloc[i], fb["lo"].iloc[i + 1], atol=1e-9)],
    }
    log("fbands: %d bands; max edge err %.2e; dropped %d bands; retained %.2f-%.2f Hz" %
        (len(fb), max_err, len(dropped_bands), fb["lo"].min(), fb["hi"].max()))

    # ---- meteorological_daily_summary.csv vs Sec. 4.3
    meteo = pd.read_csv(io.BytesIO(z.read("misc/meteorological_daily_summary.csv")))
    meteo.columns = [c.strip() for c in meteo.columns]
    date_col = meteo.columns[0]
    met = {"days": meteo[date_col].tolist(), "variables": {}}
    for c in meteo.columns[1:]:
        met["variables"][c] = {
            "overall_min": float(meteo[c].min()), "overall_max": float(meteo[c].max()),
            "argmin_day": str(meteo.loc[meteo[c].idxmin(), date_col]),
            "argmax_day": str(meteo.loc[meteo[c].idxmax(), date_col]),
        }
    R["meteo"] = met
    log("meteo days:", met["days"])
    for c, v in met["variables"].items():
        log("  %-38s %.4g .. %.4g (max on %s)" % (c, v["overall_min"], v["overall_max"], v["argmax_day"]))

    # ---- geometry arithmetic (from filename + README/paper numbers)
    dx = 10.21
    R["geometry"] = {
        "spacing_m": dx,
        "filename_sensor_range": "1440_1690_0",
        "ch1440_m": 1440 * dx, "ch1690_m": 1690 * dx,
        "span_250_ch_249_intervals_m": 249 * dx,
        "claimed_segment_m_body": 2553, "claimed_segment_m_abstract": 2554,
        "claimed_endpoints_m": [14702, 17255], "endpoint_diff_m": 17255 - 14702,
        "raw_channels_claim": 2774, "raw_channels_m": 2774 * dx,
        "cable_claim_km": 28, "channels_for_28km": 28000 / dx,
    }
    log("geometry: 1440*10.21=%.1f, 1690*10.21=%.1f, 249*10.21=%.2f vs claimed 2553/2554" %
        (1440 * dx, 1690 * dx, 249 * dx))

    # ---- class balance
    R["class_balance_1000m"] = {"computed_nearby_le_1000": int(yb.sum()),
                                "computed_far_gt_1000": int((~yb).sum()),
                                "paper": [22347, 52424]}
    log("class balance @1000m: computed %d/%d vs paper 22347/52424" % (yb.sum(), (~yb).sum()))

# ---------------------------------------------------------------- stage ml
_ML = {}

def _ml_job(args):
    nc, task, fold_date = args
    import xgboost as xgb
    from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
    X = np.load(os.path.join(WORKDIR, "Xavg_%d.npy" % nc), mmap_mode="r")
    y = np.load(os.path.join(WORKDIR, "y.npy"))
    raw_dt = np.load(os.path.join(WORKDIR, "raw_dt.npy"))
    dates = pd.to_datetime([v.decode() for v in raw_dt], utc=True).date
    te = np.array([d == fold_date for d in dates])
    tr = ~te
    Xtr = np.asarray(X[tr], dtype=np.float32); Xte = np.asarray(X[te], dtype=np.float32)
    ytr = y[tr]; yte = y[te]
    common = dict(learning_rate=0.05, max_depth=10, n_estimators=500,
                  tree_method="hist", n_jobs=8, random_state=0)
    if task == "clf":
        ztr = (ytr <= 1000).astype(int)   # 1 = vessel closer than 1000 m (paper "class 0")
        zte = (yte <= 1000).astype(int)
        m = xgb.XGBClassifier(objective="binary:logistic", **common)
        m.fit(Xtr, ztr)
        p = m.predict(Xte)
        return dict(nc=nc, task=task, fold=str(fold_date), n_test=int(te.sum()),
                    accuracy=float(accuracy_score(zte, p)),
                    f1_micro=float(f1_score(zte, p, average="micro")),
                    f1_macro=float(f1_score(zte, p, average="macro")),
                    f1_weighted=float(f1_score(zte, p, average="weighted")),
                    f1_nearby_class0=float(f1_score(zte, p, pos_label=1)),
                    f1_far_class1=float(f1_score(zte, p, pos_label=0)))
    else:
        m = xgb.XGBRegressor(objective="reg:squarederror", **common)
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        return dict(nc=nc, task=task, fold=str(fold_date), n_test=int(te.sum()),
                    mae=float(mean_absolute_error(yte, p)),
                    mae_below_1000=float(mean_absolute_error(yte[yte < 1000], p[yte < 1000])),
                    n_below_1000=int((yte < 1000).sum()))

def stage_ml():
    log("=== stage: ml (XGBoost, day-wise 10-fold CV) ===")
    import xgboost as xgb
    log("xgboost version", xgb.__version__)
    y = np.load(os.path.join(WORKDIR, "y.npy"))
    raw_dt = np.load(os.path.join(WORKDIR, "raw_dt.npy"))
    dates = pd.to_datetime([v.decode() for v in raw_dt], utc=True).date
    folds = sorted(set(dates))
    log("folds (days):", [str(f) for f in folds])
    jobs = [(nc, task, f) for nc in (10, 50, 250) for task in ("clf", "reg") for f in folds]
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(_ml_job, jobs)):
            out.append(r)
            log("fit %d/%d %s" % (i + 1, len(jobs), r))
    log("all fits done in %.1f s" % (time.time() - t0))
    # aggregate: mean over the 10 folds (paper: "average of the k test results")
    agg = {}
    for nc in (10, 50, 250):
        for task in ("clf", "reg"):
            rs = [r for r in out if r["nc"] == nc and r["task"] == task]
            keys = [k for k in rs[0] if k not in ("nc", "task", "fold", "n_test")]
            agg["%s_NC%d" % (task, nc)] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
            agg["%s_NC%d" % (task, nc)]["per_fold"] = rs
    R["ml"] = {
        "protocol": "day-wise 10-fold CV (fold = UTC day); XGBoost lr=0.05, max_depth=10, "
                    "n_estimators=500, tree_method=hist, random_state=0; features = mean of "
                    "NC contiguous channels (blocks of NC over 250 channels) -> "
                    "(250/NC)*100 features; labels y<=1000 for classification (1=nearby, paper class 0)",
        "xgb_version": xgb.__version__,
        "means_over_folds": {k: {kk: vv for kk, vv in v.items() if kk != "per_fold"}
                             for k, v in agg.items()},
        "fits": out,
        "wall_seconds": round(time.time() - t0, 1),
    }
    for k, v in R["ml"]["means_over_folds"].items():
        log(k, {kk: round(vv, 4) for kk, vv in v.items()})

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "data", "ml"])
    ap.add_argument("--results", default=RESULTS_JSON)
    args = ap.parse_args()
    if os.path.exists(args.results):
        R.update(json.load(open(args.results)))
    if args.stage in ("all", "data"):
        stage_data()
    if args.stage in ("all", "ml"):
        stage_ml()
    R["total_wall_seconds"] = round(time.time() - T0, 1)
    with open(args.results, "w") as fh:
        json.dump(R, fh, indent=2, default=str)
    log("results written to", args.results)

if __name__ == "__main__":
    main()
