#!/usr/bin/env python
"""verify.py - verify the key findings of Ramirez-Torres et al., "A Distributed
Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable
Protection" (arXiv:2607.28306) against the Marlinks-NS DAS record (Zenodo 15611778)
ingested in the running clio-core runtime (omni.yaml in this directory).

Run from this directory:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
Optional flags: --skip-ml (sections 0-5,7 only), --ml-only (section 6 only),
                --proto {both,P,R} (which XGBoost protocol to run in section 6).

Every number reported in answer.md is computed here from clio-core via cte_read.
Nothing is downloaded; the clio-core runtime must already be running.

Sections:
  0  ingest manifest, HDF5 file size, dataset shapes/dtypes          (paper Table 2, Sec. 3)
  1  fbands.csv vs Eq. (1) (100 logarithmic bands, 4-100 Hz, N0=104) (paper Sec. 2.6)
  2  meteorological_daily_summary.csv vs Sec. 4.3 ranges            (paper Sec. 4.3)
  3  y / datetimes / ship_info: recording period, 10-s windows, class
     balance at 1,000 m, vessel metadata                            (paper Sec. 2.5, 3)
  4  X: full read (timed), noisy channels 59-61, value ranges        (paper Sec. 3 note)
  5  segment geometry arithmetic (1440..1690 channels, 10.21 m)      (paper Sec. 2.1, 2.5)
  6  XGBoost baseline of Table 3, day-wise 10-fold CV, NC in {10,50,250},
     under two protocols:
       P = paper-literal: one instance per 10-s window, mean over NC central
           channels of raw X, no log transform
       R = companion-repo-faithful (github.com/UAH-PSI/das-vessel-detection):
           log(max(X,1e-23)), groups of 5 consecutive windows (step 1),
           mean over NC central channels per window, concatenated -> 500-dim,
           classification target = majority of (y>1000) in group,
           regression target = central window's y
  7  timing summary
"""
import argparse
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cte_read as cr

T_START = time.time()
TIMES = {}

p = argparse.ArgumentParser()
p.add_argument("--skip-ml", action="store_true")
p.add_argument("--ml-only", action="store_true")
p.add_argument("--proto", choices=["both", "P", "R"], default="both")
p.add_argument("--nc", choices=["all", "10", "50", "250"], default="all")
p.add_argument("--task", choices=["both", "clf", "reg"], default="both")
ARGS = p.parse_args()


def tick(name, t0):
    TIMES[name] = time.time() - t0
    print(f"    [timing] {name}: {TIMES[name]:.2f} s", flush=True)


def sec(title):
    print("\n" + "=" * 100 + f"\n## {title}\n" + "=" * 100, flush=True)


def report(*a):
    print(*a, flush=True)


def day_str(dd):
    return datetime.fromtimestamp(dd * 86400, tz=timezone.utc).strftime("%Y-%m-%d")


# ----------------------------------------------------------------------------
if not ARGS.ml_only:
    sec("0. Manifest, HDF5 size, dataset shapes/dtypes (paper Table 2 / Sec. 3)")
    t0 = time.time()
    man = cr.manifest()
    report(f"manifest rows: {len(man)}")
    h5 = [r for r in man if r["path"].endswith(".h5")][0]
    report(f"HDF5 file: {h5['path']}  size = {h5['size']:,} bytes = {h5['size']/1e9:.2f} GB "
           f"(paper: 'approximately 14-GB', 14.1 GB)")
    for r in man:
        if not r["path"].endswith(".h5"):
            report(f"  companion file: {r['path']}  {r['size']:,} bytes")
    for tag in cr.datasets():
        kind, shp = cr.shape(tag)
        short = tag.split("/")[-1] if "ship_info" not in tag else "/".join(tag.split("/")[-2:])
        report(f"  dataset {short:16s} dtype={kind:8s} shape={shp}")
    tick("manifest+shapes", t0)

    # ------------------------------------------------------------------------
    sec("1. fbands.csv vs Eq. (1): f_i = fmin*(fmax/fmin)^(i/N0), fmin=4, fmax=100, N0=104")
    t0 = time.time()
    fb_bytes = cr.read_file("fbands.csv")
    rows = [l for l in fb_bytes.decode().strip().splitlines() if l.strip()]
    csv_edges = np.array([[float(x) for x in l.split(",")] for l in rows])  # (100, 2)
    report(f"fbands.csv: {len(rows)} rows, first band {csv_edges[0]}, last band {csv_edges[-1]}")
    N0, fmin, fmax = 104, 4.0, 100.0
    f = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)          # Eq. (1), 105 edges
    bands = np.stack([f[:-1], f[1:]], axis=1)                     # 104 candidate bands

    def overlaps(b, lo, hi):
        return b[0] < hi and b[1] > lo

    disc_4951 = [i for i, b in enumerate(bands) if overlaps(b, 49.0, 51.0)]
    disc_98100 = [i for i, b in enumerate(bands) if overlaps(b, 98.0, 100.0)]
    kept = np.array([b for i, b in enumerate(bands) if i not in disc_4951 and i not in disc_98100])
    report(f"Eq.(1) candidate bands: {len(bands)}; discarded overlapping 49-51 Hz: {disc_4951} "
           f"{[tuple(np.round(bands[i], 4)) for i in disc_4951]}")
    report(f"discarded overlapping 98-100 Hz: {disc_98100} {[tuple(np.round(bands[i], 4)) for i in disc_98100]}")
    report(f"kept bands: {len(kept)}  (paper: Nbands = 100)")
    report(f"max |kept edges - fbands.csv edges| = {np.abs(kept - csv_edges).max():.3e}")
    ratios = f[1:] / f[:-1]
    report(f"edge ratio constant = (fmax/fmin)^(1/N0): min={ratios.min():.12f} max={ratios.max():.12f}")
    gap_at = np.where(np.diff(csv_edges[:, 0]) > 0)[0]
    report(f"fbands monotone increasing: {bool((np.diff(csv_edges[:,0])>0).all() and (np.diff(csv_edges[:,1])>0).all())}, "
           f"contiguous except {len(gap_at)} jump(s) (the discarded band regions): "
           f"{[(round(csv_edges[i,1],4), round(csv_edges[i+1,0],4)) for i in gap_at]}")
    report(f"fbands covers [{csv_edges[0,0]:.1f}, {csv_edges[-1,1]:.4f}] Hz")
    tick("fbands", t0)

    # ------------------------------------------------------------------------
    sec("2. meteorological_daily_summary.csv vs Sec. 4.3 ranges")
    t0 = time.time()
    met = pd.read_csv(io.BytesIO(cr.read_file("meteorological_daily_summary.csv")))
    report(f"rows (UTC days): {len(met)}, dates {met.iloc[0,0]} .. {met.iloc[-1,0]}")
    cols = met.columns[1:]
    pairs = {}
    for c in cols:
        base, mm = c.rsplit("__", 1)[0], c.rsplit("__", 1)[1].split(" ")[0]
        pairs.setdefault(base, {})[mm] = c
    paper_ranges = {  # paper Sec. 4.3
        "waveHeight__sg": (0.10, 1.31, "m"), "wavePeriod__sg": (1.95, 5.78, "s"),
        "windSpeed__sg": (0.26, 9.46, "m/s"), "waterTemperature__noaa": (16.0, 21.21, "C"),
        "precipitation__noaa": (0.0, 0.54, "mm/h"), "currentSpeed__sg": (0.0, 1.07, "m/s"),
    }
    for base, (pmin, pmax, unit) in paper_ranges.items():
        lo = met[pairs[base]["min"]].min()
        hi = met[pairs[base]["max"]].max()
        dmin = met.loc[met[pairs[base]["min"]].idxmin(), "date [UTC]"]
        dmax = met.loc[met[pairs[base]["max"]].idxmax(), "date [UTC]"]
        report(f"{base:26s} data range [{lo}, {hi}] {unit}  (paper [{pmin}, {pmax}])  "
               f"min-day {dmin}, max-day {dmax}  match={abs(lo-pmin)<1e-9 and abs(hi-pmax)<1e-9}")
    report("paper claims: largest wave height & wind speed on 19 June; highest water temp & "
           "longest wave period on 25 June")
    report(f"  day of max waveHeight max: {met.loc[met[pairs['waveHeight__sg']['max']].idxmax(),'date [UTC]']}, "
           f"max windSpeed max: {met.loc[met[pairs['windSpeed__sg']['max']].idxmax(),'date [UTC]']}, "
           f"max waterTemp max: {met.loc[met[pairs['waterTemperature__noaa']['max']].idxmax(),'date [UTC]']}, "
           f"max wavePeriod max: {met.loc[met[pairs['wavePeriod__sg']['max']].idxmax(),'date [UTC]']}")
    tick("met csv", t0)

    # ------------------------------------------------------------------------
    sec("3. y, datetimes, ship_info (paper Sec. 2.5/2.7/3)")
    t0 = time.time()
    y = cr.read_array(cr.h5_tag("y"))
    dt_raw = cr.read_array(cr.h5_tag("datetimes"))
    st_raw = cr.read_array(cr.h5_tag("ship_info/type"))
    sl = cr.read_array(cr.h5_tag("ship_info/length"))
    sb = cr.read_array(cr.h5_tag("ship_info/beam"))
    tick("read y/datetimes/ship_info", t0)
    report(f"y: dtype {y.dtype}, shape {y.shape}, NaNs {int(np.isnan(y).sum())}, "
           f"min {y.min():.3f} m, max {y.max():.3f} m")
    report(f"y percentiles [0,1,25,50,75,99,100]: {np.round(np.percentile(y,[0,1,25,50,75,99,100]),3)}")
    c_lt = int((y < 1000).sum()); c_ge = int((y >= 1000).sum())
    report(f"class balance at 1,000 m threshold: y<1000 -> {c_lt} ({100*c_lt/len(y):.2f}%), "
           f"y>=1000 -> {c_ge} ({100*c_ge/len(y):.2f}%)  (paper Sec. 2.5: 22,347 vs 52,424)")
    sy = np.sort(y)
    for target in (22347, 52424):
        hits = [th for th in range(500, 3001) if int(np.searchsorted(sy, th, side="left")) == target]
        report(f"  threshold scan: count(y < t) == {target} for t in {hits[:6]}"
               + ("  (no 500..3000 m threshold reproduces it)" if not hits else ""))
    report(f"  closest counts around 1,000 m: t=900: {int(np.searchsorted(sy,900,'left'))}, "
           f"t=1000: {c_lt}, t=1100: {int(np.searchsorted(sy,1100,'left'))}")

    s = np.array([v.decode() for v in dt_raw])
    report(f"datetimes: dtype {dt_raw.dtype}, shape {dt_raw.shape}, all len {set(len(x) for x in s)}, "
           f"example '{s[0]}' (paper format %Y-%m-%d %H:%M:%S%z)")
    d = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S%z", utc=True)
    ns = d.to_numpy(dtype="datetime64[ns]").astype("int64")
    diffs = np.diff(ns) // 10**9
    vals, counts = np.unique(diffs, return_counts=True)
    report(f"recording: first {d[0]}, last {d[-1]}, span {d[-1]-d[0]} = {(ns[-1]-ns[0])/86400e9:.4f} days")
    report(f"distinct UTC days: {d.normalize().nunique()} -> {sorted(str(x.date()) for x in d.normalize().unique())}")
    report(f"consecutive timestamp diffs (s:count): {dict(zip(vals.tolist(), counts.tolist()))}")
    report(f"  exactly 10 s: {int(counts[vals==10][0])} of {len(diffs)} pairs; non-monotonic: {bool((diffs<0).any())}")
    gi = int(np.argmax(diffs))
    report(f"  largest gap: {diffs[gi]} s ({diffs[gi]/3600:.2f} h) between {s[gi]} and {s[gi+1]}")
    span_slots = int((ns[-1]-ns[0])//10**9)//10 + 1
    report(f"  10-s slots spanned by first->last timestamp: {span_slots}; windows present: {len(y)}; "
           f"missing slots inside span: {span_slots - len(y)}; data seconds = {len(y)*10} = {len(y)*10/86400:.3f} days")
    per_day = pd.Series(d).dt.strftime("%Y-%m-%d").value_counts().sort_index()
    report("  windows per UTC day:\n" + per_day.to_string())

    sts = np.array([v.decode() for v in st_raw])
    report(f"ship_info/type: {len(pd.unique(sts))} unique strings; top: "
           + str(pd.Series(sts).value_counts().head(8).to_dict()))
    report(f"ship_info/length: dtype {sl.dtype}, NaNs {int(np.isnan(sl).sum())}, range [{np.nanmin(sl)}, {np.nanmax(sl)}] m; "
           f"beam: dtype {sb.dtype}, NaNs {int(np.isnan(sb).sum())}, range [{np.nanmin(sb)}, {np.nanmax(sb)}] m")
    report(f"  NaN length <=> type 'Unknown': {bool((np.isnan(sl) == (sts=='Unknown')).all())}")
    nan_by_type = pd.Series(sts[np.isnan(sl)]).value_counts().to_dict()
    unk_with_len = int((~np.isnan(sl) & (sts == 'Unknown')).sum())
    report(f"  NaN-length rows by type: {nan_by_type}; rows with type 'Unknown' but non-NaN length: {unk_with_len}")
    tick("y/datetimes/ship stats", t0)

    # ------------------------------------------------------------------------
    sec("4. X: full read (timed) + noisy channels 59-61 (paper Sec. 3 note)")
    t0 = time.time()
    X = cr.read_rows(cr.h5_tag("X"), 0, 74771, threads=32)
    t_read = time.time() - t0
    report(f"X read: {X.shape} {X.dtype} = {X.nbytes/1e9:.2f} GB in {t_read:.1f} s "
           f"({X.nbytes/1e6/t_read:.0f} MB/s)")
    TIMES["X full read"] = t_read
    t0 = time.time()
    report(f"X global: min {X.min():.6g}, max {X.max():.6g}, mean {X.mean():.6g}, "
           f"NaNs {int(np.isnan(X).sum())}, negatives {int((X<0).sum())}, exact zeros {int((X==0).sum())} "
           f"({100*(X==0).mean():.3f}%)")
    zf = (X == 0).mean(axis=(0, 2))
    zc = np.where(zf > 0)[0]
    report(f"channels containing exact zeros: {zc.tolist()}; zero fractions: {np.round(zf[zc],4).tolist()}")
    report(f"ch 59==60==61 elementwise everywhere: {bool(np.array_equal(X[:,59,:], X[:,60,:]) and np.array_equal(X[:,60,:], X[:,61,:]))}")
    nzw = ~((X[:, 59:62, :] == 0).all(axis=2)).all(axis=1)
    report(f"windows where any of ch 59-61 is nonzero: {int(nzw.sum())} of {X.shape[0]} "
           f"({100*nzw.mean():.3f}%); max value there {X[:,59:62,:][nzw].max():.6g}")
    report(f"paper says ch 59-61 'forced to zero in the raw data' -> zero in "
           f"{100*(1-nzw.mean()):.2f}% of windows, NOT in all")
    cm = X.mean(axis=(0, 2))
    report(f"mean energy per channel around 59-61 (ch 57..63): {np.round(cm[57:64],12).tolist()}")
    bm = X.mean(axis=(0, 1))
    report(f"per-band mean energy: argmax band {int(bm.argmax())} ({bm.max():.3e}), "
           f"argmin band {int(bm.argmin())} ({bm.min():.3e}); first 3: {np.round(bm[:3],10).tolist()}, last 3: {np.round(bm[-3:],12).tolist()}")
    tick("X stats", t0)

    # ------------------------------------------------------------------------
    sec("5. Segment geometry (paper Sec. 2.1/2.5; filename sensor_range_1440_1690_0)")
    g = 10.21
    report(f"gauge length/channel spacing 10.21 m: channel 1440 -> {1440*g:.1f} m (paper 14,702 m); "
           f"channel 1690 -> {1690*g:.1f} m (paper 17,255 m); 1690-1440 = {1690-1440} channels (paper 250)")
    report(f"segment length: 17,255-14,702 = {17255-14702} m (README/Sec.2.5: 2,553 m; abstract: '2,554 m'); "
           f"250*10.21 = {250*g:.1f} m; 2774 raw channels * 10.21 m = {2774*g:.0f} m (paper: 28 km cable)")
    report(f"alias/notch arithmetic: f_alias = 1750/(2*10.21) = {1750/(2*g):.1f} Hz (paper 85.7); "
           f"f_notch = 1750/10.21 = {1750/g:.1f} Hz (paper 171.4); NFFT = 3125*10 = {3125*10} (paper 31,250), df = 0.1 Hz")

# ----------------------------------------------------------------------------
if not ARGS.skip_ml:
    sec("6. XGBoost baseline, Table 3, day-wise 10-fold CV")
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score

    report(f"xgboost {xgb.__version__}")
    TABLE3 = {  # paper Table 3 (percent / m)
        10:  dict(acc=87.38, f1=87.01, f1_0=78.54, f1_1=91.06, mae=979.84, mae1k=196.89),
        50:  dict(acc=89.23, f1=88.99, f1_0=82.11, f1_1=92.29, mae=882.79, mae1k=191.33),
        250: dict(acc=89.58, f1=89.43, f1_0=83.10, f1_1=92.47, mae=829.90, mae1k=171.01),
    }
    report(f"paper Table 3: {TABLE3}")

    t0 = time.time()
    if ARGS.ml_only:
        X = cr.read_rows(cr.h5_tag("X"), 0, 74771, threads=32)
        y = cr.read_array(cr.h5_tag("y"))
        dt_raw = cr.read_array(cr.h5_tag("datetimes"))
        s = np.array([v.decode() for v in dt_raw])
        d = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S%z", utc=True)
        ns = d.to_numpy(dtype="datetime64[ns]").astype("int64")
        TIMES["X full read"] = time.time() - t0
        report(f"(ml-only) X re-read in {TIMES['X full read']:.1f} s")

    # windows are already chronologically sorted (checked in section 3); no permutation copy
    assert (np.diff(ns) > 0).all(), "datetimes not sorted"
    Xs = X
    ys = y
    day_num = ns // (86400 * 10**9)            # UTC day index (epoch aligned)
    ycls = (ys > 1000).astype(int)             # class 1 = further than 1000 m, class 0 = closer (paper Sec. 4.4)
    DAYS = sorted(set(day_num.tolist()))
    report(f"folds (UTC days): {[day_str(dd) for dd in DAYS]}")

    N = Xs.shape[0]
    G = 5                                       # repo: n_seconds=50 / sample_seconds=10 -> groups of 5, step 1
    blk = {250: slice(None), 50: slice(100, 150), 10: slice(120, 130)}  # repo reduce_to_size keeps CENTRAL channels
    protos = ["P", "R"] if ARGS.proto == "both" else [ARGS.proto]
    ncs = [10, 50, 250] if ARGS.nc == "all" else [int(ARGS.nc)]

    def log_mean_channels(X, sl_):
        """mean over channels of log(max(X,1e-23)), chunked to avoid huge temporaries."""
        nch = X[:, sl_, :].shape[1]
        nb = X.shape[2]
        A = np.empty((X.shape[0], nb), dtype=np.float64)
        CH = 4096
        buf = np.empty((CH, nch, nb), dtype=np.float64)
        for i in range(0, X.shape[0], CH):
            j = min(i + CH, X.shape[0])
            b = buf[: j - i]
            np.maximum(X[i:j, sl_, :], 1e-23, out=b)
            np.log(b, out=b)
            A[i:j] = b.mean(axis=1)
        return A

    t0 = time.time()
    _DATA = {}
    for nc in ncs:
        sl_ = blk[nc]
        _DATA[("P", nc)] = (Xs[:, sl_, :].mean(axis=1).astype(np.float32), ycls, ys, day_num)
        A = log_mean_channels(Xs, sl_).astype(np.float32)                 # (N,100) per-window channel-averaged log-energy
        F = np.concatenate([A[i: i + N - G + 1] for i in range(G)], axis=1)  # (N-4, 500)
        w = np.lib.stride_tricks.sliding_window_view(ycls, G, axis=0)      # (N-4, 5)
        c1 = w.sum(axis=1)
        lab = (c1 > (G - c1)).astype(int)                                 # majority (bincount argmax, ties -> 0)
        _DATA[("R", nc)] = (F, lab, ys[G // 2: G // 2 + N - G + 1], day_num[: N - G + 1])
        report(f"NC={nc}: P features {_DATA[('P',nc)][0].shape}, R features {F.shape}")
    del X
    tick("feature building", t0)

    def _worker(job):
        proto, nc, task, day = job
        F, yclf, yreg, days = _DATA[(proto, nc)]
        te = days == day
        tr = ~te
        if task == "clf":
            m = xgb.XGBClassifier(objective="binary:logistic", booster="gbtree", learning_rate=0.05,
                                  max_depth=10, n_estimators=500, random_state=42, n_jobs=8)
            m.fit(F[tr], yclf[tr])
            pr = m.predict(F[te])
            return ("clf", proto, nc, day, accuracy_score(yclf[te], pr),
                    f1_score(yclf[te], pr, average=None), f1_score(yclf[te], pr, average="weighted"),
                    int(te.sum()))
        m = xgb.XGBRegressor(objective="reg:squarederror", booster="gbtree", learning_rate=0.05,
                             max_depth=10, n_estimators=500, random_state=42, n_jobs=8)
        m.fit(F[tr], yreg[tr])
        pr = m.predict(F[te])
        mae = float(np.abs(pr - yreg[te]).mean())
        msk = yreg[te] < 1000
        mae1k = float(np.abs(pr[msk] - yreg[te][msk]).mean()) if msk.sum() else float("nan")
        return ("reg", proto, nc, day, mae, mae1k, int(te.sum()))

    t0 = time.time()
    tasks = ["clf", "reg"] if ARGS.task == "both" else [ARGS.task]
    jobs = [(proto, nc, task, day) for proto in protos for nc in ncs
            for task in tasks for day in DAYS]
    results = []
    import json
    res_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_results.jsonl")
    with ProcessPoolExecutor(max_workers=10) as ex:
        for r in ex.map(_worker, jobs, chunksize=1):
            results.append(r)
            with open(res_path, "a") as fh:
                fh.write(json.dumps(list(r)) + "\n")
            dstr = day_str(r[3])
            if r[0] == "clf":
                report(f"  fold {dstr} {r[1]}/NC={r[2]}/clf: acc={100*r[4]:.2f}% F1w={100*r[6]:.2f}% "
                       f"F1_0={100*r[5][0]:.2f}% F1_1={100*r[5][1]:.2f}% (n={r[7]})")
            else:
                report(f"  fold {dstr} {r[1]}/NC={r[2]}/reg: MAE={r[4]:.2f} m, MAE<1000m={r[5]:.2f} m (n={r[6]})")
    tick(f"XGBoost day-wise 10-fold CV ({len(jobs)} fits)", t0)

    report("\nAggregated metrics (mean over the 10 day-folds, as the paper states) vs Table 3:")
    for proto in protos:
        for nc in ncs:
            cl = [r for r in results if r[0] == "clf" and r[1] == proto and r[2] == nc]
            rg = [r for r in results if r[0] == "reg" and r[1] == proto and r[2] == nc]
            acc = 100 * np.mean([r[4] for r in cl])
            f1w = 100 * np.mean([r[6] for r in cl])
            f10 = 100 * np.mean([r[5][0] for r in cl])
            f11 = 100 * np.mean([r[5][1] for r in cl])
            mae = np.mean([r[4] for r in rg])
            mae1k = np.mean([r[5] for r in rg])
            t = TABLE3[nc]
            report(f"  [{proto} NC={nc:3d}] acc {acc:6.2f}% (paper {t['acc']}), F1w {f1w:6.2f}% ({t['f1']}), "
                   f"F1_0 {f10:6.2f}% ({t['f1_0']}), F1_1 {f11:6.2f}% ({t['f1_1']}), "
                   f"MAE {mae:7.2f} m ({t['mae']}), MAE<1k {mae1k:6.2f} m ({t['mae1k']})")

# ----------------------------------------------------------------------------
sec("7. Timing summary")
for k, v in TIMES.items():
    report(f"  {k}: {v:.2f} s")
report(f"  total verify.py wall time (this invocation): {time.time()-T_START:.1f} s")
if "X full read" in TIMES:
    report(f"  X read throughput: see section 4 (full X = 14.95 GB float64)")
