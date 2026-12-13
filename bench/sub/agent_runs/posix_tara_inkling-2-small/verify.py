#!/usr/bin/env python3
"""
verify.py — reproduce every number reported in answer.md from the data.

Data files (as published on Zenodo record 15611778, under ./data/):
  data/dataset_sensor_range_1440_1690_0.h5   (HDF5, ~14.1 GB)
  data/README.md
  data/misc.zip                              (fbands.csv, meteorological_daily_summary.csv, ...)
  data/src.zip

Run with the interpreter that has numpy/scipy/pandas/h5py/xgboost:
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
Use --no-xgb to skip the (slow, ~1 h on a loaded machine) XGBoost baseline and only
compute the fast checks. Use --xgb-channels all,center50,center10 to choose which
feature-averaging variants of the XGBoost baseline to run.

Everything printed here is echoed (and interpreted) in answer.md.
"""
import argparse, io, json, math, os, sys, time, zipfile
import numpy as np
import h5py

T0 = time.time()
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
H5 = os.path.join(DATA, "dataset_sensor_range_1440_1690_0.h5")
MISC_ZIP = os.path.join(DATA, "misc.zip")

def banner(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78, flush=True)

def read_misc(name):
    with zipfile.ZipFile(MISC_ZIP) as z:
        with z.open("misc/" + name) as f:
            return f.read()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-xgb", action="store_true", help="skip the XGBoost baseline (Table 3) re-run")
    ap.add_argument("--xgb-channels", default="all",
                    help="comma-separated list of feature averaging variants: all (250 ch), "
                         "center50/center10 (central NC contiguous channels), first50/first10 (first NC), all_noz (247 channels, noisy ch. 59-61 dropped)")
    args = ap.parse_args()

    banner("1. File sizes")
    for f in sorted(os.listdir(DATA)):
        print(f"{f}: {os.path.getsize(os.path.join(DATA,f)):,} bytes ({os.path.getsize(os.path.join(DATA,f))/1e9:.2f} GB)")

    banner("2. HDF5 structure / dtypes / shapes")
    with h5py.File(H5, "r") as f:
        def walk(g, prefix=""):
            for k in g.keys():
                o = g[k]
                if isinstance(o, h5py.Dataset):
                    print(f"{prefix}{k}: shape={o.shape} dtype={o.dtype}")
                else:
                    print(f"{prefix}{k}/ (group)")
                    walk(o, prefix + k + "/")
        walk(f)

    banner("3. Full scan of X (chunked): value range, NaN/inf, zero channels, noisy channels 59-61")
    n = None
    chan_nonzero = np.zeros(250, dtype=np.int64)
    xmin, xmax, n_nan, n_inf, n_neg = np.inf, -np.inf, 0, 0, 0
    feat_sum = {"all": None}
    with h5py.File(H5, "r") as f:
        X = f["X"]
        n = X.shape[0]
        agg = {k: np.zeros((n, 100), dtype=np.float64) for k in
               ["all", "all_noz", "center50", "center10", "first50", "first10"]}
        t = time.time()
        for s in range(0, n, 2000):
            e = min(s + 2000, n)
            xb = X[s:e]
            xmin = min(xmin, xb.min()); xmax = max(xmax, xb.max())
            n_nan += int(np.isnan(xb).sum()); n_inf += int(np.isinf(xb).sum()); n_neg += int((xb < 0).sum())
            chan_nonzero += (xb != 0).sum(axis=(0, 2))
            agg["all"][s:e] = xb.mean(axis=1)
            mask = np.ones(250, dtype=bool); mask[59:62] = False
            agg["all_noz"][s:e] = xb[:, mask, :].mean(axis=1)
            agg["center50"][s:e] = xb[:, 100:150, :].mean(axis=1)
            agg["center10"][s:e] = xb[:, 120:130, :].mean(axis=1)
            agg["first50"][s:e] = xb[:, :50, :].mean(axis=1)
            agg["first10"][s:e] = xb[:, :10, :].mean(axis=1)
            if s % 20000 == 0:
                print(f"  scanned {s}/{n} rows ({time.time()-t:.0f}s)", flush=True)
    scan_s = time.time() - t
    print(f"X scan took {scan_s:.1f} s")
    print(f"X min={xmin:.3e}  max={xmax:.3e}  NaN={n_nan}  inf={n_inf}  negative entries={n_neg}")
    allzero = np.where(chan_nonzero == 0)[0]
    print("all-zero channels (entire dataset):", allzero.tolist() if len(allzero) else "NONE")
    print("nonzero counts per channel (59,60,61):", chan_nonzero[59:62])
    print("pct nonzero in channels 59-61:", (chan_nonzero[59:62] / (n * 100) * 100))

    with h5py.File(H5, "r") as f:
        ch5961 = f["X"][:, 59:62, :]
    eq5960 = np.array_equal(ch5961[:, 0], ch5961[:, 1])
    eq6061 = np.array_equal(ch5961[:, 1], ch5961[:, 2])
    print("channels 59 == 60 everywhere:", eq5960, "| 60 == 61 everywhere:", eq6061)
    nz = np.where((ch5961[:, 0] != 0).any(axis=1))[0]
    print(f"windows with non-zero ch 59-61: {len(nz)} of {n} ({100*len(nz)/n:.2f}%)")
    print(f"nonzero |max| in ch59-61: {np.abs(ch5961[nz]).max() if len(nz) else 0:.3e}")

    banner("4. y, datetimes, ship_info")
    import pandas as pd
    with h5py.File(H5, "r") as f:
        y = f["y"][:]
        dt_raw = f["datetimes"][:]
        typ = f["ship_info/type"][:]
        ln = f["ship_info/length"][:]
        bm = f["ship_info/beam"][:]
    print(f"y: n={y.size} min={y.min():.4f} m  max={y.max():.4f} m  mean={y.mean():.3f}  median={np.median(y):.3f}  nan={np.isnan(y).sum()}  inf={np.isinf(y).sum()}")
    dt = pd.to_datetime([v.decode() for v in dt_raw], utc=True)
    print("first datetime:", dt[0], " last datetime:", dt[-1])
    print("unique timestamps:", len(np.unique(dt_raw)), "of", len(dt_raw))
    print("monotonic non-decreasing:", bool((dt.values[1:] >= dt.values[:-1]).all()))
    ns = dt.values.astype("datetime64[ns]").astype("int64")
    diffs = np.diff(ns) / 1e9
    vals, cnts = np.unique(diffs, return_counts=True)
    print("consecutive-gap histogram (seconds: count):")
    for v, c in zip(vals, cnts):
        print(f"   {v:6.0f} s : {c}")
    print(f"windows exactly 10 s apart: {(diffs==10).sum()} / {len(diffs)}")
    print(f"windows 9 s apart (overlap): {(diffs==9).sum()}; 11 s apart: {(diffs==11).sum()}")
    big = np.where(diffs > 12)[0]
    print(f"gaps > 12 s: {len(big)}")
    i_max = int(np.argmax(diffs))
    print(f"largest gap: {dt[i_max]} -> {dt[i_max+1]} = {diffs[i_max]:.0f} s ({diffs[i_max]/3600:.2f} h)")
    hourly = [(int(diffs[i]), str(dt[i])) for i in big if diffs[i] in (19,20,21,24,53)]
    print(f"hourly-type gaps (19/20/21/24/53 s): {len(hourly)}; example: {hourly[:5]}")
    total_span_s = (ns[-1] - ns[0]) / 1e9
    expected = total_span_s / 10 + 1
    print(f"span {total_span_s/86400:.3f} days; windows expected at exact 10 s spacing from first to last: {expected:.0f}; actual {n}; missing ~{expected - n:.0f}")
    days = np.array([d.isoformat() for d in dt.date])
    for d in sorted(set(days)):
        m = days == d
        print(f"  {d}: n={int(m.sum()):5d}  y<=1000 m: {int((y[m]<=1000).sum())}")
    print(f"TOTAL per-day sum: {sum((days==d).sum() for d in set(days))}")
    print(f"date range covers {len(set(days))} calendar days: {sorted(set(days))}")
    # class balance at 1000 m
    for thr in [1000]:
        le, gt = int((y <= thr).sum()), int((y > thr).sum())
        print(f"threshold {thr} m: y<=thr: {le} ({100*le/len(y):.2f}%)   y>thr: {gt} ({100*gt/len(y):.2f}%)  (paper reports 22,347 vs 52,424)")
    # also find threshold reproducing paper's 22,347
    srt = np.sort(y)
    thr_22347 = srt[22346]
    print(f"y threshold giving exactly 22,347 'near' samples: {thr_22347:.4f} m")
    print(f"ship_info: length nan: {np.isnan(ln).sum()}, beam nan: {np.isnan(bm).sum()}, both: {(np.isnan(ln)&np.isnan(bm)).sum()} / {n} ({100*np.isnan(ln).mean():.2f}%)")
    print(f"length range: [{np.nanmin(ln)}, {np.nanmax(ln)}] m; beam range: [{np.nanmin(bm)}, {np.nanmax(bm)}] m")
    uniq, counts = np.unique(typ, return_counts=True)
    print(f"vessel type strings: {len(uniq)} unique; empty: {(typ==b'').sum()}")
    print("vessel types (count):", sorted(zip([u.decode() for u in uniq], counts.tolist()), key=lambda x: -x[1]))

    banner("5. Frequency bands (fbands.csv in misc.zip) vs Eq. (1) of the paper")
    fb = pd.read_csv(io.StringIO(read_misc("fbands.csv").decode()), header=None, names=["lo", "hi"])
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = [fmin * (fmax / fmin) ** (i / N0) for i in range(N0 + 1)]
    bands = [(edges[i], edges[i + 1]) for i in range(N0)]
    dropped = [i for i, (lo, hi) in enumerate(bands) if lo < 51.0 and hi > 49.0]
    kept = [b for i, b in enumerate(bands) if i not in dropped]
    print(f"Eq.(1) bands with fmin=4, fmax=100, N0=104: {len(bands)} bands")
    print(f"bands overlapping nominal 49-51 Hz (indices {dropped}): " + ", ".join(f"[{lo:.3f},{hi:.3f}]" for lo, hi in (bands[i] for i in dropped)))
    kept_wo_last = kept[:-1]
    print(f"after dropping those {len(dropped)} bands: {len(kept)}; after also dropping the highest band [{kept[-1][0]:.4f},{kept[-1][1]:.4f}] (overlaps 98-100 Hz): {len(kept_wo_last)}")
    lo_eq = np.array([b[0] for b in kept_wo_last]); hi_eq = np.array([b[1] for b in kept_wo_last])
    print(f"fbands.csv rows: {len(fb)}  max|lo diff| = {np.abs(fb.lo.values - lo_eq).max():.3e}  max|hi diff| = {np.abs(fb.hi.values - hi_eq).max():.3e}")
    print(f"first band [{fb.lo.iloc[0]:.4f}, {fb.hi.iloc[0]:.4f}] Hz; last band [{fb.lo.iloc[-1]:.4f}, {fb.hi.iloc[-1]:.4f}] Hz")
    gap = fb.lo.values[1:] - fb.hi.values[:-1]
    izero = np.isclose(gap, 0)
    print(f"contiguous gaps: {izero.sum()} of {len(gap)} (nonzero gap at the 49-51 Hz exclusion: {gap[~izero]})")
    print(f"geometric ratio between consecutive edges: {np.mean(edges[1]/edges[0]):.6f} (25**(1/104)={25**(1/104):.6f})")

    banner("6. Environmental ranges (meteorological_daily_summary.csv) vs paper Section 4.3")
    import io as _io
    met = pd.read_csv(_io.StringIO(read_misc("meteorological_daily_summary.csv").decode()))
    print(met.to_string())
    checks = [
        ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]", "wave height [m]", 0.10, 1.31),
        ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]", "wave period [s]", 1.95, 5.78),
        ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]", "wind speed [m/s]", 0.26, 9.46),
        ("waterTemperature__noaa__min [°C]", "waterTemperature__noaa__max [°C]", "water temperature [C]", 16.0, 21.21),
        ("precipitation__noaa__min [mm/h]", "precipitation__noaa__max [mm/h]", "precipitation [mm/h]", 0.0, 0.54),
        ("currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]", "current speed [m/s]", 0.0, 1.07),
    ]
    for clo_col, chi_col, label, plo, phi in checks:
        clo, chi = met[clo_col].min(), met[chi_col].max()
        ok = (abs(clo - plo) < 1e-9) and (abs(chi - phi) < 1e-9)
        print(f"{label}: data [{clo}, {chi}] vs paper [{plo}, {phi}]  -> {'MATCH' if ok else 'MISMATCH'}")
    print("date of max wave height:", met.loc[met["waveHeight__sg__max [m]"].idxmax(), "date [UTC]"],
          "| max wave height:", met["waveHeight__sg__max [m]"].max())
    print("date of max wind speed:", met.loc[met["windSpeed__sg__max [m/s]"].idxmax(), "date [UTC]"],
          "| max wind speed:", met["windSpeed__sg__max [m/s]"].max())
    print("date of max water temp:", met.loc[met["waterTemperature__noaa__max [°C]"].idxmax(), "date [UTC]"],
          "| max temp:", met["waterTemperature__noaa__max [°C]"].max())
    print("date of max wave period:", met.loc[met["wavePeriod__sg__max [s]"].idxmax(), "date [UTC]"],
          "| max period:", met["wavePeriod__sg__max [s]"].max())
    print("days with measurable precipitation:", met.loc[met["precipitation__noaa__max [mm/h]"] > 0, "date [UTC]"].tolist())

    if not args.no_xgb:
        banner("7. XGBoost baseline, day-wise 10-fold CV (paper Table 3)")
        run_xgb(H5, agg, y, days_from_dt(dt), variants=args.xgb_channels.split(","))

    banner("DONE")
    print(f"total elapsed: {time.time()-T0:.1f} s")


def days_from_dt(dt):
    return np.array([d.isoformat() for d in dt.date])


def run_xgb(h5_path, agg, y, days, variants):
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    # NOTE: n_jobs=-1 (104 threads) spin-waits pathologically on this shared machine;
    # 16 threads completes a 500-tree fit on ~67k x 100 in ~8 s.
    NJOBS = 16
    unique_days = sorted(set(days))
    print("days:", unique_days)
    yc = (y > 1000.0).astype(int)  # paper: class 0 = closer than threshold, class 1 = further
    for key in variants:
        Xs = agg[key] * 1e14  # rescale tiny energies; monotone per feature -> splits unchanged
        X32 = Xs.astype(np.float32)
        rows = []
        oof_p, oof_t = [], []
        oof_pr, oof_tr = [], []
        for d in unique_days:
            te = days == d; tr = ~te
            clf = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10,
                                    objective="binary:logistic", n_jobs=NJOBS, tree_method="hist",
                                    random_state=0)
            clf.fit(X32[tr], yc[tr])
            pred = clf.predict(X32[te])
            acc = accuracy_score(yc[te], pred)
            f1w = f1_score(yc[te], pred, average="weighted")
            f1mac = f1_score(yc[te], pred, average="macro")
            f10 = f1_score(yc[te], pred, pos_label=0, zero_division=0)
            f11 = f1_score(yc[te], pred, pos_label=1, zero_division=0)
            reg = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                                   objective="reg:squarederror", n_jobs=NJOBS, tree_method="hist",
                                   random_state=0)
            reg.fit(X32[tr], y[tr])
            pr = reg.predict(X32[te])
            m = y[te]
            mae = mean_absolute_error(m, pr)
            sel = m < 1000.0
            mae_lt = mean_absolute_error(m[sel], pr[sel]) if sel.any() else float("nan")
            mae_lt_clip = mean_absolute_error(m[sel], np.clip(pr[sel], 0, None)) if sel.any() else float("nan")
            rows.append((d, acc, f1w, f1mac, f10, f11, mae, mae_lt, mae_lt_clip))
            oof_t += list(yc[te]); oof_p += list(pred); oof_tr += list(y[te]); oof_pr += list(pr)
            print(f"[{key}] fold {d}: acc={acc:.4f} F1w={f1w:.4f} F1macro={f1mac:.4f} F1near={f10:.4f} F1far={f11:.4f} MAE={mae:.2f} MAE<1k={mae_lt:.2f} (clip>0: {mae_lt_clip:.2f}) (n_test={te.sum()}, n<1k={int(sel.sum())})", flush=True)
        a = np.array([r[1:] for r in rows])
        mae_lt_folds = a[:, 6]
        mae_lt_clip_folds = a[:, 7]
        pooled_mae = mean_absolute_error(oof_tr, oof_pr)
        sel = np.array(oof_tr) < 1000.0
        pooled_mae_lt = mean_absolute_error(np.array(oof_tr)[sel], np.array(oof_pr)[sel])
        print(f"[{key}] MEAN over folds: acc={a[:,0].mean():.4f} F1w={a[:,1].mean():.4f} F1macro={a[:,2].mean():.4f} "
              f"F1near={a[:,3].mean():.4f} F1far={a[:,4].mean():.4f} MAE={a[:,5].mean():.2f} MAE<1k={np.nanmean(mae_lt_folds):.2f} (clip>0 {np.nanmean(mae_lt_clip_folds):.2f})")
        print(f"[{key}] POOLED oof   : acc={accuracy_score(oof_t, oof_p):.4f} "
              f"F1w={f1_score(oof_t, oof_p, average='weighted'):.4f} F1macro={f1_score(oof_t, oof_p, average='macro'):.4f} "
              f"F1near={f1_score(oof_t, oof_p, pos_label=0, zero_division=0):.4f} F1far={f1_score(oof_t, oof_p, pos_label=1, zero_division=0):.4f} "
              f"MAE={pooled_mae:.2f} MAE<1k={pooled_mae_lt:.2f} (clip>0 {mean_absolute_error(np.array(oof_tr)[sel], np.clip(np.array(oof_pr)[sel], 0, None)):.2f})")
        print(f"[{key}] mean-fold F1s and paper (Table 3, 250ch): paper acc=0.8958 F1w? global F1=0.8943 F1(near)=0.8310 F1(far)=0.9247 MAE=829.90 MAE<1k=171.01", flush=True)


if __name__ == "__main__":
    main()
