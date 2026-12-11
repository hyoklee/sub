#!/usr/bin/env python3
"""Check the Marlinks-NS DAS paper (doc/sub.pdf, arXiv:2607.28306) against its data.

usage: sub_verify.py <dir>          read <dir>/dataset_sensor_range_1440_1690_0.h5
                                    (h5py) and <dir>/misc.zip
       sub_verify.py --cte          read the same objects from clio-core
                                    (bench/sub/cte_read.py; source clio_env.sh)
       options: --quick             skip the XGBoost baseline (Table 3)
                --nthread N         XGBoost threads (default 64)

Prints one JSON document: every number in doc/sub_key_findings.md, plus
"timings" (read_s, checks_s, xgb_s). The checks are the same for both
sources, so the JSON (without timings) must be identical.
"""
import io
import json
import sys
import time
import zipfile
from collections import Counter

import numpy as np
import pandas as pd

H5 = "dataset_sensor_range_1440_1690_0.h5"
NOISY = [59, 60, 61]
THRESH = 1000.0
DX = 10.21                      # gauge length = channel spacing [m]
FIRST_CH, NCH = 1440, 250       # file name: sensor range 1440..1690
DAYS = [f"2023-06-{d}" for d in range(16, 26)]

# What the paper states (section numbers of arXiv:2607.28306v2).
PAPER = {
    "n_windows": 74771, "n_channels": 250, "n_bands": 100,
    "segment_m_abstract": 2554, "segment_m_text": 2553,
    "segment_from_m": 14702, "segment_to_m": 17255,
    "band_lo_hz": 4.0, "band_hi_hz": 100.0, "readme_band_hi_hz": 98.0,
    "notch_hz": [49.0, 51.0], "n0": 104,
    "nearby_1000": 22347, "far_1000": 52424,
    "windows_per_day_readme": 8640,
    "meteo": {"waveHeight": [0.10, 1.31], "wavePeriod": [1.95, 5.78],
              "windSpeed": [0.26, 9.46], "waterTemperature": [16.0, 21.21],
              "precipitation": [0.0, 0.54], "currentSpeed": [0.0, 1.07]},
    "table3": {10: dict(acc=87.38, f1=87.01, f1_0=78.54, f1_1=91.06, mae=979.84, mae1k=196.89),
               50: dict(acc=89.23, f1=88.99, f1_0=82.11, f1_1=92.29, mae=882.79, mae1k=191.33),
               250: dict(acc=89.58, f1=89.43, f1_0=83.10, f1_1=92.47, mae=829.90, mae1k=171.01)},
}


def r(x, n=4):
    return float(round(float(x), n))


# ---------------------------------------------------------------- reading
def load_posix(d):
    import h5py
    with h5py.File(f"{d}/{H5}", "r") as f:
        arrs = {k: f[k][:] for k in ("X", "y", "datetimes", "ship_info/type",
                                     "ship_info/length", "ship_info/beam")}
        storage = {k: dict(dtype=str(f[k].dtype), shape=list(f[k].shape))
                   for k in arrs}
    z = zipfile.ZipFile(f"{d}/misc.zip")
    misc = {n.rsplit("/", 1)[-1]: z.read(n) for n in z.namelist() if not n.endswith("/")}
    return arrs, storage, misc


def load_cte():
    import cte_read as cr
    arrs, storage = {}, {}
    for k in ("X", "y", "datetimes", "ship_info/type", "ship_info/length", "ship_info/beam"):
        t = cr.h5_tag(k)
        kind, shp = cr.shape(t)
        arrs[k] = cr.read_array(t)
        storage[k] = dict(dtype=str(arrs[k].dtype), shape=list(shp))
    misc = {n: cr.read_file(n) for n in ("fbands.csv", "meteorological_daily_summary.csv")}
    return arrs, storage, misc


# ---------------------------------------------------------------- checks
def checks(a, storage, misc):
    X, y = a["X"], a["y"]
    out = {"storage": storage}
    n, nch, nb = X.shape
    out["shape"] = dict(n_windows=n, n_channels=nch, n_bands=nb,
                        aligned=all(len(a[k]) == n for k in a))

    # values
    zero_frac = (X == 0).all(2).mean(0)          # per channel: share of all-zero windows
    keep = np.setdiff1d(np.arange(nch), NOISY)
    live = np.where(X[:, NOISY, :].any((1, 2)))[0]  # windows where 59-61 are NOT zero
    out["values"] = dict(
        nan=int(np.isnan(X).sum()), inf=int(np.isinf(X).sum()), negative=int((X < 0).sum()),
        min_positive=float(X[X > 0].min()), max=float(X.max()),
        zeros=int((X == 0).sum()),
        channels_always_zero=[int(c) for c in np.where(zero_frac == 1)[0]],
        channels_mostly_zero={int(c): r(zero_frac[c], 5) for c in np.where(zero_frac > 0.5)[0]},
        zeros_outside_noisy=int((X[:, keep, :] == 0).sum()),
        noisy_nonzero_windows=len(live),
        noisy_nonzero_median_spacing=int(np.median(np.diff(live))) if len(live) > 1 else None,
        noisy_to_neighbour_energy=r(X[live][:, NOISY, :].mean() / X[live][:, [56, 57, 58, 62, 63, 64], :].mean(), 4)
        if len(live) else None,
        all_zero_windows=int((~X.reshape(n, -1).any(1)).sum()))

    # geometry
    out["geometry"] = dict(
        from_m=r(FIRST_CH * DX, 1), to_m_exclusive=r((FIRST_CH + NCH) * DX, 1),
        last_channel_m=r((FIRST_CH + NCH - 1) * DX, 1), length_m=r(NCH * DX, 1),
        fairway_channel_1565_index=1565 - FIRST_CH)

    # time
    dt = pd.to_datetime([s.decode() if isinstance(s, bytes) else s for s in a["datetimes"]], utc=True)
    step = np.diff(dt.values).astype("timedelta64[s]").astype(int)
    per_day = pd.Series(dt.date.astype(str)).value_counts().sort_index()
    gi = int(step.argmax())
    out["time"] = dict(
        first=str(dt[0]), last=str(dt[-1]),
        span_h=r((dt[-1] - dt[0]).total_seconds() / 3600, 2),
        monotonic=bool((step > 0).all()), duplicates=int(dt.duplicated().sum()),
        steps=dict(sorted((str(k), int(v)) for k, v in Counter(step).items())),
        steps_not_10s=int((step != 10).sum()),
        missing_windows=int(sum(round(s / 10) - 1 for s in step if s >= 15)),
        one_window_drops_minute=dict(sorted(((str(k), int(v)) for k, v in Counter(
            dt[:-1][(step >= 19) & (step <= 21)].minute).items()), key=lambda kv: -kv[1])),
        one_window_drops_cross_hour=int(sum(dt[i].hour != dt[i + 1].hour
                                            for i in np.where((step >= 19) & (step <= 21))[0])),
        longest_gap=dict(after=str(dt[gi]), seconds=int(step[gi]), hours=r(step[gi] / 3600, 2)),
        per_day={k: int(v) for k, v in per_day.items()},
        days=len(per_day), max_per_day=int(per_day.max()),
        full_day_10s=8640, smallest_day=per_day.idxmin(),
        second_phase=dict(sorted((str(k), int(v)) for k, v in Counter(dt.second % 10).items())),
        windows_per_hour=dict(sorted(((str(k), int(v)) for k, v in Counter(
            pd.Series(1, index=dt).groupby([dt.date, dt.hour]).size().values).items()),
            key=lambda kv: -kv[1])))
    # where channels 59-61 escaped the zeroing: isolated windows or runs
    live = np.where(X[:, NOISY, :].any((1, 2)))[0]
    runs = np.split(live, np.where(np.diff(live) != 1)[0] + 1) if len(live) else []
    out["values"]["noisy_nonzero_runs"] = dict(
        isolated=sum(len(x) == 1 for x in runs),
        long_runs=[dict(start=str(dt[x[0]]), windows=len(x)) for x in runs if len(x) > 5])

    # labels
    near_le, near_lt = int((y <= THRESH).sum()), int((y < THRESH).sum())
    ys = np.sort(y)
    out["labels"] = dict(
        y_min=r(y.min(), 2), y_max=r(y.max(), 2), y_median=r(np.median(y), 2), y_nan=int(np.isnan(y).sum()),
        nearby_le_1000=near_le, nearby_lt_1000=near_lt, far_gt_1000=int((y > THRESH).sum()),
        paper_nearby=PAPER["nearby_1000"], paper_far=PAPER["far_1000"],
        threshold_for_paper_count=r((ys[PAPER["nearby_1000"] - 1] + ys[PAPER["nearby_1000"]]) / 2, 1),
        majority_accuracy=r(100 * (y > THRESH).mean(), 2))
    typ = np.array([s.decode() if isinstance(s, bytes) else s for s in a["ship_info/type"]])
    cnt = Counter(typ)
    low = Counter(t.lower() for t in typ)
    L, B = a["ship_info/length"], a["ship_info/beam"]
    out["ship_info"] = dict(
        n_types=len(cnt), types=dict(cnt.most_common()),
        case_duplicates=sorted(t for t in cnt if low[t.lower()] != cnt[t]),
        unknown=int(cnt.get("Unknown", 0)),
        length_nan=int(np.isnan(L).sum()), beam_nan=int(np.isnan(B).sum()),
        length_range=[r(np.nanmin(L), 1), r(np.nanmax(L), 1)],
        beam_range=[r(np.nanmin(B), 1), r(np.nanmax(B), 1)])

    # frequency bands: fbands.csv against Eq. (1)
    fb = np.loadtxt(io.BytesIO(misc["fbands.csv"]), delimiter=",")
    e = PAPER["band_lo_hz"] * (PAPER["band_hi_hz"] / PAPER["band_lo_hz"]) ** (np.arange(PAPER["n0"] + 1) / PAPER["n0"])
    eq = np.c_[e[:-1], e[1:]]
    drop_notch = [i for i, (lo, hi) in enumerate(eq) if lo < 51 and hi > 49]
    drop_top = [i for i, (lo, hi) in enumerate(eq) if hi > 98]
    kept = eq[[i for i in range(PAPER["n0"]) if i not in drop_notch + drop_top]]
    k = np.arange(15626) * 0.1
    nbins = [int(((k >= lo) & (k < hi)).sum()) for lo, hi in fb]
    gap = [i for i in range(len(fb) - 1) if not np.isclose(fb[i, 1], fb[i + 1, 0])]
    out["bands"] = dict(
        n=len(fb), lowest_hz=r(fb[0, 0]), highest_hz=r(fb[-1, 1]),
        matches_eq1=bool(kept.shape == fb.shape and np.allclose(kept, fb)),
        eq1_dropped_notch=drop_notch, eq1_dropped_top=drop_top,
        notch_hz=[r(fb[gap[0], 1]), r(fb[gap[0] + 1, 0])] if gap else None,
        notch_width_hz=r(fb[gap[0] + 1, 0] - fb[gap[0], 1]) if gap else None,
        fft_bins_min=min(nbins), fft_bins_max=max(nbins),
        bands_with_one_bin=int(sum(b == 1 for b in nbins)))

    # meteorology: misc/meteorological_daily_summary.csv against Section 4.3
    m = pd.read_csv(io.BytesIO(misc["meteorological_daily_summary.csv"]))
    met = {}
    for var, (plo, phi) in PAPER["meteo"].items():
        lo = [c for c in m.columns if c.startswith(var) and "__min" in c][0]
        hi = [c for c in m.columns if c.startswith(var) and "__max" in c][0]
        met[var] = dict(data=[r(m[lo].min(), 2), r(m[hi].max(), 2)], paper=[plo, phi],
                        match=bool(np.isclose(m[lo].min(), plo) and np.isclose(m[hi].max(), phi)),
                        day_of_max=str(m.iloc[m[hi].idxmax(), 0]))
    out["meteo"] = met
    return out, dt


# ---------------------------------------------------------------- Table 3
def table3(X, y, dt, nthread):
    """XGBoost baseline of Section 4.1: day-wise 10-fold CV, features = the
    mean of NC contiguous channels (centred on the fairway, index 125)."""
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    day = np.asarray(dt.date.astype(str))
    res = {}
    for nc in (10, 50, 250):
        lo = 125 - nc // 2 if nc < 250 else 0
        F = X[:, lo:lo + nc, :].mean(1)
        rows = []
        for d in DAYS:
            te = day == d
            tr = ~te
            p = dict(learning_rate=0.05, max_depth=10, n_estimators=500,
                     tree_method="hist", n_jobs=nthread, random_state=0)
            cls_tr = (y[tr] > THRESH).astype(int)   # class 0 = vessel nearby
            clf = xgb.XGBClassifier(objective="binary:logistic", **p).fit(F[tr], cls_tr)
            pc = clf.predict(F[te]); tc = (y[te] > THRESH).astype(int)
            reg = xgb.XGBRegressor(objective="reg:squarederror", **p).fit(F[tr], y[tr])
            pr = reg.predict(F[te])
            n1 = tr & (y < THRESH)
            reg1 = xgb.XGBRegressor(objective="reg:squarederror", **p).fit(F[n1], y[n1])
            t1 = te & (y < THRESH)
            rows.append(dict(
                day=d, n_test=int(te.sum()),
                acc=100 * accuracy_score(tc, pc),
                f1=100 * f1_score(tc, pc, average="weighted"),
                f1_macro=100 * f1_score(tc, pc, average="macro"),
                f1_0=100 * f1_score(tc, pc, pos_label=0),
                f1_1=100 * f1_score(tc, pc, pos_label=1),
                mae=mean_absolute_error(y[te], pr),
                mae1k_global_model=mean_absolute_error(y[t1], pr[y[te] < THRESH]) if t1.any() else np.nan,
                mae1k_own_model=mean_absolute_error(y[t1], reg1.predict(F[t1])) if t1.any() else np.nan))
        df = pd.DataFrame(rows)
        mean = {k: r(df[k].mean(), 2) for k in df.columns if k not in ("day", "n_test")}
        res[nc] = dict(channels=[lo, lo + nc - 1], fold_mean=mean, paper=PAPER["table3"][nc],
                       folds=[{k: (r(v, 2) if isinstance(v, float) else v) for k, v in row.items()} for row in rows])
    return res


def main():
    args = sys.argv[1:]
    quick = "--quick" in args
    nthread = int(args[args.index("--nthread") + 1]) if "--nthread" in args else 64
    t0 = time.time()
    if "--cte" in args:
        a, storage, misc = load_cte()
    else:
        a, storage, misc = load_posix([x for x in args if not x.startswith("--") and not x.isdigit()][0])
    t1 = time.time()
    out, dt = checks(a, storage, misc)
    t2 = time.time()
    if not quick:
        out["table3"] = table3(a["X"], a["y"], dt, nthread)
    t3 = time.time()
    out["timings"] = dict(read_s=r(t1 - t0, 2), checks_s=r(t2 - t1, 2), xgb_s=r(t3 - t2, 2))
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
