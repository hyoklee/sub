#!/usr/bin/env python3
"""Verify the claims of arXiv:2607.28306 against the Marlinks-NS DAS data in clio-core.

Run:  source ./clio_env.sh && python verify.py [--skip-xgb]
Everything is read through cte_read (no downloads, no local HDF5 copy).
The XGBoost baseline follows Section 4.1/4.4 as literally as the paper allows:
  * day-wise 10-fold CV (one UTC day per test fold),
  * XGBClassifier(binary:logistic) / XGBRegressor(reg:squarederror),
    eta=0.05, max_depth=10, 500 rounds,
  * features = mean of N_C contiguous channel feature vectors.
For N_C=250 this is the whole segment.  For N_C in {10,50} the paper does not
say which contiguous channels; we use blocks centred on the middle of the
released segment (index 125, i.e. raw channel 1565, the fairway crossing
highlighted in Section 2.5): C10=channels[120:130], C50=channels[100:150].
"""
import argparse
import io
import json
import re
import time

import numpy as np
import pandas as pd

import cte_read as cr

OUT = {}


def rec(key, value):
    OUT[key] = value
    print(f"{key}: {value}", flush=True)


def timed_read(name, tag):
    t0 = time.time()
    a = cr.read_array(tag)
    rec(f"read_seconds[{name}]", round(time.time() - t0, 3))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-xgb", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    # ---------------------------------------------------------------- manifest
    man = cr.manifest()
    rec("manifest_rows", len(man))
    rec("manifest_h5_size", [r["size"] for r in man if r["path"].endswith(".h5")][0])
    rec("hdf5_datasets", {d.rsplit("/", 1)[-1]: cr.shape(d) for d in cr.datasets()})

    # ------------------------------------------------------------- small arrays
    y = timed_read("y", cr.h5_tag("y"))
    dt = timed_read("datetimes", cr.h5_tag("datetimes"))
    st = timed_read("ship_info/type", cr.h5_tag("ship_info/type"))
    sl = timed_read("ship_info/length", cr.h5_tag("ship_info/length"))
    sb = timed_read("ship_info/beam", cr.h5_tag("ship_info/beam"))
    rec("y_stats", dict(shape=y.shape, dtype=str(y.dtype), min=float(y.min()),
                        max=float(y.max()), mean=float(y.mean()),
                        nan=int(np.isnan(y).sum()), unique=int(len(np.unique(y)))))
    rec("ship_shapes", dict(type=[st.shape, str(st.dtype)], length=[sl.shape, str(sl.dtype)],
                            beam=[sb.shape, str(sb.dtype)]))

    # --------------------------------------------------------------- datetimes
    s = pd.to_datetime([x.decode() for x in dt], utc=True)
    ser = pd.Series(s)
    diff = ser.diff()
    rec("datetime_first_last", [str(s[0]), str(s[-1])])
    rec("datetime_span_seconds", (s[-1] - s[0]).total_seconds())
    rec("datetime_monotonic_duplicates", [bool(ser.is_monotonic_increasing), int(ser.duplicated().sum())])
    rec("datetime_format_all_match", all(re.fullmatch(rb"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00", x) for x in dt))
    rec("datetime_gap_counts", {str(k): int(v) for k, v in diff.value_counts().sort_index().items()})
    rec("datetime_non_10s_gaps", int((diff.dropna().values != np.timedelta64(10, "s")).sum()))
    rec("datetime_big_gaps", [(int(i), str(s[i - 1]), str(s[i]), str(diff.iloc[i]))
                              for i in np.where(diff.values > np.timedelta64(60, "s"))[0]])
    per_day = pd.Series(s.date).value_counts().sort_index()
    rec("windows_per_day", {str(k): int(v) for k, v in per_day.items()})
    rec("days_with_8616", int((per_day == 8616).sum()))

    # ------------------------------------------------------------ class balance
    near = y <= 1000
    rec("class_balance_1000m", dict(near_y_le_1000=int(near.sum()), far_y_gt_1000=int((~near).sum()),
                                    y_eq_1000=int((y == 1000).sum())))
    f0, f1 = 83.10, 92.47  # Table 3, N_C=250 class-wise F1 (%), class0=near, class1=far
    rec("table3_globalF1_from_actual_counts", (near.sum() * f0 + (~near).sum() * f1) / len(y))
    rec("table3_globalF1_from_paper_counts", (22347 * f0 + 52424 * f1) / 74771)

    # --------------------------------------------------------------- ship_info
    types = np.array([x.decode() for x in st])
    vals, counts = np.unique(types, return_counts=True)
    rec("ship_type_counts", dict(sorted(zip(vals.tolist(), counts.tolist()), key=lambda kv: -kv[1])))
    rec("ship_type_variants", dict(fishing_vessel=int((types == "Fishing vessel").sum()),
                                   fishing_Vessel=int((types == "Fishing Vessel").sum()),
                                   law_enforcment=int((types == "Law enforcment").sum())))
    rec("ship_length_nan", int(np.isnan(sl).sum()))
    rec("ship_beam_nan", int(np.isnan(sb).sum()))
    rec("ship_nan_by_type", {k: int(v) for k, v in
                             pd.Series(types[np.isnan(sl)]).value_counts().items()})
    rec("ship_length_range", [float(np.nanmin(sl)), float(np.nanmax(sl))])
    rec("ship_beam_range", [float(np.nanmin(sb)), float(np.nanmax(sb))])

    # ---------------------------------------------------------------- fbands
    fb = cr.read_file("fbands.csv").decode()
    rows = np.array([tuple(map(float, line.split(","))) for line in fb.strip().splitlines()])
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    drop = [i for i in range(N0) if (edges[i] < 51 and edges[i + 1] > 49) or
            (edges[i] < 100 and edges[i + 1] > 98)]
    keep = np.array([(edges[i], edges[i + 1]) for i in range(N0) if i not in drop])
    rec("fbands", dict(n=len(rows), first=rows[0].tolist(), last=rows[-1].tolist(),
                       dropped_band_indices=drop,
                       max_abs_diff_vs_eq1=float(np.abs(rows - keep).max()),
                       edge_ratio=float((rows[:, 1] / rows[:, 0]).min()),
                       gap_after_47_577=rows[np.where(rows[:, 0] > 48)[0][0]].tolist()))

    # ------------------------------------------------------------- meteorology
    met = pd.read_csv(io.BytesIO(cr.read_file("meteorological_daily_summary.csv")))
    met_ranges = {}
    for var in ["waveHeight__sg", "wavePeriod__sg", "windSpeed__sg",
                "waterTemperature__noaa", "precipitation__noaa", "currentSpeed__sg"]:
        cols = [c for c in met.columns if c.startswith(var)]
        met_ranges[var] = dict(min=float(met[cols[0]].min()), max=float(met[cols[1]].max()),
                               day_min=str(met.loc[met[cols[0]].idxmin(), "date [UTC]"]),
                               day_max=str(met.loc[met[cols[1]].idxmax(), "date [UTC]"]))
    rec("meteo_ranges", met_ranges)
    rec("meteo_days_precip_max_gt0", int((met["precipitation__noaa__max [mm/h]"] > 0).sum()))
    # internal consistency of the reported (unreleased) time-resolved statistics
    Hs = {"wave_height": (113.99, 0.458), "wave_period": (124.92, 0.506),
          "wind_speed": (60.39, 0.224), "water_temperature": (210.12, 0.878),
          "precipitation": (74.33, 0.285), "current_speed": (178.36, 0.740)}
    rec("meteo_KW_implied_N", {k: round(10 + (H - 9) / e2, 2) for k, (H, e2) in Hs.items()})
    rec("meteo_PERMANOVA_R2_from_F_N239", 24.01 * 9 / (24.01 * 9 + (239 - 10)))

    # ---------------------------------------------------------------------- X
    X = timed_read("X", cr.h5_tag("X"))
    rec("X_stats", dict(shape=X.shape, dtype=str(X.dtype), min=float(X.min()), max=float(X.max()),
                        mean=float(X.mean()), nan=int(np.isnan(X).sum()), inf=int(np.isinf(X).sum())))
    ch_sum = X.sum(axis=(0, 2))
    ch_win_zero = (X.sum(axis=2) == 0)
    rec("X_all_zero_channels", np.where(ch_sum == 0)[0].tolist())
    rec("X_channels_with_any_zero_window", np.where(ch_win_zero.any(axis=0))[0].tolist())
    rec("X_zero_windows_59_61", ch_win_zero[:, 59:62].sum(axis=0).tolist())
    rec("X_zero_windows_other_max", int(np.delete(ch_win_zero, [59, 60, 61], axis=1).sum(axis=0).max()))
    sel = np.ascontiguousarray(X[:, 59:62, :])
    rec("X_59_60_61_identical", [bool(np.array_equal(sel[:, 0], sel[:, 1])),
                                 bool(np.array_equal(sel[:, 1], sel[:, 2]))])
    rows_nz = np.where((sel[:, 0] != 0).any(axis=1))[0]
    rec("X_59_61_nonzero_windows", dict(count=int(len(rows_nz)), fraction=float(len(rows_nz) / len(y)),
                                        bands_per_window=np.unique((sel[:, 0] != 0).sum(axis=1)[rows_nz]).tolist(),
                                        by_day={str(k): int(v) for k, v in pd.Series(s[rows_nz].date).value_counts().sort_index().items()}))
    gap20 = np.where(diff.values == np.timedelta64(20, "s"))[0]
    rec("X_59_61_nonzero_after_20s_gap", int(len(np.intersect1d(gap20, rows_nz))))
    spl = np.split(rows_nz, np.where(np.diff(rows_nz) != 1)[0] + 1)
    ranges = [(int(a[0]), int(a[-1]), len(a)) for a in spl]
    rec("X_59_61_nonzero_ranges", dict(n_ranges=len(ranges),
                                       ranges_ge_10=[r for r in ranges if r[2] >= 10],
                                       windows_in_ranges_ge_10=int(sum(r[2] for r in ranges if r[2] >= 10))))
    rec("X_59_61_nonzero_mean", float(sel[:, 0][rows_nz].mean()))
    rec("X_other_mean_same_windows", float(np.delete(ch_win_zero, [59, 60, 61], axis=1)[rows_nz].mean()))
    rec("X_other_channel_band_mean_same_windows", float(
        np.delete(X[rows_nz].sum(axis=2), [59, 60, 61], axis=1).mean() / 100))
    rec("X_other_channel_band_mean_all", float(np.delete(ch_sum, [59, 60, 61]).mean() / 100))
    rec("y_in_59_61_nonzero_windows", dict(min=float(y[rows_nz].min()), median=float(np.median(y[rows_nz])),
                                           max=float(y[rows_nz].max()),
                                           frac_near=float((y[rows_nz] <= 1000).mean())))

    # ------------------------------------------------------------- XGBoost
    if not args.skip_xgb:
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
        import xgboost as xgb
        rec("xgboost_version", xgb.__version__)
        dates = np.array(s.date)
        days = sorted(set(dates))
        ycl = near.astype(int)
        blocks = {"10": np.arange(120, 130), "50": np.arange(100, 150),
                  "250": np.arange(250)}
        xgb_res = {}
        for nc, ch in blocks.items():
            A = X[:, ch, :].mean(axis=1)
            folds = []
            for d in days:
                tr = np.where(dates != d)[0]
                te = np.where(dates == d)[0]
                clf = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10,
                                        tree_method="hist", nthread=64, objective="binary:logistic",
                                        verbosity=0).fit(A[tr], ycl[tr])
                p = clf.predict(A[te])
                f1c = f1_score(ycl[te], p, average=None, labels=[0, 1])
                reg = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                                       tree_method="hist", nthread=64, objective="reg:squarederror",
                                       verbosity=0).fit(A[tr], y[tr])
                pr = reg.predict(A[te])
                trn = tr[y[tr] < 1000]
                regn = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                                        tree_method="hist", nthread=64, objective="reg:squarederror",
                                        verbosity=0).fit(A[trn], y[trn])
                prn = regn.predict(A[te])
                m = y[te] < 1000
                folds.append(dict(day=str(d), n=int(len(te)),
                                  accuracy=float(accuracy_score(ycl[te], p)),
                                  global_F1=float(f1_score(ycl[te], p, average="weighted")),
                                  F1_class0_near=float(f1c[1]), F1_class1_far=float(f1c[0]),
                                  MAE=float(mean_absolute_error(y[te], pr)),
                                  MAE_below1000_near_trained=float(mean_absolute_error(y[te][m], prn[m])),
                                  MAE_below1000_all_trained=float(mean_absolute_error(y[te][m], pr[m]))))
                print("xgb", nc, folds[-1], flush=True)
            df = pd.DataFrame(folds)
            xgb_res[nc] = dict(folds=folds, mean=df.drop(columns=["day"]).mean().to_dict())
            rec(f"xgb_NC{nc}_means", xgb_res[nc]["mean"])
        rec("xgb_results", xgb_res)
    rec("total_seconds", round(time.time() - t_start, 1))
    with open("verification_results.json", "w") as f:
        json.dump(OUT, f, indent=1, default=str)


if __name__ == "__main__":
    main()