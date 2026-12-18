#!/usr/bin/env python3
"""Verify the claims of arXiv:2607.28306 against the Marlinks-NS DAS data.

All data are read from the running clio-core runtime through cte_read (no
 downloads).  Run:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py [--baseline]

--baseline also runs the day-wise 10-fold XGBoost baseline of Table 3
(three channel-averaging widths, classification and both regression cases).
Results are printed and written to verify_results.json.
"""
import argparse
import io
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

import cte_read as cr

GAUGE = 10.21          # m, gauge length and channel spacing (paper Sec. 2.1)
C_APP = 1750.0         # m/s, apparent propagation velocity (paper Sec. 2.6)
PAPER_CLASS_COUNTS = (22347, 52424)   # vessel-nearby / no-vessel-nearby at 1000 m
PAPER_ENV = {          # Section 4.3
    "waveHeight__sg": (0.10, 1.31), "wavePeriod__sg": (1.95, 5.78),
    "windSpeed__sg": (0.26, 9.46), "waterTemperature__noaa": (16.0, 21.21),
    "precipitation__noaa": (0.0, 0.54), "currentSpeed__sg": (0.0, 1.07),
}
PAPER_TABLE3 = {       # #channels: accuracy, global F1, class0 F1, class1 F1, MAE, below-1000 MAE
    10: (87.38, 87.01, 78.54, 91.06, 979.84, 196.89),
    50: (89.23, 88.99, 82.11, 92.29, 882.79, 191.33),
    250: (89.58, 89.43, 83.10, 92.47, 829.90, 171.01),
}


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="run the XGBoost Table 3 baseline")
    ap.add_argument("--out", default="verify_results.json")
    args = ap.parse_args()
    R = {}
    t_start = time.time()

    # ---------------------------------------------------------------- inventory
    manifest = cr.manifest()
    R["manifest"] = manifest
    print("=== MANIFEST ===")
    for r in manifest:
        print(f"  {r['path']}  {r['size']} bytes  -> {r['tag']}")
    h5_size = next(r["size"] for r in manifest if r["path"].endswith(".h5"))
    R["h5_file_size_bytes"] = h5_size

    ds = {d.rsplit("/", 1)[-1]: d for d in cr.datasets()}
    shapes = {k: cr.shape(v) for k, v in ds.items()}
    R["dataset_shapes"] = shapes
    print("\n=== HDF5 DATASETS (dtype, shape) ===")
    for k in sorted(shapes):
        print(f"  {k}: {shapes[k]}")

    # ------------------------------------------------------------- small arrays
    t0 = time.time()
    y = cr.read_array(cr.h5_tag("y"))
    dt_raw = cr.read_array(cr.h5_tag("datetimes"))
    stype = cr.read_array(cr.h5_tag("ship_info/type"))
    slen = cr.read_array(cr.h5_tag("ship_info/length"))
    sbeam = cr.read_array(cr.h5_tag("ship_info/beam"))
    R["small_array_read_seconds"] = time.time() - t0
    print(f"\nSmall arrays read in {R['small_array_read_seconds']:.2f} s")

    # --------------------------------------------------------------- datetimes
    pat = re.compile(rb"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")
    bad_fmt = [x for x in dt_raw if not pat.match(x)]
    dts = pd.to_datetime([x.decode() for x in dt_raw], utc=True)
    days = np.array([d.date() for d in dts])
    diffs = np.diff(dts.values).astype("timedelta64[s]").astype(int)
    per_day = pd.Series(days).value_counts().sort_index()
    R["datetimes"] = dict(
        first=str(dt_raw[0]), last=str(dt_raw[-1]),
        n_bad_format=len(bad_fmt), monotonic=bool(np.all(diffs > 0)),
        span_days=float((dts[-1] - dts[0]).total_seconds() / 86400),
        data_days_at_10s=float(len(y) * 10 / 86400),
        n_days=int(len(per_day)),
        per_day_counts={str(k): int(v) for k, v in per_day.items()},
        diff_seconds_counts={str(k): int(v) for k, v in Counter(diffs).most_common()},
        n_diff_not_10=int((diffs != 10).sum()),
        gaps_over_60s=[dict(from_=str(dts[i]), to=str(dts[i + 1]), seconds=int(diffs[i]))
                       for i in np.where(diffs > 60)[0]],
        full_day_windows_expected=8640,
        ten_day_windows_expected=86400,
    )
    print("\n=== DATETIMES ===")
    for k, v in R["datetimes"].items():
        print(f"  {k}: {v}")

    # ---------------------------------------------------------------- labels
    n0 = int((y <= 1000).sum())
    n1 = int((y > 1000).sum())
    ys = np.sort(y)
    R["y"] = dict(
        shape=y.shape, dtype=str(y.dtype), nan=int(np.isnan(y).sum()),
        min=float(y.min()), max=float(y.max()), mean=float(y.mean()),
        n_unique=int(len(np.unique(y))), n_eq_1000=int((y == 1000).sum()),
        n_le_1000=n0, n_gt_1000=n1,
        paper_n_le_1000=PAPER_CLASS_COUNTS[0], paper_n_gt_1000=PAPER_CLASS_COUNTS[1],
        y_at_rank_22347=float(ys[PAPER_CLASS_COUNTS[0] - 1]),
    )
    print("\n=== y / CLASS BALANCE AT 1000 m ===")
    for k, v in R["y"].items():
        print(f"  {k}: {v}")
    # Table 3's "global F1" is the support-weighted mean of the class-wise F1s.
    # Check which class counts reproduce it: the data's, or the paper's.
    w_data = np.array([n0, n1]) / len(y)
    w_paper = np.array(PAPER_CLASS_COUNTS) / len(y)
    f1_check = {}
    for nc, (_, glob, f0, f1, _, _) in PAPER_TABLE3.items():
        f1_check[nc] = dict(
            paper_global_f1=glob,
            weighted_with_data_counts=float(np.dot(w_data, [f0, f1])),
            weighted_with_paper_counts=float(np.dot(w_paper, [f0, f1])),
        )
    R["table3_global_f1_check"] = f1_check
    print("  Table 3 global-F1 reconstruction:", json.dumps(f1_check, indent=1))

    # ---------------------------------------------------------------- X tensor
    t0 = time.time()
    X = cr.read_array(cr.h5_tag("X"))
    R["X_read_seconds"] = time.time() - t0
    print(f"\n=== X {X.shape} {X.dtype} read in {R['X_read_seconds']:.2f} s "
          f"({X.nbytes/1e9:.3f} GB) ===")
    R["X"] = dict(shape=X.shape, dtype=str(X.dtype), nbytes=int(X.nbytes),
                  nan=int(np.isnan(X).sum()), inf=int(np.isinf(X).sum()),
                  min=float(X.min()), max=float(X.max()))
    print(" ", R["X"])
    t0 = time.time()
    sl = cr.read_rows(cr.h5_tag("X"), 0, 3)
    R["read_rows_seconds"] = time.time() - t0
    R["read_rows_matches_full"] = bool(np.array_equal(sl, X[:3]))
    print(f"  read_rows(0,3) matches full read: {R['read_rows_matches_full']} "
          f"({R['read_rows_seconds']:.2f} s)")

    zero = (X == 0)
    zero_frac = zero.mean(axis=(0, 2))
    ch_mean = X.sum(axis=(0, 2), dtype=np.float64) / (X.shape[0] * X.shape[2])
    noisy = list(range(59, 62))
    a = X[:, 59, :]
    nz_win = np.where((a != 0).any(axis=1))[0]
    ranges = []
    if len(nz_win):
        s0 = p = nz_win[0]
        for i in nz_win[1:]:
            if i != p + 1:
                ranges.append((int(s0), int(p)))
                s0 = i
            p = i
        ranges.append((int(s0), int(p)))
    R["noisy_channels"] = dict(
        channels_with_any_zero=[int(i) for i in np.where(zero_frac > 0)[0]],
        zero_fraction_59_61=[float(x) for x in zero_frac[59:62]],
        n_windows_with_nonzero_ch59=int(len(nz_win)),
        frac_windows_with_nonzero_ch59=float(len(nz_win) / len(y)),
        all_100_bands_nonzero_in_those_windows=bool((a[nz_win] != 0).all()),
        ch60_identical_to_ch59=bool(np.array_equal(a, X[:, 60, :])),
        ch61_identical_to_ch59=bool(np.array_equal(a, X[:, 61, :])),
        nonzero_min=float(a[a != 0].min()), nonzero_max=float(a[a != 0].max()),
        n_contiguous_nonzero_ranges=len(ranges),
        first_ranges=ranges[:10],
        per_day_nonzero_windows={str(k): int(v) for k, v in zip(*np.unique(days[nz_win], return_counts=True))},
        channel_mean_59_61=[float(x) for x in ch_mean[59:62]],
        channel_mean_min=float(ch_mean.min()), channel_mean_max=float(ch_mean.max()),
        channel_mean_argmin=int(ch_mean.argmin()), channel_mean_argmax=int(ch_mean.argmax()),
    )
    print("\n=== NOISY CHANNELS 59-61 ===")
    for k, v in R["noisy_channels"].items():
        print(f"  {k}: {v}")
    del zero, a

    # ------------------------------------------------------------- fbands/Eq.1
    fb = cr.read_file("fbands.csv").decode().strip().splitlines()
    bands = np.array([[float(v) for v in line.split(",")] for line in fb])
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    ov_49_51 = [i for i in range(N0) if edges[i] < 51 and edges[i + 1] > 49]
    ov_98_100 = [i for i in range(N0) if edges[i] < 100 and edges[i + 1] > 98]
    keep = [i for i in range(N0) if i not in ov_49_51 and i not in ov_98_100]
    recon = np.array([[edges[i], edges[i + 1]] for i in keep])
    R["fbands"] = dict(
        n_rows=len(bands), shape=bands.shape,
        n0_initial_bands=N0, removed_49_51=ov_49_51, removed_98_100=ov_98_100,
        n_kept=len(keep), matches_eq1=bool(np.allclose(recon, bands, rtol=0, atol=1e-12)),
        max_abs_diff=float(np.abs(recon - bands).max()),
        first_band=bands[0].tolist(), last_band=bands[-1].tolist(),
        effective_upper_edge=float(bands[-1, 1]),
        f_alias=C_APP / (2 * GAUGE), f_notch=C_APP / GAUGE,
        nfft=31250, delta_f=3125.0 / 31250,
    )
    print("\n=== FREQUENCY BANDS ===")
    for k, v in R["fbands"].items():
        print(f"  {k}: {v}")

    # -------------------------------------------------------- channel geometry
    R["channel_geometry"] = dict(
        h5_name=cr.H5, index_span=[1440, 1690], n_from_name=1690 - 1440,
        first_m=1440 * GAUGE, stop_m=1690 * GAUGE,
        span_m=17255 - 14702, n_times_spacing=250 * GAUGE,
        center_to_center_span_249_intervals=249 * GAUGE,
        abstract_span_m=2554, body_span_m=2553,
    )
    print("\n=== CHANNEL GEOMETRY ===")
    for k, v in R["channel_geometry"].items():
        print(f"  {k}: {v}")

    # ------------------------------------------------------------- environment
    met = pd.read_csv(io.BytesIO(cr.read_file("meteorological_daily_summary.csv")))
    env = {"n_rows": len(met), "dates": met["date [UTC]"].tolist(), "variables": {}}
    for var, (pmin, pmax) in PAPER_ENV.items():
        mincol = [c for c in met.columns if c.startswith(var + "__min")][0]
        maxcol = [c for c in met.columns if c.startswith(var + "__max")][0]
        i_min, i_max = met[mincol].idxmin(), met[maxcol].idxmax()
        env["variables"][var] = dict(
            data_min=float(met[mincol].min()), data_max=float(met[maxcol].max()),
            min_date=str(met["date [UTC]"][i_min]), max_date=str(met["date [UTC]"][i_max]),
            paper_min=pmin, paper_max=pmax,
            matches_paper=bool(met[mincol].min() == pmin and met[maxcol].max() == pmax),
        )
    R["environment"] = env
    print("\n=== ENVIRONMENT (daily min/max summary) ===")
    for k, v in env["variables"].items():
        print(f"  {k}: {v}")

    # --------------------------------------------------------------- ship_info
    types = np.array([x.decode() for x in stype])
    u, c = np.unique(types, return_counts=True)
    nan_by_type = {}
    for t in u:
        m = types == t
        if np.isnan(slen[m]).any() or np.isnan(sbeam[m]).any():
            nan_by_type[str(t)] = dict(n=int(m.sum()), length_nan=int(np.isnan(slen[m]).sum()),
                                       beam_nan=int(np.isnan(sbeam[m]).sum()))
    R["ship_info"] = dict(
        type_shape=stype.shape, type_dtype=str(stype.dtype),
        length_shape=slen.shape, length_dtype=str(slen.dtype),
        beam_shape=sbeam.shape, beam_dtype=str(sbeam.dtype),
        n_unique_types=int(len(u)),
        type_counts={str(a): int(b) for a, b in sorted(zip(u, c), key=lambda t: -t[1])},
        length_nan=int(np.isnan(slen).sum()), beam_nan=int(np.isnan(sbeam).sum()),
        nan_by_type=nan_by_type,
        case_variants=[["Fishing Vessel", int((types == "Fishing Vessel").sum())],
                       ["Fishing vessel", int((types == "Fishing vessel").sum())]],
        misspelled_labels={t: int((types == t).sum()) for t in ["Law enforcment"]},
    )
    print("\n=== SHIP_INFO ===")
    for k, v in R["ship_info"].items():
        print(f"  {k}: {v}")

    # ---------------------------------------------------------------- baseline
    if args.baseline:
        R["baseline"] = run_baseline(X, y, days)

    R["total_seconds"] = time.time() - t_start
    with open(args.out, "w") as f:
        json.dump(R, f, indent=1, default=jdefault)
    print(f"\nWrote {args.out}; total {R['total_seconds']:.1f} s")


def run_baseline(X, y, days):
    """Day-wise 10-fold XGBoost baseline of Table 3.

    One 100-band vector per window: the mean of NC contiguous channels centred
    on index 125 (global channel 1565, the fairway crossing of Section 2.5).
    Classification: y>1000 = class 1 (far), as in Section 4.4.
    Regression: global model trained on all windows; the below-1000 m case is a
    separate model trained and evaluated on windows with true y<1000 m.
    """
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

    NTHREAD, CENTER = 32, 125
    fold_days = sorted(set(days))
    out = {"center": CENTER, "folds": [str(d) for d in fold_days], "configs": {}}
    for nc in (10, 50, 250):
        lo = CENTER - nc // 2
        F = X[:, lo:lo + nc, :].mean(axis=1).astype(np.float32)
        cls_fold, reg_fold = [], []
        for d in fold_days:
            te, tr = days == d, days != d
            yte_cls = (y[te] > 1000).astype(int)
            bst = xgb.train(dict(objective="binary:logistic", eta=0.05, max_depth=10,
                                 nthread=NTHREAD, tree_method="hist"),
                            xgb.DMatrix(F[tr], label=(y[tr] > 1000).astype(int)),
                            num_boost_round=500)
            pred = (bst.predict(xgb.DMatrix(F[te])) > 0.5).astype(int)
            f1s = f1_score(yte_cls, pred, labels=[0, 1], average=None)
            cls_fold.append(dict(day=str(d), n_test=int(te.sum()),
                                 accuracy=float(accuracy_score(yte_cls, pred) * 100),
                                 f1_class0=float(f1s[0] * 100), f1_class1=float(f1s[1] * 100),
                                 f1_weighted=float(f1_score(yte_cls, pred, average="weighted") * 100),
                                 f1_macro=float(f1_score(yte_cls, pred, average="macro") * 100)))
            bst = xgb.train(dict(objective="reg:squarederror", eta=0.05, max_depth=10,
                                 nthread=NTHREAD, tree_method="hist"),
                            xgb.DMatrix(F[tr], label=y[tr]), num_boost_round=500)
            pred = bst.predict(xgb.DMatrix(F[te]))
            yt = y[te]
            mtr, mte = tr & (y < 1000), te & (y < 1000)
            bst_b = xgb.train(dict(objective="reg:squarederror", eta=0.05, max_depth=10,
                                   nthread=NTHREAD, tree_method="hist"),
                              xgb.DMatrix(F[mtr], label=y[mtr]), num_boost_round=500)
            pred_b = bst_b.predict(xgb.DMatrix(F[mte]))
            reg_fold.append(dict(day=str(d),
                                 mae=float(mean_absolute_error(yt, pred)),
                                 mae_below_1000=float(mean_absolute_error(y[mte], pred_b)),
                                 mae_below_1000_allmodel=float(
                                     mean_absolute_error(yt[yt < 1000], pred[yt < 1000]))))
            print(f"  NC={nc} fold {d}: acc={cls_fold[-1]['accuracy']:.2f} "
                  f"F1w={cls_fold[-1]['f1_weighted']:.2f} MAE={reg_fold[-1]['mae']:.2f} "
                  f"below={reg_fold[-1]['mae_below_1000']:.2f}", flush=True)
        avg = lambda rows, k: float(np.mean([r[k] for r in rows]))
        summary = {k: avg(cls_fold, k) for k in
                   ("accuracy", "f1_class0", "f1_class1", "f1_weighted", "f1_macro")}
        summary.update({k: avg(reg_fold, k) for k in
                        ("mae", "mae_below_1000", "mae_below_1000_allmodel")})
        summary["paper"] = dict(zip(
            ("accuracy", "f1_weighted", "f1_class0", "f1_class1", "mae", "mae_below_1000"),
            PAPER_TABLE3[nc]))
        out["configs"][str(nc)] = dict(classification_folds=cls_fold,
                                       regression_folds=reg_fold, summary=summary)
        print("  SUMMARY NC", nc, json.dumps(summary, indent=1), flush=True)
    return out


if __name__ == "__main__":
    main()