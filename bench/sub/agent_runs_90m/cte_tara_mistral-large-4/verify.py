#!/usr/bin/env python3
"""
verify.py -- verify the key findings of Ramirez-Torres et al., "A Distributed
Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine
Cable Protection" (arXiv:2607.28306) against the Marlinks-NS DAS data
(Zenodo 15611778) ingested into the running clio-core runtime.

Run from this directory:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py

Phase 1 (this process, no --ml): reads every object from clio-core through
cte_read.py, times each read, runs all data-level checks (dimensions, datetime
grid, noisy channels, frequency bands vs Eq. (1), class balance, meteorological
ranges, ship_info), builds the reduced ML feature matrices, saves them to a
scratch dir, then re-runs itself with --ml as a subprocess (so the XGBoost
worker pool never forks the clio-core client).  Phase 2 (--ml): runs the
day-wise 10-fold XGBoost baselines that produced the paper's Table 3, following
the companion repo UAH-PSI/das-vessel-detection (central NC channels, log
epsilon=1e-23, 50-s instances of 5 windows with stride 1, channel-mean per
window, 500 features, XGB lr=0.05 depth=10 500 rounds seed 42, 80/20 inner
split, majority-vote/mean evaluation with window 5), plus a "paper-literal"
variant (one instance per 10-s window, 100 features, no temporal voting).

Every number reported in answer.md is printed by this script and saved to
verify_results.json next to it.  The full stdout log is verify_results.txt.
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("VERIFY_SCRATCH", "/tmp/verify_scratch_%d" % os.getpid())
os.makedirs(SCRATCH, exist_ok=True)

T0 = time.perf_counter()
RESULTS = {"timings": {}, "checks": {}, "table3_paper": {}, "table3_computed": {}}


def log(*a):
    print("[%9.1fs]" % (time.perf_counter() - T0), *a, flush=True)


def timed(name, fn):
    t = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t
    RESULTS["timings"][name] = round(dt, 3)
    log("READ %-28s %8.2f s" % (name, dt))
    return out


# Paper Table 3 (Section 4.4), for comparison with the computed baselines.
TABLE3 = {
    10:  dict(acc=87.38, f1=87.01, f1c0=78.54, f1c1=91.06, mae=979.84, mae1000=196.89),
    50:  dict(acc=89.23, f1=88.99, f1c0=82.11, f1c1=92.29, mae=882.79, mae1000=191.33),
    250: dict(acc=89.58, f1=89.43, f1c0=83.10, f1c1=92.47, mae=829.90, mae1000=171.01),
}
RESULTS["table3_paper"] = TABLE3


# ----------------------------------------------------------------------------
# Phase 1: data-level checks (needs clio-core via cte_read)
# ----------------------------------------------------------------------------
def phase_data():
    import io

    import pandas as pd

    import cte_read as cr

    log("connected to clio-core runtime")
    man = cr.manifest()
    RESULTS["checks"]["manifest_rows"] = len(man)
    h5row = [r for r in man if r["path"].endswith(".h5")][0]
    RESULTS["checks"]["h5_file_size_bytes"] = h5row["size"]
    log("manifest: %d objects; HDF5 file size = %d bytes (%.2f GB decimal, %.2f GiB)"
        % (len(man), h5row["size"], h5row["size"] / 1e9, h5row["size"] / 2**30))

    # ---- dataset inventory: shapes/dtypes from descriptions ----
    ds = {}
    for t in cr.datasets():
        kind, shp = cr.shape(t)
        name = t.split("/")[-2] + "/" + t.split("/")[-1] if "ship_info" in t else t.split("/")[-1]
        ds[t.split("marlinks_ns/")[-1]] = (kind, shp)
        log("dataset %-45s dtype=%-8s shape=%s" % (t.split("marlinks_ns/")[-1], kind, shp))
    RESULTS["checks"]["datasets"] = {k: [v[0], list(v[1])] for k, v in ds.items()}

    Xt = cr.h5_tag("X")
    N = cr.shape(Xt)[1][0]

    # ---- small arrays, timed ----
    y = timed("y", lambda: cr.read_array(cr.h5_tag("y")))
    dt = timed("datetimes", lambda: cr.read_array(cr.h5_tag("datetimes")))
    stype = timed("ship_info/type", lambda: cr.read_array(cr.h5_tag("ship_info/type")))
    slen = timed("ship_info/length", lambda: cr.read_array(cr.h5_tag("ship_info/length")))
    sbeam = timed("ship_info/beam", lambda: cr.read_array(cr.h5_tag("ship_info/beam")))
    fbands_b = timed("fbands.csv", lambda: cr.read_file("fbands.csv"))
    met_b = timed("meteorological_daily_summary.csv", lambda: cr.read_file("meteorological_daily_summary.csv"))
    readme_b = timed("README.md", lambda: cr.read_file("README.md"))
    RESULTS["checks"]["readme_bytes"] = len(readme_b)

    # ---- read_rows vs read_rows consistency on a slice (cheap) ----
    a = cr.read_rows(Xt, 1000, 1100, threads=8)
    b = cr.read_rows(Xt, 900, 1300, threads=8)[100:200]
    RESULTS["checks"]["read_rows_self_consistent"] = bool(np.array_equal(a, b))
    log("read_rows slice consistency (rows 1000-1100 vs 900-1300 slice): %s"
        % RESULTS["checks"]["read_rows_self_consistent"])

    # ---- full X read, timed ----
    t = time.perf_counter()
    X = cr.read_rows(Xt, 0, N, threads=32)
    tX = time.perf_counter() - t
    RESULTS["timings"]["X_full_read_rows_threads32"] = round(tX, 2)
    log("READ X (full, %d rows, 32 threads)  %8.2f s  -> %.2f GB/s  (%.2f GB in memory)"
        % (N, tX, X.nbytes / 1e9 / tX, X.nbytes / 1e9))
    RESULTS["checks"]["X"] = dict(shape=list(X.shape), dtype=str(X.dtype),
                                  nbytes=int(X.nbytes))
    RESULTS["checks"]["read_rows_vs_full_slice_equal"] = bool(np.array_equal(a, X[1000:1100]))
    log("read_rows(1000:1100) == full-read X[1000:1100]: %s"
        % RESULTS["checks"]["read_rows_vs_full_slice_equal"])

    # ---- X sanity + noisy channels 59-61 ----
    x_nan = bool(np.isnan(X).any())
    x_min, x_max = float(X.min()), float(X.max())
    x_nonneg = float((X >= 0).mean())
    x_zero_frac = float((X == 0).mean())
    chan_sum = X.sum(axis=(0, 2))
    chan_max = X.max(axis=(0, 2))
    chan_zero_frac = (X == 0).mean(axis=(0, 2))
    zero_ch = np.where(chan_sum == 0)[0].tolist()
    chan_mean = X.mean(axis=(0, 2))
    order = np.argsort(chan_mean)
    ch59 = X[:, 59, :]
    nz_rows59 = np.where(np.any(ch59 != 0, axis=1))[0]
    ch_ident = bool(np.array_equal(X[:, 59, :], X[:, 60, :]) and np.array_equal(X[:, 60, :], X[:, 61, :]))
    identical_to_59 = [int(c) for c in range(250) if c != 59 and np.array_equal(X[:, c, :], ch59)]
    nz_days = {}
    for i in nz_rows59:
        d = (dt[i].decode() if isinstance(dt[i], bytes) else str(dt[i]))[:10]
        nz_days[d] = nz_days.get(d, 0) + 1
    c59 = dict(
        all_zero=bool(np.all(X[:, 59:62, :] == 0)),
        identical_to_each_other=ch_ident, identical_to_other_channels=identical_to_59,
        zero_frac=float(chan_zero_frac[59]),
        n_windows_nonzero=int(len(nz_rows59)), n_windows_total=int(X.shape[0]),
        max=float(chan_max[59]), sum=float(chan_sum[59]),
        nonzero_windows_per_day=nz_days,
        mean_in_nonzero_windows=float(ch59[nz_rows59].mean()) if len(nz_rows59) else 0.0,
        mean_other_channels_same_windows=float(np.delete(X[nz_rows59], [59, 60, 61], axis=1).mean()) if len(nz_rows59) else 0.0,
    )
    RESULTS["checks"]["X_stats"] = dict(
        nan=x_nan, min=x_min, max=x_max, frac_nonneg=x_nonneg, zero_frac=x_zero_frac,
        all_zero_channels=zero_ch, n_nonzero_channels=int((chan_sum > 0).sum()),
        lowest_mean_channels=[[int(i), float(chan_mean[i])] for i in order[:5]],
        highest_mean_channels=[[int(i), float(chan_mean[i])] for i in order[-5:]],
        channels_59_60_61=c59)
    log("X: nan=%s min=%.6e max=%.6e frac>=0=%.6f zero_frac=%.6f" % (x_nan, x_min, x_max, x_nonneg, x_zero_frac))
    log("X: all-zero channels = %s (channels with any nonzero: %d)" % (zero_ch, (chan_sum > 0).sum()))
    log("X: ch59/60/61 all_zero=%s identical_to_each_other=%s identical_to_other_ch=%s zero_frac=%.6f nonzero_windows=%d/%d max=%.6e"
        % (c59["all_zero"], ch_ident, identical_to_59, c59["zero_frac"], len(nz_rows59), X.shape[0], chan_max[59]))
    log("X: ch59 nonzero windows per day: %s" % nz_days)
    if len(nz_rows59):
        log("X: ch59 mean in its nonzero windows=%.3e ; other channels in same windows=%.3e"
            % (c59["mean_in_nonzero_windows"], c59["mean_other_channels_same_windows"]))
    log("X: lowest/highest mean-energy channels: %s / %s"
        % ([[int(i), "%.3e" % chan_mean[i]] for i in order[:3]],
           [[int(i), "%.3e" % chan_mean[i]] for i in order[-3:]]))

    # ---- datetimes ----
    dt_str = [v.decode() if isinstance(v, bytes) else str(v) for v in dt]
    RESULTS["checks"]["datetimes"] = dict(n=len(dt_str), first=dt_str[0], last=dt_str[-1])
    fmt_ok = all(re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00", s) for s in dt_str)
    dts = pd.to_datetime(dt_str, utc=True)
    span = dts[-1] - dts[0]
    diffs = np.diff(dts.values).astype("timedelta64[s]").astype(np.int64)
    udays, dcounts = np.unique([s[:10] for s in dt_str], return_counts=True)
    n_eq10 = int((diffs == 10).sum())
    n_lt10 = int((diffs < 10).sum())
    n_gt10 = int((diffs > 10).sum())
    gap_idx = np.where(diffs > 10)[0]
    biggest = int(diffs.max()) if len(diffs) else 0
    big_i = int(np.argmax(diffs))
    RESULTS["checks"]["datetimes"].update(
        format_ok=fmt_ok, span=str(span),
        unique_days=[d for d in udays.tolist()],
        per_day_counts={d: int(c) for d, c in zip(udays.tolist(), dcounts.tolist())},
        n_diffs_eq_10s=n_eq10, n_diffs_lt_10s=n_lt10, n_diffs_gt_10s=n_gt10,
        diff_values_lt10=sorted(set(diffs[diffs < 10].tolist())),
        diff_values_gt10=sorted(set(diffs[diffs > 10].tolist())),
        biggest_gap_s=biggest,
        biggest_gap_between=[dt_str[big_i], dt_str[big_i + 1]],
        total_window_seconds=int(N * 10),
    )
    log("datetimes: n=%d first=%s last=%s span=%s format_ok=%s" % (len(dt_str), dt_str[0], dt_str[-1], span, fmt_ok))
    log("datetimes: unique days=%d %s" % (len(udays), udays.tolist()))
    log("datetimes: per-day window counts: %s" % dict(zip(udays.tolist(), dcounts.tolist())))
    log("datetimes: diffs ==10s: %d/%d ; <10s: %d (values %s) ; >10s: %d (values %s); biggest gap %ds between %s"
        % (n_eq10, len(diffs), n_lt10, sorted(set(diffs[diffs < 10].tolist())), n_gt10,
           sorted(set(diffs[diffs > 10].tolist())), biggest,
           RESULTS["checks"]["datetimes"]["biggest_gap_between"]))
    log("datetimes: N*10s = %d s = %.3f days of window coverage" % (N * 10, N * 10 / 86400.0))

    # ---- y ----
    ystats = dict(min=float(y.min()), max=float(y.max()), mean=float(y.mean()),
                  median=float(np.median(y)), std=float(y.std()))
    c_le1000 = int((y <= 1000).sum()); c_lt1000 = int((y < 1000).sum()); c_gt1000 = int((y > 1000).sum())
    ys = np.sort(y)
    T22347 = float(ys[22346])  # threshold at which count(y<=T) == 22347
    RESULTS["checks"]["y"] = dict(stats=ystats, count_le_1000=c_le1000, count_lt_1000=c_lt1000,
                                  count_gt_1000=c_gt1000,
                                  threshold_for_22347=T22347,
                                  count_le_that=int((y <= T22347).sum()),
                                  paper_claim="22347 vs 52424 at 1000 m")
    log("y: min=%.3f max=%.3f mean=%.3f median=%.3f" % (ystats["min"], ystats["max"], ystats["mean"], ystats["median"]))
    log("y: count(y<=1000)=%d  count(y<1000)=%d  count(y>1000)=%d  (total %d)" % (c_le1000, c_lt1000, c_gt1000, len(y)))
    log("y: paper claims 22347 vs 52424 at the 1000 m threshold; threshold giving 22347 below it is T=%.3f m (count(y<=T)=%d)"
        % (T22347, int((y <= T22347).sum())))

    # ---- ship_info ----
    types = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in stype])
    ut, ct = np.unique(types, return_counts=True)
    order_t = np.argsort(-ct)
    len_nan = int(np.isnan(slen).sum()); beam_nan = int(np.isnan(sbeam).sum())
    RESULTS["checks"]["ship_info"] = dict(
        n_types=int(len(ut)),
        type_counts={str(ut[i]): int(ct[i]) for i in order_t},
        length_nan=len_nan, length_nan_frac=len_nan / len(slen),
        length_min=float(np.nanmin(slen)), length_max=float(np.nanmax(slen)),
        beam_nan=beam_nan, beam_nan_frac=beam_nan / len(sbeam),
        beam_min=float(np.nanmin(sbeam)), beam_max=float(np.nanmax(sbeam)),
        shapes={"type": list(stype.shape), "length": list(slen.shape), "beam": list(sbeam.shape)},
    )
    log("ship_info: %d types; top: %s" % (len(ut), {str(ut[i]): int(ct[i]) for i in order_t[:8]}))
    log("ship_info: 'Fishing Vessel'=%d vs 'Fishing vessel'=%d (case-duplicate type strings)"
        % (int(ct[list(ut).index("Fishing Vessel")]) if "Fishing Vessel" in ut else -1,
           int(ct[list(ut).index("Fishing vessel")]) if "Fishing vessel" in ut else -1))
    log("ship_info: length nan=%d (%.2f%%) min=%.2f max=%.2f ; beam nan=%d (%.2f%%) min=%.2f max=%.2f"
        % (len_nan, 100 * len_nan / len(slen), np.nanmin(slen), np.nanmax(slen),
           beam_nan, 100 * beam_nan / len(sbeam), np.nanmin(sbeam), np.nanmax(sbeam)))

    # ---- fbands.csv vs Eq. (1) ----
    fb = fbands_b.decode()
    rows = [ln for ln in fb.splitlines() if ln.strip()]
    has_header = not re.fullmatch(r"[\d.eE+-]+,[\d.eE+-]+", rows[0])
    lo = np.array([float(r.split(",")[0]) for r in rows])
    hi = np.array([float(r.split(",")[1]) for r in rows])
    N0, fmin, fmax = 104, 4.0, 100.0
    f = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)

    def overlaps(a, b, c, d):
        return a < d and c < b

    keep, dropped = [], []
    for i in range(N0):
        a, b = f[i], f[i + 1]
        if overlaps(a, b, 49.0, 51.0) or overlaps(a, b, 98.0, 100.0):
            dropped.append(i)
        else:
            keep.append(i)
    keep = np.array(keep)
    max_dlo = float(np.abs(lo - f[keep]).max())
    max_dhi = float(np.abs(hi - f[keep + 1]).max())
    adj = [i for i in range(len(keep) - 1) if keep[i + 1] == keep[i] + 1]  # adjacent Eq.(1) bands
    contig = float(max(abs(hi[i] - lo[i + 1]) for i in adj)) if adj else 0.0
    RESULTS["checks"]["fbands"] = dict(
        n_rows=len(rows), has_header=has_header,
        eq1=dict(N0=N0, fmin=fmin, fmax=fmax, n_edges=N0 + 1,
                 n_bands_after_drops=len(keep), n_dropped=len(dropped),
                 dropped_band_intervals=[[float(f[i]), float(f[i + 1])] for i in dropped]),
        max_abs_diff_lower=max_dlo, max_abs_diff_upper=max_dhi,
        contiguous_max_jump=contig,
        first_lower=float(lo[0]), last_upper=float(hi[-1]),
        ratio_const=float(np.max(np.abs(hi / lo - (hi / lo)[0]))),
    )
    log("fbands.csv: %d rows, header=%s" % (len(rows), has_header))
    log("fbands vs Eq.(1): N0=%d edges f0=%.1f fN=%.1f; dropped %d bands %s; kept %d"
        % (N0, f[0], f[-1], len(dropped), [[round(float(f[i]), 4), round(float(f[i + 1]), 4)] for i in dropped], len(keep)))
    log("fbands vs Eq.(1): max|dlower|=%.3e max|dupper|=%.3e ; contiguous jump=%.3e ; first=%.4f last_upper=%.6f"
        % (max_dlo, max_dhi, RESULTS["checks"]["fbands"]["contiguous_max_jump"], lo[0], hi[-1]))

    # ---- meteorological_daily_summary.csv vs Section 4.3 ----
    mdf = pd.read_csv(io.StringIO(met_b.decode()))
    met = {"n_rows": int(len(mdf)), "dates": mdf.iloc[:, 0].tolist(), "vars": {}}
    for var in ["waveHeight", "wavePeriod", "windSpeed", "waterTemperature", "precipitation", "currentSpeed"]:
        cmin = [c for c in mdf.columns if c.startswith(var) and "__min" in c][0]
        cmax = [c for c in mdf.columns if c.startswith(var) and "__max" in c][0]
        imin, imax = int(mdf[cmin].idxmin()), int(mdf[cmax].idxmax())
        met["vars"][var] = dict(
            col_min=cmin, col_max=cmax,
            overall_min=float(mdf[cmin].min()), overall_min_day=str(mdf.iloc[imin, 0]),
            overall_max=float(mdf[cmax].max()), overall_max_day=str(mdf.iloc[imax, 0]),
        )
    RESULTS["checks"]["meteo"] = met
    log("meteo csv: %d rows, dates %s..%s" % (len(mdf), mdf.iloc[0, 0], mdf.iloc[-1, 0]))
    for var, v in met["vars"].items():
        log("meteo %-16s overall min %.4g (%s)  max %.4g (%s)" % (var, v["overall_min"], v["overall_min_day"], v["overall_max"], v["overall_max_day"]))

    # ---- build reduced ML features (repo protocol + paper-literal) ----
    NC_LIST = [250, 50, 10]
    EPS = 1e-23
    GROUP = 5  # n_seconds=50 / sample_seconds=10
    n = X.shape[0]
    dt_dates = np.array([s[:10] for s in dt_str])
    y_cls_win = (y > 1000.0).astype(np.int64)  # invert_threshold_logic=false -> (y > thr)
    for nc in NC_LIST:
        start = (X.shape[1] - nc) // 2
        end = start + nc
        L = np.empty((n, X.shape[2]), dtype=np.float64)  # per-window channel-mean of log energy
        t = time.perf_counter()
        for a0 in range(0, n, 4096):
            b0 = min(a0 + 4096, n)
            blk = np.log(np.maximum(X[a0:b0, start:end, :], EPS))
            L[a0:b0] = blk.mean(axis=1)
        log("built per-window channel-mean log-features for NC=%d (channels %d:%d) in %.1f s" % (nc, start, end, time.perf_counter() - t))
        # paper-literal variant: one instance per window
        np.save(f"{SCRATCH}/X_lit_{nc}.npy", L)
        np.save(f"{SCRATCH}/y_cls_lit.npy", y_cls_win)
        np.save(f"{SCRATCH}/y_reg_lit.npy", y.astype(np.float64))
        np.save(f"{SCRATCH}/dates_lit.npy", dt_dates)
        # repo variant: instances of GROUP=5 consecutive windows, stride 1
        from numpy.lib.stride_tricks import sliding_window_view
        sw = sliding_window_view(L, GROUP, axis=0)          # (n-4, 100, 5)
        Xr = np.ascontiguousarray(sw.transpose(0, 2, 1)).reshape(n - GROUP + 1, GROUP * L.shape[1])
        c1 = sliding_window_view(y_cls_win, GROUP).sum(axis=1)  # count of class-1 in group
        y_cls_inst = (c1 >= 3).astype(np.int64)              # bincount().argmax(): 0 wins ties, 5 odd -> no tie
        y_reg_inst = y[GROUP // 2: GROUP // 2 + (n - GROUP + 1)]  # use_mid_target: center value
        np.save(f"{SCRATCH}/X_repo_{nc}.npy", Xr)
        np.save(f"{SCRATCH}/y_cls_repo.npy", y_cls_inst)
        np.save(f"{SCRATCH}/y_reg_repo.npy", y_reg_inst.astype(np.float64))
        np.save(f"{SCRATCH}/dates_repo.npy", dt_dates[: n - GROUP + 1])
        log("NC=%d: repo instances X=%s ; class0=%d class1=%d ; date counts %s"
            % (nc, Xr.shape, int((y_cls_inst == 0).sum()), int((y_cls_inst == 1).sum()),
               dict(zip(*np.unique(dt_dates[: n - GROUP + 1], return_counts=True)))))
        del Xr, sw
        RESULTS["checks"][f"instance_counts_NC{nc}"] = dict(
            n_instances=int(n - GROUP + 1), class0=int((y_cls_inst == 0).sum()), class1=int((y_cls_inst == 1).sum()))

    # free X before the ML phase
    del X
    RESULTS["timings"]["phase1_total"] = round(time.perf_counter() - T0, 1)
    log("phase 1 done in %.1f s; scratch=%s" % (time.perf_counter() - T0, SCRATCH))
    with open(f"{SCRATCH}/data_results.json", "w") as fh:
        json.dump(RESULTS, fh, indent=1, default=str)

    # ---- phase 2: XGBoost day-wise CV in a clean subprocess ----
    env = dict(os.environ, VERIFY_SCRATCH=SCRATCH)
    log("launching ML phase subprocess: %s --ml" % sys.executable)
    t = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--ml"], cwd=WS, env=env)
    RESULTS["timings"]["phase2_ml_total"] = round(time.perf_counter() - t, 1)
    if r.returncode != 0:
        raise RuntimeError("ML phase failed")
    with open(f"{SCRATCH}/ml_results.json") as fh:
        ml = json.load(fh)
    RESULTS["table3_computed"] = ml["table3_computed"]
    RESULTS["table3_per_fold"] = ml["per_fold"]
    RESULTS["timings"]["phase2_ml_total"] = ml["timings"].get("phase2_total", RESULTS["timings"]["phase2_ml_total"])
    RESULTS["timings"]["total"] = round(time.perf_counter() - T0, 1)
    with open(os.path.join(WS, "verify_results.json"), "w") as fh:
        json.dump(RESULTS, fh, indent=1, default=str)
    log("ALL DONE in %.1f s; results written to verify_results.json" % RESULTS["timings"]["total"])


# ----------------------------------------------------------------------------
# Phase 2: XGBoost day-wise 10-fold CV (no clio-core needed)
# ----------------------------------------------------------------------------
def majority5(a, b, w=5):
    from numpy.lib.stride_tricks import sliding_window_view
    wa = sliding_window_view(a, w)
    wb = sliding_window_view(b, w)
    # repo: np.bincount(win).argmax() -> class 0 wins ties; w=5 odd => no tie
    return (wa.sum(axis=1) >= (w + 1) // 2).astype(np.int64), (wb.sum(axis=1) >= (w + 1) // 2).astype(np.int64)


def run_job(job):
    variant, nc, task, day = job
    from numpy.lib.stride_tricks import sliding_window_view
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier, XGBRegressor

    S = os.environ["VERIFY_SCRATCH"]
    X = np.load(f"{S}/X_{variant}_{nc}.npy", mmap_mode="r")
    dates = np.load(f"{S}/dates_{variant}.npy")
    te = np.where(dates == day)[0]
    tr = np.where(dates != day)[0]
    Xtr = np.asarray(X[tr]); Xte = np.asarray(X[te])
    if task == "cls":
        y = np.load(f"{S}/y_cls_{variant}.npy")
    else:
        y = np.load(f"{S}/y_reg_{variant}.npy")
    ytr = y[tr]; yte = y[te]
    # repo train_model(): 80/20 split of the training fold, eval_set but no early stopping
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=42)
    if task == "cls":
        m = XGBClassifier(objective="binary:logistic", booster="gbtree",
                          learning_rate=0.05, max_depth=10, n_estimators=500,
                          random_state=42, nthread=int(os.environ.get("ML_NTHREAD", "6")))
        m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
        yp = m.predict(Xte)
        if variant == "repo":
            ytw, ypw = majority5(yte, yp)
        else:
            ytw, ypw = yte, yp
        cm = confusion_matrix(ytw, ypw, labels=[0, 1]).astype(float)
        return dict(variant=variant, nc=nc, task=task, day=day, cm=cm.tolist(),
                    acc=float(accuracy_score(ytw, ypw)), n=int(len(ytw)),
                    n_train=int(len(ya)))
    else:
        m = XGBRegressor(objective="reg:squarederror", booster="gbtree",
                         learning_rate=0.05, max_depth=10, n_estimators=500,
                         random_state=42, nthread=int(os.environ.get("ML_NTHREAD", "6")))
        m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
        yp = m.predict(Xte)
        if variant == "repo":
            ytw = sliding_window_view(yte, 5).mean(axis=1)
            ypw = sliding_window_view(yp, 5).mean(axis=1)
        else:
            ytw, ypw = yte.astype(float), yp.astype(float)
        res = ytw - ypw
        mae = float(np.mean(np.abs(res)))
        mask = ytw <= 1000.0
        mae_t = float(np.mean(np.abs(res[mask]))) if mask.any() else None
        return dict(variant=variant, nc=nc, task=task, day=day, mae=mae, n=int(len(ytw)),
                    thr_n=int(mask.sum()), thr_mae=mae_t, res=res.tolist(), mask=mask.tolist(),
                    n_train=int(len(ya)))


def f1_for_class(cm, i):
    TP = cm[i, i]; FP = cm[:, i].sum() - TP; FN = cm[i, :].sum() - TP
    return 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0


def weighted_f1(cm):
    sup = cm.sum(axis=1); tot = sup.sum()
    return sum(f1_for_class(cm, i) * sup[i] for i in range(cm.shape[0])) / tot if tot else 0.0


def phase_ml():
    from concurrent.futures import ProcessPoolExecutor

    S = os.environ["VERIFY_SCRATCH"]
    DAYS = ["2023-06-%02d" % d for d in range(16, 26)]
    WORKERS = int(os.environ.get("ML_WORKERS", "16"))
    jobs = []
    for nc in (250, 50, 10):  # priority order
        for d in DAYS:
            jobs.append(("repo", nc, "cls", d))
            jobs.append(("repo", nc, "reg", d))
    for d in DAYS:  # paper-literal probe, lowest priority
        jobs.append(("lit", 250, "cls", d))
        jobs.append(("lit", 250, "reg", d))
    log("ML phase: %d fits (priority repo 250/50/10 then lit 250; %d workers), scratch=%s"
        % (len(jobs), WORKERS, S))
    results = []
    t0 = time.perf_counter()
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            results.append(r)
            with open(f"{S}/ml_partial.json", "w") as fh:
                json.dump(results, fh, default=str)
            if (i + 1) % 4 == 0 or i + 1 == len(jobs):
                log("  fits done: %d/%d  (%.0f s elapsed)" % (i + 1, len(jobs), time.perf_counter() - t0))
    log("all %d fits done in %.0f s" % (len(results), time.perf_counter() - t0))

    # aggregate
    table3 = {}
    per_fold = []
    for variant in ("repo", "lit"):
        for nc in (250, 50, 10):
            for task in ("cls", "reg"):
                rs = [r for r in results if r["variant"] == variant and r["nc"] == nc and r["task"] == task]
                rs.sort(key=lambda r: r["day"])
                per_fold.append({"variant": variant, "nc": nc, "task": task,
                                 "days": [{k: r[k] for k in r if k not in ("res", "mask")} for r in rs]})
                if task == "cls":
                    cm = np.sum([np.array(r["cm"]) for r in rs], axis=0)
                    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
                    table3.setdefault((variant, nc), {})["cls"] = dict(
                        acc=100 * acc, f1=100 * weighted_f1(cm),
                        f1c0=100 * f1_for_class(cm, 0), f1c1=100 * f1_for_class(cm, 1),
                        cm=cm.tolist(), n=int(cm.sum()),
                        mean_daily_acc=100 * float(np.mean([r["acc"] for r in rs])))
                else:
                    maes = np.array([r["mae"] for r in rs]); ns = np.array([r["n"] for r in rs], float)
                    res = np.concatenate([np.array(r["res"]) for r in rs])
                    mask = np.concatenate([np.array(r["mask"], bool) for r in rs])
                    tmaes = np.array([r["thr_mae"] if r["thr_mae"] is not None else np.nan for r in rs])
                    tns = np.array([r["thr_n"] for r in rs], float)
                    table3.setdefault((variant, nc), {})["reg"] = dict(
                        mae_avg=float(np.mean(maes)),                     # simple mean of daily MAE
                        mae_weighted=float(np.average(maes, weights=ns)),  # support-weighted
                        mae_pooled=float(np.mean(np.abs(res))),            # pooled residuals
                        mae1000_avg=float(np.nanmean(tmaes)),
                        mae1000_weighted=float(np.nansum(tmaes * tns) / np.nansum(tns)),
                        mae1000_pooled=float(np.mean(np.abs(res[mask]))),
                        n=int(ns.sum()), n_thr=int(np.nansum(tns)))

    out = {"table3_computed": {}, "per_fold": per_fold,
           "timings": {"phase2_total": round(time.perf_counter() - T0, 1)}}
    log("")
    log("=== computed Table 3 (vs paper) ===")
    for (variant, nc) in sorted(table3, key=lambda k: (k[0], -k[1])):
        row = table3[(variant, nc)]
        out["table3_computed"][f"{variant}_NC{nc}"] = row
        p = TABLE3[nc]
        if "cls" in row:
            c = row["cls"]
            log("[%s NC=%3d] CLS  acc=%.2f (paper %.2f)  F1w=%.2f (%.2f)  F1c0=%.2f (%.2f)  F1c1=%.2f (%.2f)  cm=%s n=%d meanDailyAcc=%.2f"
                % (variant, nc, c["acc"], p["acc"], c["f1"], p["f1"], c["f1c0"], p["f1c0"],
                   c["f1c1"], p["f1c1"], [[int(x) for x in r] for r in c["cm"]], c["n"], c["mean_daily_acc"]))
        if "reg" in row:
            r = row["reg"]
            log("[%s NC=%3d] REG  MAE avg=%.2f w=%.2f pooled=%.2f (paper %.2f) | MAE<=1000 avg=%.2f w=%.2f pooled=%.2f (paper %.2f)  n=%d n_thr=%d"
                % (variant, nc, r["mae_avg"], r["mae_weighted"], r["mae_pooled"], p["mae"],
                   r["mae1000_avg"], r["mae1000_weighted"], r["mae1000_pooled"], p["mae1000"],
                   r["n"], r["n_thr"]))
    log("")
    with open(f"{S}/ml_results.json", "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    log("ML phase done in %.0f s; wrote ml_results.json" % out["timings"]["phase2_total"])


if __name__ == "__main__":
    if "--ml" in sys.argv:
        phase_ml()
        S = os.environ["VERIFY_SCRATCH"]
        data = {}
        dp = os.path.join(S, "data_results.json")
        if os.path.exists(dp):
            with open(dp) as fh:
                data = json.load(fh)
        with open(os.path.join(S, "ml_results.json")) as fh:
            ml = json.load(fh)
        data["table3_computed"] = ml["table3_computed"]
        data["table3_per_fold"] = ml["per_fold"]
        data.setdefault("timings", {})["phase2_ml_total"] = ml["timings"].get("phase2_total")
        with open(os.path.join(WS, "verify_results.json"), "w") as fh:
            json.dump(data, fh, indent=1, default=str)
        log("merged ML results into verify_results.json")
    else:
        phase_data()
