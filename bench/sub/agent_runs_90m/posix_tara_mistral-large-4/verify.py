#!/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python
"""
verify.py -- Verify the key data-related findings of
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)
against the released Zenodo record 15611778 files in ./data/.

Run with:  /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
Every number reported in answer.md is computed here from the data files.

Sections:
  1. HDF5 structure vs Table 2 / README (shapes, dtypes), incl. read timing
  2. datetimes: recording period, 10-s non-overlapping windows, gaps, per-day counts
  3. noisy channels 59-61
  4. selected segment: 250 channels, 14,702-17,255 m (arithmetic, filename, attrs)
  5. fbands.csv vs Eq. (1) (100 log-spaced bands, N0=104, 49-51 & 98-100 Hz dropped)
  6. class balance at the 1,000 m threshold vs "22,347 vs 52,424"
  7. ship_info contents
  8. meteorological daily summary vs Section 4.3 ranges
  9. XGBoost baseline (Table 3) with day-wise 10-fold cross-validation
"""
import json
import os
import time
import zipfile
from collections import Counter

import h5py
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(BASE, "data", "dataset_sensor_range_1440_1690_0.h5")
MISC_ZIP = os.path.join(BASE, "data", "misc.zip")
SCRATCH = os.environ.get(
    "VERIFY_SCRATCH",
    "/lus/flare/projects/IOWarp/hyoklee/sub/agent_homes_90m/posix_tara_mistral-large-4/state/scratch/aurora-uan-0010/sess_a020fe3f386e",
)

RESULTS = {}


def report(key, **kw):
    RESULTS[key] = kw
    print(f"\n=== {key} ===", flush=True)
    for k, v in kw.items():
        print(f"  {k}: {v}", flush=True)


# ---------------------------------------------------------------- 1. structure
print("Opening", H5, flush=True)
t_open0 = time.time()
f = h5py.File(H5, "r")
t_open = time.time() - t_open0

struct = {}
struct["top_level_keys"] = list(f.keys())
for key in ("X", "y", "datetimes"):
    ds = f[key]
    struct[key] = {"shape": tuple(ds.shape), "dtype": str(ds.dtype)}
struct["X_chunks"] = f["X"].chunks
struct["X_compression"] = (f["X"].compression, f["X"].compression_opts)
struct["root_attrs"] = {k: str(v)[:200] for k, v in f.attrs.items()}
struct["X_attrs"] = {k: str(v)[:200] for k, v in f["X"].attrs.items()}
struct["ship_info_keys"] = list(f["ship_info"].keys())
for key in f["ship_info"].keys():
    ds = f["ship_info"][key]
    struct[f"ship_info/{key}"] = {"shape": tuple(ds.shape), "dtype": str(ds.dtype)}
struct["open_seconds"] = round(t_open, 2)
report("1. HDF5 structure", **struct)

# ------------------------------------------------------------- read everything
t0 = time.time()
X = f["X"][:]
t_X = time.time() - t0
t0 = time.time()
y = f["y"][:]
dt_raw = f["datetimes"][:]
beam = f["ship_info/beam"][:]
length = f["ship_info/length"][:]
stype = f["ship_info/type"][:]
t_rest = time.time() - t0
f.close()
file_bytes = os.path.getsize(H5)
report(
    "1b. read timing",
    file_bytes=file_bytes,
    file_GiB=round(file_bytes / 2**30, 3),
    X_decompressed_GB=round(X.nbytes / 1e9, 3),
    seconds_full_X_read=round(t_X, 1),
    seconds_y_datetimes_shipinfo=round(t_rest, 1),
    X_read_MB_per_s_decompressed=round(X.nbytes / 1e6 / t_X, 1),
    compressed_read_MB_per_s=round(file_bytes / 1e6 / t_X, 1),
)

# ------------------------------------------------------------------ 2. datetimes
dt = pd.to_datetime([v.decode("utf-8") for v in dt_raw], utc=True)
d = np.diff(dt.values).astype("timedelta64[s]").astype(int)
per_day = pd.Series(dt.date).value_counts().sort_index()
gap_counter = dict(Counter(d[d > 10].tolist()))
lt10_counter = dict(Counter(d[d < 10].tolist()))
report(
    "2. datetimes / recording period",
    n=len(dt),
    first=str(dt[0]),
    last=str(dt[-1]),
    monotonic_increasing=bool(dt.is_monotonic_increasing),
    span_days=round((dt[-1] - dt[0]).total_seconds() / 86400, 4),
    n_calendar_days=int(pd.Series(dt.date).nunique()),
    calendar_days_present=[str(x) for x in per_day.index],
    per_day_counts={str(k): int(v) for k, v in per_day.items()},
    full_10day_window_capacity=10 * 8640,
    diffs_total=len(d),
    diffs_exactly_10s=int((d == 10).sum()),
    diffs_lt_10s={int(k): int(v) for k, v in lt10_counter.items()},
    diffs_gt_10s={int(k): int(v) for k, v in gap_counter.items()},
    max_gap_s=int(d.max()),
    big_gap_resumes_at=str(dt[int(np.argmax(d)) + 1]),
    window_slots_in_span=int((dt[-1] - dt[0]).total_seconds() // 10) + 1,
    missing_slots_in_span=int((dt[-1] - dt[0]).total_seconds() // 10) + 1 - len(dt),
    sample_strings=[dt_raw[0].decode(), dt_raw[-1].decode()],
    datetimes_dtype="|S26",
)

# ------------------------------------------------------------ 3. noisy channels
ch59_62 = X[:, 59:62, :]
ch_mean = X.mean(axis=(0, 2))
report(
    "3. noisy channels 59-61",
    all_zero=bool(np.all(ch59_62 == 0)),
    max_abs=float(np.abs(ch59_62).max()),
    ch59_eq_ch60=bool(np.array_equal(X[:, 59, :], X[:, 60, :])),
    ch60_eq_ch61=bool(np.array_equal(X[:, 60, :], X[:, 61, :])),
    ch59_eq_ch61=bool(np.array_equal(X[:, 59, :], X[:, 61, :])),
    mean_ch59=float(ch_mean[59]),
    mean_ch60=float(ch_mean[60]),
    mean_ch61=float(ch_mean[61]),
    median_channel_mean=float(np.median(ch_mean)),
    min_channel_mean=float(ch_mean.min()),
    max_channel_mean=float(ch_mean.max()),
    channels_with_mean_zero=np.where(ch_mean == 0)[0].tolist(),
    X_min=float(X.min()),
    X_max=float(X.max()),
    X_all_nonnegative=bool((X >= 0).all()),
    X_nan=int(np.isnan(X).sum()),
    X_exact_zero_fraction=round(float((X == 0).mean()), 6),
)

# ------------------------------------------------- 4. segment / channel geometry
GAUGE = 10.21  # m, gauge length = channel spacing (paper Sec. 2.1 / README)
report(
    "4. selected segment arithmetic",
    n_channels=int(X.shape[1]),
    gauge_m=GAUGE,
    segment_span_250ch=round(250 * GAUGE, 2),
    segment_span_249_gaps=round(249 * GAUGE, 2),
    paper_range_14702_to_17255_diff=17255 - 14702,
    filename_sensor_range="1440-1690",
    filename_channel_span=1690 - 1440,
    ch1440_x_gauge_m=round(1440 * GAUGE, 1),
    ch1690_x_gauge_m=round(1690 * GAUGE, 1),
    paper_abstract_segment_m=2554,
    paper_body_and_readme_segment_m=2553,
    hdf5_has_channel_distance_attrs=bool(struct["X_attrs"]),
)

# ------------------------------------------------------------------- 5. fbands
z = zipfile.ZipFile(MISC_ZIP)
fb = pd.read_csv(z.open("misc/fbands.csv"), header=None)
lo = fb.iloc[:, 0].to_numpy(float)
hi = fb.iloc[:, 1].to_numpy(float)
N0, fmin, fmax = 104, 4.0, 100.0
edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
bands = [(edges[i], edges[i + 1]) for i in range(N0)]
ov = lambda b, a, c: b[0] < c and b[1] > a  # band b overlaps closed interval [a, c]?
dropped = [b for b in bands if ov(b, 49, 51) or ov(b, 98, 100)]
keep = [b for b in bands if not (ov(b, 49, 51) or ov(b, 98, 100))]
kl = np.array([b[0] for b in keep])
kh = np.array([b[1] for b in keep])
report(
    "5. fbands.csv vs Eq. (1)",
    fbands_rows=int(fb.shape[0]),
    fbands_first=[float(lo[0]), float(hi[0])],
    fbands_last=[float(lo[-1]), float(hi[-1])],
    Eq1_N0=N0,
    Eq1_bands_generated=N0,
    Eq1_dropped_bands=[[round(a, 4), round(c, 4)] for a, c in dropped],
    Eq1_kept=len(keep),
    max_abs_diff_lower=float(np.abs(kl - lo).max()),
    max_abs_diff_upper=float(np.abs(kh - hi).max()),
    retained_overlaps_49_51=bool(any(ov(b, 49, 51) for b in keep)),
    retained_overlaps_98_100=bool(any(ov(b, 98, 100) for b in keep)),
    fbands_min_edge=float(lo.min()),
    fbands_max_edge=float(hi.max()),
    readme_bandwidth_claim="4-98 Hz excluding 49-51 Hz",
)

# ------------------------------------------------------- 6. class balance, y
cnt_le = int((y <= 1000).sum())
# which threshold would give the paper's 22,347 "nearby" count?
uniq = np.unique(y)
counts = np.array([(y <= t).sum() for t in uniq])
idx = int(np.argmin(np.abs(counts - 22347)))
report(
    "6. y and class balance at 1,000 m",
    y_min=float(y.min()),
    y_max=float(y.max()),
    y_mean=round(float(y.mean()), 3),
    y_median=round(float(np.median(y)), 3),
    y_nan=int(np.isnan(y).sum()),
    n_y_le_1000=cnt_le,
    n_y_gt_1000=int((y > 1000).sum()),
    n_y_lt_1000=int((y < 1000).sum()),
    paper_claim="22,347 nearby vs 52,424 no-vessel-nearby at 1,000 m threshold",
    paper_sum=22347 + 52424,
    threshold_giving_22347=float(uniq[idx]),
    count_at_that_threshold=int(counts[idx]),
    frac_y_le_1000=round(cnt_le / len(y), 4),
)

# --------------------------------------------------------------- 7. ship_info
types = pd.Series([t.decode("utf-8") for t in stype])
type_counts = types.value_counts()
nan_len = int(np.isnan(length).sum())
nan_beam = int(np.isnan(beam).sum())
unk = types == "Unknown"
report(
    "7. ship_info",
    n_unique_types=int(types.nunique()),
    top_types={k: int(v) for k, v in type_counts.head(10).items()},
    n_type_Fishing_vessel_lower=int(type_counts.get("Fishing vessel", 0)),
    n_type_Fishing_Vessel_upper=int(type_counts.get("Fishing Vessel", 0)),
    length_min=float(np.nanmin(length)),
    length_max=float(np.nanmax(length)),
    length_nan=nan_len,
    beam_min=float(np.nanmin(beam)),
    beam_max=float(np.nanmax(beam)),
    beam_nan=nan_beam,
    n_type_Unknown=int(unk.sum()),
    nan_length_and_type_Unknown=int((np.isnan(length) & unk).sum()),
    nan_length_not_Unknown=int((np.isnan(length) & ~unk).sum()),
)

# ------------------------------------------------- 8. meteorological daily summary
met = pd.read_csv(z.open("misc/meteorological_daily_summary.csv"))
spec = [
    ("wave height", "waveHeight__sg", "[m]", (0.10, 1.31)),
    ("wave period", "wavePeriod__sg", "[s]", (1.95, 5.78)),
    ("wind speed", "windSpeed__sg", "[m/s]", (0.26, 9.46)),
    ("water temperature", "waterTemperature__noaa", "[°C]", (16.0, 21.21)),
    ("precipitation", "precipitation__noaa", "[mm/h]", (0.0, 0.54)),
    ("current speed", "currentSpeed__sg", "[m/s]", (0.0, 1.07)),
]
meteo = {"n_days": int(len(met)), "days": met["date [UTC]"].tolist(), "variables": {}}
for name, var, unit, paper in spec:
    cmin, cmax = f"{var}__min {unit}", f"{var}__max {unit}"
    gmin, gmax = float(met[cmin].min()), float(met[cmax].max())
    day_max = str(met.loc[met[cmax].idxmax(), "date [UTC]"])
    meteo["variables"][name] = {
        "global_min": gmin,
        "global_max": gmax,
        "paper_range": paper,
        "match": bool(abs(gmin - paper[0]) < 1e-9 and abs(gmax - paper[1]) < 1e-9),
        "day_of_max": day_max,
    }
meteo["days_with_precip_max_gt_0"] = met.loc[
    met["precipitation__noaa__max [mm/h]"] > 0, "date [UTC]"
].tolist()
report("8. meteorological daily summary vs Sec. 4.3", **meteo)

# ------------------------------------------- 9. XGBoost baseline, day-wise 10-fold CV
def xgb_baseline(X, y, dates, n_jobs=48):
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

    days = sorted(pd.unique(dates))
    configs = {
        "NC=250 all": list(range(250)),
        "NC=250 excl 59-61": [c for c in range(250) if c not in (59, 60, 61)],
        "NC=50 center (100-149)": list(range(100, 150)),
        "NC=50 first (0-49)": list(range(0, 50)),
        "NC=10 center (120-129)": list(range(120, 130)),
        "NC=10 first (0-9)": list(range(0, 10)),
    }
    y_bin = np.where(y <= 1000, 0, 1)  # class 0 = vessel closer than 1000 m (paper Sec. 4.4)
    out = {}
    for cfg_name, chans in configs.items():
        t0 = time.time()
        Xf = np.ascontiguousarray(X[:, chans, :].mean(axis=1))  # (n, 100)
        per_fold = {k: [] for k in ("acc", "f1_0", "f1_1", "f1_macro", "f1_weighted",
                                    "mae", "mae_below1000", "mae_below1000_nearmodel",
                                    "n_test", "n_test_below1000", "n_train_below1000")}
        pooled = {"y_true": [], "y_pred_bin": [], "y_pred_reg": [], "y_near": [], "pr_near": []}
        for day in days:
            te = dates == day
            tr = ~te
            clf = xgb.XGBClassifier(
                n_estimators=500, learning_rate=0.05, max_depth=10,
                objective="binary:logistic", tree_method="hist",
                n_jobs=n_jobs, random_state=0,
            )
            clf.fit(Xf[tr], y_bin[tr])
            pb = clf.predict(Xf[te])
            reg = xgb.XGBRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=10,
                objective="reg:squarederror", tree_method="hist",
                n_jobs=n_jobs, random_state=0,
            )
            reg.fit(Xf[tr], y[tr])
            pr = reg.predict(Xf[te])
            # variant: regressor trained only on below-1000 m samples (paper Sec. 4.1 "two cases")
            tr_near = tr & (y <= 1000)
            reg_near = xgb.XGBRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=10,
                objective="reg:squarederror", tree_method="hist",
                n_jobs=n_jobs, random_state=0,
            )
            reg_near.fit(Xf[tr_near], y[tr_near])
            pr_near = reg_near.predict(Xf[te])
            yt = y_bin[te]
            near = y[te] <= 1000
            per_fold["acc"].append(float(accuracy_score(yt, pb)))
            per_fold["f1_0"].append(float(f1_score(yt, pb, pos_label=0, zero_division=0)))
            per_fold["f1_1"].append(float(f1_score(yt, pb, pos_label=1, zero_division=0)))
            per_fold["f1_macro"].append(float(f1_score(yt, pb, average="macro", zero_division=0)))
            per_fold["f1_weighted"].append(float(f1_score(yt, pb, average="weighted", zero_division=0)))
            per_fold["mae"].append(float(mean_absolute_error(y[te], pr)))
            per_fold["mae_below1000"].append(float(mean_absolute_error(y[te][near], pr[near])) if near.any() else float("nan"))
            per_fold["mae_below1000_nearmodel"].append(float(mean_absolute_error(y[te][near], pr_near[near])) if near.any() else float("nan"))
            per_fold["n_test"].append(int(te.sum()))
            per_fold["n_test_below1000"].append(int(near.sum()))
            per_fold["n_train_below1000"].append(int(tr_near.sum()))
            pooled["y_true"].append(yt)
            pooled["y_pred_bin"].append(pb)
            pooled["y_pred_reg"].append(pr)
            pooled["y_near"].append(y[te][near])
            pooled["pr_near"].append(pr_near[near])
            print(f"  [{cfg_name}] fold {day}: acc={per_fold['acc'][-1]:.4f} "
                  f"f1w={per_fold['f1_weighted'][-1]:.4f} mae={per_fold['mae'][-1]:.1f} "
                  f"({time.time()-t0:.0f}s elapsed)", flush=True)
        yt_all = np.concatenate(pooled["y_true"])
        pb_all = np.concatenate(pooled["y_pred_bin"])
        pr_all = np.concatenate(pooled["y_pred_reg"])
        yn_all = np.concatenate(pooled["y_near"])
        pn_all = np.concatenate(pooled["pr_near"])
        y_all = y  # pooled in fold order == original order
        near_all = y_all <= 1000
        res = {
            "mean_over_folds": {k: round(float(np.nanmean(v)), 4) for k, v in per_fold.items() if k.startswith(("acc", "f1", "mae"))},
            "pooled": {
                "acc": round(float(accuracy_score(yt_all, pb_all)), 4),
                "f1_0": round(float(f1_score(yt_all, pb_all, pos_label=0, zero_division=0)), 4),
                "f1_1": round(float(f1_score(yt_all, pb_all, pos_label=1, zero_division=0)), 4),
                "f1_macro": round(float(f1_score(yt_all, pb_all, average="macro", zero_division=0)), 4),
                "f1_weighted": round(float(f1_score(yt_all, pb_all, average="weighted", zero_division=0)), 4),
                "mae": round(float(mean_absolute_error(y_all, pr_all)), 2),
                "mae_below1000": round(float(mean_absolute_error(y_all[near_all], pr_all[near_all])), 2),
                "mae_below1000_nearmodel": round(float(mean_absolute_error(yn_all, pn_all)), 2),
            },
            "seconds": round(time.time() - t0, 1),
        }
        out[cfg_name] = res
        print(f"  [{cfg_name}] DONE in {res['seconds']}s -> {json.dumps(res)}", flush=True)
        del Xf
    return out


dates = np.array([d.date() for d in dt])
t0 = time.time()
xgb_res = xgb_baseline(X, y, dates)
report("9. XGBoost day-wise 10-fold CV (lr=0.05, depth=10, 500 rounds)",
       table3_paper={
           "NC=10": {"acc": 87.38, "f1_global": 87.01, "f1_0": 78.54, "f1_1": 91.06, "mae": 979.84, "mae_below1000": 196.89},
           "NC=50": {"acc": 89.23, "f1_global": 88.99, "f1_0": 82.11, "f1_1": 92.29, "mae": 882.79, "mae_below1000": 191.33},
           "NC=250": {"acc": 89.58, "f1_global": 89.43, "f1_0": 83.10, "f1_1": 92.47, "mae": 829.90, "mae_below1000": 171.01},
       },
       total_seconds=round(time.time() - t0, 1),
       **{k: v for k, v in xgb_res.items()})

# --------------------------------------------------------------------- dump JSON
os.makedirs(SCRATCH, exist_ok=True)
with open(os.path.join(SCRATCH, "verification_results.json"), "w") as fh:
    json.dump(RESULTS, fh, indent=2, default=str)
print("\nDone. Results dumped to", os.path.join(SCRATCH, "verification_results.json"), flush=True)
