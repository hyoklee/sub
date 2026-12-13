#!/usr/bin/env python3
"""
verify.py — Independent verification of the Marlinks-NS DAS dataset paper
(Ramirez-Torres et al., arXiv:2607.28306) against the released Zenodo files.

Inputs (read-only):
  data/dataset_sensor_range_1440_1690_0.h5   (the released HDF5 file)
  data/README.md                              (dataset documentation)
  misc extracted from data/misc.zip           (fbands.csv, meteorological_daily_summary.csv)
  paper text: paper.txt

Outputs:
  verify_results.json   (machine-readable results of every check)
  printed summary to stdout

Usage:
  /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py [--skip-ml] [--quick-ml]

Machine: 104 cores / ~1 TB RAM. The ML section loads the full 14.95 GB X array,
builds three blocked-average feature matrices (NC = 10, 50, 250 channels), and
runs day-wise 10-fold cross-validation with XGBoost, exactly as described in
Section 4.1/4.4 of the paper. This takes on the order of ~20-40 minutes.
"""
import argparse, json, os, re, sys, time, math
import numpy as np
import h5py
import pandas as pd

T_START = time.time()
WS = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_minerva_inkling-2-small'
H5 = os.path.join(WS, 'data', 'dataset_sensor_range_1440_1690_0.h5')
MISC = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_homes/posix_minerva_inkling-2-small/state/scratch/aurora-uan-0010/sess_4785c4ef7ddf/extracted/misc'
FBANDS = os.path.join(MISC, 'fbands.csv')
METCSV = os.path.join(MISC, 'meteorological_daily_summary.csv')

RESULTS = {}
def note(key, value):
    RESULTS[key] = value
    print(f'[{key}] {json.dumps(value, default=str)[:2000]}')

def sec(t0):
    return round(time.time() - t0, 1)

# ---------------------------------------------------------------- structural
t0 = time.time()
with h5py.File(H5, 'r') as f:
    keys = list(f.keys())
    X_shape = f['X'].shape; X_dtype = str(f['X'].dtype); X_chunks = f['X'].chunks
    y_shape = f['y'].shape; y_dtype = str(f['y'].dtype)
    dt_shape = f['datetimes'].shape; dt_dtype = str(f['datetimes'].dtype)
    si_keys = list(f['ship_info'].keys())
    si = {k: (f['ship_info'][k].shape, str(f['ship_info'][k].dtype)) for k in si_keys}
    attr = {k: dict(f[k].attrs) for k in keys}
note('hdf5_structure', dict(keys=keys, X_shape=list(X_shape), X_dtype=X_dtype,
                            X_chunks=list(X_chunks), y_shape=list(y_shape), y_dtype=y_dtype,
                            datetimes_shape=list(dt_shape), datetimes_dtype=dt_dtype,
                            ship_info=si, attrs={k: str(v) for k, v in attr.items()}))

# ------------------------------------------------------- small arrays first
t0 = time.time()
with h5py.File(H5, 'r') as f:
    y = f['y'][:]
    raw_dt = [d.decode() for d in f['datetimes'][:]]
    si_type = f['ship_info/type'][:]
    si_len = f['ship_info/length'][:].astype(np.float64)
    si_beam = f['ship_info/beam'][:].astype(np.float64)
read_small_s = sec(t0)
print(f'read small arrays in {read_small_s}s')

# ------------------------------------------------------------- datetimes
t0 = time.time()
fmt_ok = all(re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00', s) for s in raw_dt)
dts = pd.to_datetime(pd.Series(raw_dt), utc=True, format='%Y-%m-%d %H:%M:%S%z')
dsec = dts.diff().dropna().dt.total_seconds()
delta_counts = {str(int(k)): int(v) for k, v in dsec.value_counts().sort_index().items()}
per_day = {str(d): int(n) for d, n in dts.dt.date.value_counts().sort_index().items()}
total_span_s = (dts.max() - dts.min()).total_seconds()
note('datetimes', dict(format_matches_paper=bool(fmt_ok), n=int(len(dts)),
                       monotonic=bool(dts.is_monotonic_increasing), duplicates=int(dts.duplicated().sum()),
                       first=str(dts.min()), last=str(dts.max()), n_days=int(dts.dt.date.nunique()),
                       span_days=round(total_span_s/86400, 3),
                       delta_seconds_counts=delta_counts,
                       non_10s_deltas=int((dsec != 10).sum()),
                       deltas_under_10s=int((dsec < 10).sum()),
                       deltas_over_10s=int((dsec > 10).sum()),
                       per_day_counts=per_day,
                       largest_gap_s=float(dsec.max()),
                       largest_gap_end=str(dts[dsec.idxmax()]),
                       expected_windows_dense=int(np.floor(total_span_s/10)) + 1,
                       missing_vs_dense_grid=int(np.floor(total_span_s/10) + 1 - len(dts)),
                       seconds_mod_10=sorted(set(int(s) for s in dts.dt.second % 10))))

# ---------------------------------------------------------- y and classes
t0 = time.time()
y_stats = dict(n=int(y.shape[0]), min=float(y.min()), max=float(y.max()),
               mean=float(y.mean()), median=float(np.median(y)),
               nan=int(np.isnan(y).sum()), negative=int((y < 0).sum()))
n1000_le = int((y <= 1000).sum()); n1000_gt = int((y > 1000).sum())
# what threshold would give the paper's 22347?
sorted_y = np.sort(y)
thresh_for_22347 = float(sorted_y[22347 - 1])
# weighted-F1 consistency check of the paper's Table 3 (class0=near, class1=far)
f1_0, f1_1 = 0.8310, 0.9247
w_data = (n1000_le*f1_0 + n1000_gt*f1_1) / len(y)
w_paper = (22347*f1_0 + 52424*f1_1) / 74771
note('y_and_classes', dict(y_stats,
                           le_1000=n1000_le, gt_1000=n1000_gt,
                           paper_claim_near_far=[22347, 52424],
                           count_for_22347_threshold=thresh_for_22347,
                           weighted_F1_with_data_counts=round(w_data*100, 2),
                           weighted_F1_with_paper_counts=round(w_paper*100, 2),
                           per_fold_counts={str(d): int((dts.dt.date == d).sum()) for d in sorted(set(dts.dt.date))}))

# ------------------------------------------------------ ship_info stats
t0 = time.time()
note('ship_info', dict(
    n_types=int(len(np.unique(si_type))),
    type_counts={k: int(v) for k, v in pd.Series(si_type.astype(str)).value_counts().items()},
    length_min=float(np.nanmin(si_len)), length_max=float(np.nanmax(si_len)),
    length_mean=float(np.nanmean(si_len)), length_nan=int(np.isnan(si_len).sum()),
    beam_min=float(np.nanmin(si_beam)), beam_max=float(np.nanmax(si_beam)),
    beam_mean=float(np.nanmean(si_beam)), beam_nan=int(np.isnan(si_beam).sum()),
    zero_length=int((si_len == 0).sum()), zero_beam=int((si_beam == 0).sum())))

# ------------------------------------------------------------ fbands.csv
t0 = time.time()
fb = pd.read_csv(FBANDS, header=None, names=['lo', 'hi'])
N0, fmin, fmax = 104, 4.0, 100.0
edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
bands = [(edges[i], edges[i + 1]) for i in range(N0)]
def overlaps(a, b, lo, hi): return a < hi and b > lo
dropped = [(i, a, b) for i, (a, b) in enumerate(bands) if overlaps(a, b, 49, 51) or overlaps(a, b, 98, 100)]
kept = [(a, b) for i, (a, b) in enumerate(bands) if i not in [d[0] for d in dropped]]
match = len(kept) == len(fb) and all(np.isclose(a, r.lo, rtol=1e-12, atol=0) and np.isclose(b, r.hi, rtol=1e-12, atol=0) for (a, b), r in zip(kept, fb.itertuples()))
ratio = fb['hi'].values / fb['lo'].values
note('fbands', dict(n_rows=int(len(fb)), eq1_N0=N0, eq1_bands=len(bands),
                    dropped_bands=[(int(i), float(a), float(b)) for i, a, b in dropped],
                    n_kept=len(kept), exact_match_eq1_minus_dropped=bool(match),
                    first_band=[float(fb['lo'].iloc[0]), float(fb['hi'].iloc[0])],
                    last_band=[float(fb['lo'].iloc[-1]), float(fb['hi'].iloc[-1])],
                    min_lo=float(fb['lo'].min()), max_hi=float(fb['hi'].max()),
                    constant_ratio=float(ratio.mean()), ratio_std=float(ratio.std()),
                    expected_ratio=(fmax/fmin)**(1/N0)))

# --------------------------------------------- meteorological summary CSV
t0 = time.time()
met = pd.read_csv(METCSV)
ranges = {}
for col in met.columns:
    if col == 'date [UTC]':
        continue
    base = col.split('__')[0]
    ranges.setdefault(base, [np.inf, -np.inf])
    ranges[base][0] = min(ranges[base][0], float(met[col].min()))
    ranges[base][1] = max(ranges[base][1], float(met[col].max()))
note('meteo', dict(n_days=int(len(met)), dates=list(met['date [UTC]']),
                   ranges={k: [round(v[0], 4), round(v[1], 4)] for k, v in ranges.items()},
                   per_day=met.to_dict(orient='records')))

# paper claims (Section 4.3)
paper_meteo = {'waveHeight': (0.10, 1.31), 'wavePeriod': (1.95, 5.78), 'windSpeed': (0.26, 9.46),
               'waterTemperature': (16.0, 21.21), 'precipitation': (0.0, 0.54), 'currentSpeed': (0.0, 1.07)}
meteo_check = {k: dict(paper=v, data=ranges[k], match=bool(abs(v[0]-ranges[k][0]) < 1e-9 and abs(v[1]-ranges[k][1]) < 1e-9)) for k, v in paper_meteo.items()}
note('meteo_vs_paper', meteo_check)
# daily extrema locations claimed in paper
wh = met['waveHeight__sg__max [m]']; ws = met['windSpeed__sg__max [m/s]']; wt = met['waterTemperature__noaa__max [°C]']; wp = met['wavePeriod__sg__max [s]']
note('meteo_peak_days', dict(max_waveHeight_day=str(met.loc[wh.idxmax(), 'date [UTC]']),
                             max_windSpeed_day=str(met.loc[ws.idxmax(), 'date [UTC]']),
                             max_waterTemp_day=str(met.loc[wt.idxmax(), 'date [UTC]']),
                             max_wavePeriod_day=str(met.loc[wp.idxmax(), 'date [UTC]'])))

print('metadata/simple checks done in', sec(T_START), 's')

# ------------------------------------------------- X: noisy channels etc.
t0 = time.time()
with h5py.File(H5, 'r') as f:
    X = f['X'][:]
print(f'X loaded in {sec(t0)}s (shape {X.shape}, {X.nbytes/1e9:.2f} GB)')
t_load_X = sec(t0)
t0 = time.time()
noisy = {}
for ch in (59, 60, 61):
    col = X[:, ch, :]
    nz = np.count_nonzero(col)
    nz_windows = int(np.count_nonzero(np.abs(col).sum(axis=1)))
    noisy[ch] = dict(nonzero_entries=int(nz), nonzero_windows=nz_windows,
                     absmax=float(np.abs(col).max()), abs_sum=float(np.abs(col).sum()),
                     all_zero=bool(nz == 0))
exact_equal = bool(np.array_equal(X[:, 59], X[:, 60]) and np.array_equal(X[:, 59], X[:, 61]))
print('checked noisy channels in', sec(t0), 's')
t0 = time.time()
nan_count = int(np.isnan(X).sum()); inf_count = int(np.isinf(X).sum())
x_min = float(X.min()); x_max = float(X.max())
print('nan/inf scan in', sec(t0), 's')
ch_absmax = np.abs(X).max(axis=(0, 2))
zero_channels = np.where(ch_absmax == 0)[0].tolist()
note('X_checks', dict(all_zero_channels=zero_channels, noisy=noisy,
                      noisy_channels_identical=exact_equal,
                      nan=nan_count, inf=inf_count, x_min=x_min, x_max=x_max,
                      load_seconds=t_load_X,
                      duplicate_group=[59, 60, 61]))
RESULTS['total_seconds_before_ml'] = sec(T_START)

# ---- module-level ML worker (must be top-level for multiprocessing pickling)
ML = {}

def _eval_fold(args):
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    fold_i, mode = args
    feats = ML['feats']; y_cls = ML['y_cls']; y = ML['y']
    sample_day = ML['sample_day']; day_list = ML['day_list']
    te = sample_day == fold_i; tr = ~te
    out = {}
    for NC in (10, 50, 250):
        Ftr = feats[mode][NC][tr]; Fte = feats[mode][NC][te]
        clf = xgb.XGBClassifier(objective='binary:logistic', learning_rate=0.05,
                                max_depth=10, n_estimators=500, tree_method='hist',
                                n_jobs=8, random_state=42)
        clf.fit(Ftr, y_cls[tr])
        pred = clf.predict(Fte)
        reg = xgb.XGBRegressor(objective='reg:squarederror', learning_rate=0.05,
                               max_depth=10, n_estimators=500, tree_method='hist',
                               n_jobs=8, random_state=42)
        reg.fit(Ftr, y[tr])
        ypred = reg.predict(Fte)
        out[NC] = dict(
            test_day=str(day_list[fold_i]), n_test=int(te.sum()),
            y_true_cls=y_cls[te].tolist(), y_pred_cls=pred.tolist(),
            y_true=y[te].tolist(), y_pred=ypred.tolist())
    return fold_i, mode, out


def run_ml():
    import multiprocessing as mp
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

    day_list = np.array(sorted(set(dts.dt.date)))
    day_index = {d: i for i, d in enumerate(day_list)}
    sample_day = np.array([day_index[d] for d in dts.dt.date])

    NOISY = [59, 60, 61]
    keep_mask = np.ones(250, dtype=bool); keep_mask[NOISY] = False

    def build_features(mode):
        feats = {}
        for NC in (10, 50, 250):
            nb = 250 // NC
            F = np.empty((X.shape[0], nb * 100), dtype=np.float32)
            for b in range(nb):
                sl = slice(b * NC, (b + 1) * NC)
                blk = X[:, sl, :]
                if mode == 'excl':
                    m = keep_mask[sl]
                    F[:, b*100:(b+1)*100] = blk[:, m, :].mean(axis=1).astype(np.float32)
                else:
                    F[:, b*100:(b+1)*100] = blk.mean(axis=1).astype(np.float32)
            feats[NC] = F
            print(f'features NC={NC} mode={mode} built {F.shape}', flush=True)
        return feats

    feats = {mode: build_features(mode) for mode in ('excl', 'incl')}

    y_cls = (y > 1000).astype(np.int64)  # class 0 = vessel <=1000 m ('closer'), class 1 = farther

    ML.update(feats=feats, y_cls=y_cls, y=y, sample_day=sample_day, day_list=day_list)

    ctx = mp.get_context('fork')
    jobs = [(i, mode) for mode in ('excl', 'incl') for i in range(10)]
    results = {mode: {} for mode in ('excl', 'incl')}
    with ctx.Pool(processes=10) as pool:
        for fold_i, mode, out in pool.imap_unordered(_eval_fold, jobs):
            results[mode][fold_i] = out
            print(f'done mode={mode} fold={fold_i}', flush=True)

    ml = {}
    for mode in ('excl', 'incl'):
        per_nc = {}
        for NC in (10, 50, 250):
            folds = [results[mode][i][NC] for i in range(10)]
            ytc = np.concatenate([np.array(f['y_true_cls']) for f in folds])
            ypc = np.concatenate([np.array(f['y_pred_cls']) for f in folds])
            yt = np.concatenate([np.array(f['y_true']) for f in folds])
            yp = np.concatenate([np.array(f['y_pred']) for f in folds])
            below = yt <= 1000
            f1 = f1_score(ytc, ypc, average=None, labels=[0, 1], zero_division=0)
            pooled = dict(
                accuracy=float(accuracy_score(ytc, ypc)),
                f1_class0=float(f1[0]), f1_class1=float(f1[1]),
                f1_weighted=float(f1_score(ytc, ypc, average='weighted', zero_division=0)),
                f1_macro=float(f1_score(ytc, ypc, average='macro', zero_division=0)),
                mae=float(mean_absolute_error(yt, yp)),
                mae_below1000=float(mean_absolute_error(yt[below], yp[below])),
                n_below1000=int(below.sum()))
            fold_metrics = []
            for f in folds:
                fts = np.array(f['y_true_cls']); fps = np.array(f['y_pred_cls'])
                fyt = np.array(f['y_true']); fyp = np.array(f['y_pred'])
                fb = fyt <= 1000
                ff1 = f1_score(fts, fps, average=None, labels=[0, 1], zero_division=0)
                fold_metrics.append(dict(
                    test_day=f['test_day'], n_test=f['n_test'],
                    accuracy=float(accuracy_score(fts, fps)),
                    f1_class0=float(ff1[0]), f1_class1=float(ff1[1]),
                    f1_weighted=float(f1_score(fts, fps, average='weighted', zero_division=0)),
                    f1_macro=float(f1_score(fts, fps, average='macro', zero_division=0)),
                    mae=float(mean_absolute_error(fyt, fyp)),
                    mae_below1000=float(mean_absolute_error(fyt[fb], fyp[fb])) if fb.any() else float('nan')))
            fold_mean = {k: float(np.mean([m[k] for m in fold_metrics]))
                         for k in ['accuracy', 'f1_class0', 'f1_class1', 'f1_weighted', 'f1_macro', 'mae', 'mae_below1000']}
            per_nc[str(NC)] = dict(pooled=pooled, fold_mean=fold_mean, folds=fold_metrics)
        ml[mode] = per_nc
    return ml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-ml', action='store_true')
    args = ap.parse_args()
    if not args.skip_ml:
        RESULTS['ml'] = run_ml()
    RESULTS['total_seconds'] = sec(T_START)
    out = os.path.join(WS, 'verify_results.json')
    with open(out, 'w') as fh:
        json.dump(RESULTS, fh, indent=2, default=str)
    print('WROTE', out, 'total %.1f s' % RESULTS['total_seconds'])

if __name__ == '__main__':
    main()
