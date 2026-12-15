#!/usr/bin/env python
"""
Verification of the Marlinks-NS DAS dataset (Zenodo 15611778) against the claims in
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in
Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306).

Reads the local files only (data/ directory of this workspace). Prints a JSON
summary at the end and writes it to verify_results.json.
"""
import json, time, sys, os, argparse
import h5py
import numpy as np
import pandas as pd

_ap = argparse.ArgumentParser()
_ap.add_argument('--skip-ml', action='store_true', help='only run the data checks, skip the XGBoost day-wise CV')
_ap.add_argument('--configs', default='250_all,50_center_100_149,10_center_120_129,247_excl_59_61,50_first_0_49,10_first_0_9')
_ml_args, _ = _ap.parse_known_args()

T0 = time.time()
WS = os.path.dirname(os.path.abspath(__file__))
H5 = os.path.join(WS, 'data', 'dataset_sensor_range_1440_1690_0.h5')
F_RESULTS = os.path.join(WS, 'verify_results.json')
results = {}
def rec(key, value):
    results[key] = value
    print(f"[{time.time()-T0:7.1f}s] {key}: {json.dumps(value, default=str)[:2000]}", flush=True)

# ---------- 1. HDF5 structure ----------
with h5py.File(H5, 'r') as f:
    struct = {}
    def walk(name, obj):
        if isinstance(obj, h5py.Dataset):
            struct[name] = {'shape': list(obj.shape), 'dtype': str(obj.dtype)}
    f.visititems(walk)
    rec('hdf5_structure', struct)
    shapes_ok = (struct['X']['shape'] == [74771, 250, 100] and struct['y']['shape'] == [74771]
                 and struct['datetimes']['shape'] == [74771]
                 and struct['ship_info/type']['shape'] == [74771]
                 and struct['ship_info/length']['shape'] == [74771]
                 and struct['ship_info/beam']['shape'] == [74771])
    rec('shapes_match_paper_table2', shapes_ok)

    # ---------- 2. datetimes ----------
    dt_raw = f['datetimes'][:]
    dt = pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in dt_raw], utc=True)
    s = pd.Series(dt)
    uniq_days = sorted(set(d.date().isoformat() for d in dt))
    per_day = s.dt.date.value_counts().sort_index()
    per_day = {str(k): int(v) for k, v in per_day.items()}
    diffs = s.diff().dt.total_seconds().dropna()
    counts = {str(int(k)): int(v) for k, v in diffs.value_counts().sort_index().items()}
    rec('datetime_dtype', str(dt_raw.dtype))
    rec('datetime_sample_first', str(dt[0]))
    rec('datetime_first', str(dt[0]))
    rec('datetime_last', str(dt[-1]))
    rec('n_unique_timestamps', int(s.nunique()))
    rec('monotonic_nondecreasing', bool(s.is_monotonic_increasing))
    rec('unique_days', uniq_days)
    rec('n_unique_days', len(uniq_days))
    rec('per_day_counts', per_day)
    rec('diff_seconds_counts', counts)
    rec('n_windows_span_days', (dt[-1]-dt[0]).total_seconds()/86400)
    rec('total_windows', len(dt))
    # format check against %Y-%m-%d %H:%M:%S%z
    fmt_ok = all(True for _ in [0])
    try:
        parsed = pd.to_datetime([v.decode() for v in dt_raw[:100]], format='%Y-%m-%d %H:%M:%S%z', utc=True)
        fmt_ok = True
    except Exception:
        fmt_ok = False
    rec('format_matches_strftime_%Y-%m-%d_%H:%M:%S%z', bool(fmt_ok))
    # gaps
    diff_vals = diffs.to_numpy()
    pos = np.where(diff_vals != 10.0)[0]  # position j -> dt[j+1] - dt[j]
    gap_rows = [(str(dt[j]), str(dt[j+1]), float(diff_vals[j])) for j in pos]
    rec('non_10s_spacing_events', {'n_total': int(len(pos)),
                                   'n_7s': int((diff_vals == 7.0).sum()),
                                   'n_9s': int((diff_vals == 9.0).sum()),
                                   'n_11s': int((diff_vals == 11.0).sum()),
                                   'n_19s': int((diff_vals == 19.0).sum()),
                                   'n_20s': int((diff_vals == 20.0).sum()),
                                   'n_21s': int((diff_vals == 21.0).sum()),
                                   'n_24s': int((diff_vals == 24.0).sum()),
                                   'n_53s': int((diff_vals == 53.0).sum()),
                                   'n_other': int(((diff_vals != 10.0) & ~np.isin(diff_vals, [7,9,11,19,20,21,24,53])).sum()),
                                   'largest_gaps': sorted(gap_rows, key=lambda x: -x[2])[:5]})

    # ---------- 3. y ----------
    y = f['y'][:]
    rec('y_dtype', str(y.dtype))
    rec('y_min', float(y.min())); rec('y_max', float(y.max()))
    rec('y_mean', float(y.mean())); rec('y_median', float(np.median(y)))
    rec('y_n_nan', int(np.isnan(y).sum())); rec('y_n_negative', int((y < 0).sum()))
    rec('y_n_le_1000', int((y <= 1000).sum()))
    rec('y_frac_le_1000', float((y <= 1000).mean()))
    rec('y_frac_le_500', float((y <= 500).mean()))
    rec('y_frac_le_2000', float((y <= 2000).mean()))
    rec('y_frac_le_3000', float((y <= 3000).mean()))

    # ---------- 4. ship_info ----------
    ship = {k: f[f'ship_info/{k}'][:] for k in f['ship_info'].keys()}
    rec('ship_info_keys', list(ship.keys()))
    for k, v in ship.items():
        if v.dtype.kind == 'S':
            vals, counts = np.unique(v, return_counts=True)
            order = np.argsort(-counts)
            rec(f'ship_info_{k}_n_unique', int(len(vals)))
            rec(f'ship_info_{k}_top', {str(vals[i].decode()): int(counts[i]) for i in order[:15]})
            rec(f'ship_info_{k}_n_empty', int((v == b'').sum()))
        else:
            vf = v.astype(np.float64)
            rec(f'ship_info_{k}_min', float(np.nanmin(vf)) if not np.isnan(vf).all() else None)
            rec(f'ship_info_{k}_max', float(np.nanmax(vf)) if not np.isnan(vf).all() else None)
            rec(f'ship_info_{k}_n_nan', int(np.isnan(vf).sum()))
            rec(f'ship_info_{k}_mean', float(np.nanmean(vf)))

    # ---------- 5. X pass 1: stats, noisy channels ----------
    t_read = time.time()
    X = f['X'][:]  # ~14 GB into RAM
    rec('X_load_seconds', time.time() - t_read)
    rec('X_dtype', str(X.dtype))
    rec('X_shape', list(X.shape))
    rec('X_min', float(X.min()))
    rec('X_max', float(X.max()))
    rec('X_n_nan', int(np.isnan(X).sum()))
    rec('X_n_inf', int(np.isinf(X).sum()))
    zero_frac = (X == 0).mean(axis=(0,))
    all_zero_channels = np.where((X == 0).all(axis=(0)).all(axis=-1) if False else (X == 0).all(axis=(0, 2)))[0]
    rec('X_all_zero_channels', [int(c) for c in all_zero_channels])
    rec('X_zero_fraction_per_channel_minmax', [float(zero_frac.min()), float(zero_frac.max())])
    ch_stats = []
    for c in range(250):
        ch_stats.append((c, float(X[:, c, :].max()), float((X[:, c, :] == 0).mean())))
    # check channels 59,60,61 exactly zero + detailed analysis
    for c in [59, 60, 61]:
        rec(f'X_channel_{c}_all_zero', bool((X[:, c, :] == 0).all()))
    nz59 = np.nonzero((X[:, 59, :] != 0).any(axis=1))[0]
    rec('X_ch59_nonzero_windows', int(len(nz59)))
    rec('X_ch59_nonzero_window_fraction', float(len(nz59) / X.shape[0]))
    rec('X_ch59_nonzero_entries', int(np.count_nonzero(X[:, 59, :])))
    rec('X_ch60_eq_ch59', bool(np.array_equal(X[:, 59], X[:, 60])))
    rec('X_ch61_eq_ch59', bool(np.array_equal(X[:, 59], X[:, 61])))
    rec('X_ch59_nonzero_first_last', [str(d for d in [0])][0] if False else [str(pd.Timestamp(dt[nz59[0]])), str(pd.Timestamp(dt[nz59[-1]]))])
    for c in [59, 60, 61]:
        rec(f'X_channel_{c}_nonzero_max', float(X[:, c, :].max()))
    # all other channels: any zeros at all?
    other_min_zero_frac = float(min((X[:, c, :] == 0).mean() for c in range(250) if c not in (59, 60, 61)))
    rec('X_other_channels_min_zero_fraction', other_min_zero_frac)
    print('X pass 1 done', time.time() - T0, flush=True)

    # features: mean over channels for several NC settings
    feats = {}
    feats['250_all'] = X.mean(axis=1, dtype=np.float64)
    feats['247_excl_59_61'] = np.delete(X, [59, 60, 61], axis=1).mean(axis=1, dtype=np.float64)
    feats['50_center_100_149'] = X[:, 100:150, :].mean(axis=1, dtype=np.float64)
    feats['10_center_120_129'] = X[:, 120:130, :].mean(axis=1, dtype=np.float64)
    feats['10_first_0_9'] = X[:, 0:10, :].mean(axis=1, dtype=np.float64)
    feats['50_first_0_49'] = X[:, 0:50, :].mean(axis=1, dtype=np.float64)
    # cumulative channel-energy distribution for context
    chan_energy = X.sum(axis=(0, 2))
    rec('X_channel_energy_min_max', [float(chan_energy.min()), float(chan_energy.max())])
    del X
    for k, v in feats.items():
        feats[k] = v.astype(np.float32)
    np.savez(os.path.join(WS, 'features.npz'), **feats)
    np.save(os.path.join(WS, 'y_labels.npy'), y)
    print('features saved', time.time() - T0, flush=True)

# ---------- 6. fbands.csv vs Eq (1) ----------
fbands = np.loadtxt(os.path.join(WS, 'data', '..', 'data', 'fbands.csv'), delimiter=',') if False else None
import zipfile
with zipfile.ZipFile(os.path.join(WS, 'data', 'misc.zip')) as zf:
    with zf.open('misc/fbands.csv') as fh:
        fbands = np.loadtxt(fh, delimiter=',')
N0 = 104
fmin, fmax = 4.0, 100.0
edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
bands = np.column_stack([edges[:-1], edges[1:]])
# bands overlapping [49,51]
def overlaps(lo, hi, a, b):
    return lo < b and hi > a
mask_49_51 = np.array([overlaps(lo, hi, 49.0, 51.0) for lo, hi in bands])
mask_98_100 = np.array([overlaps(lo, hi, 98.0, 100.0) for lo, hi in bands])
exclude = mask_49_51 | (np.arange(N0) == np.where(mask_98_100)[0].max())  # all [49,51] overlappers + highest overlapping [98,100]
kept = bands[~exclude]
rec('fbands_csv_shape', list(fbands.shape))
rec('eq1_edges_first8', edges[:8].tolist())
rec('eq1_edges_last4', edges[-4:].tolist())
rec('fbands_csv_first3', fbands[:3].tolist())
rec('fbands_csv_last3', fbands[-3:].tolist())
rec('eq1_n_bands_overlapping_49_51', int(mask_49_51.sum()))
rec('eq1_n_bands_overlapping_98_100', int(mask_98_100.sum()))
rec('eq1_kept_bands', int((~exclude).sum()))
rec('fbands_matches_eq1_after_exclusion', bool(kept.shape == fbands.shape and np.allclose(kept, fbands, rtol=1e-9, atol=1e-12)))
if kept.shape == fbands.shape:
    rec('fbands_max_abs_diff', float(np.abs(kept - fbands).max()))

# ---------- 7. meteorological CSV vs Section 4.3 ----------
import zipfile
with zipfile.ZipFile(os.path.join(WS, 'data', 'misc.zip')) as zf:
    with zf.open('misc/meteorological_daily_summary.csv') as fh:
        met = pd.read_csv(fh)
env = {}
cols = list(met.columns)
print('meteo columns:', cols)
for key, (mn, mx) in {
    'wave_height': ('waveHeight__sg__min [m]','waveHeight__sg__max [m]'),
    'wave_period': ('wavePeriod__sg__min [s]','wavePeriod__sg__max [s]'),
    'wind_speed': ('windSpeed__sg__min [m/s]','windSpeed__sg__max [m/s]'),
    'water_temp': ('waterTemperature__noaa__min [°C]','waterTemperature__noaa__max [°C]'),
    'precipitation': ('precipitation__noaa__min [mm/h]','precipitation__noaa__max [mm/h]'),
    'current_speed': ('currentSpeed__sg__min [m/s]','currentSpeed__sg__max [m/s]'),
}.items():
    env[key+'_min'] = float(met[mn].min())
    env[key+'_max'] = float(met[mx].max())
met['date'] = met['date [UTC]']
rec('meteo_overall_ranges', env)
rec('meteo_days', met['date'].tolist())
rec('meteo_max_wave_height_day', str(met.loc[met['waveHeight__sg__max [m]'].idxmax(), 'date']))
rec('meteo_max_wind_day', str(met.loc[met['windSpeed__sg__max [m/s]'].idxmax(), 'date']))
rec('meteo_max_water_temp_day', str(met.loc[met['waterTemperature__noaa__max [°C]'].idxmax(), 'date']))
rec('meteo_max_wave_period_day', str(met.loc[met['wavePeriod__sg__max [s]'].idxmax(), 'date']))
rec('meteo_precip_nonzero_days', int((met['precipitation__noaa__max [mm/h]'] > 0).sum()))

# ---------- 8. cable geometry ----------
rec('geometry', {
    '1440*10.21': 1440*10.21, '1690*10.21': 1690*10.21,
    'channel_span_m': (1690-1440)*10.21, 'n_channels': 1690-1440,
    '17255-14702': 17255-14702, '250*10.21': 250*10.21,
    'channel_1565_m': 1565*10.21,
})


# ---------- 9. XGBoost day-wise 10-fold CV (Table 3 of the paper) ----------
if not _ml_args.skip_ml:
    from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
    from xgboost import XGBClassifier, XGBRegressor
    ycls = (y > 1000).astype(int)  # class 0 = vessel near (<=1000 m), class 1 = far
    day_of = pd.Series(dt).dt.date.to_numpy()
    day_list = sorted(set(day_of))
    ml_results = {}
    for cfg in _ml_args.configs.split(','):
        Xc = np.load(os.path.join(WS, 'features.npz'))[cfg].astype(np.float32)
        fold_rows = []
        for day in day_list:
            te = day_of == day
            tr = ~te
            clf = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10,
                                objective='binary:logistic', n_jobs=96, random_state=0,
                                tree_method='hist', eval_metric='logloss')
            clf.fit(Xc[tr], ycls[tr])
            pred = clf.predict(Xc[te])
            yte = ycls[te]
            f1_pc = f1_score(yte, pred, average=None, labels=[0, 1])
            reg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=10,
                               objective='reg:squarederror', n_jobs=96, random_state=0,
                               tree_method='hist')
            reg.fit(Xc[tr], y[tr])
            ypred = reg.predict(Xc[te])
            mae_all = mean_absolute_error(y[te], ypred)
            mask = y[te] < 1000
            mae_1000 = mean_absolute_error(y[te][mask], ypred[mask]) if mask.any() else float('nan')
            fold_rows.append({'day': str(day), 'n_test': int(te.sum()),
                              'acc': float(accuracy_score(yte, pred)),
                              'f1_weighted': float(f1_score(yte, pred, average='weighted')),
                              'f1_macro': float(f1_score(yte, pred, average='macro')),
                              'f1_class0': float(f1_pc[0]), 'f1_class1': float(f1_pc[1]),
                              'mae': float(mae_all), 'mae_below_1000': float(mae_1000)})
            print('cfg={} day={} n_test={} acc={:.4f} f1w={:.4f} f1_0={:.4f} f1_1={:.4f} mae={:.2f} mae<1000={:.2f}'.format(
                cfg, day, int(te.sum()), fold_rows[-1]['acc'], fold_rows[-1]['f1_weighted'],
                fold_rows[-1]['f1_class0'], fold_rows[-1]['f1_class1'], mae_all, mae_1000), flush=True)
        agg = {k: float(np.mean([r[k] for r in fold_rows])) for k in ['acc','f1_weighted','f1_macro','f1_class0','f1_class1','mae','mae_below_1000']}
        ml_results[cfg] = {'per_fold': fold_rows, 'mean_of_folds': agg}
        print('AGG', cfg, json.dumps(agg, indent=2), flush=True)
    rec('ml_results', ml_results)
    with open(os.path.join(WS, 'ml_results.json'), 'w') as fh:
        json.dump(ml_results, fh, indent=2)

with open(F_RESULTS, 'w') as fh:
    json.dump(results, fh, indent=2, default=str)
print('TOTAL_DATA_CHECK_SECONDS', time.time() - T0)
