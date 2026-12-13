#!/usr/bin/env python3
"""
verify.py - Recompute every number reported in answer.md from the Marlinks-NS
DAS dataset as ingested in clio-core (read-only through cte_read).

Usage:
    source ./clio_env.sh
    python verify.py [--skip-xgb] [--out scratch/verify_results.json]

Sections:
  1  ingested objects / file manifest
  2  HDF5 shapes & dtypes (Table 2 of the paper)
  3  datetimes: span, format, day-wise counts, gaps, non-overlap
  4  y (distance labels): stats, 1000 m class balance (paper Sec. 2.5)
  5  fbands.csv vs Eq. (1) of the paper (100 log-spaced bands, 4-100 Hz, 104 intervals minus exclusions)
  6  meteorological_daily_summary.csv vs paper Sec. 4.3 ranges
  7  X tensor: NaN, zeroed channels 59-61, duplicate channels, value range
  8  ship_info: types, length/beam ranges, NaNs
  9  XGBoost baseline (Table 3): day-wise 10-fold CV, NC in {10, 50, 250}
"""
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/cte_tara_inkling-2-small')
import cte_read as cr

T0 = time.time()
RESULTS = {}

def sec(name):
    print(f'\n=== {name} ===', flush=True)

def rec(key, value):
    RESULTS[key] = value
    print(f'{key}: {value}', flush=True)

# ---------------------------------------------------------------- 1. manifest
sec('1. Ingested objects (clio-core manifest)')
manifest = cr.manifest()
for r in manifest:
    print(f"  {r['size']:>12}  {r['path']}")
rec('n_manifest_objects', len(manifest))
h5_size = next(r['size'] for r in manifest if r['path'].endswith('.h5'))
print(f'HDF5 file size: {h5_size/1e9:.2f} GB')

# ---------------------------------------------------------------- 2. shapes
sec('2. HDF5 shapes / dtypes (paper Table 2)')
ds = cr.datasets()
print('datasets:', ds)
shapes = {}
for d in ds:
    shapes[d.split('.h5/')[1]] = cr.shape(d)
    print(' ', d.split('.h5/')[1], shapes[d.split('.h5/')[1]])
X_shape = shapes['X']; y_shape = shapes['y']; dt_shape = shapes['datetimes']
rec('X_shape', shapes['X']); rec('y_shape', shapes['y']); rec('datetimes_shape', shapes['datetimes'])
for k in ['ship_info/type','ship_info/length','ship_info/beam']:
    rec(k.replace('/','_') + '_shape', shapes[k])

# ---------------------------------------------------------------- 3. datetimes
sec('3. datetimes')
import datetime as D
y = cr.read_array(cr.h5_tag('y'))
dt_raw = cr.read_array(cr.h5_tag('datetimes'))
dt = dt_raw.astype(str)
fmt_ok = all(D.datetime.strptime(s, '%Y-%m-%d %H:%M:%S%z') for s in dt)
print('all parse with %Y-%m-%d %H:%M:%S%z :', fmt_ok)
rec('datetime_format_ok', bool(fmt_ok))
print('example:', dt[0], dt[-1])
ts = [D.datetime.strptime(s, '%Y-%m-%d %H:%M:%S%z') for s in dt]
rec('first_timestamp', str(ts[0]))
rec('last_timestamp', str(ts[-1]))
rec('span_days', round((ts[-1]-ts[0]).total_seconds()/86400, 4))
days = np.array([t.date().isoformat() for t in ts])
uniq, counts = np.unique(days, return_counts=True)
rec('unique_days', uniq.tolist())
rec('per_day_counts', dict(zip(uniq.tolist(), counts.tolist())))
rec('n_unique_days', int(len(uniq)))
tsec = np.array([t.timestamp() for t in ts])
diffs = np.diff(tsec)
rec('n_windows', int(len(ts)))
rec('n_gaps_neq_10s', int((diffs != 10).sum()))
rec('n_gaps_lt_10s', int((diffs < 10).sum()))
rec('n_gaps_gt_10s', int((diffs > 10).sum()))
rec('timestamps_strictly_increasing', bool((diffs > 0).all()))
big = np.where(diffs > 100)[0]
for i in big:
    print(f'  outage: {ts[i]} -> {ts[i+1]}  ({diffs[i]/3600:.2f} h)')
rec('total_missing_windows_est', int(np.sum([round((d-10)/10) for d in diffs if d > 10])))
# expected 10-s slots over the observed span
rec('nominal_slots_over_span', int((tsec[-1]-tsec[0])//10 + 1))

# ---------------------------------------------------------------- 4. y stats
sec('4. y (closest vessel distance, m)')
rec('y_min', float(y.min())); rec('y_max', float(y.max()))
rec('y_mean', float(y.mean())); rec('y_median', float(np.median(y)))
rec('y_nan_count', int(np.isnan(y).sum()))
n_near = int((y < 1000).sum()); n_far = int((y >= 1000).sum())
rec('n_y_lt_1000', n_near); rec('n_y_ge_1000', n_far)
rec('frac_y_lt_1000', n_near / len(y))
print(f'y<1000m: {n_near}   y>=1000m: {n_far}   (paper: 22,347 vs 52,424)')
# threshold that would give the paper's count
ys = np.sort(y)
print('y value at rank 22347:', ys[22346], '-> paper count 22347 corresponds to threshold ~%.1f m' % ys[22346])

# ------------------------------------------------------- 5. fbands vs Eq (1)
sec('5. fbands.csv vs Eq. (1)')
import io, csv
fbands_raw = cr.read_file('fbands.csv').decode()
rows = list(csv.reader(io.StringIO(fbands_raw)))
bands = np.array([[float(a), float(b)] for a, b in rows])
rec('fbands_n', len(bands))
N0 = 104; fmin, fmax = 4.0, 100.0
edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
kept = []
for i in range(N0):
    lo, hi = edges[i], edges[i+1]
    if hi > 49.0 and lo < 51.0:
        continue
    if hi > 98.0 and lo < 100.0:
        continue
    kept.append((lo, hi))
kept = np.array(kept)
print('reconstructed kept bands:', len(kept))
print('max abs deviation vs fbands.csv:', np.abs(kept - bands).max())
rec('fbands_max_abs_err', float(np.abs(kept - bands).max()))
rec('fbands_first_edge', float(bands[0,0]))
rec('fbands_last_edge', float(bands[-1,1]))
# adjacent continuity
contig = np.all(np.isclose(bands[1:,0], bands[:-1,1]))
print('bands contiguous (ignoring excluded gaps):', contig)
# gaps between bands
gaps = bands[1:,0] - bands[:-1,1]
print('gap between band 46 and 47 (around 49-51 Hz exclusion):', gaps[45] if len(gaps)>45 else None)

# ------------------- 6. meteorological summary vs paper Sec 4.3 ranges -------
sec('6. meteorological_daily_summary.csv')
met_raw = cr.read_file('meteorological_daily_summary.csv').decode()
import pandas as pd
met = pd.read_csv(io.StringIO(met_raw))
print(met.to_string())
summary = {}
for col in met.columns[1:]:
    summary[col] = [float(met[col].min()), float(met[col].max())]
for k, v in summary.items():
    print(k, 'range', v)
rec('meteo', summary)
rec('meteo_days', met['date [UTC]'].tolist())

# ------------------------------------------------------- 7. X tensor checks
sec('7. X tensor checks (this reads 15 GB)')
t0 = time.time()
X = cr.read_array(cr.h5_tag('X'))
print(f'read X in {time.time()-t0:.1f}s shape={X.shape} dtype={X.dtype}')
rec('X_read_seconds', time.time() - t0)
rec('X_any_nan', bool(np.isnan(X).any()))
rec('X_min', float(X.min())); rec('X_max', float(X.max()))
ch_absmax = np.abs(X).max(axis=(0, 2))
rec('channel_absmax_min', float(ch_absmax.min()))
rec('channel_absmax_max', float(ch_absmax.max()))
zero_frac = np.array([(X[:, c] == 0).mean() for c in range(250)])
zero_chs = np.where(zero_frac > 0)[0]
print('channels with any exact zeros:', zero_chs.tolist())
rec('channels_with_zeros', zero_chs.tolist())
rec('ch59_zero_frac', float(zero_frac[59]))
rec('ch60_zero_frac', float(zero_frac[60]))
rec('ch61_zero_frac', float(zero_frac[61]))
rec('ch59_eq_ch60', bool(np.array_equal(X[:,59], X[:,60])))
rec('ch60_eq_ch61', bool(np.array_equal(X[:,60], X[:,61])))
rec('overall_zero_fraction', float((X == 0).mean()))
# nonzero rows in noisy channels
nz_rows = np.where((X[:,59] != 0).any(axis=1))[0]
rec('ch59_61_nonzero_rows', int(len(nz_rows)))

# ------------------------------------------------------- 8. ship_info
sec('8. ship_info')
st = cr.read_array(cr.h5_tag('ship_info/type')).astype(str)
sl = cr.read_array(cr.h5_tag('ship_info/length'))
sb = cr.read_array(cr.h5_tag('ship_info/beam'))
rec('ship_type_nunique', int(len(np.unique(st))))
from collections import Counter
rec('ship_type_counts', dict(Counter(st)))
rec('length_min', float(np.nanmin(sl))); rec('length_max', float(np.nanmax(sl)))
rec('beam_min', float(np.nanmin(sb))); rec('beam_max', float(np.nanmax(sb)))
rec('length_nan', int(np.isnan(sl).sum())); rec('beam_nan', int(np.isnan(sb).sum()))
rec('length_nan_eq_beam_nan_rows', bool((np.isnan(sl) == np.isnan(sb)).all()))

# ------------------------- 9. XGBoost day-wise 10-fold CV (Table 3 of paper)
sec('9. XGBoost baseline, day-wise 10-fold CV')
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

days_arr = np.array([t.date().isoformat() for t in ts])
uniq_days = sorted(set(days_arr))
print('fold days:', uniq_days)

def feats(NC):
    if NC == 250:
        return X.mean(axis=1, dtype=np.float32)
    start = (250 - NC) // 2
    return X[:, start:start+NC, :].mean(axis=1, dtype=np.float32)

y_cls = (y >= 1000).astype(np.int64)  # class 1 = farther than 1000 m; class 0 = closer
tbl = {}
for NC in [10, 50, 250]:
    F = feats(NC)
    print(f'NC={NC}: feature matrix {F.shape} {F.dtype}', flush=True)
    fold_metrics = []
    for d in uniq_days:
        te = days_arr == d
        tr = ~te
        clf = xgb.XGBClassifier(objective='binary:logistic', learning_rate=0.05,
                                max_depth=10, n_estimators=500, tree_method='hist',
                                n_jobs=104, eval_metric='logloss')
        clf.fit(F[tr], y_cls[tr])
        pred = clf.predict(F[te])
        acc = accuracy_score(y_cls[te], pred)
        f1_0 = f1_score(y_cls[te], pred, pos_label=0, average='binary', zero_division=0)
        f1_1 = f1_score(y_cls[te], pred, pos_label=1, average='binary', zero_division=0)
        f1_w = f1_score(y_cls[te], pred, average='weighted', zero_division=0)
        reg = xgb.XGBRegressor(objective='reg:squarederror', learning_rate=0.05,
                               max_depth=10, n_estimators=500, tree_method='hist',
                               n_jobs=104)
        reg.fit(F[tr], y[tr])
        pred_r = reg.predict(F[te])
        mae_all = mean_absolute_error(y[te], pred_r)
        m = y[te] < 1000
        mae_lt = mean_absolute_error(y[te][m], pred_r[m]) if m.any() else float('nan')
        fold_metrics.append((d, acc, f1_w, f1_0, f1_1, mae_all, mae_lt))
        print(f'  fold {d}: acc={acc:.4f} F1w={f1_w:.4f} F1_0={f1_0:.4f} F1_1={f1_1:.4f} MAE={mae_all:.2f} MAE<1k={mae_lt:.2f}', flush=True)
    arr = np.array([m[1:] for m in fold_metrics])
    means = arr.mean(axis=0)
    tbl[NC] = dict(zip(['acc','f1_weighted','f1_class0','f1_class1','mae_global','mae_below1000'], means.tolist()))
    print(f'NC={NC} mean over folds: acc={means[0]:.4f} F1w={means[1]:.4f} F1_0={means[2]:.4f} F1_1={means[3]:.4f} MAE={means[4]:.2f} MAE<1k={means[5]:.2f}', flush=True)
rec('table3_reproduced', tbl)

rec('total_runtime_s', time.time() - T0)
print(f'\nTOTAL RUNTIME {time.time()-T0:.1f}s')
import os
out = sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else 'scratch/verify_results.json'
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as f:
    json.dump(RESULTS, f, indent=2, default=str)
print('wrote', out)
