#!/usr/bin/env python
"""
verify.py - Computation behind every number in answer.md.

Verifies, against the released Marlinks-NS DAS files in ./data/:
  A. HDF5 structure/shapes/dtypes (X, y, datetimes, ship_info/*)
  B. Timestamps: range, ten-day claim, spacing (non-overlapping 10 s windows claim)
  C. X array: dtype, min/max, NaN/inf, noisy channels 59-61
  D. Class balance of y at the 1000 m threshold (paper claims 22,347 vs 52,424)
  E. fbands.csv vs Eq. (1): 100 log bands from 104 intervals, fmin=4 Hz, fmax=100 Hz
  F. meteorological_daily_summary.csv vs Section 4.3 ranges
  G. XGBoost baseline of Table 3 with day-wise 10-fold CV.

Feature interpretation for "averaging the feature vectors from NC contiguous
channels" (the paper does not specify how the NC channels are chosen):
  blocks_<NC>  : partition 250 channels into contiguous blocks of NC, average each
                 block to one 100-D vector, concatenate (NC=10 -> 2500 feats,
                 NC=50 -> 500, NC=250 -> 100). [primary reading]
  firstNC_<NC> : average the first NC contiguous channels into one 100-D vector.
  allbutNoisy_NC250 : average of all channels except noisy 59,60,61 (247 ch, 100 feats).

Generated artifacts (created on demand):
  verify_work/X_f32.npy          float32 copy of X (speeds up ML)
  verify_work/feat_<tag>.npy     cached feature matrices
  verify_work/ml/<cfg>_fold<k>.json   per-fold metrics
  verify_work/results.json       aggregate of sections A-F (+ ML summary)
  verify_work/ml_summary.json    aggregate of ML fold JSONs

Usage:
  python verify.py                 # sections A-F, then all ML configs (hours)
  python verify.py --no-ml         # sections A-F only (fast)
  python verify.py --prep          # build X_f32.npy cache only
  python verify.py --ml blocks_NC50 [--fold 3]   # one ML config/fold
  python verify.py --aggregate     # merge per-fold JSONs -> print Table-3 comparison
"""
import argparse, json, os, time, sys
import numpy as np
import pandas as pd

T0 = time.time()
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
WORK = os.path.join(BASE, 'verify_work')
MLDIR = os.path.join(WORK, 'ml')
H5 = os.path.join(DATA, 'dataset_sensor_range_1440_1690_0.h5')
X_F32 = os.path.join(WORK, 'X_f32.npy')
ML_CONFIGS = ['blocks_NC10', 'blocks_NC50', 'blocks_NC250',
              'firstNC_NC10', 'firstNC_NC50', 'allbutNoisy_NC250']


def load_small():
    import h5py
    with h5py.File(H5, 'r') as f:
        return (f['y'][:], f['datetimes'][:], f['ship_info/beam'][:],
                f['ship_info/length'][:], f['ship_info/type'][:])


def section_abf():
    """Sections A, B, D, E, F and ship_info (no X read)."""
    import h5py
    import zipfile
    import io
    from datetime import datetime
    out = {}
    print('=' * 78); print('A. HDF5 structure'); print('=' * 78)
    with h5py.File(H5, 'r') as f:
        for k in ['X', 'y', 'datetimes', 'ship_info/beam', 'ship_info/length', 'ship_info/type']:
            d = f[k]; print(f'{k:18s} shape={d.shape} dtype={d.dtype}')
        out['shapes'] = {k: list(f[k].shape) for k in ['X', 'y', 'datetimes', 'ship_info/beam', 'ship_info/length', 'ship_info/type']}
        out['dtypes'] = {k: str(f[k].dtype) for k in ['X', 'y', 'datetimes', 'ship_info/beam', 'ship_info/length', 'ship_info/type']}
    y, dt_raw, beam, length, stype = load_small()

    print(); print('=' * 78); print('B. Timestamps'); print('=' * 78)
    dts = pd.to_datetime([d.decode() for d in dt_raw], utc=True)
    diffs = np.diff(dts.values).astype('timedelta64[s]').astype(int)
    fmt_ok = all(datetime.strptime(d.decode(), '%Y-%m-%d %H:%M:%S%z') for d in dt_raw)
    vals, counts = np.unique(diffs, return_counts=True)
    print('first:', dts.min(), ' last:', dts.max(), ' span days: %.3f' % ((dts.max()-dts.min()).total_seconds()/86400))
    print('unique timestamps:', dts.nunique(), 'of', len(dts), '| format ok:', fmt_ok)
    for v, c in zip(vals, counts): print(f'  spacing {v:6d} s : {c}')
    day_counts = pd.Series(dts.date).value_counts().sort_index()
    print('windows per UTC day:\n', day_counts)
    span_s = (dts.max()-dts.min()).total_seconds()
    print('span %.2f h; expected 10 s windows in span: %.0f; actual %d; missing ~%d' % (
        span_s/3600, span_s/10+1, len(dts), span_s/10+1-len(dts)))
    print('max gap %.2f h at %s -> %s' % (diffs.max()/3600, dts[diffs.argmax()], dts[diffs.argmax()+1]))
    out['timestamps'] = {
        'first': str(dts.min()), 'last': str(dts.max()),
        'span_days': (dts.max()-dts.min()).total_seconds()/86400,
        'unique': int(dts.nunique()), 'fmt_ok': bool(fmt_ok),
        'spacing_counts': {int(v): int(c) for v, c in zip(vals, counts)},
        'n_lt10s': int((diffs < 10).sum()), 'n_eq10s': int((diffs == 10).sum()), 'n_gt10s': int((diffs > 10).sum()),
        'max_gap_s': int(diffs.max()),
        'per_day': {str(k): int(v) for k, v in day_counts.items()},
        'expected_windows_in_span': span_s/10+1}

    print(); print('=' * 78); print('D. Class balance at 1000 m threshold'); print('=' * 78)
    cls0 = int((y <= 1000).sum()); cls1 = int((y > 1000).sum())
    print(f'y<=1000 (closer, paper class 0): {cls0} ({100*cls0/len(y):.2f}%)')
    print(f'y> 1000 (farther, paper class 1): {cls1} ({100*cls1/len(y):.2f}%)')
    print('paper: 22,347 vs 52,424')
    print('y min %.3f max %.3f mean %.3f median %.3f  nan %d  exactly==1000: %d' % (
        y.min(), y.max(), y.mean(), np.median(y), int(np.isnan(y).sum()), int((y == 1000).sum())))
    out['y'] = {'min': float(y.min()), 'max': float(y.max()), 'mean': float(y.mean()),
                'median': float(np.median(y)), 'n_le_1000': cls0, 'n_gt_1000': cls1,
                'paper_le': 22347, 'paper_gt': 52424, 'nan': int(np.isnan(y).sum())}

    print(); print('ship_info')
    print('beam: min %.2f max %.2f mean %.2f nan %d' % (np.nanmin(beam), np.nanmax(beam), np.nanmean(beam), np.isnan(beam).sum()))
    print('length: min %.2f max %.2f mean %.2f nan %d' % (np.nanmin(length), np.nanmax(length), np.nanmean(length), np.isnan(length).sum()))
    types, tcnt = np.unique(stype, return_counts=True)
    print('unique types:', len(types), '| NaN beam&length rows:', int((np.isnan(beam) & np.isnan(length)).sum()))
    out['ship_info'] = {'beam_min': float(np.nanmin(beam)), 'beam_max': float(np.nanmax(beam)),
                        'length_min': float(np.nanmin(length)), 'length_max': float(np.nanmax(length)),
                        'nan_beam_length': int(np.isnan(beam).sum()), 'n_types': int(len(types)),
                        'types': {t.decode(): int(c) for t, c in zip(types, tcnt)}}

    print(); print('=' * 78); print('E. fbands.csv vs Eq. (1)'); print('=' * 78)
    import zipfile, io
    with zipfile.ZipFile(os.path.join(DATA, 'misc.zip')) as z:
        fb = pd.read_csv(io.BytesIO(z.read('misc/fbands.csv')), header=None, names=['lo', 'hi'])
        meteo = pd.read_csv(io.BytesIO(z.read('misc/meteorological_daily_summary.csv')))
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    bands = [(edges[i], edges[i+1]) for i in range(N0)]
    drop49 = [i for i, (a, b) in enumerate(bands) if a < 51 and b > 49]
    droptop = [i for i, (a, b) in enumerate(bands) if a < 100 and b > 98]
    keep = [b for i, b in enumerate(bands) if i not in set(drop49) | {max(droptop)}]
    csv_arr = fb.values
    match = len(keep) == len(csv_arr) and all(abs(keep[i][0]-csv_arr[i, 0]) < 1e-9 and abs(keep[i][1]-csv_arr[i, 1]) < 1e-9 for i in range(len(keep)))
    print('rows:', len(fb), '| bands dropped (overlap 49-51 Hz):', [(i, tuple(round(x, 4) for x in bands[i])) for i in drop49])
    print('top band dropped (overlap 98-100 Hz):', (max(droptop), tuple(round(x, 4) for x in bands[max(droptop)])))
    print('Eq.(1) reproduces fbands.csv exactly:', match)
    ratios = fb['hi'] / fb['lo']
    print('band ratio min/max %.13f / %.13f (constant; expected %.13f)' % (ratios.min(), ratios.max(), (fmax/fmin)**(1/N0)))
    print('first band [%.6f, %.6f]  last band [%.6f, %.6f]' % (fb.lo.iloc[0], fb.hi.iloc[0], fb.lo.iloc[-1], fb.hi.iloc[-1]))
    out['fbands'] = {'n_bands': len(fb), 'eq1_match': bool(match),
                     'first_band': [float(fb.lo.iloc[0]), float(fb.hi.iloc[0])],
                     'last_band': [float(fb.lo.iloc[-1]), float(fb.hi.iloc[-1])],
                     'dropped_49_51': [int(i) for i in drop49], 'dropped_top': int(max(droptop))}

    print(); print('=' * 78); print('F. meteorological_daily_summary.csv vs Section 4.3'); print('=' * 78)
    print('rows (days):', len(meteo))
    ranges = {
        'wave_height_m': (meteo['waveHeight__sg__min [m]'].min(), meteo['waveHeight__sg__max [m]'].max(), 0.10, 1.31),
        'wave_period_s': (meteo['wavePeriod__sg__min [s]'].min(), meteo['wavePeriod__sg__max [s]'].max(), 1.95, 5.78),
        'wind_speed_m_s': (meteo['windSpeed__sg__min [m/s]'].min(), meteo['windSpeed__sg__max [m/s]'].max(), 0.26, 9.46),
        'water_temp_C': (meteo['waterTemperature__noaa__min [°C]'].min(), meteo['waterTemperature__noaa__max [°C]'].max(), 16.0, 21.21),
        'precip_mm_h': (meteo['precipitation__noaa__min [mm/h]'].min(), meteo['precipitation__noaa__max [mm/h]'].max(), 0.0, 0.54),
        'current_speed_m_s': (meteo['currentSpeed__sg__min [m/s]'].min(), meteo['currentSpeed__sg__max [m/s]'].max(), 0.0, 1.07),
    }
    for k, (lo, hi, plo, phi) in ranges.items():
        ok = abs(lo-plo) < 1e-9 and abs(hi-phi) < 1e-9
        print(f'{k:18s} data [{lo}, {hi}]  paper [{plo}, {phi}]  match={ok}')
    out['meteo'] = {k: [float(a), float(b)] for k, (a, b, _, _) in ranges.items()}
    out['meteo_match'] = {k: bool(abs(a-plo) < 1e-9 and abs(b-phi) < 1e-9) for k, (a, b, plo, phi) in ranges.items()}
    return out


def section_c():
    import h5py
    t = time.time()
    with h5py.File(H5, 'r') as f:
        X = f['X'][:]
    rd = time.time() - t
    print('=' * 78); print('C. X array (read %.1f s)' % rd); print('=' * 78)
    info = {'read_seconds': rd, 'shape': list(X.shape), 'dtype': str(X.dtype)}
    print('shape', X.shape, 'dtype', X.dtype)
    print('min %.4e  max %.4e' % (X.min(), X.max()))
    nans, infs, negs = int(np.isnan(X).sum()), int(np.isinf(X).sum()), int((X < 0).sum())
    print('NaN %d  inf %d  negative %d' % (nans, infs, negs))
    zf = np.mean(X == 0)
    print('zero fraction overall: %.6f' % zf)
    zf_ch = np.mean(X == 0, axis=(0, 2))
    zero_ch = [int(i) for i, z in enumerate(zf_ch) if z]
    print('all-zero channels:', zero_ch)
    for i in (59, 60, 61):
        nz = int(np.count_nonzero(X[:, i, :]))
        print('ch %d: nonzero %d/%d (%.4f%%) max %.3e' % (i, nz, X[:, i, :].size, 100*nz/X[:, i, :].size, X[:, i, :].max()))
    eq5960 = bool(np.array_equal(X[:, 59, :], X[:, 60, :]))
    eq6061 = bool(np.array_equal(X[:, 60, :], X[:, 61, :]))
    print('ch59==ch60 identical:', eq5960, '| ch60==ch61 identical:', eq6061)
    nz_rows = int(len(np.unique(np.nonzero(np.abs(X[:, 59, :]).sum(axis=1))[0])))
    print('rows with nonzero ch59/60/61:', nz_rows, '(%.3f%% of windows)' % (100*nz_rows/X.shape[0]))
    info.update({'min': float(X.min()), 'max': float(X.max()), 'nan': nans, 'inf': infs, 'neg': negs,
                 'zero_fraction': float(zf), 'zero_channels': zero_ch,
                 'ch59_nonzero': int(np.count_nonzero(X[:, 59, :])),
                 'ch60_nonzero': int(np.count_nonzero(X[:, 60, :])),
                 'ch61_nonzero': int(np.count_nonzero(X[:, 61, :])),
                 'ch59_60_identical': eq5960, 'ch60_61_identical': eq6061,
                 'ch_noisy_nonzero_rows': nz_rows})
    return info


def build_features(tag):
    cache = os.path.join(WORK, 'feat_%s.npy' % tag)
    if os.path.exists(cache):
        return np.load(cache, mmap_mode='r')
    if os.path.exists(X_F32):
        X = np.load(X_F32, mmap_mode='r')
    else:
        import h5py
        with h5py.File(H5, 'r') as f:
            X = f['X'][:].astype(np.float32)
    n = X.shape[0]
    if tag.startswith('blocks_NC'):
        NC = int(tag.split('_NC')[1]); nb = 250 // NC
        F = np.ascontiguousarray(X[:].reshape(n, nb, NC, 100).mean(axis=2).reshape(n, nb*100))
    elif tag.startswith('firstNC_NC'):
        NC = int(tag.split('_NC')[1])
        F = np.ascontiguousarray(X[:, :NC, :].mean(axis=1))
    elif tag == 'allbutNoisy_NC250':
        keep = [i for i in range(250) if i not in (59, 60, 61)]
        F = np.ascontiguousarray(X[:, keep, :].mean(axis=1))
    else:
        raise ValueError(tag)
    os.makedirs(WORK, exist_ok=True)
    np.save(cache, F)
    return F


def run_fold(tag, fold):
    import h5py
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    with h5py.File(H5, 'r') as f:
        y = f['y'][:]; dt_raw = f['datetimes'][:]
    days = np.array(pd.to_datetime([d.decode() for d in dt_raw], utc=True).date)
    uniq = sorted(set(days))
    day = uniq[fold]
    m = days == day
    F = build_features(tag)
    Xtr, Xte = F[~m], F[m]
    ytr, yte = y[~m], y[m]
    ytr_c, yte_c = (ytr > 1000).astype(int), (yte > 1000).astype(int)
    t = time.time()
    clf = xgb.XGBClassifier(n_estimators=500, max_depth=10, learning_rate=0.05,
                            objective='binary:logistic', tree_method='hist',
                            n_jobs=32, random_state=42)
    clf.fit(Xtr, ytr_c)
    pred = clf.predict(Xte)
    clf_s = time.time() - t
    t = time.time()
    reg = xgb.XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.05,
                           objective='reg:squarederror', tree_method='hist',
                           n_jobs=32, random_state=42)
    reg.fit(Xtr, ytr)
    pred_y = reg.predict(Xte)
    reg_s = time.time() - t
    f1 = f1_score(yte_c, pred, average=None, labels=[0, 1])
    sel = yte < 1000
    res = dict(config=tag, fold=int(fold), day=str(day), n_test=int(m.sum()),
               acc=float(accuracy_score(yte_c, pred)),
               f1_0=float(f1[0]), f1_1=float(f1[1]),
               f1_weighted=float(f1_score(yte_c, pred, average='weighted')),
               f1_macro=float(f1_score(yte_c, pred, average='macro')),
               mae=float(mean_absolute_error(yte, pred_y)),
               mae_lt1000=float(mean_absolute_error(yte[sel], pred_y[sel])) if sel.any() else None,
               clf_seconds=clf_s, reg_seconds=reg_s)
    os.makedirs(MLDIR, exist_ok=True)
    with open(os.path.join(MLDIR, '%s_fold%d.json' % (tag, fold)), 'w') as fh:
        json.dump(res, fh, indent=2)
    print('done %s fold %d (%s) acc=%.4f f1_w=%.4f mae=%.2f mae<1000=%.2f (clf %.0fs reg %.0fs)' % (
        tag, fold, day, res['acc'], res['f1_weighted'], res['mae'], res['mae_lt1000'], clf_s, reg_s), flush=True)


def aggregate():
    import glob
    rows = []
    for p in glob.glob(os.path.join(MLDIR, '*_fold*.json')):
        with open(p) as fh:
            rows.append(json.load(fh))
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault(r['config'], {})[r['fold']] = r
    summary = {}
    for cfg, folds in sorted(by_cfg.items()):
        rr = [folds[k] for k in sorted(folds)]
        agg = {k: float(np.mean([r[k] for r in rr])) for k in
               ['acc', 'f1_0', 'f1_1', 'f1_weighted', 'f1_macro', 'mae', 'mae_lt1000']}
        agg['n_folds'] = len(rr)
        agg['pooled_mae_note'] = 'mean of fold metrics, as in paper'
        summary[cfg] = agg
        print('%-18s n=%2d  acc %.2f  F1_0 %.2f  F1_1 %.2f  F1_w %.2f  F1_macro %.2f  MAE %.1f  MAE<1000 %.2f' % (
            cfg, len(rr), 100*agg['acc'], 100*agg['f1_0'], 100*agg['f1_1'], 100*agg['f1_weighted'],
            100*agg['f1_macro'], agg['mae'], agg['mae_lt1000']))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-ml', action='store_true')
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--ml', default=None, help='ML config to run (see ML_CONFIGS) or "all"')
    ap.add_argument('--fold', type=str, default=None, help='fold index or comma list, e.g. 3 or 0,1,2 (default: all)')
    ap.add_argument('--aggregate', action='store_true')
    args = ap.parse_args()

    if args.prep:
        if os.path.exists(X_F32):
            print('cache exists:', X_F32); return
        import h5py
        t = time.time()
        with h5py.File(H5, 'r') as f:
            X = f['X'][:].astype(np.float32)
        np.save(X_F32, X)
        print('saved %s in %.1f s' % (X_F32, time.time()-t))
        return
    if args.aggregate:
        summary = aggregate()
        out_path = os.path.join(WORK, 'ml_summary.json')
        with open(out_path, 'w') as fh:
            json.dump(summary, fh, indent=2)
        print('wrote', out_path)
        return
    if args.ml:
        cfgs = ML_CONFIGS if args.ml == 'all' else [args.ml]
        for cfg in cfgs:
            folds = [int(x) for x in args.fold.split(',')] if args.fold is not None else list(range(10))
            for fd in folds:
                run_fold(cfg, fd)
        return
    results = {'A_to_F': section_abf()}
    results['C_X'] = section_c()
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, 'results.json'), 'w') as fh:
        json.dump(results, fh, indent=2, default=str)
    if not args.no_ml:
        for cfg in ML_CONFIGS:
            build_features(cfg)
            for fd in range(10):
                run_fold(cfg, fd)
        results['ml'] = aggregate()
        with open(os.path.join(WORK, 'results.json'), 'w') as fh:
            json.dump(results, fh, indent=2, default=str)
    print('TOTAL %.1f s' % (time.time()-T0))


if __name__ == '__main__':
    main()
