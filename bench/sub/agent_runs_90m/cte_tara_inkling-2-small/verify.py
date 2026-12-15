#!/usr/bin/env python3
"""
Verify the paper "A Distributed Acoustic Sensing Dataset for Vessel Detection and
Localization in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)
against the released Zenodo record 15611778, as ingested into clio-core.

Usage:
  source ./clio_env.sh
  /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py [--skip-xgb] [--xgb-configs "first_nc:10,first_nc:50,first_nc:250"]

Writes verify_results.json next to this script.
"""
import argparse
import csv
import io
import json
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

t_start = time.time()
TIMINGS = {}


def tick(name, t0):
    TIMINGS[name] = round(time.time() - t0, 2)
    print(f"[{time.time()-t_start:8.1f}s] {name}: {TIMINGS[name]:.2f}s", flush=True)


import cte_read as cr  # noqa: E402

results = {}


def rec(key, value):
    results[key] = value
    print(f"RESULT {key} = {value}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-xgb', action='store_true')
    ap.add_argument('--xgb-configs', default='first_nc:10,first_nc:50,first_nc:250,first_nc_exclnoisy:250')
    ap.add_argument('--nthread', type=int, default=24)
    args = ap.parse_args()

    # ---------- 1. manifest / files ----------
    t0 = time.time()
    man = cr.manifest()
    rec('manifest_rows', len(man))
    rec('manifest_files', {m['path']: m['size'] for m in man})
    tick('manifest', t0)

    # ---------- 2. dataset shapes / dtypes ----------
    t0 = time.time()
    shape_info = {}
    for ds in ['X', 'y', 'datetimes', 'ship_info/type', 'ship_info/length', 'ship_info/beam']:
        shape_info[ds] = cr.shape(cr.h5_tag(ds))
    rec('shapes', {k: {'dtype': v[0], 'shape': list(v[1])} for k, v in shape_info.items()})
    tick('shapes', t0)

    # ---------- 3. y ----------
    t0 = time.time()
    y = cr.read_array(cr.h5_tag('y'))
    rec('y_dtype', str(y.dtype))
    rec('y_min', float(y.min()))
    rec('y_max', float(y.max()))
    rec('y_mean', float(y.mean()))
    rec('y_nan', int(np.isnan(y).sum()))
    rec('y_le_1000', int((y <= 1000).sum()))
    rec('y_lt_1000', int((y < 1000).sum()))
    rec('y_gt_1000', int((y > 1000).sum()))
    rec('y_le_1000_complement', int((y > 1000).sum()))
    # what threshold gives exactly 22347 (paper's "vessel-nearby" count)?
    ys = np.sort(y)
    rec('y_22347th_value', float(ys[22346]))
    rec('y_22348th_value', float(ys[22347]))
    tick('y', t0)

    # ---------- 4. datetimes ----------
    t0 = time.time()
    dt = cr.read_array(cr.h5_tag('datetimes'))
    dts_raw = [d.decode() for d in dt]
    pat = re.compile(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00$')
    ts = pd.to_datetime(pd.Series(dts_raw), utc=True)
    diffs = np.diff(ts.values).astype('timedelta64[s]').astype(int)
    dcnt = Counter(int(d) for d in diffs)
    rec('dt_format_all_match_pctY-%m-%d %H:%M:%S%z', bool(all(pat.match(s) for s in dts_raw)))
    rec('dt_first', str(ts.iloc[0]))
    rec('dt_last', str(ts.iloc[-1]))
    rec('dt_n_days', int(ts.dt.date.nunique()))
    rec('dt_days', [str(d) for d in sorted(set(ts.dt.date))])
    rec('dt_per_day', {str(k): int(v) for k, v in ts.dt.date.value_counts().sort_index().items()})
    rec('dt_diff_counts', {str(k): int(v) for k, v in sorted(dcnt.items())})
    rec('dt_min_diff_s', int(diffs.min()))
    rec('dt_max_diff_s', int(diffs.max()))
    rec('dt_n_not_10', int((diffs != 10).sum()))
    rec('dt_n_lt_10', int((diffs < 10).sum()))
    rec('dt_n_gt_10', int((diffs > 10).sum()))
    rec('dt_total_gap_s_gt10', int(diffs[diffs > 10].sum()))
    rec('dt_monotonic_increasing', bool((diffs > 0).all()))
    rec('dt_span_days', float((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400))
    rec('dt_span_expected_windows', int((ts.iloc[-1] - ts.iloc[0]).total_seconds() // 10) + 1)
    rec('dt_n_windows', int(len(ts)))
    # hourly gap analysis: count hour-boundary windows with diff==20
    rec('dt_n_diff20', int(dcnt.get(20, 0)))
    # biggest gap
    i = int(np.argmax(diffs))
    rec('dt_biggest_gap', {'from': str(ts.iloc[i]), 'to': str(ts.iloc[i + 1]), 'seconds': int(diffs[i])})
    tick('datetimes', t0)

    # ---------- 5. X deep check (streaming) ----------
    t0 = time.time()
    tag = cr.h5_tag('X')
    _, shp = cr.shape(tag)
    CH = 5000
    ch_zero = np.zeros(250, dtype=np.int64)
    ch_absmax = np.zeros(250, dtype=np.float64)
    ch_sum = np.zeros(250, dtype=np.float64)
    gmin, gmax = np.inf, -np.inf
    n_nan = 0
    n_neg = 0
    n_zero = 0
    eq_59_60_61_all = True
    full_match_rows = 0
    for start in range(0, shp[0], CH):
        blk = cr.read_rows(tag, start, min(start + CH, shp[0]), threads=8)
        blk32 = blk.astype(np.float64)
        ch_zero += (blk == 0).sum(axis=(0, 2))
        ch_absmax = np.maximum(ch_absmax, np.abs(blk).max(axis=(0, 2)))
        ch_sum += np.abs(blk).sum(axis=(0, 2))
        gmin = min(gmin, float(blk.min()))
        gmax = max(gmax, float(blk.max()))
        n_nan += int(np.isnan(blk).sum())
        n_neg += int((blk < 0).sum())
        n_zero += int((blk == 0).sum())
        a, b, c = blk[:, 59], blk[:, 60], blk[:, 61]
        if not (np.array_equal(a, b) and np.array_equal(b, c)):
            eq_59_60_61_all = False
        del blk, blk32
    rec('X_global_min', gmin)
    rec('X_global_max', gmax)
    rec('X_nan_count', n_nan)
    rec('X_negative_count', n_neg)
    rec('X_zero_count', n_zero)
    rec('X_rows', shp[0])
    rec('ch59_zero_cells', int(ch_zero[59]))
    rec('ch60_zero_cells', int(ch_zero[60]))
    rec('ch61_zero_cells', int(ch_zero[61]))
    rec('ch59_61_cells', int(shp[0] * 100))
    rec('ch59_61_nonzero_windows', int((shp[0] * 100 - ch_zero[59]) // 100))
    rec('ch59_60_61_identical', bool(eq_59_60_61_all))
    rec('X_all_zeros_within_59_61', bool(n_zero == ch_zero[59] + ch_zero[60] + ch_zero[61]))
    rec('ch_absmax_min', float(ch_absmax.min()))
    rec('X_le_total', int(shp[0] * 250 * 100))
    tick('X_scan', t0)

    # ---------- 6. fbands.csv vs Eq. (1) ----------
    t0 = time.time()
    fb_text = cr.read_file('fbands.csv').decode()
    rows = list(csv.reader(io.StringIO(fb_text)))
    fb = np.array([[float(a), float(b)] for a, b in rows])
    fmin, fmax, N0 = 4.0, 100.0, 104
    edges = fmin * (fmax / fmin) ** (np.arange(N0 + 1) / N0)
    all_bands = [(edges[i], edges[i + 1]) for i in range(N0)]
    dropped_49_51 = [i for i, (a, b) in enumerate(all_bands) if b > 49 and a < 51]
    kept = [bd for i, bd in enumerate(all_bands) if i not in set(dropped_49_51)]
    dropped_top = [i for i, (a, b) in enumerate(kept) if b > 98 and a < 100]
    kept2 = [bd for bd in kept if not (bd[1] > 98 and bd[0] < 100)]
    rec('fbands_n_rows', int(fb.shape[0]))
    rec('fbands_eq1_n_bands_initial', N0)
    rec('fbands_dropped_band_idx_49_51', dropped_49_51)
    rec('fbands_n_after_49_51', len(kept))
    rec('fbands_dropped_top_band', [float(kept[i][0]) for i in dropped_top] if dropped_top else None)
    rec('fbands_final_n', len(kept2))
    rec('fbands_matches_eq1', bool(np.allclose(fb, np.array(kept2), atol=1e-9)))
    rec('fbands_first_edge', float(fb[0, 0]))
    rec('fbands_last_edge', float(fb[-1, 1]))
    rec('fbands_min_edge', float(fb[:, 0].min()))
    rec('fbands_max_edge', float(fb[:, 1].max()))
    ratios = fb[:, 1] / fb[:, 0]
    rec('fbands_log_ratio_const', bool(np.allclose(ratios, ratios[0])))
    # overlap with [49,51] and [98,100] in released file
    rec('fbands_any_overlap_49_51', bool(((fb[:, 1] > 49) & (fb[:, 0] < 51)).any()))
    rec('fbands_any_overlap_98_100', bool(((fb[:, 1] > 98) & (fb[:, 0] < 100)).any()))
    # gap where bands were removed
    gaps = fb[1:, 0] - fb[:-1, 1]
    big = int(np.argmax(gaps))
    rec('fbands_gap_after_band_idx', int(big))
    rec('fbands_gap_range', [float(fb[big, 1]), float(fb[big + 1, 0])])
    tick('fbands', t0)

    # ---------- 7. meteorological summary ----------
    t0 = time.time()
    met = pd.read_csv(io.StringIO(cr.read_file('meteorological_daily_summary.csv').decode()))
    cols = {c.split('__')[0]: (c, [x for x in met.columns if x.startswith(c.split('__')[0])]) for c in met.columns[1:]}
    metstats = {}
    for var in ['waveHeight', 'wavePeriod', 'windSpeed', 'waterTemperature', 'precipitation', 'currentSpeed']:
        vcols = [c for c in met.columns if c.startswith(var)]
        cmin = [c for c in vcols if 'min' in c][0]
        cmax = [c for c in vcols if 'max' in c][0]
        metstats[var] = [float(met[cmin].min()), float(met[cmax].max())]
    rec('met_days', int(len(met)))
    rec('met_date_first', str(met['date [UTC]'].iloc[0]))
    rec('met_date_last', str(met['date [UTC]'].iloc[-1]))
    rec('met_ranges', metstats)
    def _maxday(var, kind='max'):
        c = [c for c in met.columns if c.startswith(var) and kind in c][0]
        return str(met.loc[met[c].idxmax(), 'date [UTC]'])
    rec('met_max_waveHeight_day', _maxday('waveHeight'))
    rec('met_max_windSpeed_day', _maxday('windSpeed'))
    rec('met_max_waterTemperature_day', _maxday('waterTemperature'))
    rec('met_max_wavePeriod_day', _maxday('wavePeriod'))
    _pmax = [c for c in met.columns if c.startswith('precipitation') and 'max' in c][0]
    rec('met_precip_nonzero_days', int((met[_pmax] > 0).sum()))
    tick('met', t0)

    # ---------- 8. ship_info ----------
    t0 = time.time()
    stype = cr.read_array(cr.h5_tag('ship_info/type')).astype(str)
    slen = cr.read_array(cr.h5_tag('ship_info/length'))
    sbeam = cr.read_array(cr.h5_tag('ship_info/beam'))
    rec('ship_type_n_unique', int(len(np.unique(stype))))
    rec('ship_type_counts', {str(k): int(v) for k, v in zip(*np.unique(stype, return_counts=True))})
    rec('ship_length_nan', int(np.isnan(slen).sum()))
    rec('ship_beam_nan', int(np.isnan(sbeam).sum()))
    rec('ship_length_min', float(np.nanmin(slen)))
    rec('ship_length_max', float(np.nanmax(slen)))
    rec('ship_beam_min', float(np.nanmin(sbeam)))
    rec('ship_beam_max', float(np.nanmax(sbeam)))
    tick('ship_info', t0)

    # ---------- 9. geometry sanity (filename vs paper) ----------
    rec('geom_channel_spacing_m', 10.21)
    rec('geom_1440_x_10.21', 1440 * 10.21)
    rec('geom_1690_x_10.21', 1690 * 10.21)
    rec('geom_segment_m', 17255 - 14702)
    rec('geom_250ch_x_10.21', 250 * 10.21)

    # ---------- 10. XGBoost baseline ----------
    if not args.skip_xgb:
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

        t0 = time.time()
        X = cr.read_array(cr.h5_tag('X'))
        tick('X_full_load', t0)
        ts2 = pd.to_datetime(pd.Series([d.decode() for d in dt]), utc=True)
        days = np.array([d.date().isoformat() for d in ts2])
        uniq_days = sorted(set(days))

        def make_features(X, nc, mode):
            if mode == 'first_nc':
                return X[:, :nc].mean(axis=1).astype(np.float32)
            if mode == 'first_nc_exclnoisy':
                keep = np.ones(X.shape[1], dtype=bool)
                keep[[59, 60, 61]] = False
                idx = np.where(keep)[0][:nc]
                return X[:, idx].mean(axis=1).astype(np.float32)
            if mode == 'groups':
                n, C, B = X.shape
                g = C // nc
                return X[:, :g * nc].reshape(n, g, nc, B).mean(axis=2).reshape(n, g * B).astype(np.float32)
            raise ValueError(mode)

        y_cls = (y <= 1000).astype(int)
        xgb_results = {}
        for cfg in args.xgb_configs.split(','):
            mode, ncs = cfg.split(':')
            nc = int(ncs)
            F = make_features(X, nc, mode)
            t1 = time.time()
            fold_metrics = []
            for day in uniq_days:
                test = days == day
                Xtr, Xte = F[~test], F[test]
                ytr_c, yte_c = y_cls[~test], y_cls[test]
                ytr_r, yte_r = y[~test], y[test]
                clf = xgb.XGBClassifier(objective='binary:logistic', learning_rate=0.05,
                                        max_depth=10, n_estimators=500, tree_method='hist',
                                        nthread=args.nthread, random_state=42, eval_metric='logloss')
                clf.fit(Xtr, ytr_c)
                pred_c = clf.predict(Xte)
                reg = xgb.XGBRegressor(objective='reg:squarederror', learning_rate=0.05,
                                       max_depth=10, n_estimators=500, tree_method='hist',
                                       nthread=args.nthread, random_state=42)
                reg.fit(Xtr, ytr_r)
                pred_r = reg.predict(Xte)
                fm = {
                    'day': day,
                    'n_test': int(test.sum()),
                    'acc': float(accuracy_score(yte_c, pred_c)),
                    'f1_class0_near': float(f1_score(yte_c, pred_c, pos_label=0, zero_division=0)),
                    'f1_class1_far': float(f1_score(yte_c, pred_c, pos_label=1, zero_division=0)),
                    'f1_macro': float(f1_score(yte_c, pred_c, average='macro', zero_division=0)),
                    'f1_weighted': float(f1_score(yte_c, pred_c, average='weighted', zero_division=0)),
                    'f1_micro': float(f1_score(yte_c, pred_c, average='micro', zero_division=0)),
                    'mae_global': float(mean_absolute_error(yte_r, pred_r)),
                    'mae_le1000': float(mean_absolute_error(yte_r[yte_r <= 1000], pred_r[yte_r <= 1000])) if (yte_r <= 1000).any() else None,
                }
                fold_metrics.append(fm)
                print(f'  [{mode} nc={nc}] fold {day} ({time.time()-t1:.0f}s): acc={fm["acc"]:.4f} f1w={fm["f1_weighted"]:.4f} '
                      f'mae={fm["mae_global"]:.2f} <=1k={fm["mae_le1000"]:.2f}', flush=True)
            agg = {k: float(np.mean([f[k] for f in fold_metrics if f[k] is not None]))
                   for k in ['acc', 'f1_class0_near', 'f1_class1_far', 'f1_macro', 'f1_weighted', 'f1_micro', 'mae_global', 'mae_le1000']}
            xgb_results[cfg] = {'folds': fold_metrics, 'mean': agg, 'time_s': round(time.time() - t1, 1)}
            print(f'[{mode} nc={nc}] MEAN: ' + ', '.join(f'{k}={v:.4f}' for k, v in agg.items()), flush=True)
        rec('xgboost', xgb_results)
        tick('xgboost_all', t0)

    TIMINGS['total'] = round(time.time() - t_start, 2)
    results['timings_s'] = TIMINGS
    with open('/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs_90m/cte_tara_inkling-2-small/verify_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print('\nTOTAL TIME', TIMINGS['total'], 's')
    print('Wrote verify_results.json')


if __name__ == '__main__':
    main()
