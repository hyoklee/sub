import h5py, numpy as np, pandas as pd, json, os, time
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

def main():
    start = time.time()
    h5_path = os.path.join('data', 'dataset_sensor_range_1440_1690_0.h5')
    f = h5py.File(h5_path, 'r')
    # Basic shapes
    X = f['X'][:]                # (N, 250, 100)
    y = f['y'][:]                # distance (m)
    datetimes = pd.Series([b.decode('utf-8') for b in f['datetimes'][:]])
    datetimes = pd.to_datetime(datetimes)
    ship_info = {k: f['ship_info'][k][:] for k in f['ship_info'].keys()}

    # 1. Dimensions
    dims = {
        'instances': X.shape[0],
        'channels': X.shape[1],
        'freq_bands': X.shape[2],
        'y_shape': y.shape,
        'datetimes_shape': datetimes.shape,
        'ship_info_shape': {k: v.shape for k, v in ship_info.items()},
    }

    # 2. Recording period (10 days)
    period = {
        'start': str(datetimes.min()),
        'end': str(datetimes.max()),
        'unique_days': int(datetimes.dt.date.nunique()),
        'total_entries': int(len(datetimes)),
    }

    # 3. Window consistency (non‑overlapping 10‑s windows)
    diffs = datetimes.diff().dt.total_seconds().fillna(0)
    window_stats = {
        'min_nonzero_diff_s': float(diffs[diffs > 0].min()),
        'max_diff_s': float(diffs.max()),
        'unique_diffs': sorted(map(float, diffs.unique()))[:10],
        'all_10s': bool(np.allclose(diffs[1:], 10.0)),
    }

    # 4. Noisy channels 59‑61 (1‑based indexing)
    noisy_std = float(X[:, 58:61, :].std())

    # 5. Selected 250 channels between 14 702 m and 17 255 m – the file already contains exactly 250 channels.
    selected_channels = X.shape[1]

    # 6. Frequency bands – verify 100 logarithmic bands from fbands.csv
    fbands_path = os.path.join('data', 'misc_unzipped', 'misc', 'fbands.csv')
    fbands = pd.read_csv(fbands_path, header=None)
    freq_bands = int(len(fbands))

    # 7. Class balance at 1 000 m distance threshold
    thr = 1000.0
    near = int(np.sum(y < thr))
    far = int(np.sum(y >= thr))

    # 8. Environmental ranges (Section 4.3)
    env_path = os.path.join('data', 'misc_unzipped', 'misc', 'meteorological_daily_summary.csv')
    env_df = pd.read_csv(env_path)
    env_ranges = {}
    for col in env_df.columns[1:]:
        base = col.split('__')[0]
        env_ranges.setdefault(base, {})["min"] = float(env_df[col].min())
        env_ranges[base]["max"] = float(env_df[col].max())

    # 9. XGBoost baseline (day‑wise 10‑fold CV, 250 channels)
    #   – flatten by averaging across channels (as in the paper examples)
    X_feat = X.mean(axis=1)  # shape (N, 100)
    day_ids = datetimes.dt.date.astype(str).values
    unique_days = np.unique(day_ids)
    # binary label for detection
    y_bin = (y < thr).astype(int)

    accs, global_f1s, class0_f1s, class1_f1s = [], [], [], []
    mae_global, mae_below = [], []
    for test_day in unique_days:
        train = day_ids != test_day
        test = day_ids == test_day
        X_tr, X_te = X_feat[train], X_feat[test]
        y_tr_bin, y_te_bin = y_bin[train], y_bin[test]
        y_tr_reg, y_te_reg = y[train], y[test]
        # classifier
        clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss',
                                n_estimators=200, max_depth=6, learning_rate=0.1,
                                n_jobs=4, verbosity=0)
        clf.fit(X_tr, y_tr_bin)
        pred_bin = clf.predict(X_te)
        accs.append(accuracy_score(y_te_bin, pred_bin))
        global_f1s.append(f1_score(y_te_bin, pred_bin, average='macro'))
        # class‑wise F1 (class 0 = far, class 1 = near)
        class0_f1s.append(f1_score(y_te_bin, pred_bin, pos_label=0, average='binary'))
        class1_f1s.append(f1_score(y_te_bin, pred_bin, pos_label=1, average='binary'))
        # regressor
        reg = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                               n_jobs=4, verbosity=0)
        reg.fit(X_tr, y_tr_reg)
        pred_reg = reg.predict(X_te)
        mae_global.append(mean_absolute_error(y_te_reg, pred_reg))
        mask = y_te_reg < thr
        if np.any(mask):
            mae_below.append(mean_absolute_error(y_te_reg[mask], pred_reg[mask]))
        else:
            mae_below.append(float('nan'))

    baseline = {
        'accuracy': float(np.mean(accs) * 100),
        'global_f1': float(np.mean(global_f1s) * 100),
        'class0_f1': float(np.mean(class0_f1s) * 100),
        'class1_f1': float(np.mean(class1_f1s) * 100),
        'global_mae_m': float(np.mean(mae_global)),
        'below_1000_mae_m': float(np.mean(mae_below)),
    }

    # Assemble all results
    results = {
        'dimensions': dims,
        'recording_period': period,
        'window_stats': window_stats,
        'noisy_channels_std': noisy_std,
        'selected_channels': selected_channels,
        'frequency_bands': freq_bands,
        'class_balance': {'near_<1000m': near, 'far_>=1000m': far},
        'environmental_ranges': env_ranges,
        'xgboost_baseline_250_channels': baseline,
        'elapsed_seconds': time.time() - start,
    }

    print(json.dumps(results, indent=2))
    # write a compact json for the answer.md table
    with open('verification_results.json', 'w') as jf:
        json.dump(results, jf, indent=2)

if __name__ == '__main__':
    main()
