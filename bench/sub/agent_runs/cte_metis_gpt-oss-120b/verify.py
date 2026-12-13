'''Verification script for Marlinks-NS DAS dataset.
Computes key statistics required for the reproducibility report.
'''
import sys, json, io
import numpy as np
import pandas as pd
from datetime import datetime
import cte_read as cr

def main():
    results = {}
    # Shapes
    X_dtype, X_shape = cr.shape(cr.h5_tag('X'))
    y_dtype, y_shape = cr.shape(cr.h5_tag('y'))
    dt_dtype, dt_shape = cr.shape(cr.h5_tag('datetimes'))
    ship_type_shape = cr.shape(cr.h5_tag('ship_info/type'))[1]
    ship_len_shape = cr.shape(cr.h5_tag('ship_info/length'))[1]
    ship_beam_shape = cr.shape(cr.h5_tag('ship_info/beam'))[1]
    results['X'] = {'dtype': X_dtype, 'shape': X_shape}
    results['y'] = {'dtype': y_dtype, 'shape': y_shape}
    results['datetimes'] = {'dtype': dt_dtype, 'shape': dt_shape}
    results['ship_info'] = {
        'type_shape': ship_type_shape,
        'length_shape': ship_len_shape,
        'beam_shape': ship_beam_shape,
    }
    # Recording period
    dt_array = cr.read_array(cr.h5_tag('datetimes'))
    timestamps = [s.decode() if isinstance(s, bytes) else s for s in dt_array]
    results['recording'] = {
        'start': timestamps[0],
        'end': timestamps[-1],
        'windows': len(timestamps),
    }
    # Noisy channels 59-61 (0-indexed)
    X = cr.read_array(cr.h5_tag('X'))
    noisy = X[:, 59:62, :]
    results['noisy_channels_zero'] = bool(np.all(noisy == 0))
    # Frequency bands
    fbands_bytes = cr.read_file('fbands.csv')
    fbands_text = fbands_bytes.decode()
    fbands_lines = fbands_text.strip().split('\n')
    results['fbands'] = {'rows': len(fbands_lines) - 1}
    # Class balance at 1000 m
    y = cr.read_array(cr.h5_tag('y')).astype(float)
    near = int(np.sum(y <= 1000))
    far = int(np.sum(y > 1000))
    results['class_counts'] = {'near_1000m': near, 'far_1000m': far}
    # Environmental ranges
    met_bytes = cr.read_file('meteorological_daily_summary.csv')
    met_df = pd.read_csv(io.StringIO(met_bytes.decode()))
    env = {}
    for col in met_df.columns:
        if col.startswith('min_') or col.startswith('max_'):
            env[col] = {'min': float(met_df[col].min()), 'max': float(met_df[col].max())}
    results['environment'] = env
    # Baseline XGBoost (day‑wise 10‑fold CV) – accelerated configuration
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    import xgboost as xgb
    # Group by UTC date
    dates = []
    for t in timestamps:
        try:
            dt = datetime.fromisoformat(t)
        except ValueError:
            dt = datetime.strptime(t, "%Y-%m-%d %H:%M:%S%z")
        dates.append(dt.date())
    groups = np.array(dates)
    # Feature matrix: average across channels
    X_avg = X.mean(axis=1)  # (Nwindows, Nbands)
    y_bin = (y <= 1000).astype(int)
    accs, f1s, f1_c0, f1_c1 = [], [], [], []
    mae_glob, mae_below = [], []
    gkf = GroupKFold(n_splits=10)
    for tr, te in gkf.split(X_avg, y_bin, groups):
        Xtr, Xte = X_avg[tr], X_avg[te]
        ytr_bin, yte_bin = y_bin[tr], y_bin[te]
        ytr_reg, yte_reg = y[tr], y[te]
        # classifier (fast histogram tree method)
        clf = xgb.XGBClassifier(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=200,
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            n_jobs=8,
            use_label_encoder=False,
            verbosity=0,
        )
        clf.fit(Xtr, ytr_bin)
        pred_bin = (clf.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
        accs.append(accuracy_score(yte_bin, pred_bin))
        f1s.append(f1_score(yte_bin, pred_bin))
        f1_c0.append(f1_score(yte_bin, pred_bin, pos_label=1))
        f1_c1.append(f1_score(yte_bin, pred_bin, pos_label=0))
        # regressor
        reg = xgb.XGBRegressor(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=200,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=8,
            verbosity=0,
        )
        reg.fit(Xtr, ytr_reg)
        pred_reg = reg.predict(Xte)
        mae_glob.append(mean_absolute_error(yte_reg, pred_reg))
        mask = yte_reg <= 1000
        mae_below.append(mean_absolute_error(yte_reg[mask], pred_reg[mask]))
    results['xgboost'] = {
        'accuracy': float(np.mean(accs)),
        'global_f1': float(np.mean(f1s)),
        'class0_f1': float(np.mean(f1_c0)),
        'class1_f1': float(np.mean(f1_c1)),
        'global_mae': float(np.mean(mae_glob)),
        'below_1000_mae': float(np.mean(mae_below)),
    }
    json.dump(results, sys.stdout, indent=2)

if __name__ == '__main__':
    main()
