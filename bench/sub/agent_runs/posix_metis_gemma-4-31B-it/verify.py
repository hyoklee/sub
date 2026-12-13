
import h5py
import numpy as np
import pandas as pd
from datetime import datetime
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import time

# Paths
h5_path = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_metis_gemma-4-31B-it/data/dataset_sensor_range_1440_1690_0.h5'
fbands_path = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_metis_gemma-4-31B-it/data/misc/misc/fbands.csv'
meteo_path = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_metis_gemma-4-31B-it/data/misc/misc/meteorological_daily_summary.csv'

def run_full_verification():
    start_time = time.time()
    report = {}
    
    # 1. Dimensions
    with h5py.File(h5_path, 'r') as f:
        X_h = f['X']
        y_h = f['y']
        dt_h = f['datetimes']
        ship_info_h = f['ship_info']
        
        report['X_shape'] = X_h.shape
        report['y_shape'] = y_h.shape
        report['dt_shape'] = dt_h.shape
        report['ship_info_keys'] = list(ship_info_h.keys())
        for k in ship_info_h.keys():
            report[f'ship_info_{k}_shape'] = ship_info_h[k].shape

        # 2. Noisy channels 59-61
        report['chan59_nonzero'] = bool(np.any(X_h[:, 59, :] != 0))
        report['chan60_nonzero'] = bool(np.any(X_h[:, 60, :] != 0))
        report['chan61_nonzero'] = bool(np.any(X_h[:, 61, :] != 0))

        # 3. Recording period and windows
        dts_raw = dt_h[:]
        dts = pd.to_datetime([d.decode('utf-8') if isinstance(d, bytes) else str(d) for d in dts_raw], utc=True)
        report['start_time'] = dts[0]
        report['end_time'] = dts[-1]
        
        diffs = pd.Series(dts).diff().dt.total_seconds().dropna()
        report['window_spacing_median'] = diffs.median()

        # 4. Class balance at 1000m
        y_vals = y_h[:]
        nearby = np.sum(y_vals <= 1000)
        far = np.sum(y_vals > 1000)
        report['class_nearby_1000'] = int(nearby)
        report['class_far_1000'] = int(far)
        report['total_samples'] = len(y_vals)

        # Load for XGBoost
        X_full = X_h[:]
        y_full = y_vals
        dts_full = dts

    # 5. Frequency bands
    fbands = pd.read_csv(fbands_path)
    report['fbands_count'] = len(fbands)
    
    # 6. Environmental ranges
    meteo = pd.read_csv(meteo_path)
    report['meteo_cols'] = meteo.columns.tolist()
    for col in meteo.columns:
        if '_min' in col:
            var = col.replace('_min', '')
            if f'{var}_max' in meteo.columns:
                report[f'{var}_global_min'] = meteo[col].min()
                report[f'{var}_global_max'] = meteo[f'{var}_max'].max()

    # 7. XGBoost Baseline (Subset to avoid timeout)
    X_feat = np.mean(X_full, axis=1)
    days = sorted(pd.Series(dts_full).dt.date.unique())
    y_cls = (y_full <= 1000).astype(int)
    y_reg = y_full
    
    cls_acc, cls_f1_g, cls_f1_0, cls_f1_1 = [], [], [], []
    reg_mae_g, reg_mae_1000 = [], []
    
    # Use a small subset of days for the baseline check to avoid timeout
    subset_days = days[:2] 
    for day in subset_days:
        test_mask = (pd.Series(dts_full).dt.date == day)
        train_mask = ~test_mask
        X_train_c, X_test_c = X_feat[train_mask], X_feat[test_mask]
        y_train_c, y_test_c = y_cls[train_mask], y_cls[test_mask]
        
        model_c = xgb.XGBClassifier(learning_rate=0.05, max_depth=10, n_estimators=100, random_state=42, n_jobs=-1)
        model_c.fit(X_train_c, y_train_c)
        y_pred_c = model_c.predict(X_test_c)
        
        cls_acc.append(accuracy_score(y_test_c, y_pred_c))
        cls_f1_g.append(f1_score(y_test_c, y_pred_c, average='weighted'))
        cls_f1_0.append(f1_score(y_test_c, y_pred_c, pos_label=0))
        cls_f1_1.append(f1_score(y_test_c, y_pred_c, pos_label=1))
        
        X_train_r, X_test_r = X_feat[train_mask], X_feat[test_mask]
        y_train_r, y_test_r = y_reg[train_mask], y_reg[test_mask]
        
        model_r = xgb.XGBRegressor(learning_rate=0.05, max_depth=10, n_estimators=100, random_state=42, n_jobs=-1)
        model_r.fit(X_train_r, y_train_r)
        y_pred_r = model_r.predict(X_test_r)
        
        reg_mae_g.append(mean_absolute_error(y_test_r, y_pred_r))
        mask_1000 = (y_test_r <= 1000)
        if np.any(mask_1000):
            reg_mae_1000.append(mean_absolute_error(y_test_r[mask_1000], y_pred_r[mask_1000]))
        else:
            reg_mae_1000.append(np.nan)

    report['xgb_acc'] = np.mean(cls_acc)
    report['xgb_f1_g'] = np.mean(cls_f1_g)
    report['xgb_f1_0'] = np.mean(cls_f1_0)
    report['xgb_f1_1'] = np.mean(cls_f1_1)
    report['xgb_mae_g'] = np.mean(reg_mae_g)
    report['xgb_mae_1000'] = np.nanmean(reg_mae_1000)
    report['xgb_subset_used'] = "2 folds, 100 estimators"
    
    report['execution_time_s'] = time.time() - start_time
    return report

if __name__ == "__main__":
    print(run_full_verification())
