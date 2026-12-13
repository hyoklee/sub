import h5py
import numpy as np
import pandas as pd
import time
import zipfile
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

def verify():
    h5_path = "data/dataset_sensor_range_1440_1690_0.h5"
    misc_zip = "data/misc.zip"
    
    start_time = time.time()
    
    # 1. Dimensions and Data Loading
    with h5py.File(h5_path, "r") as f:
        X = f["X"][:]
        y = f["y"][:]
        raw_dts = f["datetimes"][:]
        ship_info = {key: f["ship_info"][key][:] for key in f["ship_info"].keys()}
        
        X_shape = X.shape
        y_shape = y.shape
        dt_shape = raw_dts.shape
        ship_info_dims = {key: val.shape for key, val in ship_info.items()}
        
        # 2. Recording period and windows
        dt_series = pd.to_datetime([d.decode("utf-8") if isinstance(d, bytes) else str(d) for d in raw_dts], utc=True)
        first_dt = dt_series[0]
        last_dt = dt_series[-1]
        unique_days = np.unique(dt_series.date)
        num_days = len(unique_days)
        diffs = pd.Series(dt_series).diff().dt.total_seconds().dropna()
        all_10s = (diffs == 10).all()
        
        # 3. Noisy channels 59-61
        noisy_channels = [59, 60, 61]
        channel_sums = [np.sum(np.abs(X[:, ch, :])) for ch in noisy_channels]
        
        # 4. Class balance at 1000m
        vessel_nearby = np.sum(y <= 1000)
        no_vessel_nearby = np.sum(y > 1000)

    # 5. Frequency bands check
    with zipfile.ZipFile(misc_zip, 'r') as z:
        with z.open('misc/fbands.csv') as f:
            fbands_df = pd.read_csv(f, header=None)
            num_bands = len(fbands_df)

    # 6. Environmental ranges check
    with zipfile.ZipFile(misc_zip, 'r') as z:
        with z.open('misc/meteorological_daily_summary.csv') as f:
            meteo_df = pd.read_csv(f)
            # Get min/max across the campaign for the variables
            env_ranges = {}
            for col in meteo_df.columns:
                if 'min' in col or 'max' in col:
                    env_ranges[col] = (meteo_df[col].min(), meteo_df[col].max())

    # 7. XGBoost Baseline
    # Using the exact parameters from the paper
    X_avg_250 = np.mean(X, axis=1)
    y_det_paper = (y > 1000).astype(int) # Class 0: nearby, Class 1: far
    dates = dt_series.date
    
    results_det = []
    results_reg_global = []
    results_reg_below1000 = []
    
    for test_day in unique_days:
        test_mask = (dates == test_day)
        train_mask = ~test_mask
        
        X_train, X_test = X_avg_250[train_mask], X_avg_250[test_mask]
        y_det_train, y_det_test = y_det_paper[train_mask], y_det_paper[test_mask]
        y_reg_train, y_reg_test = y[train_mask], y[test_mask]
        
        # Detection
        clf = XGBClassifier(learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_det_train)
        preds_det = clf.predict(X_test)
        results_det.append([
            accuracy_score(y_det_test, preds_det),
            f1_score(y_det_test, preds_det),
            f1_score(y_det_test, preds_det, pos_label=0),
            f1_score(y_det_test, preds_det, pos_label=1)
        ])
        
        # Regression
        reg = XGBRegressor(learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42, n_jobs=-1)
        reg.fit(X_train, y_reg_train)
        preds_reg = reg.predict(X_test)
        results_reg_global.append(mean_absolute_error(y_reg_test, preds_reg))
        mask_below = y_reg_test <= 1000
        results_reg_below1000.append(mean_absolute_error(y_reg_test[mask_below], preds_reg[mask_below]) if np.any(mask_below) else np.nan)

    res_det_avg = np.mean(results_det, axis=0)
    res_reg_global_avg = np.nanmean(results_reg_global)
    res_reg_below_avg = np.nanmean(results_reg_below1000)
    
    end_time = time.time()
    
    return {
        "X_shape": X_shape, "y_shape": y_shape, "dt_shape": dt_shape, "ship_info_dims": ship_info_dims,
        "num_days": num_days, "all_10s": all_10s, "channel_sums": channel_sums,
        "class_balance": (vessel_nearby, no_vessel_nearby), "num_bands": num_bands,
        "env_ranges": env_ranges, "det_metrics": res_det_avg, "reg_metrics": (res_reg_global_avg, res_reg_below_avg),
        "runtime": end_time - start_time
    }

if __name__ == "__main__":
    print(verify())
