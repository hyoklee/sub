import os
import time
import numpy as np
import pandas as pd
import io
from datetime import datetime
import cte_read as cr
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import KFold

def get_day_folds(datetimes):
    # Group indices by day
    day_map = {}
    for i, dt in enumerate(datetimes):
        dt_str = dt.decode('utf-8') if isinstance(dt, bytes) else dt
        day = dt_str.split(' ')[0]
        if day not in day_map:
            day_map[day] = []
        day_map[day].append(i)
    
    sorted_days = sorted(day_map.keys())
    return [day_map[day] for day in sorted_days]

def verify():
    results = {}
    start_time = time.time()

    # 1. Dimensions
    X_shape = cr.shape(cr.h5_tag("X"))[1] # (dtype, shape)
    # The cr.shape returns (dtype, shape_tuple)
    X_full_shape = cr.shape(cr.h5_tag("X"))[1]
    y_full_shape = cr.shape(cr.h5_tag("y"))[1]
    dt_full_shape = cr.shape(cr.h5_tag("datetimes"))[1]
    
    results["X_shape"] = X_full_shape
    results["y_shape"] = y_full_shape
    results["dt_shape"] = dt_full_shape

    # 2 & 3. Recording period and windows
    dts = cr.read_array(cr.h5_tag("datetimes"))
    parsed_dts = [datetime.strptime(dt.decode('utf-8') if isinstance(dt, bytes) else dt, "%Y-%m-%d %H:%M:%S%z") for dt in dts]
    duration = parsed_dts[-1] - parsed_dts[0]
    diffs = np.diff([dt.timestamp() for dt in parsed_dts])
    
    results["duration_days"] = duration.days + duration.seconds/86400
    results["is_10s_windows"] = np.allclose(diffs, 10.0)

    # 4. Noisy channels 59-61
    X_sample = cr.read_rows(cr.h5_tag("X"), 0, 1000)
    results["noisy_channels_zero"] = np.all(X_sample[:, 59:62, :] == 0)

    # 5. Sensor range: n_channels
    results["n_channels"] = X_full_shape[1]

    # 6. Frequency bands
    fbands_bytes = cr.read_file("fbands.csv")
    fbands = pd.read_csv(io.StringIO(fbands_bytes.decode()))
    results["n_bands"] = len(fbands)

    # 7. Class balance (threshold 1000m)
    y = cr.read_array(cr.h5_tag("y"))
    nearby = np.sum(y < 1000)
    no_nearby = np.sum(y >= 1000)
    results["class_balance_nearby"] = nearby
    results["class_balance_no_nearby"] = no_nearby

    # 8. Environmental ranges
    met_bytes = cr.read_file("meteorological_daily_summary.csv")
    met = pd.read_csv(io.StringIO(met_bytes.decode()))
    env_vars = {
        "wave_height": ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]"),
        "wave_period": ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]"),
        "wind_speed": ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]"),
        "water_temp": ("waterTemperature__noaa__min [°C]", "waterTemperature__noaa__max [°C]"),
        "precip": ("precipitation__noaa__min [mm/h]", "precipitation__noaa__max [mm/h]"),
        "current_speed": ("currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]"),
    }
    env_results = {}
    for var, (min_col, max_col) in env_vars.items():
        env_results[var] = (met[min_col].min(), met[max_col].max())
    results["env_ranges"] = env_results

    # 9. XGBoost Baseline
    # To avoid memory issues, we read X and y
    X = cr.read_array(cr.h5_tag("X"))
    y = cr.read_array(cr.h5_tag("y"))
    
    # Day-wise folds
    day_folds = get_day_folds(dts)
    
    # NC=250 averaging: X is (N, 250, 100). Average across channels.
    X_avg = np.mean(X, axis=1) # (N, 100)
    
    # Classification Task (threshold 1000m)
    y_clf = (y < 1000).astype(int) # 1: nearby, 0: no-nearby. 
    # WAIT: Paper says "class 0 and class 1 cases refer to vessels closer or further than the distance threshold"
    # So: y < 1000 -> Class 0, y >= 1000 -> Class 1.
    y_clf_paper = (y >= 1000).astype(int) 

    clf_metrics = []
    for i in range(len(day_folds)):
        test_idx = day_folds[i]
        train_idx = np.concatenate([day_folds[j] for j in range(len(day_folds)) if j != i])
        
        X_train, X_test = X_avg[train_idx], X_avg[test_idx]
        y_train, y_test = y_clf_paper[train_idx], y_clf_paper[test_idx]
        
        model = XGBClassifier(learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        clf_metrics.append({
            "acc": accuracy_score(y_test, preds),
            "f1_global": f1_score(y_test, preds),
            "f1_class0": f1_score(y_test, preds, pos_label=0),
            "f1_class1": f1_score(y_test, preds, pos_label=1),
        })
    
    clf_res = pd.DataFrame(clf_metrics).mean()
    results["xgb_clf"] = clf_res.to_dict()

    # Regression Task
    reg_metrics = []
    for i in range(len(day_folds)):
        test_idx = day_folds[i]
        train_idx = np.concatenate([day_folds[j] for j in range(len(day_folds)) if j != i])
        
        X_train, X_test = X_avg[train_idx], X_avg[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model = XGBRegressor(learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Global MAE
        global_mae = mean_absolute_error(y_test, preds)
        # Below 1000m MAE
        mask = y_test < 1000
        below_1000_mae = mean_absolute_error(y_test[mask], preds[mask]) if np.any(mask) else np.nan
        
        reg_metrics.append({
            "global_mae": global_mae,
            "below_1000_mae": below_1000_mae
        })
        
    reg_res = pd.DataFrame(reg_metrics).mean()
    results["xgb_reg"] = reg_res.to_dict()

    end_time = time.time()
    results["read_time"] = end_time - start_time
    
    return results

if __name__ == "__main__":
    res = verify()
    for k, v in res.items():
        print(f"{k}: {v}")
