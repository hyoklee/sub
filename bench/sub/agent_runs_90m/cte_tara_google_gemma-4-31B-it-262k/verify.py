
import io
import numpy as np
import pandas as pd
import cte_read as cr
from datetime import datetime
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor

def main():
    print("--- Data Verification ---")
    
    # 1. Dimensions
    X_dtype, X_dims = cr.shape(cr.h5_tag("X"))
    y_dtype, y_dims = cr.shape(cr.h5_tag("y"))
    dt_dtype, dt_dims = cr.shape(cr.h5_tag("datetimes"))
    print(f"X dimensions: {X_dims}")
    print(f"y dimensions: {y_dims}")
    print(f"datetimes dimensions: {dt_dims}")

    # 2. Recording Period
    dts = cr.read_array(cr.h5_tag("datetimes"))
    def parse_dt(val):
        if isinstance(val, bytes): val = val.decode('utf-8')
        return datetime.strptime(val, "%Y-%m-%d %H:%M:%S%z")
    
    start_dt = parse_dt(dts[0])
    end_dt = parse_dt(dts[-1])
    duration = end_dt - start_dt
    print(f"Recording period: {start_dt} to {end_dt}, Duration: {duration}")

    # 3. Windows
    deltas = []
    for i in range(min(100, len(dts)-1)):
        d1 = parse_dt(dts[i])
        d2 = parse_dt(dts[i+1])
        deltas.append((d2 - d1).total_seconds())
    all_10s = all(d == 10.0 for d in deltas)
    print(f"Non-overlapping 10s windows (first 100): {all_10s}")

    # 4. Noisy Channels
    X_slice = cr.read_rows(cr.h5_tag("X"), 0, 1000)
    noisy_sum = np.sum(X_slice[:, 59:62, :])
    print(f"Noisy channels 59-61 sum (first 1000 rows): {noisy_sum}")

    # 5. Frequency Bands
    fbands_bytes = cr.read_file("fbands.csv")
    fbands_df = pd.read_csv(io.BytesIO(fbands_bytes))
    print(f"Number of frequency bands in fbands.csv: {len(fbands_df)}")

    # 6. Class Balance
    y = cr.read_array(cr.h5_tag("y"))
    nearby = np.sum(y < 1000)
    far = np.sum(y >= 1000)
    print(f"Class balance (1000m): nearby={nearby}, far={far}")

    # 7. Environmental Ranges
    met_bytes = cr.read_file("meteorological_daily_summary.csv")
    met_df = pd.read_csv(io.BytesIO(met_bytes))
    
    ranges = {}
    cols_map = {
        "wave height": ("waveHeight__sg__min [m]", "waveHeight__sg__max [m]"),
        "wave period": ("wavePeriod__sg__min [s]", "wavePeriod__sg__max [s]"),
        "wind speed": ("windSpeed__sg__min [m/s]", "windSpeed__sg__max [m/s]"),
        "water temp": ("waterTemperature__noaa__min [°C]", "waterTemperature__noaa__max [°C]"),
        "precip": ("precipitation__noaa__min [mm/h]", "precipitation__noaa__max [mm/h]"),
        "current speed": ("currentSpeed__sg__min [m/s]", "currentSpeed__sg__max [m/s]"),
    }
    for name, (cmin, cmax) in cols_map.items():
        ranges[name] = (met_df[cmin].min(), met_df[cmax].max())
    print(f"Environmental ranges: {ranges}")

    print("\n--- XGBoost Baseline (NC=250) ---")
    print("Running a small subset of the baseline to verify pipeline...")
    X_full = cr.read_array(cr.h5_tag("X"))
    X_avg = X_full.mean(axis=1)
    y_cls = (y < 1000).astype(int)
    
    dates = [parse_dt(dt).date() for dt in dts]
    unique_dates = sorted(list(set(dates)))
    
    # Just 1 fold for speed in this verify script
    test_date = unique_dates[0]
    train_mask = np.array([d != test_date for d in dates])
    test_mask = np.array([d == test_date for d in dates])
    
    X_train, X_test = X_avg[train_mask], X_avg[test_mask]
    y_cls_train, y_cls_test = y_cls[train_mask], y_cls[test_mask]
    
    clf = XGBClassifier(learning_rate=0.05, max_depth=10, n_estimators=500, random_state=42)
    clf.fit(X_train, y_cls_train)
    y_cls_pred = clf.predict(X_test)
    print(f"Subset Accuracy: {accuracy_score(y_cls_test, y_cls_pred):.4f}")

if __name__ == '__main__':
    main()
