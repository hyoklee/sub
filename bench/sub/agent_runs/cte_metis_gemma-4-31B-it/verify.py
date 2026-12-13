import cte_read as cr
import numpy as np
import pandas as pd
import time
import io
from datetime import datetime

# Note: xgboost and sklearn are required for the baseline reproduction.
# If they are missing in the environment, those parts will be skipped.
try:
    from xgboost import XGBClassifier, XGBRegressor
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    HAS_ML = True
except ImportError:
    HAS_ML = False

def verify_dimensions():
    print("Checking dimensions...")
    X_shape = cr.shape(cr.h5_tag("X"))
    y_shape = cr.shape(cr.h5_tag("y"))
    dt_shape = cr.shape(cr.h5_tag("datetimes"))
    type_shape = cr.shape(cr.h5_tag("ship_info/type"))
    len_shape = cr.shape(cr.h5_tag("ship_info/length"))
    beam_shape = cr.shape(cr.h5_tag("ship_info/beam"))
    return {"X": X_shape, "y": y_shape, "datetimes": dt_shape, "ship_info/type": type_shape, "ship_info/length": len_shape, "ship_info/beam": beam_shape}

def verify_time():
    print("Checking recording period...")
    dts = cr.read_array(cr.h5_tag("datetimes"))
    parsed = [datetime.strptime(d, "%Y-%m-%d %H:%M:%S%z") for d in dts]
    start, end = parsed[0], parsed[-1]
    duration = end - start
    diffs = np.diff([t.timestamp() for t in parsed])
    is_10s = np.all(np.isclose(diffs, 10.0))
    return {"start": start.isoformat(), "end": end.isoformat(), "duration_days": duration.days, "is_10s_windows": bool(is_10s), "num_windows": len(dts)}

def verify_noisy_channels():
    print("Checking noisy channels 59-61...")
    X_sample_start = cr.read_rows(cr.h5_tag("X"), 0, 1000)
    is_zero_start = np.all(X_sample_start[:, 59:62, :] == 0)
    X_sample_end = cr.read_rows(cr.h5_tag("X"), 73771, 74771)
    is_zero_end = np.all(X_sample_end[:, 59:62, :] == 0)
    return {"channels_59_61_zero": bool(is_zero_start and is_zero_end)}

def verify_freq_bands():
    print("Checking frequency bands...")
    fbands_bytes = cr.read_file("fbands.csv")
    fbands_df = pd.read_csv(io.StringIO(fbands_bytes.decode()))
    return {"num_bands": len(fbands_df)}

def verify_class_balance():
    print("Checking class balance at 1000m...")
    y = cr.read_array(cr.h5_tag("y"))
    nearby = np.sum(y < 1000)
    far = np.sum(y >= 1000)
    return {"nearby": int(nearby), "far": int(far), "total": int(len(y))}

def verify_environmental():
    print("Checking environmental ranges...")
    env_bytes = cr.read_file("meteorological_daily_summary.csv")
    env_df = pd.read_csv(io.StringIO(env_bytes.decode()))
    return {"env_data_present": True, "cols": list(env_df.columns), "rows": len(env_df)}

def run_xgboost_baseline():
    if not HAS_ML:
        return "ML libraries missing"
    print("Running XGBoost baseline...")
    X = cr.read_array(cr.h5_tag("X"))
    y = cr.read_array(cr.h5_tag("y"))
    dts = cr.read_array(cr.h5_tag("datetimes"))
    days = [d.split(" ")[0] for d in dts]
    unique_days = sorted(list(set(days)))
    y_clf = (y >= 1000).astype(int)
    X_avg_250 = np.mean(X, axis=1)
    clf_acc, clf_f1_global, clf_f1_0, clf_f1_1 = [], [], [], []
    reg_mae_global, reg_mae_1000 = [], []
    for i in range(10):
        test_day = unique_days[i]
        train_days = [d for d in unique_days if d != test_day]
        train_idx = [j for j, d in enumerate(days) if d in train_days]
        test_idx = [j for j, d in enumerate(days) if d == test_day]
        model_clf = XGBClassifier(learning_rate=0.05, max_depth=10, n_estimators=500, eval_metric="logloss")
        model_clf.fit(X_avg_250[train_idx], y_clf[train_idx])
        preds_clf = model_clf.predict(X_avg_250[test_idx])
        clf_acc.append(accuracy_score(y_clf[test_idx], preds_clf))
        clf_f1_global.append(f1_score(y_clf[test_idx], preds_clf, average="weighted"))
        clf_f1_0.append(f1_score(y_clf[test_idx], preds_clf, pos_label=0))
        clf_f1_1.append(f1_score(y_clf[test_idx], preds_clf, pos_label=1))
        model_reg = XGBRegressor(learning_rate=0.05, max_depth=10, n_estimators=500)
        model_reg.fit(X_avg_250[train_idx], y[train_idx])
        preds_reg = model_reg.predict(X_avg_250[test_idx])
        reg_mae_global.append(mean_absolute_error(y[test_idx], preds_reg))
        mask_1000 = y[test_idx] < 1000
        if np.any(mask_1000):
            reg_mae_1000.append(mean_absolute_error(y[test_idx][mask_1000], preds_reg[mask_1000]))
    return {
        "clf_accuracy": np.mean(clf_acc), "clf_f1_global": np.mean(clf_f1_global),
        "clf_f1_0": np.mean(clf_f1_0), "clf_f1_1": np.mean(clf_f1_1),
        "reg_mae_global": np.mean(reg_mae_global), "reg_mae_1000": np.mean(reg_mae_1000)
    }

if __name__ == "__main__":
    start_time = time.time()
    results = {}
    try:
        results["dimensions"] = verify_dimensions()
        results["time"] = verify_time()
        results["noisy_channels"] = verify_noisy_channels()
        results["freq_bands"] = verify_freq_bands()
        results["class_balance"] = verify_class_balance()
        results["environmental"] = verify_environmental()
        results["xgboost"] = run_xgboost_baseline()
    except Exception as e:
        print(f"Error during verification: {e}")
    
    results["total_read_time"] = time.time() - start_time
    print(results)
