#!/usr/bin/env python3
"""Verification script for Marlinks-NS DAS dataset.
It computes various statistics reported in the paper and checks consistency.
"""
import os, sys, zipfile
import numpy as np, pandas as pd
import h5py, json
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor

DATA_ROOT = Path(__file__).parent / "data"
H5_PATH = DATA_ROOT / "dataset_sensor_range_1440_1690_0.h5"
MISC_ZIP = DATA_ROOT / "misc.zip"

def load_h5():
    with h5py.File(H5_PATH, "r") as f:
        X = f["X"][:]  # shape (Nwindows, Nchannels, Nbands)
        y = f["y"][:]  # (Nwindows,)
        dt = f["datetimes"][:].astype(str)
        # Load ship info group (may be empty or contain type, length, beam)
    ship_grp = f.get("ship_info")
    ship = {}
    if ship_grp is not None:
        for k in ship_grp.keys():
            ship[k] = ship_grp[k][:].astype(str)
    return X, y, dt, ship

def check_noisy_channels(X):
    # indices 59,60,61 should be all zeros
    noisy = X[:, 59:62, :]
    return np.all(noisy == 0)

def load_fbands():
    # extract fbands.csv from misc.zip
    with zipfile.ZipFile(MISC_ZIP) as z:
        with z.open("misc/fbands.csv") as f:
            df = pd.read_csv(f)
    return df

def class_balance(y, threshold=1000.0):
    near = (y <= threshold).sum()
    far = (y > threshold).sum()
    return near, far

def day_wise_folds(datetimes):
    # return list of arrays of indices per day (UTC date part)
    dates = pd.to_datetime(datetimes).date
    df = pd.DataFrame({"idx": np.arange(len(dates)), "date": dates})
    folds = [group["idx"].values for _, group in df.groupby("date")]
    return folds

def avg_over_channels(X):
    # average across channel axis -> shape (Nwindows, Nbands)
    return X.mean(axis=1)

def xgboost_classification(X, y, folds):
    # train on 9 folds, test on 1, repeat
    preds = []
    trues = []
    for i in range(len(folds)):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = XGBClassifier(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=200,
            tree_method='hist',
            n_jobs=4,
            objective="binary:logistic",
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
        )
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        preds.append(pred)
        trues.append(y_test)
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    # classwise F1
    f1_0 = f1_score(y_true, y_pred, pos_label=0)
    f1_1 = f1_score(y_true, y_pred, pos_label=1)
    return acc, f1, f1_0, f1_1

def xgboost_regression(X, y, folds):
    mae_all = []
    mae_below = []
    for i in range(len(folds)):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = XGBRegressor(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=200,
            tree_method='hist',
            n_jobs=4,
            objective="reg:squarederror",
            verbosity=0,
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae_all.append(mean_absolute_error(y_test, pred))
        mask = y_test <= 1000.0
        if mask.sum()>0:
            mae_below.append(mean_absolute_error(y_test[mask], pred[mask]))
    global_mae = np.mean(mae_all)
    below_mae = np.mean(mae_below) if mae_below else None
    return global_mae, below_mae

def load_meteorology():
    with zipfile.ZipFile(MISC_ZIP) as z:
        with z.open("misc/meteorological_daily_summary.csv") as f:
            df = pd.read_csv(f)
    return df

def main():
    X, y_dist, dt, ship = load_h5()
    # dimensions
    dims = {
        "Nwindows": X.shape[0],
        "Nchannels": X.shape[1],
        "Nbands": X.shape[2],
    }
    # noisy channels check
    noisy_ok = check_noisy_channels(X)
    # frequency bands file
    fbands = load_fbands()
    num_bands = len(fbands)
    # class balance
    near, far = class_balance(y_dist, threshold=1000.0)
    # day-wise folds
    folds = day_wise_folds(dt)
    # average over channels
    X_avg = avg_over_channels(X)
    # binary labels for classification
    y_bin = (y_dist <= 1000.0).astype(int)
    # classification baseline
    acc, f1_global, f1_0, f1_1 = xgboost_classification(X_avg, y_bin, folds)
    # regression baseline
    mae_global, mae_below = xgboost_regression(X_avg, y_dist, folds)
    # meteorology ranges
    met = load_meteorology()
    met_ranges = {col: (met[col].min(), met[col].max()) for col in met.columns if col!='day'}
    result = {
        "dimensions": dims,
        "noisy_channels_zero": bool(noisy_ok),
        "num_frequency_bands": num_bands,
        "class_balance": {"near<=1000": int(near), "far>1000": int(far)},
        "classification": {
            "accuracy": acc,
            "global_f1": f1_global,
            "class0_f1": f1_0,
            "class1_f1": f1_1,
        },
        "regression": {
            "global_mae": mae_global,
            "below_1000_mae": mae_below,
        },
        "meteorology_ranges": met_ranges,
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
