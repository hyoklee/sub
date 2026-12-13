"""Verification script for Marlinks-NS DAS dataset findings.
It reproduces key numbers reported in the paper using the ingested clio-core data.
"""
import os, sys, json

# Ensure the workspace root is on PYTHONPATH for cte_read import
workspace_root = os.path.abspath(os.path.dirname(__file__))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

import cte_read as cr
import numpy as np
import pandas as pd

def main():
    # Shapes
    dtype_x, shape_x = cr.shape(cr.h5_tag("X"))
    dtype_y, shape_y = cr.shape(cr.h5_tag("y"))
    dtype_dt, shape_dt = cr.shape(cr.h5_tag("datetimes"))
    # ship_info type shape
    dtype_ship, shape_ship = cr.shape(cr.h5_tag("ship_info/type"))
    print("X shape:", shape_x)
    print("y shape:", shape_y)
    print("datetimes shape:", shape_dt)
    print("ship_info/type shape:", shape_ship)

    # Number of instances
    n_instances = shape_x[0]
    print("Number of instances (should be 74771):", n_instances)

    # Recording period (days)
    # datetimes are stored as ISO‑8601 byte strings
    raw_dt = cr.read_array(cr.h5_tag("datetimes"))
    # Decode bytes to str
    dt_strings = [s.decode('utf-8') for s in raw_dt]
    datetimes = pd.to_datetime(dt_strings)
    start = datetimes[0]
    end = datetimes[-1]
    duration_days = (end - start).days + 1
    print("Recording start:", start)
    print("Recording end:", end)
    print("Recording duration (days):", duration_days)

    # Class balance at 1000m threshold
    distances = cr.read_array(cr.h5_tag("y"))  # assuming y stores distance (float)
    threshold = 1000.0
    near = np.sum(distances <= threshold)
    far = np.sum(distances > threshold)
    print("Instances with distance <=1000m:", int(near))
    print("Instances with distance >1000m:", int(far))

    # Frequency bands from fbands.csv
    fbands_bytes = cr.read_file("fbands.csv")
    import io
    fbands = pd.read_csv(io.StringIO(fbands_bytes.decode()))
    print("Frequency bands count (rows):", len(fbands))

    # Noisy channels 59-61 statistics (std across instances)
    X = cr.read_array(cr.h5_tag("X"))  # shape (N, 250, 100)
    noisy_idxs = [58, 59, 60]  # zero‑based indices for channels 59‑61
    noisy_std = X[:, noisy_idxs, :].std(axis=(0,2))
    print("Std of noisy channels 59‑61 (per channel):", noisy_std)

    # Channel depth range check: attributes may contain channel depths
    attrs = cr.attributes(cr.h5_tag())
    # Look for a key that holds channel depths, e.g., "channel_depths"
    depths = attrs.get('channel_depths')
    if depths is not None:
        depths = np.array(depths)
        mask = (depths >= 14702) & (depths <= 17255)
        print("Number of channels between 14702 and 17255 m:", int(mask.sum()))
    else:
        print("Channel depth attribute not found in H5 attributes.")

    # XGBoost baseline (Day‑wise 10‑fold CV) – using up to 5000 instances for feasibility
    try:
        from xgboost import XGBClassifier
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import accuracy_score
        y_bin = (distances <= threshold).astype(int)
        # groups will be defined after sub_n is known
        cv = GroupKFold(n_splits=10)
        accs = []
        # Limit to first 5000 instances for speed
        sub_n = min(5000, n_instances)
        X_sub = X[:sub_n]
        distances_sub = distances[:sub_n]
        groups = datetimes.dayofyear[:sub_n]
        y_bin = (distances_sub <= threshold).astype(int)
        X_flat = X_sub.reshape(sub_n, -1)
        for train_idx, test_idx in cv.split(X_flat, y_bin, groups):
            model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
            model.fit(X_flat[train_idx], y_bin[train_idx])
            preds = model.predict(X_flat[test_idx])
            accs.append(accuracy_score(y_bin[test_idx], preds))
        print("XGBoost day‑wise 10‑fold CV accuracy mean:", np.mean(accs))
        print("Individual fold accuracies:", accs)
    except Exception as e:
        print("XGBoost baseline could not be reproduced (reason):", e)

if __name__ == "__main__":
    main()
