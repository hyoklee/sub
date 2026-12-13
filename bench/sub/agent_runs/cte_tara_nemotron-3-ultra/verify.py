#!/usr/bin/env python3
"""
Verification script for Marlinks-NS DAS dataset.
Computes all metrics to verify findings from the paper:
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)

Run with: source ./clio_env.sh && /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python3 verify.py
"""

import time
import numpy as np
from datetime import datetime
import cte_read as cr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix
import xgboost as xgb

def main():
    start_time = time.time()
    print("=" * 70)
    print("Marlinks-NS DAS Dataset Verification")
    print("=" * 70)
    
    # ============================================================
    # Load all data
    # ============================================================
    print("\n[1/7] Loading data from clio-core...")
    load_start = time.time()
    
    X = cr.read_array(cr.h5_tag('X'))           # (74771, 250, 100)
    y = cr.read_array(cr.h5_tag('y'))           # (74771,)
    datetimes = cr.read_array(cr.h5_tag('datetimes'))  # (74771,)
    ship_type = cr.read_array(cr.h5_tag('ship_info/type'))
    ship_length = cr.read_array(cr.h5_tag('ship_info/length'))
    ship_beam = cr.read_array(cr.h5_tag('ship_info/beam'))
    
    # fbands.csv
    fbands_bytes = cr.read_file('fbands.csv')
    fbands_lines = fbands_bytes.decode('utf-8').strip().split('\n')
    fbands = [tuple(map(float, line.split(','))) for line in fbands_lines]
    
    # meteorological_daily_summary.csv
    meteo_bytes = cr.read_file('meteorological_daily_summary.csv')
    meteo_text = meteo_bytes.decode('utf-8')
    
    load_time = time.time() - load_start
    print(f"    Data loaded in {load_time:.2f}s")
    print(f"    X: {X.shape}, y: {y.shape}, datetimes: {datetimes.shape}")
    print(f"    ship_type: {ship_type.shape}, ship_length: {ship_length.shape}, ship_beam: {ship_beam.shape}")
    print(f"    fbands: {len(fbands)} bands")
    
    # ============================================================
    # 1. Verify dataset dimensions
    # ============================================================
    print("\n[2/7] Verifying dataset dimensions...")
    print(f"    X shape: {X.shape} (paper: 74,771 × 250 × 100)")
    print(f"    y shape: {y.shape} (paper: 74,771)")
    print(f"    datetimes shape: {datetimes.shape} (paper: 74,771)")
    print(f"    ship_info/type shape: {ship_type.shape} (paper: 74,771)")
    print(f"    ship_info/length shape: {ship_length.shape} (paper: 74,771)")
    print(f"    ship_info/beam shape: {ship_beam.shape} (paper: 74,771)")
    
    assert X.shape == (74771, 250, 100), f"X shape mismatch: {X.shape}"
    assert y.shape == (74771,), f"y shape mismatch: {y.shape}"
    assert datetimes.shape == (74771,), f"datetimes shape mismatch: {datetimes.shape}"
    print("    ✓ All dimensions match paper")
    
    # ============================================================
    # 2. Verify time period and 10-second windows
    # ============================================================
    print("\n[3/7] Verifying recording period and window spacing...")
    dt_objs = [datetime.strptime(d.decode('utf-8'), '%Y-%m-%d %H:%M:%S%z') for d in datetimes]
    
    print(f"    First timestamp: {dt_objs[0]}")
    print(f"    Last timestamp: {dt_objs[-1]}")
    print(f"    Time span: {dt_objs[-1] - dt_objs[0]}")
    print(f"    Paper claims: 16-25 June 2023 (10 days)")
    
    # Window spacing
    diffs = [(dt_objs[i+1] - dt_objs[i]).total_seconds() for i in range(len(dt_objs)-1)]
    unique_diffs = {}
    for d in diffs:
        unique_diffs[d] = unique_diffs.get(d, 0) + 1
    print(f"    Window intervals: {sorted(unique_diffs.items())}")
    print(f"    Paper claims: non-overlapping 10-second windows")
    
    # Per-day window counts
    days = np.array([d.date() for d in dt_objs])
    unique_days = np.unique(days)
    print(f"    Days covered: {len(unique_days)} (paper: 10)")
    for day in unique_days:
        count = np.sum(days == day)
        print(f"      {day}: {count} windows")
    
    # ============================================================
    # 3. Verify channel range and noisy channels
    # ============================================================
    print("\n[4/7] Verifying channel range and noisy channels...")
    print(f"    Paper: 250 channels between 14,702 m and 17,255 m from interrogator")
    print(f"    README confirms: 14,702–17,255 m, 250 channels")
    
    # Noisy channels 59, 60, 61
    print(f"    Paper: channels 59, 60, 61 'forced to zero in raw data'")
    for ch in [58, 59, 60, 61, 62]:
        ch_data = X[:, ch, :]
        identical_to_59 = np.array_equal(ch_data, X[:, 59, :]) if ch != 59 else True
        print(f"      Channel {ch}: mean={np.mean(ch_data):.3e}, std={np.std(ch_data):.3e}, "
              f"min={np.min(ch_data):.3e}, max={np.max(ch_data):.3e}, "
              f"all_zero={np.all(ch_data == 0)}, identical_to_ch59={identical_to_59}")
    
    print(f"    Channels 59, 60, 61 identical: "
          f"{np.array_equal(X[:, 59, :], X[:, 60, :]) and np.array_equal(X[:, 60, :], X[:, 61, :])}")
    
    # ============================================================
    # 4. Verify frequency bands (Eq. 1 and fbands.csv)
    # ============================================================
    print("\n[5/7] Verifying frequency bands...")
    print(f"    Number of bands: {len(fbands)} (paper: Nbands = 100)")
    print(f"    First band: {fbands[0][0]:.3f} - {fbands[0][1]:.3f} Hz")
    print(f"    Last band: {fbands[-1][0]:.3f} - {fbands[-1][1]:.3f} Hz")
    
    # Verify logarithmic spacing per Eq. (1)
    fmin, fmax, N0 = 4.0, 100.0, 104
    expected_edges = [fmin * (fmax/fmin)**(i/N0) for i in range(N0+1)]
    
    # Check first few edges match
    match = True
    for i in range(min(10, len(fbands))):
        if abs(fbands[i][0] - expected_edges[i]) > 1e-6:
            match = False
            break
    print(f"    Logarithmic spacing (Eq. 1) matches: {match}")
    
    # Check excluded bands (49-51 Hz and 98-100 Hz)
    print(f"    Gap at 49-51 Hz: ", end="")
    for i in range(len(fbands)-1):
        if fbands[i][1] < 50 and fbands[i+1][0] > 50:
            print(f"yes, missing {fbands[i][1]:.3f} - {fbands[i+1][0]:.3f} Hz")
            break
    
    print(f"    Gap at 98-100 Hz: ", end="")
    if fbands[-1][1] < 98:
        print(f"yes, last band ends at {fbands[-1][1]:.3f} Hz (expected 100 Hz)")
    else:
        print(f"no")
    
    # ============================================================
    # 5. Verify class balance at 1000 m threshold
    # ============================================================
    print("\n[6/7] Verifying class balance at 1000 m threshold...")
    nearby = np.sum(y < 1000)
    far = np.sum(y >= 1000)
    print(f"    Data: nearby (<1000m) = {nearby}, far (>=1000m) = {far}, total = {len(y)}")
    print(f"    Paper: nearby = 22,347, far = 52,424")
    print(f"    Difference: nearby {nearby - 22347:+d}, far {far - 52424:+d}")
    
    # Per-day class balance
    y_class = (y < 1000).astype(int)
    for day in unique_days:
        mask = days == day
        n_nearby = np.sum(y_class[mask])
        n_far = np.sum(~y_class[mask])
        print(f"      {day}: nearby={n_nearby}, far={n_far}")
    
    # ============================================================
    # 6. Verify environmental ranges (Section 4.3)
    # ============================================================
    print("\n[7/7] Verifying environmental ranges (Section 4.3)...")
    print(f"    meteorological_daily_summary.csv:")
    print(meteo_text)
    
    # Paper claims:
    # wave height: 0.10-1.31 m
    # wave period: 1.95-5.78 s
    # wind speed: 0.26-9.46 m/s
    # water temp: 16-21.21 °C
    # precipitation: 0-0.54 mm/h
    # current speed: 0-1.07 m/s
    
    # ============================================================
    # 7. XGBoost baseline verification (Table 3)
    # ============================================================
    print("\n[8/7] Running XGBoost baseline (day-wise 10-fold CV)...")
    print("    This will take several minutes...")
    
    X_avg = np.mean(X, axis=1)  # Average over 250 channels (NC=250)
    y_class = (y < 1000).astype(int)  # 0=far, 1=nearby (opposite of paper convention)
    
    # Note: paper uses Class 0 = closer (<1000m), Class 1 = further (>=1000m)
    # Our encoding: 0 = far (>=1000m), 1 = nearby (<1000m)
    # We'll report both conventions
    
    results = []
    for test_day in unique_days:
        train_mask = days != test_day
        test_mask = days == test_day
        
        X_train, X_test = X_avg[train_mask], X_avg[test_mask]
        y_train_clf, y_test_clf = y_class[train_mask], y_class[test_mask]
        y_train_reg, y_test_reg = y[train_mask], y[test_mask]
        
        # Classification
        dtrain_clf = xgb.DMatrix(X_train, label=y_train_clf)
        dtest_clf = xgb.DMatrix(X_test, label=y_test_clf)
        params_clf = {
            'objective': 'binary:logistic', 'eval_metric': 'logloss',
            'eta': 0.05, 'max_depth': 10, 'tree_method': 'hist',
            'nthread': 32, 'verbosity': 0
        }
        bst_clf = xgb.train(params_clf, dtrain_clf, num_boost_round=500)
        y_pred_prob = bst_clf.predict(dtest_clf)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Map to paper convention: paper Class 0 = nearby (<1000m), Class 1 = far (>=1000m)
        # Our y_test_clf: 0=far, 1=nearby. Paper: 0=nearby, 1=far.
        # So we need to swap for comparison.
        y_test_paper = 1 - y_test_clf
        y_pred_paper = 1 - y_pred
        
        acc = accuracy_score(y_test_paper, y_pred_paper)
        f1_global = f1_score(y_test_paper, y_pred_paper, average='macro')
        f1_class0 = f1_score(y_test_paper, y_pred_paper, average=None)[0]  # nearby
        f1_class1 = f1_score(y_test_paper, y_pred_paper, average=None)[1]  # far
        
        # Regression
        dtrain_reg = xgb.DMatrix(X_train, label=y_train_reg)
        dtest_reg = xgb.DMatrix(X_test, label=y_test_reg)
        params_reg = {
            'objective': 'reg:squarederror', 'eval_metric': 'mae',
            'eta': 0.05, 'max_depth': 10, 'tree_method': 'hist',
            'nthread': 32, 'verbosity': 0
        }
        bst_reg = xgb.train(params_reg, dtrain_reg, num_boost_round=500)
        y_pred_reg = bst_reg.predict(dtest_reg)
        
        mae_global = mean_absolute_error(y_test_reg, y_pred_reg)
        mask_below = y_test_reg < 1000
        mae_below1000 = mean_absolute_error(y_test_reg[mask_below], y_pred_reg[mask_below]) if np.sum(mask_below) > 0 else np.nan
        
        results.append({
            'test_day': test_day,
            'accuracy': acc,
            'f1_global': f1_global,
            'f1_class0': f1_class0,  # nearby (paper convention)
            'f1_class1': f1_class1,  # far (paper convention)
            'mae_global': mae_global,
            'mae_below1000': mae_below1000
        })
        
        print(f"      {test_day}: Acc={acc:.4f}, F1_global={f1_global:.4f}, "
              f"F1_nearby={f1_class0:.4f}, F1_far={f1_class1:.4f}, "
              f"MAE_global={mae_global:.2f}, MAE_below1000={mae_below1000:.2f}")
    
    # Summary
    print(f"\n    Summary (mean ± std over 10 folds):")
    for k in ['accuracy', 'f1_global', 'f1_class0', 'f1_class1', 'mae_global', 'mae_below1000']:
        vals = [r[k] for r in results]
        print(f"      {k}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    
    # Compare with paper Table 3 (250 channels)
    print(f"\n    Paper Table 3 (250 channels):")
    paper = {'accuracy': 0.8958, 'f1_global': 0.8943, 'f1_class0': 0.8310, 
             'f1_class1': 0.9247, 'mae_global': 829.90, 'mae_below1000': 171.01}
    for k in ['accuracy', 'f1_global', 'f1_class0', 'f1_class1', 'mae_global', 'mae_below1000']:
        vals = [r[k] for r in results]
        my_mean = np.mean(vals)
        paper_val = paper[k]
        diff = my_mean - paper_val
        print(f"      {k}: paper={paper_val:.4f}, mine={my_mean:.4f}, diff={diff:+.4f}")
    
    total_time = time.time() - start_time
    print(f"\nTotal verification time: {total_time:.2f}s (data loading: {load_time:.2f}s)")
    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)

if __name__ == '__main__':
    main()