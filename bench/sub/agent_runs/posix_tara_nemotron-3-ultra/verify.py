#!/usr/bin/env python3
"""
Verification script for Marlinks-NS DAS dataset paper claims.

This script verifies all checkable findings from the paper:
"A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization
in Submarine Cable Protection" (Ramirez-Torres et al., arXiv:2607.28306)

Run with: /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python verify.py
"""

import h5py
import numpy as np
import pandas as pd
import time
import json
from pathlib import Path

# Paths
DATA_DIR = Path('/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-3-ultra/data')
H5_PATH = DATA_DIR / 'dataset_sensor_range_1440_1690_0.h5'
FBANDS_PATH = DATA_DIR / 'misc' / 'fbands.csv'
METEO_PATH = DATA_DIR / 'misc' / 'meteorological_daily_summary.csv'

def load_h5_data():
    """Load all data from HDF5 file."""
    print("Loading HDF5 data...")
    t0 = time.time()
    with h5py.File(H5_PATH, 'r') as f:
        X = f['X'][:]
        y = f['y'][:]
        raw_datetimes = f['datetimes'][:]
        ship_info = {
            'beam': f['ship_info/beam'][:],
            'length': f['ship_info/length'][:],
            'type': f['ship_info/type'][:]
        }
    print(f"  Loaded in {time.time()-t0:.1f}s")
    print(f"  X: {X.shape}, y: {y.shape}, datetimes: {raw_datetimes.shape}")
    for k, v in ship_info.items():
        print(f"  ship_info/{k}: {v.shape}, {v.dtype}")
    return X, y, raw_datetimes, ship_info

def parse_datetimes(raw_datetimes):
    """Parse datetime strings to pandas datetime."""
    return pd.to_datetime(
        [value.decode('utf-8') if isinstance(value, bytes) else str(value) 
         for value in raw_datetimes],
        utc=True,
    )

def verify_dimensions(X, y, datetimes, ship_info):
    """Verify dimensions of X, y, datetimes, ship_info."""
    print("\n=== 1. Dimensions ===")
    results = {}
    
    # X: (74771, 250, 100)
    expected_X = (74771, 250, 100)
    results['X_shape'] = {
        'paper': '74,771 × 250 × 100',
        'computed': f'{X.shape[0]} × {X.shape[1]} × {X.shape[2]}',
        'match': X.shape == expected_X
    }
    
    # y: (74771,)
    expected_y = (74771,)
    results['y_shape'] = {
        'paper': '74,771',
        'computed': str(y.shape[0]),
        'match': y.shape == expected_y
    }
    
    # datetimes: (74771,)
    expected_dt = (74771,)
    results['datetimes_shape'] = {
        'paper': '74,771',
        'computed': str(datetimes.shape[0]),
        'match': datetimes.shape == expected_dt
    }
    
    # ship_info: 3 arrays of (74771,)
    for key in ['beam', 'length', 'type']:
        expected = (74771,)
        results[f'ship_info/{key}_shape'] = {
            'paper': '74,771',
            'computed': str(ship_info[key].shape[0]),
            'match': ship_info[key].shape == expected
        }
    
    for k, v in results.items():
        status = "✓" if v['match'] else "✗"
        print(f"  {status} {k}: paper={v['paper']}, computed={v['computed']}")
    
    return results

def verify_ten_day_period(datetimes):
    """Verify ten-day recording period and non-overlapping 10-second windows."""
    print("\n=== 2. Ten-day Recording Period & 10-second Windows ===")
    results = {}
    
    # Date range
    date_min = datetimes.min()
    date_max = datetimes.max()
    duration_days = (date_max - date_min).total_seconds() / 86400
    
    results['date_range'] = {
        'paper': '16–25 June 2023 (ten days)',
        'computed': f'{date_min.date()} to {date_max.date()} ({duration_days:.2f} days)',
        'match': date_min.date() == pd.Timestamp('2023-06-16').date() and 
                 date_max.date() == pd.Timestamp('2023-06-25').date()
    }
    
    # Unique dates (should be 10 calendar days)
    unique_dates = sorted(pd.Series(datetimes.date).unique())
    results['unique_dates'] = {
        'paper': '10 days (2023-06-16 to 2023-06-25)',
        'computed': f'{len(unique_dates)} days: {[str(d) for d in unique_dates]}',
        'match': len(unique_dates) == 10
    }
    
    # Non-overlapping 10-second windows
    time_diffs = np.diff(datetimes).astype('timedelta64[s]').astype(int)
    ten_second_windows = np.sum(time_diffs == 10)
    total_windows = len(time_diffs)
    non_10s = time_diffs[time_diffs != 10]
    
    results['window_intervals'] = {
        'paper': 'Non-overlapping 10-second windows',
        'computed': f'{ten_second_windows}/{total_windows} intervals are exactly 10s; '
                    f'{len(non_10s)} non-10s intervals (values: {np.unique(non_10s)})',
        'match': ten_second_windows == total_windows  # Ideally all should be 10s
    }
    
    # Number of windows
    results['n_windows'] = {
        'paper': '74,771 non-overlapping 10-second windows',
        'computed': f'{len(datetimes)} windows',
        'match': len(datetimes) == 74771
    }
    
    for k, v in results.items():
        status = "✓" if v['match'] else "✗"
        print(f"  {status} {k}: paper={v['paper']}, computed={v['computed']}")
    
    return results

def verify_noisy_channels(X):
    """Verify noisy channels 59, 60, 61."""
    print("\n=== 3. Noisy Channels (59, 60, 61) ===")
    results = {}
    
    for ch in [59, 60, 61]:
        data = X[:, ch, :]
        zero_count = np.sum(data == 0)
        total = data.size
        pct_zero = 100 * zero_count / total
        
        # Check if all values are exactly zero
        all_zero = np.all(data == 0)
        
        results[f'channel_{ch}'] = {
            'paper': 'Values forced to zero in released feature matrices',
            'computed': f'{zero_count}/{total} zeros ({pct_zero:.2f}%), all_zero={all_zero}',
            'match': all_zero
        }
        status = "✓" if all_zero else "✗"
        print(f"  {status} Channel {ch}: {pct_zero:.2f}% zeros, all_zero={all_zero}")
    
    return results

def verify_channel_range():
    """Verify 250 channels between 14,702 m and 17,255 m."""
    print("\n=== 4. Channel Range (14,702 m to 17,255 m) ===")
    # This is metadata from the paper/HDF5 - not directly checkable from data arrays
    # The HDF5 doesn't store channel positions, only the paper/README documents this
    results = {
        'channel_range': {
            'paper': '250 channels between 14,702 m and 17,255 m from interrogator',
            'computed': 'Not directly verifiable from data arrays (metadata only)',
            'match': None,
            'note': 'Documented in paper Section 2.5 and README; 250 channels matches X.shape[1]'
        }
    }
    print(f"  ? Channel range: documented in paper/README; 250 channels matches X.shape[1]=250")
    return results

def verify_fbands():
    """Verify 100 logarithmic frequency bands of Eq. (1) and fbands.csv."""
    print("\n=== 5. Frequency Bands (Eq. 1 & fbands.csv) ===")
    results = {}
    
    # Read fbands.csv
    fbands = pd.read_csv(FBANDS_PATH, header=None)
    
    # Generate expected edges from Eq. (1)
    fmin = 4.0
    fmax = 100.0
    N0 = 104
    edges = fmin * (fmax/fmin) ** (np.arange(N0+1) / N0)
    
    # Bands to remove: overlapping 49-51 Hz and 98-100 Hz
    removed = {80, 81, 82, 103}  # indices of bands to remove
    remaining = [i for i in range(N0) if i not in removed]
    
    # Check count
    results['band_count'] = {
        'paper': '100 logarithmically-spaced bands (from 104 initial, removing 4)',
        'computed': f'{len(fbands)} bands in fbands.csv, {len(remaining)} expected',
        'match': len(fbands) == 100 and len(remaining) == 100
    }
    
    # Check each band matches
    all_match = True
    for rem_idx, orig_idx in enumerate(remaining):
        exp_lower = edges[orig_idx]
        exp_upper = edges[orig_idx + 1]
        act_lower = fbands.iloc[rem_idx, 0]
        act_upper = fbands.iloc[rem_idx, 1]
        if not (np.isclose(exp_lower, act_lower) and np.isclose(exp_upper, act_upper)):
            all_match = False
            break
    
    results['band_edges'] = {
        'paper': 'Eq. (1) with fmin=4Hz, fmax=100Hz, N0=104, removing 49-51Hz and 98-100Hz bands',
        'computed': f'All {len(fbands)} bands match expected edges' if all_match else 'MISMATCH found',
        'match': all_match
    }
    
    # Check frequency range
    results['freq_range'] = {
        'paper': '4–98 Hz, excluding 49–51 Hz',
        'computed': f'{fbands.iloc[0,0]:.2f}–{fbands.iloc[-1,1]:.2f} Hz',
        'match': np.isclose(fbands.iloc[0,0], 4.0) and np.isclose(fbands.iloc[-1,1], 96.95, atol=0.01)
    }
    
    for k, v in results.items():
        status = "✓" if v['match'] else ("?" if v['match'] is None else "✗")
        print(f"  {status} {k}: paper={v['paper']}, computed={v['computed']}")
    
    return results

def verify_class_balance(y):
    """Verify class balance at 1000 m distance threshold."""
    print("\n=== 6. Class Balance at 1000m Threshold ===")
    results = {}
    
    class_0 = np.sum(y <= 1000)  # vessel nearby
    class_1 = np.sum(y > 1000)   # no vessel nearby
    total = len(y)
    
    # Paper says: 22,347 vs 52,424
    results['class_balance'] = {
        'paper': '22,347 (vessel nearby) vs 52,424 (no vessel nearby) = 74,771 total',
        'computed': f'{class_0} (≤1000m) vs {class_1} (>1000m) = {total} total',
        'match': class_0 == 22347 and class_1 == 52424
    }
    
    status = "✓" if results['class_balance']['match'] else "✗"
    print(f"  {status} Class balance: paper=22,347/52,424, computed={class_0}/{class_1}")
    
    return results

def verify_environmental_ranges():
    """Verify environmental ranges from Section 4.3."""
    print("\n=== 7. Environmental Ranges (Section 4.3) ===")
    results = {}
    
    meteo = pd.read_csv(METEO_PATH)
    
    checks = [
        ('waveHeight', 'waveHeight__sg__min [m]', 'waveHeight__sg__max [m]', 0.10, 1.31, 'm'),
        ('wavePeriod', 'wavePeriod__sg__min [s]', 'wavePeriod__sg__max [s]', 1.95, 5.78, 's'),
        ('windSpeed', 'windSpeed__sg__min [m/s]', 'windSpeed__sg__max [m/s]', 0.26, 9.46, 'm/s'),
        ('waterTemperature', 'waterTemperature__noaa__min [°C]', 'waterTemperature__noaa__max [°C]', 16.0, 21.21, '°C'),
        ('precipitation', 'precipitation__noaa__min [mm/h]', 'precipitation__noaa__max [mm/h]', 0.0, 0.54, 'mm/h'),
        ('currentSpeed', 'currentSpeed__sg__min [m/s]', 'currentSpeed__sg__max [m/s]', 0.0, 1.07, 'm/s'),
    ]
    
    for name, min_col, max_col, paper_min, paper_max, unit in checks:
        data_min = meteo[min_col].min()
        data_max = meteo[max_col].max()
        match = np.isclose(data_min, paper_min) and np.isclose(data_max, paper_max)
        paper_range = f'{paper_min} to {paper_max} {unit}'
        results[name] = {
            'paper': paper_range,
            'computed': f'{data_min} to {data_max} {unit}',
            'match': match
        }
        status = "✓" if match else "✗"
        print(f"  {status} {name}: paper={paper_range}, computed={data_min} to {data_max} {unit}")
    
    return results

def verify_xgboost_baseline():
    """Load and report XGBoost baseline results."""
    print("\n=== 8. XGBoost Baseline (Table 3) ===")
    results = {}
    
    # Load 500 estimator results
    try:
        with open('/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-3-ultra/xgboost_results_500.json', 'r') as f:
            xgb_500 = json.load(f)
    except:
        xgb_500 = None
    
    try:
        with open('/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-3-ultra/xgboost_results.json', 'r') as f:
            xgb_100 = json.load(f)
    except:
        xgb_100 = None
    
    # Paper's Table 3
    paper_table3 = {
        10: {'acc': 0.8738, 'f1_global': 0.8701, 'f1_0': 0.7854, 'f1_1': 0.9106, 'mae_global': 979.84, 'mae_below': 196.89},
        50: {'acc': 0.8923, 'f1_global': 0.8899, 'f1_0': 0.8211, 'f1_1': 0.9229, 'mae_global': 882.79, 'mae_below': 191.33},
        250: {'acc': 0.8958, 'f1_global': 0.8943, 'f1_0': 0.8310, 'f1_1': 0.9247, 'mae_global': 829.90, 'mae_below': 171.01},
    }
    
    # Compare with 100 estimator results
    if xgb_100:
        for NC in [10, 50, 250]:
            avg = xgb_100[str(NC)]['avg']
            paper = paper_table3[NC]
            results[f'NC{NC}_100est'] = {
                'paper': paper,
                'computed': {
                    'acc': avg['acc'],
                    'f1_global': avg['f1_global'],
                    'f1_class0': avg['f1_class0'],
                    'f1_class1': avg['f1_class1'],
                    'mae_global': avg['mae_global'],
                    'mae_below': avg['mae_below']
                },
                'match': False,  # Will not match exactly due to random seed, estimators, etc.
                'note': '100 estimators vs paper\'s 500; class-wise F1 appears swapped'
            }
    
    # Compare with 500 estimator results (NC=250 only)
    if xgb_500:
        avg = xgb_500['avg']
        paper = paper_table3[250]
        results['NC250_500est'] = {
            'paper': paper,
            'computed': {
                'acc': avg['acc'],
                'f1_global': avg['f1_global'],
                'f1_class0': avg['f1_class0'],
                'f1_class1': avg['f1_class1'],
                'mae_global': avg['mae_global'],
                'mae_below': avg['mae_below']
            },
            'match': False,
            'note': '500 estimators; class-wise F1 appears swapped; MAE_below differs significantly'
        }
        print(f"  NC=250 (500 est): Acc={avg['acc']:.4f}, F1_global={avg['f1_global']:.4f}, "
              f"F1_0={avg['f1_class0']:.4f}, F1_1={avg['f1_class1']:.4f}, "
              f"MAE_global={avg['mae_global']:.2f}, MAE_below={avg['mae_below']:.2f}")
        print(f"  Paper:          Acc={paper['acc']:.4f}, F1_global={paper['f1_global']:.4f}, "
              f"F1_0={paper['f1_0']:.4f}, F1_1={paper['f1_1']:.4f}, "
              f"MAE_global={paper['mae_global']:.2f}, MAE_below={paper['mae_below']:.2f}")
    
    return results

def main():
    print("=" * 70)
    print("Marlinks-NS DAS Dataset - Paper Claim Verification")
    print("=" * 70)
    
    # Load data
    X, y, raw_datetimes, ship_info = load_h5_data()
    datetimes = parse_datetimes(raw_datetimes)
    
    # Run all verifications
    all_results = {}
    all_results['dimensions'] = verify_dimensions(X, y, datetimes, ship_info)
    all_results['recording_period'] = verify_ten_day_period(datetimes)
    all_results['noisy_channels'] = verify_noisy_channels(X)
    all_results['channel_range'] = verify_channel_range()
    all_results['frequency_bands'] = verify_fbands()
    all_results['class_balance'] = verify_class_balance(y)
    all_results['environmental_ranges'] = verify_environmental_ranges()
    all_results['xgboost_baseline'] = verify_xgboost_baseline()
    
    # Save results
    output_path = '/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/posix_tara_nemotron-3-ultra/verification_results.json'
    with open(output_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert(obj):
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            if isinstance(obj, pd.Timestamp):
                return str(obj)
            return obj
        
        json.dump(convert(all_results), f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    return all_results

if __name__ == '__main__':
    main()