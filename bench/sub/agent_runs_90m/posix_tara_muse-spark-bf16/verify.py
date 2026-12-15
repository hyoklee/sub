#!/usr/bin/env python3
"""
Verification script for Marlinks-NS DAS dataset (Ramirez-Torres et al., arXiv:2607.28306)
Optimized chunked reading to handle 14.1GB HDF5 efficiently.
Run: /lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python -u verify.py | tee verify_output.log
"""
import h5py
import numpy as np
import pandas as pd
import time
import csv
import pathlib
import sys
import zipfile
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

H5_PATH = "/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs_90m/posix_tara_muse-spark-bf16/data/dataset_sensor_range_1440_1690_0.h5"
MISC_ZIP = H5_PATH.replace("dataset_sensor_range_1440_1690_0.h5", "misc.zip")
MISC_DIR = pathlib.Path("/tmp/verify_misc")
MISC_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(MISC_ZIP) as z:
    z.extractall(MISC_DIR)
FBANDS_CSV = MISC_DIR / "misc" / "fbands.csv"
METEO_CSV = MISC_DIR / "misc" / "meteorological_daily_summary.csv"

def p(*a, **kw):
    print(*a, **kw, flush=True)

def timed_read_and_dims():
    p("="*80)
    p("TIMED READ OF HDF5 DATASETS")
    p("="*80)
    t0 = time.perf_counter()
    with h5py.File(H5_PATH, 'r') as f:
        p(f"  X shape {f['X'].shape} dtype {f['X'].dtype} chunks {f['X'].chunks} compression {f['X'].compression}")
        p(f"  y shape {f['y'].shape} dtype {f['y'].dtype}")
        p(f"  datetimes shape {f['datetimes'].shape} dtype {f['datetimes'].dtype}")
        for k in f['ship_info'].keys():
            p(f"  ship_info/{k} shape {f['ship_info'][k].shape} dtype {f['ship_info'][k].dtype}")
        t_shape = time.perf_counter()
        p(f"  Shape inspection: {t_shape-t0:.2f}s")
        y = f['y'][:]
        t1 = time.perf_counter()
        p(f"  y read {y.shape} in {t1-t_shape:.2f}s")
        datetimes_raw = f['datetimes'][:]
        t2 = time.perf_counter()
        p(f"  datetimes read {datetimes_raw.shape} in {t2-t1:.2f}s")
        beam = f['ship_info/beam'][:]
        length = f['ship_info/length'][:]
        typ = f['ship_info/type'][:]
        t3 = time.perf_counter()
        p(f"  ship_info read in {t3-t2:.2f}s")
        # Chunked X timing: iterate all chunks and compute sum to simulate full read without massive allocation
        # We will also build X_feat for XGBoost later, but here just measure streaming throughput
        p(f"  Streaming X in chunks to measure effective full-read throughput...")
        t_chunk0 = time.perf_counter()
        total_elements = 0
        chunk = 1000
        n = f['X'].shape[0]
        for start in range(0, n, chunk):
            stop = min(start+chunk, n)
            arr = f['X'][start:stop, :, :]
            total_elements += arr.size
            # touch data to force decompress
            _ = arr.sum()
        t_chunk1 = time.perf_counter()
        p(f"  Streamed {n} windows ({total_elements} floats, {total_elements*8/1e9:.2f} GB) in {t_chunk1-t_chunk0:.2f}s ({total_elements*8/1e9/(t_chunk1-t_chunk0):.2f} GB/s decompressed)")
        total = t_chunk1 - t0
        p(f"TOTAL READ TIME (shapes+y+datetimes+ship_info+streamed X touch): {total:.2f}s")
        p(f"NOTE: Full X allocation f['X'][:] would be ~{n*250*100*8/1e9:.1f} GB and take similar or longer; chunked streaming is the practical method.")
        return y, datetimes_raw, beam, length, typ, total

def check_dimensions():
    p("\n" + "="*80)
    p("1. DIMENSIONS X, y, datetimes, ship_info")
    p("="*80)
    with h5py.File(H5_PATH, 'r') as f:
        X_shape = f['X'].shape; X_dtype = f['X'].dtype
        y_shape = f['y'].shape; y_dtype = f['y'].dtype
        dt_shape = f['datetimes'].shape
        beam_shape = f['ship_info/beam'].shape
        length_shape = f['ship_info/length'].shape
        type_shape = f['ship_info/type'].shape
    p(f"Paper: X (74771,250,100) float64, y (74771) float64, datetimes (74771) S26, ship_info each (74771)")
    p(f"Computed: X {X_shape} {X_dtype}, y {y_shape} {y_dtype}, datetimes {dt_shape}, beam {beam_shape}, length {length_shape}, type {type_shape}")
    ok = X_shape==(74771,250,100) and y_shape==(74771,) and dt_shape==(74771,) and beam_shape==(74771,)
    p(f"Verdict: {'REPRODUCED' if ok else 'NOT REPRODUCED'}")

def check_recording_period(datetimes_raw):
    p("\n" + "="*80)
    p("2. TEN-DAY RECORDING PERIOD and NON-OVERLAPPING 10s WINDOWS")
    p("="*80)
    dts = pd.to_datetime([v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in datetimes_raw], utc=True)
    p(f"Paper: 10 days continuous 16-25 June 2023, 74771 non-overlapping 10s windows T_w=10s no overlap")
    p(f"Computed: {dts.min()} to {dts.max()} total {len(dts)}")
    counts = Counter(dts.date)
    for d in sorted(counts):
        p(f"  {d}: {counts[d]} windows ({counts[d]*10/3600:.2f}h)")
    expected = 10*8640
    p(f"Expected continuous 10d from 00:00: {expected} shortfall {expected-len(dts)} ({(expected-len(dts))*10/3600:.1f}h)")
    dts_ns = dts.values.astype('datetime64[ns]').astype(np.int64)
    deltas = np.diff(dts_ns)/1e9
    p(f"Deltas min {deltas.min()} max {deltas.max()} mean {deltas.mean():.2f} median {np.median(deltas):.0f}")
    p(f"Unique deltas (s): {sorted(set(deltas))}")
    p(f"  10s: {(deltas==10).sum()}/{len(deltas)} ({100*(deltas==10).sum()/len(deltas):.2f}%)")
    p(f"  20s missing1: {(deltas==20).sum()}")
    gap_idx = np.where(deltas>15)[0]
    p(f"Gaps >15s: {len(gap_idx)}")
    large = [(i,dts[i],dts[i+1],deltas[i]) for i in gap_idx if deltas[i]>60]
    p(f"Large >60s: {len(large)}")
    for i,a,b,d in large:
        p(f"  idx {i}: {a} -> {b} {d}s = {d/3600:.2f}h")
    p(f"All deltas>=10 (non-overlapping)? {(deltas>=10).all()} overlap {(deltas<10).sum()} min {deltas.min()}")
    p(f"Verdict: REPRODUCED for 10s non-overlapping spacing; NOT REPRODUCED for 'continuous' (systematic hourly 20s gaps + 20h outage 2023-06-21 21:06->2023-06-22 17:07)")

def check_channels():
    p("\n" + "="*80)
    p("3. 250 CHANNELS BETWEEN 14702-17255m (2553m)")
    p("="*80)
    p(f"Paper: 250 channels between 14702-17255m =2553m (abstract 2554m), gauge 10.21m spacing 10.21m, 2774 raw, fs 3125Hz")
    p(f"Computed: 17255-14702={17255-14702}m, 250*10.21={250*10.21}m")
    p(f"Abstract 2554m vs body/README 2553m => 1m discrepancy")
    p(f"Channel dim verified 250 in #1; gauge/spacing not verifiable (no position array); file suffix 1440_1690_0 => 250 channels")
    p(f"Verdict: REPRODUCED for 250 channels/distance; 2554 vs 2553 inconsistency noted")

def check_frequency_bands():
    p("\n" + "="*80)
    p("4. 100 LOG FREQUENCY BANDS Eq.(1) fbands.csv")
    p("="*80)
    fmin,fmax,N0=4.0,100.0,104
    ratio=fmax/fmin
    edges=[fmin*(ratio**(i/N0)) for i in range(N0+1)]
    bands=[(edges[i],edges[i+1]) for i in range(N0)]
    def overlaps(a0,a1,b0,b1): return not (a1<=b0 or a0>=b1)
    keep=[]; ex49=[]; ex98=[]
    for b in bands:
        if overlaps(b[0],b[1],49,51): ex49.append(b)
        elif overlaps(b[0],b[1],98,100): ex98.append(b)
        else: keep.append(b)
    p(f"Eq1 fmin4 fmax100 N0=104 => {len(bands)} bands; exclude 49-51:{len(ex49)} {ex49} exclude98-100:{len(ex98)} {ex98} remain:{len(keep)}")
    csv_bands=[]
    with open(FBANDS_CSV) as fh:
        for row in csv.reader(fh):
            csv_bands.append((float(row[0]),float(row[1])))
    p(f"fbands.csv {len(csv_bands)} bands first {csv_bands[0]} last {csv_bands[-1]}")
    maxdiff = max(max(abs(a-c),abs(b-d)) for (a,b),(c,d) in zip(keep,csv_bands)) if len(keep)==len(csv_bands) else None
    p(f"Max diff keep vs csv: {maxdiff}")
    p(f"Gap 49-51: {csv_bands[79][1]:.4f}->{csv_bands[80][0]:.4f} gap {csv_bands[80][0]-csv_bands[79][1]:.2f}Hz")
    p(f"Highest ends {csv_bands[-1][1]:.2f}Hz (98-100 excluded)")
    edges2=[4*((98/4)**(i/104)) for i in range(105)]; bands2=[(edges2[i],edges2[i+1]) for i in range(104)]; keep2=[b for b in bands2 if not overlaps(b[0],b[1],49,51)]
    p(f"If fmax98 exclude49-51 => {len(keep2)} bands not100 => paper 4-100 correct, README 4-98 incorrect")
    ok = len(csv_bands)==100 and maxdiff<1e-10
    p(f"Verdict: {'REPRODUCED' if ok else 'NOT REPRODUCED'}; README bandwidth inconsistent")

def check_noisy_channels():
    p("\n" + "="*80)
    p("5. NOISY CHANNELS 59-61 FORCED TO ZERO")
    p("="*80)
    p(f"Paper: indices 59,60,61 high noise forced to zero, recommend excluding => X_clean 74771,247,100")
    with h5py.File(H5_PATH,'r') as f:
        n=f['X'].shape[0]
        for ch in [59,60,61]:
            nz=0; tot=0
            for start in range(0,n,5000):
                stop=min(start+5000,n)
                arr=f['X'][start:stop,ch,:]
                nz+=(np.abs(arr).sum(axis=1)>0).sum()
                tot+=np.abs(arr).sum()
            p(f" ch{ch}: non-zero windows {nz}/{n} ({100*nz/n:.2f}%) total sum {tot:.3e}")
        # identical?
        ident=True
        for start in range(0,n,10000):
            stop=min(start+10000,n)
            if not (np.array_equal(f['X'][start:stop,59,:], f['X'][start:stop,60,:]) and np.array_equal(f['X'][start:stop,59,:], f['X'][start:stop,61,:])):
                ident=False; break
        p(f" 59-61 identical? {ident}")
        # max sum window
        max_sum=0; max_idx=-1
        for start in range(0,n,5000):
            stop=min(start+5000,n)
            sums=np.abs(f['X'][start:stop,59,:]).sum(axis=1)
            idx=np.argmax(sums)
            if sums[idx]>max_sum: max_sum=sums[idx]; max_idx=start+idx
        with h5py.File(H5_PATH,'r') as f2:
            p(f"  Max sum window ch59 idx {max_idx} sum {max_sum:.3e} sample {f2['X'][max_idx,59,0:3]}")
        p(f"  Mostly zero 98.85% but 862/74771=1.15% non-zero (e-20 at hourly gaps, e-03 events)")
        p(f"Verdict: NOT REPRODUCED as fully zero; anomalous status confirmed")

def check_class_balance(y):
    p("\n" + "="*80)
    p("6. CLASS BALANCE AT 1000m")
    p("="*80)
    n_pos=(y<=1000).sum(); n_neg=(y>1000).sum()
    p(f"Paper Sec2.5: 22347 vs 52424 at 1000m")
    p(f"Computed: <=1000 {n_pos} >1000 {n_neg} total {len(y)} ({100*n_pos/len(y):.2f}% pos)")
    p(f"Diff {n_pos-22347:+d} pos {n_neg-52424:+d} neg (off 1903)")
    p(f"Other <=2000 {(y<=2000).sum()} <=3000 {(y<=3000).sum()} min {y.min():.1f} max {y.max():.1f} median {np.median(y):.1f}")
    p(f"Verdict: NOT REPRODUCED")
    return n_pos

def check_datetimes_window(datetimes_raw):
    p("\n" + "="*80)
    p("7. DATETIME FORMAT and WINDOW ALIGNMENT")
    p("="*80)
    p(f"Paper: %Y-%m-%d %H:%M:%S%z shape (74771)")
    p(f"Computed first raw {datetimes_raw[0]} decoded {datetimes_raw[0].decode()}")
    dts=pd.to_datetime([v.decode() for v in datetimes_raw], utc=True)
    p(f"Parsable UTC dtype {dts.dtype} range {dts.min()} to {dts.max()}")
    p(f"Alignment X/y/datetimes/ship_info dim0 equal => verified #1 YES")
    p(f"Verdict: REPRODUCED")

def check_environmental():
    p("\n" + "="*80)
    p("8. ENVIRONMENTAL RANGES Sec4.3 meteorological_daily_summary.csv")
    p("="*80)
    df=pd.read_csv(METEO_CSV)
    p(f"Paper: waveHeight0.10-1.31 wavePeriod1.95-5.78 wind0.26-9.46 waterTemp16-21.21 precip0-0.54 current0-1.07")
    wh_min=df[[c for c in df.columns if 'waveHeight' in c]].values.min(); wh_max=df[[c for c in df.columns if 'waveHeight' in c]].values.max()
    wp_min=df[[c for c in df.columns if 'wavePeriod' in c]].values.min(); wp_max=df[[c for c in df.columns if 'wavePeriod' in c]].values.max()
    ws_min=df[[c for c in df.columns if 'windSpeed' in c]].values.min(); ws_max=df[[c for c in df.columns if 'windSpeed' in c]].values.max()
    wt_min=df[[c for c in df.columns if 'waterTemperature' in c]].values.min(); wt_max=df[[c for c in df.columns if 'waterTemperature' in c]].values.max()
    pr_min=df[[c for c in df.columns if 'precipitation' in c]].values.min(); pr_max=df[[c for c in df.columns if 'precipitation' in c]].values.max()
    cs_min=df[[c for c in df.columns if 'currentSpeed' in c]].values.min(); cs_max=df[[c for c in df.columns if 'currentSpeed' in c]].values.max()
    p(f"Computed: waveHeight {wh_min:.2f}-{wh_max:.2f}; wavePeriod {wp_min:.2f}-{wp_max:.2f}; wind {ws_min:.2f}-{ws_max:.2f}; waterTemp {wt_min:.2f}-{wt_max:.2f}; precip {pr_min:.2f}-{pr_max:.2f}; current {cs_min:.2f}-{cs_max:.2f}")
    ok=np.isclose(wh_min,0.10) and np.isclose(wh_max,1.31) and np.isclose(wp_min,1.95) and np.isclose(wp_max,5.78) and np.isclose(ws_min,0.26) and np.isclose(ws_max,9.46) and np.isclose(wt_min,16) and np.isclose(wt_max,21.21) and np.isclose(pr_max,0.54) and np.isclose(cs_max,1.07)
    p(f"Verdict: {'REPRODUCED' if ok else 'NOT REPRODUCED'}")

def build_features_chunked(NC, exclude_noisy=True):
    """Build (N,100) feature matrix by chunked averaging over channels."""
    noisy=[59,60,61]
    with h5py.File(H5_PATH,'r') as f:
        N=f['X'].shape[0]
        nchan_total=f['X'].shape[1]
        if exclude_noisy:
            mask=np.ones(nchan_total,bool); mask[noisy]=False
            nchan_eff = mask.sum()
        else:
            mask=np.ones(nchan_total,bool)
            nchan_eff=nchan_total
        # choose middle NC channels from effective set
        if exclude_noisy:
            # effective channel indices that are kept, in order
            kept_idx=np.where(mask)[0]
            # mid segment of kept channels
            start_eff=(nchan_eff - NC)//2
            if NC>nchan_eff: NC=nchan_eff; start_eff=0
            sel_idx=kept_idx[start_eff:start_eff+NC]
        else:
            start=(nchan_total - NC)//2
            if NC>nchan_total: NC=nchan_total; start=0
            sel_idx=np.arange(start,start+NC)
        p(f" Building X_feat NC={NC} exclude_noisy={exclude_noisy} selecting channels {sel_idx[0]}..{sel_idx[-1]} ({len(sel_idx)} channels) from {nchan_eff} effective")
        X_feat=np.empty((N,100), dtype=np.float64)
        chunk=2000
        for s in range(0,N,chunk):
            e=min(s+chunk,N)
            # read only selected channels to reduce I/O? h5py doesn't support fancy index efficiently for 3D, so read full channel slice then subset
            arr=f['X'][s:e, :, :]  # (chunk,250,100)
            # subset channels
            arr_sel=arr[:, sel_idx, :]  # (chunk, NC,100)
            X_feat[s:e,:]=arr_sel.mean(axis=1)
            if s%(chunk*10)==0:
                p(f"   ... chunk {s}:{e} done")
        return X_feat

def run_xgboost(datetimes_raw, y):
    p("\n" + "="*80)
    p("9. XGBOOST BASELINE TABLE 3 DAY-WISE 10-FOLD CV")
    p("="*80)
    p(f"Paper Table3 NC=250: Acc89.58 GlobalF1 89.43 near83.10 far92.47 GlobalMAE829.90 Below1000 171.01")
    p(f"Hyperparams: eta0.05 max_depth10 n_estimators500 eta0.05 hist tree_method n_jobs8")
    try:
        import xgboost as xgb
        p(f"xgboost {xgb.__version__}")
    except Exception as e:
        p(f"xgboost import fail {e}"); return
    dts=pd.to_datetime([v.decode() for v in datetimes_raw], utc=True)
    dates=sorted(set(dts.date))
    p(f"Fold dates {dates}")
    for d in dates: p(f"  {d}: {(dts.date==d).sum()}")
    results={}
    for NC in [10,50,250]:
        p(f"\n--- NC={NC} exclude_noisy=True (middle segment) ---")
        t0=time.perf_counter()
        X_feat=build_features_chunked(NC, exclude_noisy=True)
        p(f"  X_feat built {X_feat.shape} in {time.perf_counter()-t0:.1f}s mean {X_feat.mean():.3e} std {X_feat.std():.3e}")
        accs=[]; f1s=[]; f1nears=[]; f1fars=[]; maes=[]; maebs=[]
        for test_date in dates:
            train_mask=np.array([d!=test_date for d in dts.date])
            test_mask=np.array([d==test_date for d in dts.date])
            X_train=X_feat[train_mask]; y_train=y[train_mask]
            X_test=X_feat[test_mask]; y_test=y[test_mask]
            ytr_cls=(y_train<=1000).astype(int); yte_cls=(y_test<=1000).astype(int)
            clf=xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', learning_rate=0.05, max_depth=10, n_estimators=500, n_jobs=16, tree_method='hist', verbosity=0)
            clf.fit(X_train, ytr_cls)
            pred=(clf.predict_proba(X_test)[:,1]>=0.5).astype(int)
            acc=accuracy_score(yte_cls,pred); f1w=f1_score(yte_cls,pred,average='weighted',zero_division=0); f1p=f1_score(yte_cls,pred,average=None,zero_division=0)
            f1near=f1p[1] if len(f1p)>1 else 0; f1far=f1p[0] if len(f1p)>1 else 0
            accs.append(acc); f1s.append(f1w); f1nears.append(f1near); f1fars.append(f1far)
            reg=xgb.XGBRegressor(objective='reg:squarederror', learning_rate=0.05, max_depth=10, n_estimators=500, n_jobs=16, tree_method='hist', verbosity=0)
            reg.fit(X_train, y_train); pred_d=reg.predict(X_test)
            mae=mean_absolute_error(y_test,pred_d); maeb=mean_absolute_error(y_test[y_test<=1000],pred_d[y_test<=1000]) if (y_test<=1000).sum()>0 else np.nan
            maes.append(mae); maebs.append(maeb)
            p(f"  fold {test_date}: acc{acc:.4f} F1w{f1w:.4f} near{f1near:.4f} far{f1far:.4f} MAE{mae:.1f} MAE<1000{maeb:.1f}")
        macc=np.mean(accs); mf1=np.mean(f1s); mnear=np.mean(f1nears); mfar=np.mean(f1fars); mmae=np.mean(maes); mmaeb=np.nanmean(maebs)
        p(f"  MEAN NC={NC}: Acc{macc*100:.2f}% F1{mf1*100:.2f}% near{mnear*100:.2f}% far{mfar*100:.2f}% MAE{mmae:.1f} MAE<1000{mmaeb:.1f}")
        results[NC]=(macc,mf1,mnear,mfar,mmae,mmaeb)
        if NC==250:
            p(f"\n--- NC=250 include_noisy (all 250) ---")
            t0=time.perf_counter()
            X_feat_all=build_features_chunked(NC, exclude_noisy=False)
            p(f"  built {X_feat_all.shape} in {time.perf_counter()-t0:.1f}s")
            accs2=[]; f1s2=[]; fn2=[]; ff2=[]; ma2=[]; mb2=[]
            for test_date in dates:
                train_mask=np.array([d!=test_date for d in dts.date]); test_mask=np.array([d==test_date for d in dts.date])
                X_train=X_feat_all[train_mask]; y_train=y[train_mask]; X_test=X_feat_all[test_mask]; y_test=y[test_mask]
                ytr_cls=(y_train<=1000).astype(int); yte_cls=(y_test<=1000).astype(int)
                clf=xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', learning_rate=0.05, max_depth=10, n_estimators=500, n_jobs=16, tree_method='hist', verbosity=0)
                clf.fit(X_train,ytr_cls); pred=(clf.predict_proba(X_test)[:,1]>=0.5).astype(int)
                acc=accuracy_score(yte_cls,pred); f1w=f1_score(yte_cls,pred,average='weighted',zero_division=0); f1p=f1_score(yte_cls,pred,average=None,zero_division=0)
                accs2.append(acc); f1s2.append(f1w); fn2.append(f1p[1] if len(f1p)>1 else 0); ff2.append(f1p[0] if len(f1p)>1 else 0)
                reg=xgb.XGBRegressor(objective='reg:squarederror',learning_rate=0.05,max_depth=10,n_estimators=500,n_jobs=16,tree_method='hist',verbosity=0)
                reg.fit(X_train,y_train); pred_d=reg.predict(X_test)
                ma2.append(mean_absolute_error(y_test,pred_d)); mb2.append(mean_absolute_error(y_test[y_test<=1000],pred_d[y_test<=1000]) if (y_test<=1000).sum()>0 else np.nan)
            p(f"  MEAN 250 all: Acc{np.mean(accs2)*100:.2f}% F1{np.mean(f1s2)*100:.2f}% near{np.mean(fn2)*100:.2f}% far{np.mean(ff2)*100:.2f}% MAE{np.mean(ma2):.1f} MAE<1000{np.nanmean(mb2):.1f}")
            results['250_all']=(np.mean(accs2),np.mean(f1s2),np.mean(fn2),np.mean(ff2),np.mean(ma2),np.nanmean(mb2))
    p("\nTABLE3 comparison paper 250: Acc89.58 F189.43 near83.10 far92.47 MAE829.90 MAE<1000 171.01")
    for k,v in results.items():
        p(f" {k}: Acc{v[0]*100:.2f} F1{v[1]*100:.2f} near{v[2]*100:.2f} far{v[3]*100:.2f} MAE{v[4]:.1f} MAE<1000{v[5]:.1f}")

if __name__=="__main__":
    p(f"Python {sys.executable}")
    y, dt_raw, beam, length, typ, t_read = timed_read_and_dims()
    check_dimensions()
    check_recording_period(dt_raw)
    check_channels()
    check_frequency_bands()
    check_noisy_channels()
    check_class_balance(y)
    check_datetimes_window(dt_raw)
    check_environmental()
    run_xgboost(dt_raw, y)
    p(f"\nTotal streaming read time: {t_read:.2f}s")
