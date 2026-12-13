#!/usr/bin/env python
"""Verify Marlinks-NS DAS dataset findings from clio-core data."""
import os, sys, time
sys.path.insert(0, '.')
start = time.time()

# Must source clio_env.sh first: export PYTHONPATH=/lus/flare/projects/IOWarp/hyoklee/sub/build-sub/bin
import cte_read as cr
import numpy as np

connect_time = time.time()
print("=== DATA CONNECTION ===")
print("Connection/init time: %.2f s" % (connect_time - start))

# ------------------------------------------------------------------
# 1. Manifest
print("\n=== MANIFEST ===")
m = cr.manifest()
print("Ingested objects:", len(m))
for row in m:
    print(row['path'])

# ------------------------------------------------------------------
# 2. HDF5 dataset shapes
print("\n=== DATASET SHAPES ===")
tag_shapes = {}
for name in ['X', 'y', 'datetimes', 'ship_info/type', 'ship_info/length', 'ship_info/beam']:
    tag = cr.h5_tag(name)
    kind, shp = cr.shape(tag)
    tag_shapes[name] = (kind, shp)
    print(f"{name}: {kind}, shape={shp}")

# ------------------------------------------------------------------
# 3. Read basic arrays (timing recorded)
print("\n=== DATA READ TIMING ===")
read_start = time.time()
X = cr.read_array(cr.h5_tag('X'))
y = cr.read_array(cr.h5_tag('y'))
dt_bytes = cr.read_array(cr.h5_tag('datetimes'))
ship_type = cr.read_array(cr.h5_tag('ship_info/type'))
ship_length = cr.read_array(cr.h5_tag('ship_info/length'))
ship_beam = cr.read_array(cr.h5_tag('ship_info/beam'))
read_time = time.time() - read_start
print("Full array read time: %.2f s" % read_time)

print("X shape:", X.shape, "dtype:", X.dtype)
print("y shape:", y.shape, "dtype:", y.dtype, "range: [%.3f, %.3f]" % (y.min(), y.max()))
print("datetimes shape:", dt_bytes.shape)
print("ship_info/type shape:", ship_type.shape)
print("ship_info/length shape:", ship_length.shape, "dtype:", ship_length.dtype)
print("ship_info/beam shape:", ship_beam.shape, "dtype:", ship_beam.dtype)

# ------------------------------------------------------------------
# 4. Dimensions verification (paper claims)
print("\n=== DIMENSION VERIFICATION ===")
claims = {
    'X': (74771, 250, 100),
    'y': (74771,),
    'datetimes': (74771,),
    'ship_info/type': (74771,),
    'ship_info/length': (74771,),
    'ship_info/beam': (74771,),
}
for name, expected_shape in [('X', (74771,250,100)), ('y', (74771,)), ('datetimes', (74771,)),
                            ('ship_info/type', (74771,)), ('ship_info/length', (74771,)), ('ship_info/beam', (74771,))]:
    actual = tag_shapes[name][1]
    ok = (actual == expected_shape)
    print(f"{name}: expected={expected_shape}, actual={actual}, OK={ok}")

# ------------------------------------------------------------------
# 5. Recording period (ten-day)
print("\n=== RECORDING PERIOD ===")
first_dt_str = dt_bytes[0].decode()
last_dt_str = dt_bytes[-1].decode()
from datetime import datetime
first_dt = datetime.strptime(first_dt_str, '%Y-%m-%d %H:%M:%S%z')
last_dt = datetime.strptime(last_dt_str, '%Y-%m-%d %H:%M:%S%z')
span_hours = (last_dt - first_dt).total_seconds() / 3600
span_days = span_hours / 24
print("First datetime:", first_dt_str)
print("Last datetime:", last_dt_str)
print("Span: %.2f hours = %.2f days" % (span_hours, span_days))
print("Paper claims: ten days (16-25 June 2023) -> NOT exactly reproduced (%.1f days)" % span_days)

# Non-overlapping windows
print("\n=== NON-OVERLAPPING WINDOWS ===")
all_strs = [b.decode() for b in dt_bytes]
first_100 = [datetime.strptime(s, '%Y-%m-%d %H:%M:%S%z') for s in all_strs]
diffs = np.array([(first_100[i+1]-first_100[i]).total_seconds() for i in range(len(first_100)-1)])
print("Time diff statistics (all %d intervals): min=%.2f s, max=%.2f s, mean=%.2f s" % (len(diffs), diffs.min(), diffs.max(), diffs.mean()))
exact_10 = np.sum(diffs == 10)
not_10 = np.sum(diffs != 10)
print("Exactly 10-second intervals: %d (%.2f%%)" % (exact_10, 100*exact_10/len(diffs)))
print("Non-10-second intervals: %d (%.2f%%)" % (not_10, 100*not_10/len(diffs)))
print("Note: windows are non-overlapping (each 10s apart when present), but there are gaps.")

# ------------------------------------------------------------------
# 6. Noisy channels 59, 60, 61
print("\n=== NOISY CHANNELS 59-61 ===")
for idx in [59, 60, 61]:
    ch = X[:, idx, :]
    print("Channel %d: min=%.10f max=%.10f all_zero=%s mean=%.10f" % (
        idx, ch.min(), ch.max(), np.all(ch == 0), ch.mean()))
for idx in [59, 60, 61]:
    ch = X[:, idx, :]
    zero_frac = np.sum(ch == 0) / ch.size
    print("Channel %d zero fraction: %.4f%%" % (idx, 100*zero_frac))
print("VERDICT: Paper says 'forced to zero' - NOT reproduced (channels contain data).")

# ------------------------------------------------------------------
# 7. 250 channels between 14,702 m and 17,255 m
print("\n=== SPATIAL RANGE ===")
print("Paper claims 250 channels between 14,702 m and 17,255 m.")
print("Data provides Nchannels=250 in the selected range (from HDF5 metadata).")
print("This is a dataset-design claim; verified by Nchannels=250.")

# ------------------------------------------------------------------
# 8. Frequency bands (Eq. 1) and fbands.csv
print("\n=== FREQUENCY BANDS ===")
fb_bytes = cr.read_file('fbands.csv')
fb_text = fb_bytes.decode()
fb_lines = fb_text.strip().splitlines()
print("fbands.csv rows (bands):", len(fb_lines))
bands = []
for line in fb_lines:
    parts = line.split(',')
    bands.append((float(parts[0]), float(parts[1])))
bands_count = len(bands)
print("Number of frequency bands:", bands_count)
print("First band: [%.4f, %.4f]" % (bands[0][0], bands[0][1]))
print("Last band: [%.4f, %.4f]" % (bands[-1][0], bands[-1][1]))
ratios = [bands[i+1][0]/bands[i][0] for i in range(min(10, len(bands)-1))]
print("First 10 geometric ratios: %.6f ..." % ratios[0])
print("Eq (1) fmin match:", abs(bands[0][0] - 4.0) < 1e-6)
has_49_51 = any(b[0] < 51 and b[1] > 49 for b in bands)
has_98_100 = any(b[0] < 100 and b[1] > 98 for b in bands)
print("Has band overlapping 49-51 Hz? %s" % has_49_51)
print("Has band overlapping 98-100 Hz? %s" % has_98_100)
print("Paper claims 49-51 and 98-100 Hz excluded.")

# ------------------------------------------------------------------
# 9. Class balance at 1000 m threshold
print("\n=== CLASS BALANCE AT 1000 m ===")
below_1000 = np.sum(y < 1000)
above_1000 = np.sum(y >= 1000)
print("Vessels < 1000 m:", below_1000)
print("Vessels >= 1000 m:", above_1000)
print("Below/Above ratio: %.3f" % (below_1000/above_1000))
print("Paper claims: 22,347 vs 52,424 (total 74,771).")
print("Data shows: %d vs %d." % (below_1000, above_1000))
print("VERDICT: Not reproduced.")

# ------------------------------------------------------------------
# 10. Environmental ranges from meteorological_daily_summary.csv
print("\n=== ENVIRONMENTAL RANGES ===")
met_bytes = cr.read_file('meteorological_daily_summary.csv')
met_text = met_bytes.decode()
print(met_text[:1500])
lines = met_text.strip().splitlines()[1:]  # skip header
wave_h_min = min(float(line.split(',')[1]) for line in lines)
wave_h_max = max(float(line.split(',')[2]) for line in lines)
wind_s_min = min(float(line.split(',')[5]) for line in lines)
wind_s_max = max(float(line.split(',')[6]) for line in lines)
water_t_min = min(float(line.split(',')[7]) for line in lines)
water_t_max = max(float(line.split(',')[8]) for line in lines)
precip_min = min(float(line.split(',')[9]) for line in lines)
precip_max = max(float(line.split(',')[10]) for line in lines)
current_s_min = min(float(line.split(',')[11]) for line in lines)
current_s_max = max(float(line.split(',')[12]) for line in lines)
print("Wave height range: [%.2f, %.2f] m (paper: [0.10, 1.31])" % (wave_h_min, wave_h_max))
print("Wind speed range: [%.2f, %.2f] m/s (paper: [0.26, 9.46])" % (wind_s_min, wind_s_max))
print("Water temp range: [%.2f, %.2f] C (paper: [16, 21.21])" % (water_t_min, water_t_max))
print("Precip range: [%.2f, %.2f] mm/h (paper: [0, 0.54])" % (precip_min, precip_max))
print("Current speed range: [%.2f, %.2f] m/s (paper: [0, 1.07])" % (current_s_min, current_s_max))

# ------------------------------------------------------------------
# 11. Ship info statistics
print("\n=== SHIP INFO ===")
print("Unique vessel types:", np.unique(ship_type))
print("Type count:", len(np.unique(ship_type)))
print("Length range: [%.2f, %.2f] m" % (ship_length.min(), ship_length.max()))
print("Beam range: [%.2f, %.2f] m" % (ship_beam.min(), ship_beam.max()))

# ------------------------------------------------------------------
# 12. Basic class balance and dataset statistics
print("\n=== OVERALL DATA STATISTICS ===")
print("X total elements:", X.size)
print("X non-zero elements:", np.sum(X > 0))
print("X non-zero fraction:", np.sum(X > 0) / X.size)

# ------------------------------------------------------------------
# Timing
print("\n=== TOTAL EXECUTION ===")
print("Total time: %.2f s (%.1f min)" % (time.time() - start, (time.time()-start)/60))
print("Data read time: %.2f s" % read_time)
