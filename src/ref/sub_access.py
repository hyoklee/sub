#!/usr/bin/env python3
"""Time the read patterns an analysis of the Marlinks-NS X tensor uses.

usage: sub_access.py <dir> | --cte      prints JSON {pattern: seconds}
  window   X[37000]                 one 10-s window (250 x 100)
  hour     X[37000:37360]           one hour
  day      X[30000:38616]           one day (the largest fold, 8,616 windows)
  channels X[:, 120:130, :]         10 contiguous channels over the 10 days
                                    (the NC=10 baseline input)
  full     X[:]                     the whole tensor (15 GB)
h5py reads each pattern from the file (gzip chunks of 1169 x 8 x 4); clio-core
reads the decompressed tensor's blobs with cte_read.read_rows (channels and
full: the whole tensor, then a NumPy slice).
"""
import json
import sys
import time

import numpy as np

H5 = "dataset_sensor_range_1440_1690_0.h5"
PATTERNS = [("window", 37000, 37001), ("hour", 37000, 37360), ("day", 30000, 38616)]


def main():
    out = {}
    if sys.argv[1] == "--cte":
        import cte_read as cr
        tag = cr.h5_tag("X")
        cr.connect()
        for name, a, b in PATTERNS:
            t = time.time(); x = cr.read_rows(tag, a, b); out[name] = round(time.time() - t, 3)
        t = time.time(); x = np.ascontiguousarray(cr.read_array(tag)[:, 120:130, :]); out["channels"] = round(time.time() - t, 3)
        t = time.time(); x = cr.read_array(tag); out["full"] = round(time.time() - t, 3)
    else:
        import h5py
        with h5py.File(f"{sys.argv[1]}/{H5}", "r") as f:
            X = f["X"]
            for name, a, b in PATTERNS:
                t = time.time(); x = X[a:b]; out[name] = round(time.time() - t, 3)
            t = time.time(); x = X[:, 120:130, :]; out["channels"] = round(time.time() - t, 3)
            t = time.time(); x = X[:]; out["full"] = round(time.time() - t, 3)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
