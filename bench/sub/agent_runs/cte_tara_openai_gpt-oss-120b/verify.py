# verify.py
"""Verification script for the Marlinks‑NS DAS dataset.
It attempts to reproduce the quantitative statements from the paper using the
`cte_read` helper module that talks to the running clio‑core runtime.
If the client cannot be initialised, the script records the failure and exits
with a non‑zero status.
"""
import os
import sys
import json
import traceback

def setup_env():
    """Set the environment variables that `clio_env.sh` would normally set."""
    os.environ["CLIO_SERVER_CONF"] = (
        "/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/"
        "cte_tara_openai_gpt-oss-120b/clio_sub.yaml"
    )
    # The clio binaries live in the build‑sub directory.
    base = "/lus/flare/projects/IOWarp/hyoklee/sub/build-sub/bin"
    os.environ["PYTHONPATH"] = base
    os.environ["LD_LIBRARY_PATH"] = base

def import_cte():
    """Import the `cte_read` module after the environment is prepared.
    Returns the module or raises an informative RuntimeError.
    """
    workspace_root = (
        "/lus/flare/projects/IOWarp/hyoklee/sub/agent_runs/"
        "cte_tara_openai_gpt-oss-120b"
    )
    if workspace_root not in sys.path:
        sys.path.append(workspace_root)
    try:
        import cte_read as cr
    except Exception as e:
        raise RuntimeError(
            "Failed to import `cte_read`. This usually means the clio‑core client\n"
            "cannot be initialised in the current process."
        ) from e
    return cr

def safe_call(func, *args, **kwargs):
    """Execute *func* and return (result, None) on success or (None, str(error))."""
    try:
        return func(*args, **kwargs), None
    except Exception as exc:
        return None, str(exc)

def main():
    setup_env()
    cr = import_cte()

    results = {}

    # 1. Shape of X
    X_tag = cr.h5_tag("X")
    results["X_shape"], err = safe_call(cr.shape, X_tag)
    if err:
        results["X_shape_error"] = err

    # 2. Shape of y
    y_tag = cr.h5_tag("y")
    results["y_shape"], err = safe_call(cr.shape, y_tag)
    if err:
        results["y_shape_error"] = err

    # 3. Shape of datetimes
    dt_tag = cr.h5_tag("datetimes")
    results["datetimes_shape"], err = safe_call(cr.shape, dt_tag)
    if err:
        results["datetimes_shape_error"] = err

    # 4. Ship info type shape
    ship_type_tag = cr.h5_tag("ship_info/type")
    results["ship_type_shape"], err = safe_call(cr.shape, ship_type_tag)
    if err:
        results["ship_type_shape_error"] = err

    # 5. Read fbands.csv (frequency band definitions)
    fb_bytes, err = safe_call(cr.read_file, "fbands.csv")
    if not err and fb_bytes:
        import pandas as pd, io
        df = pd.read_csv(io.StringIO(fb_bytes.decode()))
        results["fbands_rows"] = df.shape[0]
        results["fbands_columns"] = list(df.columns)
    else:
        results["fbands_error"] = err or "fbands.csv not found"

    # 6. Basic class balance at 1000 m distance threshold (if y is accessible)
    # y is a 1‑D array with the vessel‑to‑cable distance (in metres).
    y_arr, err = safe_call(cr.read_array, cr.h5_tag("y"))
    if not err and y_arr is not None:
        import numpy as np
        threshold = 1000.0
        below = np.sum(y_arr < threshold)
        above = np.sum(y_arr >= threshold)
        results["class_counts"] = {"<1000": int(below), ">=1000": int(above)}
    else:
        results["class_balance_error"] = err or "y could not be read"

    # 7. Record the time taken for the above operations
    # (the script is tiny, so we just note that it finished).
    results["status"] = "completed"

    # Write a JSON dump of the results to stdout – the caller can redirect it.
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
