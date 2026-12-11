"""Read the Marlinks-NS DAS dataset out of clio-core (CTE).

`clio-cae marlinks_ns_das.omni.yaml` range-read the one HDF5 file of Zenodo
record 15611778 (dataset_sensor_range_1440_1690_0.h5, 14.1 GB) and its small
companion files straight from zenodo.org, and ingested them under the tag
prefix "sub/marlinks_ns":
  sub/marlinks_ns                       blob "manifest": one line per object
                                        (path, size, file_id, member, tag)
  sub/marlinks_ns/<file>                a non-HDF5 file stored as bytes
                                        (README.md, fbands.csv, ...):
                                        read_file(name)
  sub/marlinks_ns/<h5>                  blob "attributes": the file's root
                                        HDF5 attributes as JSON
  sub/marlinks_ns/<h5>/<path>           an HDF5 dataset: X, y, datetimes,
                                        ship_info/type, ship_info/length,
                                        ship_info/beam. read_array(tag) gives
                                        a numpy array; blob "description"
                                        holds "tensor<dtype, dims...>"
<h5> is H5 = "dataset_sensor_range_1440_1690_0.h5"; h5_tag("X") is the tag
of X. X is 74,771 x 250 x 100 float64 (15 GB): read it once and keep it, or
read a range of windows with read_rows(h5_tag("X"), start, stop).
Environment: `source ./clio_env.sh` first (clio-core bin/ on PYTHONPATH and
LD_LIBRARY_PATH, CLIO_SERVER_CONF pointing at the runtime config).
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import clio_cte_core_ext as cte

_DTYPES = {"float32": np.float32, "float64": np.float64, "int8": np.int8,
           "int16": np.int16, "int32": np.int32, "int64": np.int64,
           "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
           "uint64": np.uint64, "bool": np.bool_}
_client = None
PREFIX = "sub"
DATASETS = ["marlinks_ns"]
H5 = "dataset_sensor_range_1440_1690_0.h5"


def connect():
    """Attach to the running clio-core runtime (once per process)."""
    global _client
    if _client is None:
        if not cte.clio_init(cte.RuntimeMode.kClient, False):
            raise RuntimeError("clio_init failed: is the runtime up?")
        if not cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Local()):
            raise RuntimeError("initialize_cte failed")
        _client = cte.get_cte_client()
    return _client


def tags(regex):
    """Tag names matching a full-string regex, e.g. r"sub/marlinks_ns/.*/ship_info/.*"."""
    return connect().TagQuery(regex, 0, cte.PoolQuery.Local())


def blobs(tag_name):
    """Blob names stored under one tag. (Every cte.Tag needs connect() first:
    building one before the client exists crashes the process.)"""
    connect()
    return list(cte.Tag(tag_name).GetContainedBlobs())


def _blob(tag, name):
    return tag.GetBlob(name, tag.GetBlobSize(name))


def _chunks(tag, threads=4):
    """The chunk_* blobs of a tag concatenated, read by `threads` threads into
    one preallocated buffer (about 3x faster than joining sequential reads)."""
    names = [b for b in tag.GetContainedBlobs() if b.startswith("chunk_")]
    names.sort(key=lambda b: int(b[6:]))
    sizes = [tag.GetBlobSize(b) for b in names]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    out = bytearray(int(offs[-1]))
    mv = memoryview(out)

    def get(i):
        mv[offs[i]:offs[i + 1]] = tag.GetBlob(names[i], sizes[i])

    if len(names) <= 2 or threads <= 1:
        for i in range(len(names)):
            get(i)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(get, range(len(names))))
    return bytes(out) if len(names) == 1 else out


def manifest(datasets=None):
    """Manifest rows of every ingested dataset: dicts with path
    ("marlinks_ns/<file>", or "marlinks_ns/misc.zip/misc/fbands.csv" for a
    zip member), size, file_id, member, tag."""
    connect()
    rows = []
    for ds in datasets or DATASETS:
        t = cte.Tag(f"{PREFIX}/{ds}")
        if "manifest" not in t.GetContainedBlobs():
            continue
        for line in _blob(t, "manifest").decode().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            path, size, file_id, member, tag = line.split("\t")
            rel = tag[len(f"{PREFIX}/{ds}/"):] if tag.startswith(f"{PREFIX}/{ds}/") else _relpath(path)
            rows.append(dict(path=f"{ds}/{rel}", size=int(size),
                             file_id=int(file_id), member=member, tag=tag))
    return rows


def _relpath(path):
    """A manifest path (the source URL's tail) relative to the record."""
    return path.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]


def file_tag(dataset, filename, dataset_path=""):
    """Tag of an ingested file, or of one of its HDF5 datasets ("X", "ship_info/type")."""
    t = f"{PREFIX}/{dataset}/{filename}"
    return f"{t}/{dataset_path}" if dataset_path else t


def h5_tag(dataset_path=""):
    """Tag of the Marlinks-NS HDF5 file, or of one of its datasets ("X", "y", ...)."""
    return file_tag(DATASETS[0], H5, dataset_path)


def datasets(dataset=DATASETS[0], filename=H5):
    """Tags of every HDF5 dataset in one ingested file."""
    base = re.escape(file_tag(dataset, filename))
    return sorted(t for t in tags(base + "/.*") if "description" in blobs(t))


def describe(tag_name):
    """The "description" blob of a dataset tag, e.g. "tensor<float32, 1, 101, 128, 384>"."""
    connect()
    return _blob(cte.Tag(tag_name), "description").decode()


def shape(tag_name):
    """(dtype, shape) of a dataset tag, from its description."""
    m = re.fullmatch(r"tensor<(\w+)((?:, *\d+)*)>", describe(tag_name).strip())
    return m.group(1), tuple(int(x) for x in re.findall(r"\d+", m.group(2)))


def attributes(tag_name):
    """HDF5 attributes stored with a file, group or dataset tag, as a dict ({} if none)."""
    connect()
    t = cte.Tag(tag_name)
    if "attributes" not in t.GetContainedBlobs():
        return {}
    return json.loads(_blob(t, "attributes").decode() or "{}")


def read_array(tag_name):
    """A dataset ingested by the HDF5 assimilator, as a numpy array."""
    connect()
    t = cte.Tag(tag_name)
    kind, shp = shape(tag_name)
    if kind == "vstring":  # variable-length strings, each NUL-terminated
        raw = bytes(_chunks(t))
        items = raw.split(b"\0")[:-1] if raw else []
        return np.array([x.decode("utf-8") for x in items], dtype=object).reshape(shp)
    dtype = np.dtype(kind) if re.fullmatch(r"S\d+", kind) else _DTYPES[kind]
    if 0 in shp:
        return np.zeros(shp, dtype)
    return np.frombuffer(_chunks(t), dtype=dtype).reshape(shp)


def read_rows(tag_name, start, stop, threads=4):
    """Rows [start, stop) along the first axis of a numeric dataset, e.g.
    read_rows(h5_tag("X"), 0, 8616) for the first 8,616 windows of X. Only
    the chunk_* blobs that hold those rows are read."""
    connect()
    t = cte.Tag(tag_name)
    kind, shp = shape(tag_name)
    dtype = np.dtype(kind) if re.fullmatch(r"S\d+", kind) else np.dtype(_DTYPES[kind])
    stop = min(stop, shp[0])
    row = dtype.itemsize * int(np.prod(shp[1:], dtype=np.int64))
    lo, hi = start * row, stop * row
    names = sorted((b for b in t.GetContainedBlobs() if b.startswith("chunk_")), key=lambda b: int(b[6:]))
    sizes = [t.GetBlobSize(b) for b in names]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    first = int(np.searchsorted(offs, lo, side="right") - 1)
    last = int(np.searchsorted(offs, hi, side="left"))
    out = bytearray(int(offs[last] - offs[first]))
    mv = memoryview(out)

    def get(i):
        a = int(offs[i] - offs[first])
        mv[a:a + sizes[i]] = t.GetBlob(names[i], sizes[i])

    with ThreadPoolExecutor(max(1, threads)) as ex:
        list(ex.map(get, range(first, last)))
    a = int(lo - offs[first])
    return np.frombuffer(out, dtype=dtype, count=(stop - start) * row // dtype.itemsize,
                         offset=a).reshape((stop - start,) + tuple(shp[1:]))


def read_bytes(tag_name):
    """A file ingested as binary (stats.yaml), as bytes."""
    connect()
    return bytes(_chunks(cte.Tag(tag_name)))


def read_file(name, dataset=DATASETS[0]):
    """A non-HDF5 file of the record as bytes, or None: "README.md", or a zip
    member by its path ("misc.zip/misc/fbands.csv") or bare name ("fbands.csv")."""
    t = f"{PREFIX}/{dataset}/{name}"
    if tags(re.escape(t)):
        return read_bytes(t)
    hits = tags(re.escape(f"{PREFIX}/{dataset}/") + ".*/" + re.escape(name.rsplit("/", 1)[-1]))
    return read_bytes(hits[0]) if len(hits) == 1 else None
