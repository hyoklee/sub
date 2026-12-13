#!/bin/bash
# usage: perf_inflate.sh [reps]
# HDF5 assimilation time of the Marlinks-NS file against
# CAE_HDF5_INFLATE_THREADS (1 = the old single H5Dread), from the CAE staging
# cache (no download: run perf_ingest.sh or clio-cae once first). Fresh
# runtime per run. Appends to results/perf_inflate.jsonl.
ulimit -c 0
reps=${1:-2}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
source "$here/clio_env.sh"
S=$SUB_SCRATCH; out=$here/results/perf_inflate.jsonl; mkdir -p "$S/perf_inflate"
for r in $(seq 1 "$reps"); do
  for th in 1 4 16 32; do
    log=$S/perf_inflate/runtime_${th}_$r.log
    CAE_HDF5_INFLATE_THREADS=$th CTP_LOG_LEVEL=info SUB_RUNTIME_LOG=$log "$here/clio_run.sh" > /dev/null
    t0=$(date +%s.%N); (cd "$repo" && CTP_LOG_LEVEL=error clio-cae omni/marlinks_ns_das.omni.yaml > /dev/null 2>&1); t1=$(date +%s.%N)
    as=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -o "assimilate [0-9.]* ms" | head -1 | grep -o "[0-9.]*")
    echo "{\"threads\":$th,\"rep\":$r,\"assimilate_ms\":$as,\"clio_cae_s\":$(python3 -c "print(round($t1-$t0,2))")}" | tee -a "$out"
  done
done
