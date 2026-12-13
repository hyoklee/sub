#!/bin/bash
# usage: perf_ingest.sh [reps]
# Getting the Marlinks-NS record (14.1 GB HDF5 + 3 small files) from Zenodo,
# cold each time:
#   curl     fetch_ref.sh: 16 ranged curl streams to Lustre, no md5 (bytes
#            on disk, nothing parsed)
#   cae      fresh runtime + empty staging cache, clio-cae with the defaults
#            of clio_env.sh (16 streams x 64 MB parts), then HDF5 assimilation
#   cae_s32  the same with 32 streams
# The order rotates per rep. Appends to results/perf_ingest.jsonl. The runtime
# is left up holding the data.
ulimit -c 0
reps=${1:-3}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
source "$here/clio_env.sh"
S=$SUB_SCRATCH
out=$here/results/perf_ingest.jsonl
mkdir -p "$S/perf_ingest"
now() { date +%s.%N; }
el() { python3 -c "print(round($2-$1,3))"; }
strip() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }
run_curl() {
  d=$S/perf_ingest/curl_$1; rm -rf "$d"; mkdir -p "$d"
  t0=$(now); CHECK_MD5=0 "$here/fetch_ref.sh" "$d" 16 > "$d.log" 2>&1; t1=$(now)
  echo "{\"mode\":\"curl\",\"rep\":$1,\"get_s\":$(el $t0 $t1),\"bytes\":$(du -sb "$d" | cut -f1)}" | tee -a "$out"
  rm -rf "$d"
}
run_cae() {  # rep mode streams
  rm -rf "$CAE_DATAVERSE_CACHE"
  log=$S/perf_ingest/runtime_$2_$1.log
  CAE_HTTP_STREAMS=$3 CTP_LOG_LEVEL=info SUB_RUNTIME_LOG=$log "$here/clio_run.sh" > /dev/null
  t0=$(now); (cd "$repo" && CTP_LOG_LEVEL=error clio-cae omni/marlinks_ns_das.omni.yaml > "$S/perf_ingest/cae_$2_$1.log" 2>&1); t1=$(now)
  n=$(strip "$log" | grep -c "ingested .* objects under 'sub/")
  pf=$(strip "$log" | grep -o "prefetched [0-9]* of [0-9]* web sources with [0-9]* jobs in [0-9.]* s" | head -1)
  as=$(strip "$log" | grep -o "assimilate [0-9.]* ms" | head -1)
  echo "{\"mode\":\"$2\",\"rep\":$1,\"get_s\":$(el $t0 $t1),\"transfers\":$n,\"prefetch\":\"$pf\",\"hdf5\":\"$as\"}" | tee -a "$out"
}
for r in $(seq 1 "$reps"); do
  case $(( r % 3 )) in
    1) run_curl $r; run_cae $r cae 16; run_cae $r cae_s32 32;;
    2) run_cae $r cae_s32 32; run_curl $r; run_cae $r cae 16;;
    0) run_cae $r cae 16; run_cae $r cae_s32 32; run_curl $r;;
  esac
done
