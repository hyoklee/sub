# source me: clio-core sub/dev-hdf5 (hyoklee/core: dev + fix/cae-manifest-merge
# + feat/cae-omni-prefetch + fix/cae-web-resolve-once), built at
# /lus/flare/projects/IOWarp/hyoklee/sub/build-sub from ~/clio-core.dev.wrk
SUB_SCRATCH=${SUB_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/sub}
B=${CLIO_CORE_BIN:-$SUB_SCRATCH/build-sub/bin}
export LD_LIBRARY_PATH=$B:/opt/aurora/26.181.0/oneapi/compiler/latest/lib:/home/hyoklee/miniconda3/envs/iowarp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$B:$PATH
export PYTHONPATH=$B
export CLIO_SERVER_CONF=${CLIO_SERVER_CONF:-$HOME/sub/bench/sub/clio_sub.yaml}
export CAE_DATAVERSE_CACHE=${CAE_DATAVERSE_CACHE:-$SUB_SCRATCH/dvcache}
# One Zenodo connection gives ~4 MB/s: many ranged streams for the one file.
export CAE_HTTP_PART_MB=${CAE_HTTP_PART_MB:-64}
export CAE_HTTP_STREAMS=${CAE_HTTP_STREAMS:-16}
export CAE_HTTP_PROGRESS_S=${CAE_HTTP_PROGRESS_S:-0}
# No core dumps: a crashed client dumps the runtime's shared memory into the
# working directory, which on /home exceeds the quota.
ulimit -c 0
