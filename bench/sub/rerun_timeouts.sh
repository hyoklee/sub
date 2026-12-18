#!/bin/bash
# Re-run agent runs from a list ("mode cluster model" per line) with a longer cap,
# into new roots so the original runs stay as they were. The original runs,
# homes and other answer-bearing scratch dirs are locked as well.
#   rerun_timeouts.sh <list> [timeout_s=5400] [suffix=90m]
ulimit -c 0
H=$(cd "$(dirname "$0")" && pwd)
S=${SUB_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/sub}
list=$1; to=${2:-5400}; sfx=${3:-90m}
export SUB_TIMEOUT=$to SUB_RUN_ROOT=$S/agent_runs_$sfx SUB_AGENT_HOMES=$S/agent_homes_$sfx
export SUB_LOCK="$S/agent_runs $S/agent_homes $(ls -d $S/agent_runs_* $S/agent_homes_* 2>/dev/null | grep -v "_$sfx\$" | tr "\n" " ")$S/old_agent_runs $S/ais $(ls -d $S/failed_preflight_* 2>/dev/null | tr '\n' ' ')${SUB_LOCK_EXTRA:-}"
mkdir -p "$SUB_RUN_ROOT" "$SUB_AGENT_HOMES"
source "$H/clio_env.sh"
rows() { CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:$H timeout 120 $S/venv/bin/python -c "import cte_read as cr; print(len(cr.manifest()))" 2>/dev/null | tail -1; }
for try in 1 2; do
  [ "$(rows)" = 16 ] && break
  echo "$(date '+%F %T') ingest (try $try)"
  "$H/clio_run.sh" && (cd "$H/../.." && CTP_LOG_LEVEL=error timeout 900 clio-cae omni/marlinks_ns_das.omni.yaml > "$S/cae_rerun_$try.log" 2>&1)
done
echo "$(date '+%F %T') manifest rows: $(rows)"
while read -r mode c m; do
  [ -z "$mode" ] && continue
  tag=${mode}_${c}_${m//\//_}
  [ -f "$SUB_RUN_ROOT/$tag/meta.json" ] && { echo "skip $tag"; continue; }
  echo "$(date '+%F %T') start $tag"
  "$H/run_agent_sub.sh" "$m" "$mode" "$c" 2>&1 | tail -1
done < "$list"
echo "$(date '+%F %T') rerun done"
