#!/bin/bash
# usage: perf_access.sh [reps]
# Analysis of the Marlinks-NS key findings without and with clio-core, on the
# data already in place (the reference download in $S/ref and the runtime
# holding the ingest): no agent.
#   patterns: src/ref/sub_access.py (window, hour, day, 10 channels, full X)
#   quick:    src/ref/sub_verify.py --quick (every check but Table 3)
#   full:     src/ref/sub_verify.py (with the XGBoost Table 3 baseline), once
# Modes alternate per rep. Writes results/perf_access.jsonl; the JSON of the
# two backends must be identical (mode "check").
reps=${1:-5}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
source "$here/clio_env.sh"
S=$SUB_SCRATCH; PY=$S/venv/bin/python
out=$here/results/perf_access.jsonl
mkdir -p "$here/results" "$S/perf"
export CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:$here
now() { date +%s.%N; }
el() { python3 -c "print(round($2-$1,3))"; }
inner() { python3 -c "import json;print(json.dumps(json.load(open('$1'))['timings']))"; }
same() { python3 -c "
import json
a=json.load(open('$1')); b=json.load(open('$2')); a.pop('timings'); b.pop('timings')
print(str(a==b).lower())"; }
for r in $(seq 1 "$reps"); do
  for m in posix cte; do
    arg=$S/ref; [ $m = cte ] && arg=--cte
    echo "{\"mode\":\"patterns_$m\",\"rep\":$r,\"s\":$(cd "$here" && $PY "$repo/src/ref/sub_access.py" $arg 2>/dev/null)}" | tee -a "$out"
    t0=$(now); (cd "$here" && $PY "$repo/src/ref/sub_verify.py" $arg --quick > "$S/perf/quick_$m.json" 2>/dev/null); t1=$(now)
    echo "{\"mode\":\"quick_$m\",\"rep\":$r,\"analysis_s\":$(el $t0 $t1),\"inner\":$(inner "$S/perf/quick_$m.json")}" | tee -a "$out"
  done
  echo "{\"mode\":\"check_quick\",\"rep\":$r,\"identical\":$(same "$S/perf/quick_posix.json" "$S/perf/quick_cte.json")}" | tee -a "$out"
done
for m in posix cte; do
  arg=$S/ref; [ $m = cte ] && arg=--cte
  t0=$(now); (cd "$here" && $PY "$repo/src/ref/sub_verify.py" $arg > "$S/perf/full_$m.json" 2>/dev/null); t1=$(now)
  echo "{\"mode\":\"full_$m\",\"analysis_s\":$(el $t0 $t1),\"inner\":$(inner "$S/perf/full_$m.json")}" | tee -a "$out"
done
echo "{\"mode\":\"check_full\",\"identical\":$(same "$S/perf/full_posix.json" "$S/perf/full_cte.json")}" | tee -a "$out"
cp "$S/perf/full_cte.json" "$here/results/reference_verify.json"
