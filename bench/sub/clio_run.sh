#!/bin/bash
# usage: clio_run.sh   (re)start the private Marlinks-NS runtime (port 9815) and wait for it
# Stops only the runtime this script started before (its pid file).
here=$(cd "$(dirname "$0")" && pwd)
source "$here/clio_env.sh"
log=${SUB_RUNTIME_LOG:-$SUB_SCRATCH/runtime.log}
pidf=$SUB_SCRATCH/runtime.pid
if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
  kill "$(cat "$pidf")"
  timeout 120 bash -c "while kill -0 $(cat "$pidf") 2>/dev/null; do sleep 1; done"
fi
CTP_LOG_LEVEL=${CTP_LOG_LEVEL:-info} nohup clio_run start > "$log" 2>&1 &
echo $! > "$pidf"
timeout 120 bash -c "until grep -q 'dashboard listening' '$log'; do sleep 1; done"
echo "runtime pid $(cat "$pidf") log $log"
