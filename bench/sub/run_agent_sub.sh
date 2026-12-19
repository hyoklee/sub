#!/bin/bash
# usage: run_agent_sub.sh <model> <cte|posix> [cluster]
# CLIO Agent (clio-agent develop, unattended `clio-agent -q --workspace`,
# ~/.local/share/clio-dev) on an ALCF inference model identifies and verifies
# the Marlinks-NS DAS paper's key findings from the Zenodo record:
#   cte   - the data is read from clio-core (runtime on port 9815, ingested by
#           `clio-cae omni/marlinks_ns_das.omni.yaml`) through cte_read.py;
#   posix - the record's files, hard-linked into data/ (read-only).
# Both modes get paper.txt. cluster: tara (default), minerva, metis or sophia.
# Same harness as ~/well bench/well and ~/jerk bench/jerk.
# SUB_AGENT=alcf-claude runs Claude Code through `alcf-ai agent run claude`
# (the ALCF gateway's Anthropic endpoint) instead of clio-agent: same prompt,
# workspace, preflight and locks; the agent home is then CLAUDE_CONFIG_DIR.
# Everything (workspaces, agent homes) lives on /lus/flare.
ulimit -c 0
m=$1; mode=$2; cluster=${3:-tara}
case $mode in cte|posix) ;; *) echo "mode must be cte or posix" >&2; exit 2;; esac
tag=${mode}_${cluster}_${m//\//_}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
S=${SUB_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/sub}
R=${SUB_RUN_ROOT:-$S/agent_runs}
export CLIO_PREFIX=${CLIO_DEV_PREFIX:-$HOME/.local/share/clio-dev}
# One agent home per run, on Lustre: /home hits EDQUOT and the server then
# comes up with "no model provider".
export CLIO_AGENT_HOME=${SUB_AGENT_HOMES:-$S/agent_homes}/$tag
V=$CLIO_PREFIX/clio-agent/.venv
w=$R/$tag
[ -e "$w" ] && { mkdir -p "$S/old_agent_runs"; mv "$w" "$S/old_agent_runs/$tag.$(date +%s)"; }
[ -e "$CLIO_AGENT_HOME" ] && mv "$CLIO_AGENT_HOME" "$CLIO_AGENT_HOME.old.$(date +%s)"
mkdir -p "$w" "$CLIO_AGENT_HOME" "$R/_hooks"
cp "$here/deliverables_stop_hook.py" "$R/_hooks/"
cp "$here/prompt_$mode.txt" "$w/prompt.txt"
pdftotext -layout "$repo/doc/sub.pdf" "$w/paper.txt"
if [ "$mode" = cte ]; then
  cp "$here/cte_read.py" "$here/clio_sub.yaml" "$w/"
  # Without the header lines that name the reference findings and script.
  grep -vE 'sub_key_findings|sub_verify\.py' "$repo/omni/marlinks_ns_das.omni.yaml" > "$w/omni.yaml"
  sed "s|^export CLIO_SERVER_CONF=.*|export CLIO_SERVER_CONF=$w/clio_sub.yaml|; /CAE_DATAVERSE_CACHE/d" \
    "$here/clio_env.sh" > "$w/clio_env.sh"
else
  # Hard links into the run (same Lustre project): no 14 GB copy per run, and
  # the reference directory itself stays locked.
  mkdir -p "$w/data"
  for f in dataset_sensor_range_1440_1690_0.h5 README.md misc.zip src.zip; do ln "$S/ref/$f" "$w/data/$f"; done
  chmod a-w "$w/data"/*
fi
# Lock every answer and every other copy of the data while the agent works
# (agents walk up from their workspace). Restored on exit.
locked=()
for p in "$repo"/{src,doc,wiki,omni/make_omni.py} "$here"/agent_runs_* \
         "$here"/{results,agent_runs,perf_access.sh,perf_ingest.sh,score_agents.py,summarize.py,fetch_ref.sh} \
         "$S"/{ref,ref_misc,zen,perf,perf_ingest,dvcache,old_agent_runs} "$S"/*.json "$S"/*.log "$S"/*.npy "$S"/*.err \
         "${SUB_AGENT_HOMES:-$S/agent_homes}"/* "$HOME/.clio/cae_dataverse" \
         /lus/flare/projects/IOWarp/hyoklee/{well,jerk} "$HOME"/{well,jerk} /tmp/claude-36126/s "$R"/*/ $SUB_LOCK; do
  p=${p%/}
  case $p in "$S/sweep.log"|"$S/runtime.log") continue;; esac
  [ -e "$p" ] && [ "$p" != "$w" ] && [ "$p" != "$CLIO_AGENT_HOME" ] && [ "$p" != "$R/_hooks" ] \
    && [ $(( 8#$(stat -c %a "$p") & 8#777 )) != 0 ] || continue  # setgid dirs read 2000 when locked
  locked+=("$p:$(stat -c %a "$p")"); chmod 000 "$p"
done
unlock() { for e in "${locked[@]}"; do chmod "${e##*:}" "${e%:*}"; done; }
trap unlock EXIT
(
  # Context window from the ALCF models page (2026-12-09); output cap 32k
  # unless set below or by SUB_MAX_TOKENS
  # (16k for 64k windows, 8k for Metis's 32k Mistral-Large-3).
  case $cluster:$m in
    tara:openai/gpt-oss-20b|sophia:openai/gpt-oss-120b) ctx=65536; maxt=16384;;
    tara:openai/gpt-oss-120b|metis:gpt-oss-120b|sophia:openai/gpt-oss-20b) ctx=131072; maxt=32768;;
    sophia:google/gemma-4-E4B-it|sophia:arcee-ai/Trinity-Large-Thinking-W4A16) ctx=131072; maxt=32768;;
    sophia:google/gemma-4-31B-it) ctx=128000; maxt=32768;;
    *:google/gemma-4-31B-it-262k|metis:gemma-4-31B-it|sophia:google/gemma-4-26B-A4B-it|sophia:nvidia/nemotron-3-super-120b) ctx=262144; maxt=32768;;
    metis:Mistral-Large-3-675B-Instruct-2512) ctx=32768; maxt=8192;;
    # Ergo reasons at length: 32k of output went entirely to reasoning (2026-12-14).
    *:ergo) ctx=1048576; maxt=131072;;
    *) ctx=1000000; maxt=32768;;
  esac
  maxt=${SUB_MAX_TOKENS:-$maxt}
  case $cluster in sophia) api=sophia/vllm/v1;; *) api=$cluster/api/v1;; esac
  # From the default clio-agent home, where `argonne_auth authenticate` stores the
  # sign-in; each run's own home has an empty token store.
  export ALCF_INFERENCE_TOKEN=$(env -u CLIO_AGENT_HOME "$V/bin/python" -c \
    "from clio_agent.providers import argonne_auth as a; print(a.get_access_token(allow_interactive=False))")
  export CLIO_LM_PROVIDER=argonne_metis
  export CLIO_LM_API_BASE=https://inference-api.alcf.anl.gov/resource_server/$api
  export CLIO_LM_MODEL=$m CLIO_LM_CONTEXT_WINDOW=$ctx CLIO_LM_MAX_TOKENS=$maxt
  export CLIO_ALLOWED_ROOTS="$R:/tmp" CLIO_NO_UPDATE_CHECK=1
  # One plugin store for all runs: a fresh home otherwise downloads the marketplace
  # plugins again (over 5 minutes at a slow hour). Tooling only, no answers.
  export CLIO_PLUGIN_STORE=${SUB_PLUGIN_STORE:-$S/plugin_store}
  export CLIO_SHELL_MAX_TIMEOUT_S=${CLIO_SHELL_MAX_TIMEOUT_S:-600}
  case $m in nemotron-35*) export CLIO_LM_MAX_REQUEST_IMAGES=${CLIO_LM_MAX_REQUEST_IMAGES:-1};; esac
  cat > "$CLIO_AGENT_HOME/sub_hooks.json" <<EOF
{"hooks": [{"id": "sub-deliverables", "on": ["Stop"],
  "run": {"type": "command", "command": "/usr/bin/python3", "args": ["$R/_hooks/deliverables_stop_hook.py", "$w", "verify.py", "answer.md"]},
  "timeoutMs": 10000, "loopLimit": 3}]}
EOF
  export CLIO_HOOKS_CONFIG=$CLIO_AGENT_HOME/sub_hooks.json
  [ "${SUB_AGENT:-clio}" = clio ] && { "$CLIO_PREFIX/clio" stop >/dev/null 2>&1; "$CLIO_PREFIX/clio" start > "$w/server_start.log" 2>&1
  timeout 300 bash -c 'until curl --noproxy "*" -s -m 3 http://127.0.0.1:17800/v1/health | grep -q "\"readiness\":\"ready\""; do sleep 3; done'; }
  if [ "$mode" = cte ]; then
    # Pre-flight: the runtime must still hold the ingested objects.
    n=$( cd "$w" && source ./clio_env.sh && CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:$w timeout 120 \
         "$S/venv/bin/python" -c "import cte_read as cr; print(len(cr.manifest()))" 2>/dev/null | tail -1 )
    echo "preflight: $n manifest rows" | tee "$w/preflight.txt"
    [ "$n" = "${SUB_EXPECT_ROWS:-16}" ] || { echo '{"model":"'$m'","mode":"'$mode'","cluster":"'$cluster'","rc":99,"error":"preflight"}' > "$w/meta.json"; exit 99; }
  fi
  cd "$w"; start=$(date +%s)
  if [ "${SUB_AGENT:-clio}" = alcf-claude ]; then
    # Fresh config dir: no memory, settings or transcripts of other sessions.
    # The same Stop hook, re-driving at most 3 times (clio's loopLimit). Web
    # tools denied (the prompt forbids downloads). stream-json, so a timed-out
    # run still leaves its log.
    export CLAUDE_CONFIG_DIR=$CLIO_AGENT_HOME CLAUDE_CODE_MAX_OUTPUT_TOKENS=$maxt
    export DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1
    cat > "$CLIO_AGENT_HOME/stop_hook.sh" <<EOF
#!/bin/bash
n=\$(( \$(cat "$CLIO_AGENT_HOME/stop_count" 2>/dev/null || echo 0) + 1 )); echo \$n > "$CLIO_AGENT_HOME/stop_count"
[ \$n -gt 3 ] && exit 0
exec /usr/bin/python3 "$R/_hooks/deliverables_stop_hook.py" "$w" verify.py answer.md
EOF
    chmod +x "$CLIO_AGENT_HOME/stop_hook.sh"
    cat > "$CLIO_AGENT_HOME/sub_settings.json" <<EOF
{"permissions": {"deny": ["WebFetch", "WebSearch", "Read(//home/hyoklee/sub/**)", "Read(//home/hyoklee/.claude/**)"]},
 "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "$CLIO_AGENT_HOME/stop_hook.sh", "timeout": 10}]}]}}
EOF
    timeout "${SUB_TIMEOUT:-2700}" alcf-ai agent run claude -m "$m" -c "$cluster" -- \
      -p "$(cat prompt.txt)" --output-format stream-json --verbose \
      --permission-mode bypassPermissions --settings "$CLIO_AGENT_HOME/sub_settings.json" \
      > "$w/out.json" 2> "$w/stderr.log"
    rc=$?
  else
  timeout "${SUB_TIMEOUT:-2700}" "$V/bin/clio-agent" -q "$(cat prompt.txt)" --json --workspace "$w" --port 17800 \
    > "$w/out.json" 2> "$w/stderr.log"
  rc=$?
  fi
  [ "${SUB_AGENT:-clio}" = clio ] && "$CLIO_PREFIX/clio" stop >/dev/null 2>&1  # a timed-out turn keeps running in the server
  # clio stop can leave a busy server behind; kill whatever still runs with this home.
  for p in $(pgrep -u "$USER" -f clio-agent); do
    grep -qxF "CLIO_AGENT_HOME=$CLIO_AGENT_HOME" <(tr '\0' '\n' < /proc/$p/environ 2>/dev/null) && kill "$p" 2>/dev/null
  done
  echo "{\"agent\":\"${SUB_AGENT:-clio}\",\"model\":\"$m\",\"mode\":\"$mode\",\"cluster\":\"$cluster\",\"rc\":$rc,\"wall_s\":$(( $(date +%s)-start )),\"max_tokens\":$maxt,\"context\":$ctx}" > "$w/meta.json"
  cat "$w/meta.json" )
