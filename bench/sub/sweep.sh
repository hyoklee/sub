#!/bin/bash
# usage: sweep.sh [cluster:model ...]
# Every ALCF chat model the Well sweep used (~/well: Tara's 11, Minerva's
# mistral-large-4-nvfp4, Metis's 3), plus what the gateway's list-endpoints
# and docs.alcf.anl.gov (models page updated 2026-12-09) show on 2026-12-11:
#   - Minerva now also serves ergo, inkling-2-small and muse-spark-bf16;
#   - Sophia's vLLM chat models with tool calling and >= 64k context
#     (the Well excluded Sophia as 16-32k, which holds only for the others).
# Both modes, one run at a time (each run locks all the others). Skips runs
# that already have a meta.json. Sophia models that were cold on 2026-12-11
# (Trinity, gemma-4-26B-A4B, nemotron-3-super) go last.
here=$(cd "$(dirname "$0")" && pwd)
S=${SUB_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/sub}
R=${SUB_RUN_ROOT:-$S/agent_runs}
models=("$@")
[ ${#models[@]} -eq 0 ] && models=(
  tara:mistral-large-4 tara:muse-spark-bf16 tara:nemotron-35-super-vl tara:beam-1.0-fp8
  tara:nemotron-3-ultra tara:google/gemma-4-31B-it-262k tara:openai/gpt-oss-120b
  tara:openai/gpt-oss-20b tara:inkling-2-small tara:inkling-bf16 tara:ergo
  minerva:mistral-large-4-nvfp4 minerva:ergo minerva:inkling-2-small minerva:muse-spark-bf16
  metis:Mistral-Large-3-675B-Instruct-2512 metis:gemma-4-31B-it metis:gpt-oss-120b
  sophia:openai/gpt-oss-120b sophia:openai/gpt-oss-20b sophia:google/gemma-4-31B-it
  sophia:google/gemma-4-E4B-it
  sophia:arcee-ai/Trinity-Large-Thinking-W4A16 sophia:google/gemma-4-26B-A4B-it
  sophia:nvidia/nemotron-3-super-120b)
for cm in "${models[@]}"; do
  c=${cm%%:*}; m=${cm#*:}
  for mode in cte posix; do
    tag=${mode}_${c}_${m//\//_}
    [ -f "$R/$tag/meta.json" ] && { echo "skip $tag"; continue; }
    echo "$(date '+%F %T') start $tag"
    "$here/run_agent_sub.sh" "$m" "$mode" "$c" 2>&1 | tail -1
  done
done
echo "$(date '+%F %T') sweep done"
