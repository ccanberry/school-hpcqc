#!/usr/bin/env bash
# GPU preflight before an experiment: show every process holding a CUDA context.
#   scripts/gpu_preflight.sh          list holders (pid, GPU memory, age, command)
#   scripts/gpu_preflight.sh --kill   also stop holders that are our own experiment processes
#                                     (hpcqc run/learn workers, adapter pythons, pytest); never anything else
set -euo pipefail
kill_ours=0
[[ "${1:-}" == "--kill" ]] && kill_ours=1
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader |
  awk -F', ' '{print "GPU: " $1 " / " $2 " used, utilisation " $3}'
holders=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true)
if [[ -z "$holders" ]]; then echo "no process holds the GPU"; exit 0; fi
while IFS=, read -r pid mem; do
  pid=${pid// /}
  args=$(ps -o args= -p "$pid" 2>/dev/null || echo "?")
  age=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ' || echo "?")
  ours=no
  if [[ "$args" =~ (hpcqc\ (run|learn)|adapters/.*/python|pytest) ]]; then ours=yes; fi
  echo "pid $pid  mem$mem  age $age  ours=$ours  ${args:0:110}"
  if (( kill_ours )) && [[ $ours == yes ]]; then kill "$pid" && echo "  stopped $pid"; fi
done <<< "$holders"
