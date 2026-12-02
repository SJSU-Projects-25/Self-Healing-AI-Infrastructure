#!/usr/bin/env bash
# Login-side metadata only; no Slurm allocation or node SSH is requested.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd)"
endpoint="${LENS_SCHEDULER_ENDPOINT:-}"
if [[ -z "$endpoint" ]]; then
  endpoint="$(cat "$root/demo_endpoint")"
  endpoint="${endpoint%/batches}/scheduler"
fi
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$root/results"
exec python -m lens.bounded_log --resume --path "$root/results/scheduler.log" -- \
  python -u -m lens.scheduler_collector --cluster-id sjsu --endpoint "$endpoint" \
  --token-file "$root/publisher_token" --state-dir "/tmp/lens-scheduler-$(id -u)" \
  --hostname-suffix hpc.coe --interval 60
