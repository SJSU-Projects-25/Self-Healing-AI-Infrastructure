#!/usr/bin/env bash
# Run from the uploaded root on the login node; publisher exits after this job.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
endpoint="${1:-$(cat "$root/demo_endpoint")}"
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
test -s "$root/publisher_token"
python -c 'import sys; from lens.publisher import validate_endpoint; validate_endpoint(sys.argv[1])' "$endpoint"
job="$(bash "$root/scripts/submit_hpc_demo.sh")"
job="${job%%;*}"
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm response" >&2; exit 1; }
echo "Slurm job: $job; dashboard run: hpc-demo-$job"
echo "Collection target: ${LENS_DEMO_SECONDS:-140}s; Ctrl-C stops forwarding, not Slurm."
echo "Gateway log: $root/results/gateway_$job.log"
result=0
python -m lens.bounded_log --path "$root/results/gateway_$job.log" -- \
    python -u "$root/scripts/run_demo_gateway.py" --root "$root" --job-id "$job" \
    --endpoint "$endpoint" --nodes "${LENS_DEMO_NODES:-2}" --max-seconds "$(( ${LENS_DEMO_SECONDS:-140} + 100 ))" \
    --with-training-progress \
    --rolling-spool \
    --schema-version "${LENS_DEMO_SCHEMA:-telemetry-v2}" || result=$?
tail -n 1 "$root/results/gateway_$job.log"
exit "$result"
