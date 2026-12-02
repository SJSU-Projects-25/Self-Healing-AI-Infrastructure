#!/usr/bin/env bash
set -euo pipefail
root="$1"; job="$2"; endpoint="$3"; nodes="$4"
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${5:-0}" == 1 ]]; then
    exec python -m lens.bounded_log --resume --path "$root/results/gateway_$job.log" -- \
        python -u -m lens.node_drain --root "$root" --job-id "$job" --nodes "$nodes" --endpoint "$endpoint"
fi
python -m lens.bounded_log --resume --path "$root/results/gateway_$job.log" -- \
    python -u "$root/scripts/run_demo_gateway.py" --root "$root" --job-id "$job" --run-id "gpu-job-$job" \
    --endpoint "$endpoint" --nodes "$nodes" --max-seconds 0 --allocation-lifetime \
    --state-dir "/tmp/lens-job-$(id -u)-$job" --rolling-spool --with-training-progress --schema-version telemetry-v2
