#!/usr/bin/env bash
# Collect only inside the supplied workload allocation.
set -euo pipefail

root="${1:?Supply the uploaded demo root}"
out="${2:?Supply the shared output directory}"
shift 2
(( $# )) || exit 2
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
if [[ "${LENS_NODE_STREAM:-0}" == 1 ]]; then
    exec python -u -m lens.node_monitor --root "$root" --shared-output "$out" \
        --endpoint "${LENS_ENDPOINT:?Supply the private API endpoint}" \
        --relay "${LENS_RELAY_HOST:-coe-hpc2}" -- "$@"
fi
node="$(hostname)"
printf '%s\n' "$node" > "$out/source_${SLURM_PROCID:-0}"
poller_pid=""
workload_pid=""
cleanup() {
    result=$?
    trap - EXIT
    for process in "$poller_pid" "$workload_pid"; do
        if [[ -n "$process" ]]; then
            kill -TERM "$process" 2>/dev/null || true
            wait "$process" 2>/dev/null || true
        fi
    done
    printf '%s\n' "$result" > "$out/exit_code_${node}"
    touch "$out/COMPLETE_${node}"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
python -m lens.bounded_log --path "$out/poller_${node}.log" -- \
    python -u "$root/src/telemetry_poller.py" --output-dir "$out" --interval 0.5 --duration 0 &
poller_pid=$!
python -m lens.bounded_log --path "$out/training_${node}.log" -- "$@" &
workload_pid=$!
while kill -0 "$workload_pid" 2>/dev/null; do
    if ! kill -0 "$poller_pid" 2>/dev/null; then
        wait "$poller_pid" || exit "$?"
        echo "Collector stopped before training finished" >&2
        exit 1
    fi
    sleep 1
done
workload_result=0
wait "$workload_pid" || workload_result=$?
workload_pid=""
exit "$workload_result"
