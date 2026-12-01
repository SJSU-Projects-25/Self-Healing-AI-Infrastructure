#!/usr/bin/env bash
# Short telemetry demo using the existing synthetic DDP workload, without IB stress.
set -euo pipefail

root="${1:?Supply the uploaded demo root}"
out="${2:?Supply the shared output directory}"
master="${3:?Supply the DDP master hostname}"
port="${4:?Supply the DDP master port}"
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
mkdir -p "$out"
node="$(hostname)"
printf '%s\n' "$node" > "$out/source_${SLURM_PROCID:-0}"
poller_pid=""
cleanup() {
    result=$?
    trap - EXIT
    if [[ -n "$poller_pid" ]]; then
        kill -TERM "$poller_pid" 2>/dev/null || true
        wait "$poller_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$out/exit_code_${node}"
    touch "$out/COMPLETE_${node}"
    exit "$result"
}
trap cleanup EXIT
python "$root/src/telemetry_poller.py" --output-dir "$out" --interval 0.5 --duration 140 \
    > "$out/poller_${node}.log" 2>&1 &
poller_pid=$!
sleep 10
set +e
timeout --signal=TERM --kill-after=10s 90s \
    python -u "$root/src/ddp_workload.py" --batch-size 16 --epochs 100000 \
    --master-addr "$master" --master-port "$port" \
    --progress-dir "$out" --training-session-id "$LENS_TRAINING_SESSION_ID" \
    > "$out/training_${node}.log" 2>&1
workload_result=$?
set -e
# Timeout is the planned end of this bounded synthetic training phase.
if [[ "$workload_result" != 0 && "$workload_result" != 124 ]]; then
    echo "Training workload failed with exit code $workload_result" >&2
    exit "$workload_result"
fi
wait "$poller_pid"
poller_pid=""
