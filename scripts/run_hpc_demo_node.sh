#!/usr/bin/env bash
# Bounded telemetry/training experiment without IB stress.
set -euo pipefail

root="${1:?Supply the uploaded demo root}"
out="${2:?Supply the shared output directory}"
master="${3:?Supply the DDP master hostname}"
port="${4:?Supply the DDP master port}"
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
seconds="${LENS_DEMO_SECONDS:-140}"
[[ "$seconds" =~ ^[0-9]+$ ]] && (( seconds >= 60 && seconds <= 86400 )) || exit 2
mkdir -p "$out"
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
    /usr/bin/time -v python -u "$root/src/telemetry_poller.py" --output-dir "$out" --interval 0.5 --duration "$seconds" &
poller_pid=$!
sleep 10
python -m lens.bounded_log --path "$out/training_${node}.log" -- \
    timeout --signal=TERM --kill-after=10s "$((seconds - 50))s" \
    python -u "$root/src/ddp_workload.py" --batch-size 16 --epochs 100000 \
    --master-addr "$master" --master-port "$port" \
    --progress-dir "$out" --training-session-id "$LENS_TRAINING_SESSION_ID" \
    &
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
# Timeout is the planned end of this bounded synthetic training phase.
if [[ "$workload_result" != 0 && "$workload_result" != 124 ]]; then
    echo "Training workload failed with exit code $workload_result" >&2
    exit "$workload_result"
fi
wait "$poller_pid"
poller_pid=""
