#!/usr/bin/env bash
set -euo pipefail

ACTIVATE="${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
source "$ACTIVATE"
POC_DIR="${LENS_POC_DIR:-$HOME/lens_poc}"
OUTPUT_DIR="${1:?Supply the shared output directory}"
MASTER_ADDR="${2:?Supply the DDP master address}"
MASTER_PORT="${3:?Supply the DDP master port}"
POLLER_PID=""
WORKLOAD_PID=""

cleanup() {
    result=$?
    trap - EXIT
    for process in "$POLLER_PID" "$WORKLOAD_PID"; do
        if [[ -n "$process" ]]; then
            kill -TERM "$process" 2>/dev/null || true
            wait "$process" 2>/dev/null || true
        fi
    done
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

poller=(python3 "$POC_DIR/telemetry_poller.py" \
    --output-dir "$OUTPUT_DIR" --interval 0.5 --duration 0 \
    --ib-device "${IB_DEVICE:-mlx4_0}" --ib-port "${IB_PORT:-1}")
workload=(python3 "$POC_DIR/ddp_workload.py" \
    --epochs 99999 --batch-size 16 \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT")
if [[ "${LENS_ROLLING_RECORDINGS:-0}" == 1 ]]; then
    export PYTHONPATH="$(dirname "$POC_DIR")${PYTHONPATH:+:$PYTHONPATH}"
    log_id="${SLURM_JOB_ID:-local}_$(hostname)"
    poller=(python3 -m lens.bounded_log --path "$OUTPUT_DIR/poller_${log_id}.log" -- "${poller[@]}")
    workload=(python3 -m lens.bounded_log --path "$OUTPUT_DIR/training_${log_id}.log" -- "${workload[@]}")
fi
"${poller[@]}" &
POLLER_PID=$!

"${workload[@]}" &
WORKLOAD_PID=$!
while kill -0 "$WORKLOAD_PID" 2>/dev/null; do
    if ! kill -0 "$POLLER_PID" 2>/dev/null; then
        wait "$POLLER_PID" || exit "$?"
        echo "Collector stopped before the workload" >&2
        exit 1
    fi
    sleep 0.1
done
wait "$WORKLOAD_PID"
