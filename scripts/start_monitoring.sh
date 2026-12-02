#!/usr/bin/env bash
# Submit the supplied workload and retain collection for its allocation lifetime.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd)"
[[ "${1:-}" == -- ]] && shift
(( $# )) || { echo 'Usage: scripts/start_monitoring.sh -- command [arguments...]' >&2; exit 2; }
minutes="${LENS_JOB_MINUTES:-60}"
nodes="${LENS_JOB_NODES:-2}"
[[ "$minutes" =~ ^[0-9]+$ ]] && (( minutes >= 1 && minutes <= 1440 )) || exit 2
[[ "$nodes" =~ ^[1-2]$ ]] || exit 2
command -v tmux >/dev/null
source "${LENS_ACTIVATE:-/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
endpoint="${LENS_ENDPOINT:-$(cat "$root/demo_endpoint")}"
python -c 'import sys; from lens.publisher import validate_endpoint; validate_endpoint(sys.argv[1])' "$endpoint"
test -s "$root/publisher_token"
export LENS_ROLLING_RECORDINGS=1
export LENS_NODE_STREAM=1
export LENS_ENDPOINT="$endpoint"
export LENS_RELAY_HOST="${LENS_RELAY_HOST:-coe-hpc2}"
mkdir -p "$root/results"
job="$(sbatch --parsable --job-name=lens-monitored-job --partition=gpuqs \
    --no-requeue --nodes="$nodes" --ntasks-per-node=1 --gres=gpu:p100:1 --cpus-per-task=2 --mem=8G \
    --time="$minutes" --output="$root/results/slurm_%j.log" \
    "$root/scripts/submit_monitored_job.sh" "$root" "$@")"
job="${job%%;*}"
[[ "$job" =~ ^[0-9]+$ ]] || exit 1
if ! tmux new-session -d -s "lens-job-$job" bash "$root/scripts/run_monitoring_gateway.sh" "$root" "$job" "$endpoint" "$nodes" "$LENS_NODE_STREAM"; then
    scancel "$job"
    exit 1
fi
printf 'Slurm job: %s; live run: gpu-job-%s\nGateway: tmux attach -t lens-job-%s\n' "$job" "$job" "$job"

printf "Dashboard: http://127.0.0.1:3000/ (Live GPU & ML; job %s)\n" "$job"
