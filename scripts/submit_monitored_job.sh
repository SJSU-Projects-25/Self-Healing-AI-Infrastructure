#!/usr/bin/env bash
set -euo pipefail
umask 077
root="${1:?Supply project root}"; shift
out="$root/results/$SLURM_JOB_ID"
mkdir -p "$out"
export LENS_TRAINING_SESSION_ID="job-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
export LENS_PROGRESS_DIR="$out"
printf '%s\n' "$LENS_TRAINING_SESSION_ID" > "$out/training_session_id"
master="$(scontrol show hostnames "$SLURM_NODELIST" | head -1)"
export MASTER_ADDR="$master"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
srun --kill-on-bad-exit=1 bash "$root/scripts/run_monitored_node.sh" "$root" "$out" "$@"
