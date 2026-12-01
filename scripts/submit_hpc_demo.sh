#!/usr/bin/env bash
# Submit a bounded, allocation-scoped training/collection experiment.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
seconds="${LENS_DEMO_SECONDS:-140}"
[[ "$seconds" =~ ^[0-9]+$ ]] && (( seconds >= 60 && seconds <= 86400 )) || {
    echo "LENS_DEMO_SECONDS must be 60–86400" >&2; exit 2;
}
export LENS_DEMO_SECONDS="$seconds"
export LENS_ROLLING_RECORDINGS="${LENS_ROLLING_RECORDINGS:-1}"
mkdir -p "$root/results"
sbatch --parsable --job-name=lens-http-demo --partition=gpuqs \
    --nodes="${LENS_DEMO_NODES:-2}" --ntasks-per-node=1 --gres="${LENS_DEMO_GRES:-gpu:p100:1}" \
    --cpus-per-task=2 --mem=8G --time="$(( (seconds + 40 + 59) / 60 ))" \
    --output="$root/results/slurm_%j.log" \
    --export="ALL,LENS_DEMO_ROOT=$root" <<'SLURM'
#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$LENS_DEMO_ROOT"
out="$root/results/$SLURM_JOB_ID"
mkdir -p "$out"
export LENS_TRAINING_SESSION_ID="demo-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
printf '%s\n' "$LENS_TRAINING_SESSION_ID" > "$out/training_session_id"
master="$(scontrol show hostnames "$SLURM_NODELIST" | head -1)"
port="$((20000 + SLURM_JOB_ID % 20000))"
srun bash "$root/scripts/run_hpc_demo_node.sh" "$root" "$out" "$master" "$port"
SLURM
