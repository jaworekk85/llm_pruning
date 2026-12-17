#!/bin/bash
# Usage: submit.sh <hours> <job-name> <command ...>    (extra sbatch flags via SBATCH_EXTRA, e.g. --dependency=afterok:123)
# Needs PLG_ACCOUNT (e.g. plgXXX-gpu-a100 / plgXXX-gpu-gh200) and PLG_PARTITION (e.g. plgrid-gpu-a100 / plgrid-gpu-gh200).
set -euo pipefail
hours=$1; name=$2; shift 2
export LLMP_REPO="${LLMP_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
mkdir -p "$LLMP_REPO/results/logs"
sbatch --parsable -A "${PLG_ACCOUNT:?}" -p "${PLG_PARTITION:?}" --time="$hours:00:00" -J "$name" \
    --output="$LLMP_REPO/results/logs/slurm-$name-%j.out" ${SBATCH_EXTRA:-} \
    "$LLMP_REPO/experiments/icml2027/plgrid/job.sbatch" "$@"
