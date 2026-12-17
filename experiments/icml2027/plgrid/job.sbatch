#!/bin/bash
# Generic single-GPU job: sbatch [-A grant -p partition --time ...] job.sbatch <command ...>
# Use submit.sh, which fills account/partition from PLG_ACCOUNT / PLG_PARTITION.
#SBATCH --job-name=llmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
cd "${LLMP_REPO:?set LLMP_REPO to the repo path}" || exit 1
. experiments/icml2027/plgrid/env.sh
echo "$(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) cmd=$*"
"$@"
rc=$?
echo "$(date '+%F %T') EXIT=$rc"
exit $rc
