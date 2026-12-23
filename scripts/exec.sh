#!/bin/bash
# Run one command where the GPU is: here (HSI_EXEC_MODE=local) or inside a Slurm job you hold (HSI_EXEC_MODE=slurm).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$HSI_ROOT"
[ "$HSI_EXEC_MODE" = slurm ] || exec "$@"
JOB=${HSI_SLURM_JOBID:-}
if [ -z "$JOB" ] || ! squeue -h -j "$JOB" -o %T 2>/dev/null | grep -q RUNNING; then
  echo "HSI_EXEC_MODE=slurm needs HSI_SLURM_JOBID = a running GPU job of yours (got '${JOB:-none}')" >&2; exit 1
fi
exec srun --jobid="$JOB" --ntasks=1 --overlap --export=ALL "$@"
