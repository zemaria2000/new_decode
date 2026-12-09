#!/bin/bash
# Submit the 2-stage (CPU -> GPU) Slurm pipeline with per-seed dependency chaining.
#
# Usage:
#   ./submit_slurm.sh           # Submit all 5 seeds (array 0-4)
#   ./submit_slurm.sh 0         # Test run with a single seed (index 0 -> seed 5)
#   ./submit_slurm.sh 0,1       # Run specific seed indices

set -euo pipefail

mkdir -p logs/slurm

ARRAY_ARG=()
if [[ $# -ge 1 ]]; then
    ARRAY_ARG=(--array="$1")
fi

CPU_JOB_ID=$(sbatch --parsable "${ARRAY_ARG[@]}" slurm/01_cpu_stage.slurm)
echo "Submitted Stage 1 (CPU) job array: ${CPU_JOB_ID}"

# aftercorr: each GPU array task starts as soon as its matching CPU seed task succeeds
GPU_JOB_ID=$(sbatch --parsable "${ARRAY_ARG[@]}" --dependency="aftercorr:${CPU_JOB_ID}" slurm/02_gpu_stage.slurm)
echo "Submitted Stage 2 (GPU) job array: ${GPU_JOB_ID} (depends on aftercorr:${CPU_JOB_ID})"

echo ""
echo "Monitor with: squeue -u \$USER"
echo "Cancel both:  scancel ${CPU_JOB_ID} ${GPU_JOB_ID}"
