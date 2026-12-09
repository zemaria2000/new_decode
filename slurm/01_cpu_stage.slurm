#!/bin/bash
#SBATCH --job-name=decode_cpu
#SBATCH --partition=cpuPartition
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00

set -euo pipefail

source venv/bin/activate

seeds=(5 29 47 71 97)
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
yaml_file="data/final_datasets.yaml"

echo "=========================================="
echo "Stage 1 (CPU) | Job: ${SLURM_JOB_ID:-local} | Task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname) | Seed: ${seed}"
echo "Start time: $(date)"
echo "=========================================="

run_pipeline=(
    "scripts/run_framework/01_pre_process.py"
    "scripts/run_framework/02_baseline_opt.py"
    "scripts/run_framework/03_ae_opt.py"
    "scripts/run_framework/04_expanded_set_gen.py"
    "scripts/run_framework/05_decode_opt.py"
)

evaluate_pipeline=(
    "scripts/evaluate_framework/01_ae_reconstruction.py"
    "scripts/evaluate_framework/02_overall_testing.py"
)

mapfile -t datasets < <(
    python -c "import yaml; print('\n'.join(yaml.safe_load(open('$yaml_file'))))"
)

for dataset in "${datasets[@]}"; do
    for script in "${cpu_scripts[@]}"; do
        echo "[$(date +%T)] Running $script with seed $seed and dataset $dataset"
        python "$script" -s "$seed" -d "$dataset"
        echo "[$(date +%T)] Finished $script with seed $seed and dataset $dataset"
    done
done
