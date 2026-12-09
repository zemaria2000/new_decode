#!/bin/bash
#SBATCH --job-name=decode_gpu
#SBATCH --partition=gpuPartition
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
# Run 5 seeds, capped at 2 concurrent GPUs (out of 5 total) to share cluster fairly
#SBATCH --array=0-4%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Matches either RTXa4000 (atari, xbox) or RTX2080 (sega-hpc).
# To use only RTX A4000 nodes, change to: --gres=gpu:RTXa4000:1
#SBATCH --gres=gpu:1
# gpuPartition has timelimit=infinite; 7 days is a generous safety cap
#SBATCH --time=7-00:00:00

# set -euo pipefail

source slurm/env.sh

seeds=(5 29 47 71 97)
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
yaml_file="data/final_datasets.yaml"

echo "=========================================="
echo "Stage 2 (GPU) | Job: ${SLURM_JOB_ID:-local} | Task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname) | Seed: ${seed}"
echo "GPU(s): ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Start time: $(date)"
echo "=========================================="

gpu_pipeline_1=(
    "scripts/run_framework/03_ae_opt.py"
    "scripts/run_framework/04_expanded_set_gen.py"
    "scripts/run_framework/05_decode_opt.py"
)

gpu_pipeline_2=(
    "scripts/evaluate_framework/01_ae_reconstruction.py"
    "scripts/evaluate_framework/02_overall_testing.py"
)

mapfile -t datasets < <(
    python -c "import yaml; print('\n'.join(yaml.safe_load(open('$yaml_file'))))"
)

for dataset in "${datasets[@]}"; do
    for script in "${gpu_pipeline_1[@]}"; do
        echo "[$(date +%T)] Running $script with seed $seed and dataset $dataset"
        python "$script" -s "$seed" -d "$dataset"
    done
done

for dataset in "${datasets[@]}"; do
    for script in "${gpu_pipeline_2[@]}"; do
        echo "[$(date +%T)] Running $script with seed $seed and dataset $dataset"
        python "$script" -s "$seed" -d "$dataset"
    done
done

echo "Finished Stage 2 (GPU) for seed ${seed} at $(date)"
