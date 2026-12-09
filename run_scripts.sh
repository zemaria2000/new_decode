#!/bin/bash

set -euo pipefail

seeds=(5 29 47 71 97)   # seeds=(42 123 etc)
yaml_file="data/final_datasets.yaml"

script_pipeline_1=(
    "scripts/run_framework/01_pre_process.py"
    "scripts/run_framework/02_baseline_opt.py"
    "scripts/run_framework/03_ae_opt.py"
    "scripts/run_framework/04_expanded_set_gen.py"
    "scripts/run_framework/05_decode_opt.py"
)
script_pipeline_2=(
    "scripts/evaluate_framework/01_ae_reconstruction.py"
    "scripts/evaluate_framework/02_overall_testing.py"
)

for seed in "${seeds[@]}"; do
    mapfile -t datasets < <(
        python -c "import yaml; print('\n'.join(yaml.safe_load(open('$yaml_file'))))"
    )
    for dataset in "${datasets[@]}"; do
        for script in "${script_pipeline_1[@]}"; do
            echo "Running $script with seed $seed and dataset $dataset"
            python "$script" -s "$seed" -d "$dataset"
        done
    done

    for dataset in "${datasets[@]}"; do
        for script in "${script_pipeline_2[@]}"; do
            echo "Running $script with seed $seed and dataset $dataset"
            python "$script" -s "$seed" -d "$dataset"
        done

    done
done