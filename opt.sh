#!/bin/bash
set -euo pipefail

YAML_FILE="data/filtered_datasets.yaml"

while IFS= read -r dataset; do
    [[ -z "$dataset" ]] && continue
    dataset="${dataset#- }"

    echo "Running ae_opt.py for dataset: $dataset"
    python scripts/opt/ae_opt.py -d "$dataset"
done < "$YAML_FILE"