!/bin/bash
YAML_FILE="data/filtered_datasets.yaml"

while IFS= read -r dataset; do
    [[ -z "$dataset" ]] && continue
    dataset="${dataset#- }"

    echo "Running ae_opt.py for dataset: $dataset"
    python scripts/opt/ae_opt.py -d "$dataset"
done < "$YAML_FILE"

# Ordem dos scripts
# python scripts/00_define_datasets.py
# python scripts/01_preprocess_data.py
# python scripts/opt/ae_opt.py
python scripts/02_create_datasets.py
# otimizações (restantes)
# python scripts/opt/baseline_opt.py
python scripts/opt/decode_opt.py
# python scripts/03_test_framework.py
python scripts/multiple_surrogates/unified_tests.py

python scripts/multiple_surrogates/prelim_variations.py
python scripts/multiple_surrogates/pruning_decode_tests.py

# Scripts de teste