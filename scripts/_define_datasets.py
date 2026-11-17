from pmlb import fetch_data
import pandas as pd
import os
from decode_comparison.utils import load_configs
import tqdm
import yaml

if __name__ == '__main__':

    configs = load_configs()

    df = pd.read_csv(os.path.join(configs.folders.data, 'all_summary_stats.tsv'), sep = '\t')

    # defining a series of filters to apply to the dataframe
    filters = (
        (df['task'] == 'classification') &                              # only clf datasets
        (df['n_classes'] <= 5) &                                        # only datasets with less than 10 classes
        # (df['n_features'] <= 100) &                                     # less than 100 features (reducible to a latent space)
        (df['n_continuous_features'] > 0) &                             # we have some continuous features
        (~df['dataset'].str.contains('deprecated')) &                   # deprecated datasets are not used
        (~df['dataset'].str.contains('GAMETES'))                       # GAMETES datasets are not used
        # (df['n_categorical_features'] + df['n_binary_features'] <= 10)  # we have few categorical features, so that we can use the one-hot encoding without exploding the feature space
    )
    filtered_df = df[filters]

    # Assessing if it is possible, through the API, to download all the datasets that passed the filters
    ds_names = filtered_df['dataset'].to_list()
    failed_datasets = []
    for ds in tqdm.tqdm(ds_names):
        try:
            _, _ = fetch_data(ds, return_X_y = True)
        except Exception as e:
            failed_datasets.append(ds)

    # removing the datasets that failed to be downloaded from the filtered dataframe
    ds_names = [ds for ds in ds_names if ds not in failed_datasets] + ['real_use_case']

    # Additional step defining datasets that require encoding
    require_encoding = []
    for ds in ds_names:
        if ds != 'real_use_case':
            if filtered_df.loc[filtered_df['dataset'] == ds, 'n_features'].values[0] > 5:
                require_encoding.append(ds)
        else:   # NOTE: the real use case does have more than 5 features, so it requires encoding
            require_encoding.append(ds)
        
    # storing the final list of datasets that passed the filters and were successfully downloaded
    with open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'w') as file:
        yaml.dump(ds_names, file)
    with open(os.path.join(configs.folders.data, 'failed_datasets.yaml'), 'w') as file:
        yaml.dump(failed_datasets, file)
    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'w') as file:
        yaml.dump(require_encoding, file)