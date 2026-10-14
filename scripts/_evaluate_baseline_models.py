"""
    Very simple script to evaluate the baseline models on the datasets
"""

import os
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_baseline_hyperparams, calculate_performance_metrics
from decode_comparison.opt.baseline_opt import OptBaseline
from decode_comparison.ae import build_sparse_ae
from decode_comparison.mixed_ae import *
import tqdm
import argparse
import warnings
from keras import callbacks
import joblib
from copy import deepcopy
warnings.filterwarnings("ignore", module="sklearn")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", "--model", help = "Model to test", default = 'all')
    parser.add_argument("-n", '--n_trials', help = "Number of trials for the optimisation", type = int, default = None)
    return parser.parse_args()


if __name__ == '__main__':

    # load configs
    configs = load_configs()
    # set up logger
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info("Script started")
    args = parse_args()

    # Loading the baseline models
    base_models = base_bb_models(seed = configs.general.seed)
    # load the dataset list
    with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as file:
        ds_list = Munch.fromDict(yaml.safe_load(file))

    # If we just want to run the optimisation for a specific dataset, we can filter the list accordingly
    if args.dataset != 'all':
        if args.dataset in ds_list:
            ds_list = [args.dataset]
        else:
            raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")
    if args.model != 'all':
        if args.model in base_models.keys():
            base_models = {args.model: base_models[args.model]}
        else:
            raise ValueError(f"Model {args.model} not found in the list of models to use. Please check the name and try again.")

    metrics_df = pd.DataFrame()

    for ds_name in tqdm.tqdm(ds_list, desc = 'Optimising models for datasets'):

        # load dataset info --- to see if we actually need to train an model for this dataset
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
        _, _, _, _, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)
        testX_scaled = scale_data(testX, scaler, ds_info)

        # Iterating over the baseline models
        for model_name in base_models.keys():

            logger.info(f"Started evaluation for dataset: {ds_name}, and model: {model_name}.")

            # Loading the trained model
            model_path = os.path.join(configs.folders.models, 'baseline', ds_name, f'{model_name}.joblib')
            model = joblib.load(model_path)

            preds = model.predict(testX_scaled)

            # metrics
            metrics = calculate_performance_metrics(testY, preds)
            aux_metrics_df = pd.DataFrame(metrics, index = [0])
            aux_metrics_df.insert(0, 'dataset', ds_name)
            aux_metrics_df.insert(0, 'model', model_name)
            metrics_df = pd.concat([metrics_df, aux_metrics_df], ignore_index=True)

            metrics_df.to_csv(os.path.join(configs.folders.results, 'baseline_metrics.csv'), index = False)

