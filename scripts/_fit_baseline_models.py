"""
    Small script just to fit the baseline models with the optimised hyperparameters
"""


import os
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_baseline_hyperparams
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
    parser.add_argument("-n", '--n_trials', help = "Number of trials for the optimisation", type = int, default = None)
    return parser.parse_args()


if __name__ == '__main__':

    # load configs
    configs = load_configs()
    # set up logger
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info("Script started")
    args = parse_args()

    # load the dataset list
    with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as file:
        ds_list = Munch.fromDict(yaml.safe_load(file))

    # If we just want to run the optimisation for a specific dataset, we can filter the list accordingly
    if args.dataset != 'all':
        if args.dataset in ds_list:
            ds_list = [args.dataset]
        else:
            raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")

    # Loading the baseline models
    base_models = base_bb_models(seed = configs.general.seed)

    for ds_name in tqdm.tqdm(ds_list, desc = 'Fitting models for datasets'):

        # load dataset info --- to see if we actually need to train an model for this dataset
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)

        for model_name in base_models.keys():

            logger.info(f"Started fitting for dataset: {ds_name}, and model: {model_name}.")
                
            ########################################################################
            ######################## BASELINE MODEL FITTING ########################
            ########################################################################

            # loading the hyperparams        
            hyperparams = load_baseline_hyperparams(configs, ds_name, model_name)
            # loading the necessary data + info
            _, _, trainX, trainY, _, _ = load_processed_data(ds_name, configs.folders.data)
            scaler = load_scaler(ds_name, configs.folders.data)
            ds_info = load_ds_info(ds_name, configs.folders.data)
            # scaling the data
            trainX_scaled = scale_data(trainX, scaler, ds_info)
            # Fitting our baseline model
            model = deepcopy(base_models[model_name])
            model.set_params(**hyperparams)
            model.fit(trainX_scaled, trainY)
            # store the model
            target_folder = os.path.join(configs.folders.models, 'baseline', ds_name)
            os.makedirs(target_folder, exist_ok = True)
            joblib.dump(model, os.path.join(target_folder, f"{model_name}.joblib"))

            logger.info(f"Model {model_name} for dataset {ds_name} saved.")
            logger.info('------------------------------------------------------------------------')

    logger.info("Script finished")
