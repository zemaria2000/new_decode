"""
    Script for conducting the optimisation for the DECODE model
"""

import numpy as np
import os
from sklearn.model_selection import train_test_split
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_baseline_hyperparams, load_bb_model, load_ae_model, fit_bb_model
from decode_comparison.opt.decode_opt import OptDECODE
import tqdm
import argparse
import warnings
from keras import callbacks
import joblib
from copy import deepcopy
from sklearn.metrics import matthews_corrcoef
warnings.filterwarnings("ignore", module="sklearn")
# optuna.logging.set_verbosity(optuna.logging.ERROR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", '--model', help = "Model to test", default = 'all')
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

    # for ds_name in tqdm.tqdm(ds_list, desc = 'Optimising models for datasets'):
    for ds_name in ['Hill_Valley_with_noise']:

        # load dataset info --- to see if we actually need to train an model for this dataset
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)

        # for model_name in base_models.keys(): 
        for model_name in ['gaussian']:

            if model_name.lower() == 'dummy':
                logger.info(f"Skipping optimisation for Dummy model for dataset {ds_name}.")
                continue
            # if os.path.isdir(os.path.join(configs.folders.optimisations, ds_name, model_name)):
            #     logger.info(f"Skipping optimisation for dataset: {ds_name}, and model: {model_name}. Optimisation already exists.")
            #     continue

            # 0. Loading the black-box model, and assessing its performance on the real dataset. If the performance is too low, we will skip the optimisation for this dataset and model (and use the DECODE default parameters...)

            # load all relevant info - data, scaler, black-box model 
            _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
            scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)
            trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)
            testX_scaled = scale_data(testX, scaler = scaler, ds_info = ds_info)
            # try to load the bb model - if it does not exist, we will fit the model
            try:
                bb_model = load_bb_model(ds_name = ds_name, model_name = model_name,model_path = configs.folders.models)
            except:
                logger.info(f"Could not load the black-box model for dataset {ds_name} and model {model_name}. Fitting a new model.")
                bb_model = fit_bb_model(ds_name = ds_name, model_name = model_name, X = trainX_scaled, y = trainY, configs = configs, return_model = True)
            # assessing the black-box model performance
            bb_preds = bb_model.predict(testX_scaled)
            mcc = matthews_corrcoef(testY, bb_preds)
            # if mcc < 0.70:
            #     logger.info(f"Skipping optimisation for dataset: {ds_name}, and model: {model_name}. The black-box model performance is too low (MCC = {mcc:.4f}).")
            #     continue

            logger.info(f"Started optimisation for dataset: {ds_name}, and model: {model_name}.")

            # 1. Load our target optimisation dataset - for now I will use the sobol train dataset - and all relevant dataset information
            opt_train_set = np.load(os.path.join(configs.folders.data, ds_name, 'sobol_opt_dataset.npy'), allow_pickle = True)

            # 2. Create the labels with the black-box model 
            opt_train_set_scaled = scale_data(opt_train_set, scaler = scaler, ds_info = ds_info)
            y_pred = bb_model.predict(opt_train_set_scaled)

            # if we only have 1 predicted class...
            if len(np.unique(y_pred)) == 1:
                logger.info(f"Dataset {ds_name} has only one predicted class for model {model_name}. Skipping optimisation.")
                continue

            # 4. Conducting the optimisation process
            opt = OptDECODE(ds_name = ds_name,
                            model_name = model_name,
                            X = opt_train_set,
                            y = y_pred,
                            scaler = scaler,
                            bb_model = bb_model,
                            feature_types = list(ds_info.feature_types))
            opt.run_optimisation(n_trials = args.n_trials if args.n_trials is not None else int(configs.decode.opt.n_trials))
            opt.store_opt_results()

            logger.info(f"Finished optimisation for dataset: {ds_name}, model: {model_name}. Best score: {opt.study.best_value} with hyperparams: {opt.study.best_trial.params}")
            


