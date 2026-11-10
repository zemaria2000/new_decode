"""
    Script focused on optimising the baseline models for the datasets. It is to be assumed that datasets have already been pre-processed and stored in the corresponding folders.
"""

import numpy as np
from decode_comparison.utils import load_configs, load_processed_data, set_global_seed, get_logger, handle_args, load_baseline_hyperparams, base_bb_models, load_scaler, scale_data, load_ds_info
from decode_comparison.opt.baseline_opt import OptBaseline
import tqdm
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")
import os
import joblib

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, "run_framework")
    os.makedirs(log_dir, exist_ok = True)
    logger = get_logger(__file__, logs_dir = log_dir)

    # handle the arguments
    args = handle_args(args = args, configs = configs)

    logger.info(f"Starting the optimisation of baseline models for datasets: {args.dataset} and models: {args.model} with seed: {args.seed}")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):

            model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')
            os.makedirs(model_path, exist_ok = True)

            logger.info(f"Optimising model: {model_name} for dataset: {ds_name}")

            # Run the optimisation for the baseline model
            opt_baseline = OptBaseline(ds_name, model_name,
                                       seed = args.seed,
                                       logger = logger)
            opt_baseline.run_optimisation(n_trials = configs.baseline_models.opt.n_trials)
            opt_baseline.store_opt_results()
            logger.info(f"Finished optimisation of model: {model_name} for dataset: {ds_name}")

            # FIT THE BASELINE MODEL AND IMMEDIATELY STORE IT 
            # load hyperparams + data + scaler
            best_hyperparams = load_baseline_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed, model_name = model_name)
            _, _, trainX, trainY, _, _ = load_processed_data(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)
            # fit the model and store it
            base_model = base_bb_models(seed = args.seed)[model_name]
            base_model.set_params(**best_hyperparams)
            base_model.fit(trainX_scaled, trainY)
            joblib.dump(base_model, os.path.join(model_path, f"{model_name}.joblib"))

            logger.info(f"Finished fitting and storing the baseline model: {model_name} for dataset: {ds_name} in path: {model_path}")

        logger.info(f"Finished processing all models for dataset: {ds_name}")

    logger.info(f"Finished optimisation of baseline models for all datasets and models with seed: {args.seed}\n\n\n")


