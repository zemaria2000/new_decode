"""
    Optimising now the DECODE method with the DECODE opt ESS dataset
"""


import numpy as np
import os
from sklearn.model_selection import train_test_split
import yaml
from munch import Munch
import optuna
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_baseline_hyperparams, load_bb_model, load_ae_model, fit_bb_model, set_global_seed, handle_args, inverse_scale_data, transform_synth_datasets, get_or_predict
from decode_comparison.opt.decode_opt import OptDECODE
from decode_comparison.mixed_ae import transform_preds
import tqdm
import argparse
import warnings
from keras import callbacks
from keras.models import load_model
import joblib
from copy import deepcopy
from sklearn.metrics import matthews_corrcoef
warnings.filterwarnings("ignore", module="sklearn")
# optuna.logging.set_verbosity(optuna.logging.ERROR)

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

    # Load additional info
    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = Munch.fromDict(yaml.safe_load(file))

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Optimising models for datasets'):
    
        # load necessary information - dataset info, scaler, ae, bb_model, etc
        # dataset + info
        ess_opt_set_aux = np.load(os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", 'ess_opt_dataset.npy'), allow_pickle = True)
        ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
        require_encoding = ds_name in require_encoding_ds_list
        if require_encoding:
            ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
            decoder = ae.get_layer('decoder')
        else:
            decoder = None
        scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
        # important transformation - we need to further process the dataset if the dataset requires encoding
        
        ess_opt_set = transform_synth_datasets(synth_set = ess_opt_set_aux, 
                                               ds_info = ds_info, 
                                               scaler = scaler, 
                                               decoder = decoder, 
                                               require_encoding = require_encoding)

        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):
            
            # load the trained bb model
            bb_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", f"{model_name.lower()}.joblib"))
            
            # label the dataset according to the bb model knowledge
            ess_opt_set_scaled = scale_data(ess_opt_set, scaler = scaler, ds_info = ds_info)
            y_prob = get_or_predict(model = bb_model,
                                    model_name = model_name,
                                    X = ess_opt_set_scaled,
                                    npz_path = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", f"ess_opt_probs.npz"),
                                    proba = True,
                                    dtype = np.float32)
            y_pred = np.argmax(y_prob, axis = 1)

            # if we only have 1 predicted class...
            if len(np.unique(y_pred)) == 1:
                logger.info(f"Dataset {ds_name} has only one predicted class for model {model_name}. Skipping optimisation.")
                continue

            # 4. Conducting the optimisation process
            opt = OptDECODE(ds_name = ds_name,
                            model_name = model_name,
                            X = ess_opt_set,
                            y = y_pred,
                            y_prob = y_prob,
                            scaler = scaler,
                            bb_model = bb_model,
                            seed = args.seed,
                            feature_types = list(ds_info.feature_types))
            opt.run_optimisation(n_trials = int(configs.decode.opt.n_trials))
            opt.store_opt_results()

            logger.info(f"Finished optimisation for dataset: {ds_name}, model: {model_name}. Best score: {opt.study.best_value} with hyperparams: {opt.study.best_trial.params}")

        logger.info(f"Finished optimisation for dataset: {ds_name}.")

    logger.info(f"Finished optimisation for all datasets and models. Seed: {args.seed}.")


