"""
    Running an autoencoder optimisation with the given hyperparameters.
"""

import os
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data
from decode_comparison.opt.ae_opt_mixed import OptAEMixed
from decode_comparison.mixed_ae import *
import tqdm
import argparse
import warnings
from keras import callbacks
warnings.filterwarnings("ignore", module="sklearn")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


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


    for ds_name in tqdm.tqdm(ds_list, desc = 'Optimising autoencoders for datasets'):
        # if os.path.isdir(os.path.join(configs.folders.models, 'autoencoders', ds_name)):
        #     logger.info(f"Autoencoder for dataset {ds_name} already exists. Skipping optimisation.")
        #     continue

        #######################################################################
        ##################### AUTOENCODER OPTIMISATION ########################
        #######################################################################

        # load dataset info --- to see if we actually need to train an autoencoder for this dataset
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
        n_features = len(ds_info.feature_names)
        if n_features <= int(configs.general.feature_threshold):
            logger.info(f"Dataset {ds_name} has {n_features} features, which is less than or equal to the threshold of {configs.general.feature_threshold}. Skipping autoencoder optimisation.")
            continue

        logger.info(f"Started optimisation for dataset: {ds_name}")
            
        # run the optimisation
        opt_ae = OptAEMixed(ds_name = ds_name)
        opt_ae.run_optimisation(
            n_trials = args.n_trials if args.n_trials is not None else int(configs.ae.opt.n_trials))
        opt_ae.store_opt_results(
            opt_name = ds_name,
        )

        logger.info(f"Finished optimisation for dataset: {ds_name}. Best score: {opt_ae.study.best_value} with hyperparams: {opt_ae.study.best_trial.params}")

        ########################################################################
        ######################## AUTOENCODER FITTING ###########################
        ########################################################################

        # loading ae hyperparams        
        hyperparams, batch_size = load_ae_hyperparams(configs, ds_name)
        # loading the necessary data + info
        _, _, trainX, _, _, _ = load_processed_data(ds_name, configs.folders.data)
        scaler = load_scaler(ds_name, configs.folders.data)
        ds_info = load_ds_info(ds_name, configs.folders.data)
        # scaling the data
        trainX_scaled = scale_data(trainX, scaler, ds_info)
        # preparing the data for the autoencoder
        ae_trainX, ae_trainY, category_values, category_sizes, n_numerical_features = prepare_data(trainX_scaled, ds_info, return_info = True)
        # building and fitting the autoencoder with the best hyperparameters
        ae, _, _ = build_model(
            input_shape = (ae_trainX.shape[1], ),
            n_numerical_features = n_numerical_features,
            category_sizes = category_sizes,
            **hyperparams
        )
        ae.fit(ae_trainX, ae_trainY,
               batch_size = batch_size,
               epochs = int(configs.ae.fitting.epochs),
               shuffle = configs.ae.fitting.shuffle,
               verbose = 1,
               validation_split = configs.ae.fitting.validation_split,
               callbacks = [callbacks.EarlyStopping(monitor = 'val_loss', 
                                                   patience = int(configs.ae.fitting.patience), 
                                                   restore_best_weights = True)]
                )
        # store the autoencoder
        target_folder = os.path.join(configs.folders.models, 'autoencoders', ds_name)
        os.makedirs(target_folder, exist_ok = True)
        ae.save(os.path.join(target_folder, 'ae_model.keras'))

        del ae

        logger.info(f"Autoencoder for dataset {ds_name} saved.")
        logger.info('------------------------------------------------------------------------')

    logger.info("Script finished")