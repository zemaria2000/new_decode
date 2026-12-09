"""
    Conducting autoencoder optimisation for the datasets in the test
"""

import os
import sys
import yaml
import numpy as np
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from decode_comparison.utils import (
    load_configs,
    get_logger,
    load_ds_info,
    load_ae_hyperparams,
    load_processed_data,
    load_scaler,
    scale_data,
    set_global_seed,
    handle_args,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.opt.ae_opt_mixed import OptAEMixed
from decode_comparison.mixed_ae import prepare_data, build_model
import tqdm
import argparse
import warnings
import keras
from keras import callbacks
warnings.filterwarnings("ignore", module="sklearn")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from keras.models import save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip datasets whose optimised autoencoder already exists")
    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, "run_framework")
    safe_makedirs(log_dir)
    logger = get_logger(__file__, logs_dir = log_dir)

    # handle the arguments
    args = handle_args(args = args, configs = configs)

    logger.info(f"Started optimisation for seed {args.seed}")

    opt_fit_configs = dict(
        epochs = configs.ae.opt.epochs,
        patience = configs.ae.opt.patience,
        validation_split = configs.ae.opt.validation_split,
        n_trials = configs.ae.opt.n_trials,
        opt_patience = configs.ae.opt.opt_patience            
    )

    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding = yaml.load(file, Loader = yaml.FullLoader)

    failed_datasets = []
    fit_verbose = 2 if sys.stdout.isatty() else 0

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        if ds_name not in require_encoding:
            logger.info(f"Dataset {ds_name} does not require encoding, skipping optimisation and fitting of the autoencoder.")
            continue

        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')
        ae_model_file = os.path.join(model_path, 'autoencoder.keras')
        ae_hyperparams_file = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, f'seed_{args.seed}', 'hyperparams.yaml')
        if args.skip_existing and os.path.exists(ae_model_file) and os.path.exists(ae_hyperparams_file):
            logger.info(f"Autoencoder already exists for dataset {ds_name} (seed {args.seed}); skipping.")
            continue

        logger.info(f"Started optimisation for dataset: {ds_name}")
        ae = None
        try:
            ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)

            results_path = os.path.join(configs.folders.results, 'autoencoder_history', ds_name, f'seed_{args.seed}')
            safe_makedirs(model_path)
            safe_makedirs(results_path)

            ############################################################
            #################### OPTIMISATION PHASE ####################
            ############################################################

            opt_ae = OptAEMixed(ds_name = ds_name, seed = args.seed, logger = logger, **opt_fit_configs)
            opt_ae.run_optimisation()
            opt_ae.store_opt_results()

            ############################################################
            ####################### FITTING PHASE ######################
            ############################################################

            # Load the best hyperparameters from the optimisation + data + scaler
            ae_hyperparams, batch_size = load_ae_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed)
            _, _, trainX, _, _, _ = load_processed_data(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            trainX_scaled = scale_data(trainX, scaler, ds_info)

            # prepare data for autoencoder
            ae_trainX, ae_trainY, category_values, category_sizes, n_numerical_features = prepare_data(trainX_scaled, ds_info, return_info = True)
            # building and fitting the autoencoder with the best hyperparameters
            ae, _, _ = build_model(
                input_shape = (ae_trainX.shape[1], ),
                n_numerical_features = n_numerical_features,
                category_sizes = category_sizes,
                seed = args.seed,
                show_summary = False,
                **ae_hyperparams
            )
            history = ae.fit(ae_trainX, ae_trainY,
                   batch_size = batch_size,
                   epochs = int(configs.ae.fitting.epochs),
                   shuffle = configs.ae.fitting.shuffle,
                   verbose = fit_verbose,
                   validation_split = configs.ae.fitting.validation_split,
                   callbacks = [callbacks.EarlyStopping(
                                    monitor = 'val_loss',
                                    patience = int(configs.ae.fitting.patience),
                                    restore_best_weights = True),
                                    ]
                    )
            # Save the model and history
            save_model(ae, ae_model_file)
            np.save(os.path.join(results_path, 'dr_history.npy'), np.vstack([history.history['loss'], history.history['val_loss']]))

            logger.info(f"Finished optimisation and fitting for dataset: {ds_name} with seed {args.seed}")
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error optimising/fitting autoencoder for dataset {ds_name}: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
        finally:
            if ae is not None:
                del ae
            keras.backend.clear_session()

    if failed_datasets:
        logger.warning(f"Autoencoder optimisation finished with {len(failed_datasets)}/{len(args.dataset)} failed dataset(s): {failed_datasets}")
    logger.info(f"Finished optimisation for all datasets with seed {args.seed}\n\n\n")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)
        
        
                








