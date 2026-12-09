"""
    After AE optimisation, it is possible to generate the expanded sets. Those will be:
    - ess_opt - dataset generated using ESS for optimisation of the framework's hyperparameters (smaller than the final explanation set)
    - ess_final - dataset generated using ESS for creating the final explanation set (larger than the optimisation set)
    - sobol_test - dataset generated using Sobol sequences for testing the framework's performance on unseen data (larger than the optimisation set)
"""

import numpy as np
import os
import sys
import tqdm
import yaml
from decode_comparison.utils import (
    load_configs,
    load_ds_info,
    load_processed_data,
    load_scaler,
    scale_data,
    set_global_seed,
    handle_args,
    get_logger,
    inverse_scale_data,
    invalidate_cached_predictions,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.mixed_ae import prepare_data
import argparse
import keras
from keras.models import load_model
from decode_comparison.ess import sobol_sampling, ess_sampling
from typing import Union

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip datasets whose expanded synthetic sets already exist")

    return parser.parse_args()

def generate_ess_dataset(X,
                          ds_info,
                          scaler,
                          require_encoding: bool,
                          n_samples: int,
                          encoder = None,
                          n_background_samples: Union[int, float] = 0.05,
                          background_method: str = 'random',
                          seed: int = 42,
                          **ess_kwargs):
    """
        Function to generate an ESS dataset.
        Note that the ESS dataset will be returned in the encoded space if an encoder is necessary, to spare some time and resources when storing the dataset.
    """

    # define the number of background samples for the ESS sampling process
    if isinstance(n_background_samples, float):
        n_background_samples = min(int(n_background_samples * n_samples), len(X))
    elif isinstance(n_background_samples, int):
        n_background_samples = min(n_background_samples, len(X))

    # in case we have a small dataset, without need for an encoding process
    if not require_encoding:   # because its dimension is small enough to be handled by the ESS sampling process  

        # 2.1. ESS sampling
        scaled_ess_ds, _ = ess_sampling(X = X,
                                     n_background_samples = n_background_samples,
                                     background_method = background_method,
                                     n_samples = n_samples,
                                     seed = seed,
                                     **ess_kwargs)

        # 2.2. Handling numerical and categorical variables
        if 'C' in ds_info.feature_types:
            cat_feature_idx = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
            # cat_samples
            for ft in cat_feature_idx:
                n_categories = ds_info.n_cat_values[ft]
                if n_categories <= 1:
                    scaled_ess_ds[:, ft] = 0
                else:
                    scaled_ess_ds[:, ft] = np.clip(
                        np.floor(scaled_ess_ds[:, ft] * n_categories / (n_categories - 1)), 0, n_categories - 1).astype(np.int8)

        # 2.3. Inverse scaling the ESS samples
        ess_ds = inverse_scale_data(scaled_ess_ds, scaler, ds_info)

        return ess_ds

    # otherwise, in case we have to utilise the autoencoder
    else:

        # 3.1. Prepare the data for the autoencoder
        ae_X, _ = prepare_data(X, ds_info, return_info = False)
        # 3.2. Encode the data 
        encoded_ae_X = encoder.predict(ae_X, batch_size = 4096, verbose = 0)
        # 3.3. ESS sampling in the latent space
        ess_latent_ds, _ = ess_sampling(X = encoded_ae_X,
                                     n_background_samples = n_background_samples,
                                     background_method = background_method,
                                     n_samples = n_samples,
                                     seed = seed,
                                     **ess_kwargs)

        return ess_latent_ds


def generate_sobol_dataset(X,
                            ds_info,
                            scaler,
                            require_encoding: bool,
                            n_samples: int,
                            encoder = None,
                            seed: int = 42,
                            **sobol_params):

    """
        Function to generate a Sobol dataset.
        Note that the Sobol dataset will be returned in the encoded space if an encoder is necessary, to spare some time and resources when storing the dataset.
    """

    # in case we have a small dataset, without need for an encoding process
    if not require_encoding:

        # Sampling the Sobol dataset
        sobolX_scaled = sobol_sampling(X = X,
                                n_samples = n_samples,
                                seed = seed,
                                **sobol_params)

        # handle the categorical variables
        if 'C' in ds_info.feature_types:
            cat_feature_idx = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
            # cat_samples
            for ft in cat_feature_idx:
                n_categories = ds_info.n_cat_values[ft]
                if n_categories <= 1:
                    sobolX_scaled[:, ft] = 0
                else:
                    sobolX_scaled[:, ft] = np.clip(
                        np.floor(sobolX_scaled[:, ft] * n_categories / (n_categories - 1)), 0, n_categories - 1).astype(np.int8)

        # 5. Inverse scaling the Sobol samples
        sobolX = inverse_scale_data(sobolX_scaled, scaler, ds_info)

        return sobolX

    # otherwise, in case we have to utilise the autoencoder
    else:

        # 1. Prepare the data for the autoencoder
        ae_X, _ = prepare_data(X, ds_info, return_info = False)
        # 2. Encode the data 
        encoded_ae_X = encoder.predict(ae_X, batch_size = 4096, verbose = 0)

        # 3. generate the sobol dataset directly on the latent space dimension
        sobolX_latent = sobol_sampling(X = encoded_ae_X,
                                n_samples = n_samples,
                                seed = seed) 

        return sobolX_latent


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

    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = yaml.load(file, Loader = yaml.FullLoader)

    logger.info(f"Script started with seed: {args.seed}")

    failed_datasets = []
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        # base info
        target_data_path = os.path.join(configs.folders.data, ds_name, f'seed_{args.seed}')
        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')

        if (
            args.skip_existing
            and os.path.exists(os.path.join(target_data_path, 'ess_opt_dataset.npy'))
            and os.path.exists(os.path.join(target_data_path, 'ess_fit_dataset.npy'))
            and os.path.exists(os.path.join(target_data_path, 'sobol_dataset.npy'))
        ):
            logger.info(f"Expanded datasets already exist for dataset {ds_name} (seed {args.seed}); skipping.")
            continue

        ae = None
        encoder = None
        require_encoding = ds_name in require_encoding_ds_list
        try:
            # Load the real data
            _, _, trainX, trainY, _, _ = load_processed_data(ds_name, args.seed, configs.folders.data)
            ds_info = load_ds_info(ds_name, args.seed, configs.folders.data)
            scaler = load_scaler(ds_name, args.seed, configs.folders.data)
            trainX_scaled = scale_data(trainX, scaler, ds_info)
            # Load the fitted autoencoder (if necessary)
            if require_encoding:
                ae = load_model(os.path.join(model_path, 'autoencoder.keras'))
                encoder = ae.get_layer('encoder')
                logger.debug(f"Loaded autoencoder for dataset: {ds_name}")

            ####################################################
            ################### ESS datasets ###################
            ####################################################
            # ess_opt - smaller variation for optimisation of the framework's hyperparameters
            # ess_fit - larger variation for creating the final explanation set

            for ess_type in ['ess_opt', 'ess_fit']:

                # Defining the number of samples for each synthetic dataset
                if require_encoding:
                    n_samples = configs.synth_ds_sizes.dim5[ess_type]
                else:
                    dataset_n_dims = trainX_scaled.shape[1]
                    n_samples = configs.synth_ds_sizes[f"dim{dataset_n_dims}"][ess_type]

                n_back_samples = int(configs.general.back_sample_split*n_samples)
                if ess_type == 'ess_opt':
                    seed = args.seed + 1
                else:
                    seed = args.seed

                # 2 specific cases -- the dataset can either require encoding or not, depending on the number of features
                ess_ds = generate_ess_dataset(X = trainX_scaled,
                                               ds_info = ds_info,
                                               scaler = scaler,
                                               require_encoding = require_encoding,
                                               n_samples = n_samples,
                                               n_background_samples = n_back_samples,
                                               background_method = 'random',
                                               encoder = encoder,
                                               seed = seed)
                logger.debug(f"Generated {ess_type} dataset for dataset {ds_name} with {n_samples} samples.")

                # store the ESS dataset and invalidate any stale cached probabilities
                np.save(os.path.join(target_data_path, f"{ess_type}_dataset.npy"), ess_ds.astype(np.float32), allow_pickle = True)
                invalidate_cached_predictions(data_dir = target_data_path, filenames = [f"{ess_type}_probs.npz"])

                logger.info(f"Stored {ess_type} dataset for dataset: {ds_name}.")

            ####################################################
            ################### Sobol dataset ##################
            ####################################################

            # Generate the Sobol dataset
            if require_encoding:
                n_samples = configs.synth_ds_sizes.dim5['sobol_test']
            else:
                dataset_n_dims = trainX_scaled.shape[1]
                n_samples = configs.synth_ds_sizes[f"dim{dataset_n_dims}"]['sobol_test']
            sobol_dataset = generate_sobol_dataset(X = trainX_scaled,
                                                    ds_info = ds_info,
                                                    scaler = scaler,
                                                    require_encoding = require_encoding,
                                                    n_samples = n_samples,
                                                    encoder = encoder,
                                                    seed = args.seed)

            logger.debug(f"Generated Sobol dataset for dataset {ds_name} with {n_samples} samples.")

            # store the Sobol dataset and invalidate any stale cached probabilities
            np.save(os.path.join(target_data_path, f"sobol_dataset.npy"), sobol_dataset.astype(np.float32), allow_pickle = True)
            invalidate_cached_predictions(data_dir = target_data_path, filenames = ["sobol_probs.npz"])

            logger.info(f"Stored Sobol dataset for dataset: {ds_name}.")
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error generating expanded datasets for {ds_name}: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
        finally:
            if ae is not None:
                del ae
            if encoder is not None:
                del encoder
            if require_encoding:
                keras.backend.clear_session()

    if failed_datasets:
        logger.warning(f"Expanded set generation finished with {len(failed_datasets)}/{len(args.dataset)} failed dataset(s): {failed_datasets}")
    logger.info("Script finished\n\n\n\n")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)
    
