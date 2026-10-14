"""
    Script that creates the datasets for the experiments, based on the pre-processed data. Here, both the ESS and the Sobol Sampled test dataset will be created
"""

import os
import yaml
import numpy as np
from scipy.stats import qmc
from decode_comparison.ess import *
from keras.models import load_model
from decode_comparison.utils import inverse_scale_data
from decode_comparison.mixed_ae import build_model, prepare_data, transform_preds
from decode_comparison.utils import load_configs, load_ds_info, load_ae_hyperparams, load_processed_data, load_scaler, load_ds_info, scale_data
from sklearn.preprocessing  import MinMaxScaler
from scipy.stats import qmc
import tqdm
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")
from typing import Union

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    return parser.parse_args()


def _load_autoencoder(configs,
                        ds_name,
                        ds_info,
                        trainX_scaled):

    # check if the autoencoder has already been trained for this dataset
    if os.path.exists(os.path.join(configs.folders.models, 'autoencoders', ds_name, 'ae_model.keras')):
        ae = load_model(os.path.join(configs.folders.models, 'autoencoders', ds_name, 'ae_model.keras'))
        ae_hyperparams, batch_size = load_ae_hyperparams(configs, ds_name = ds_name)
        encoder = ae.get_layer('encoder')
        decoder = ae.get_layer('decoder')

    else:
        # load the best hyperparameters for the autoencoder
        ae_hyperparams, batch_size = load_ae_hyperparams(configs, ds_name = ds_name)
        # preparing the data for the autoencoder
        ae_trainX, ae_trainY, category_values, category_sizes, n_numerical_features = prepare_data(trainX_scaled, ds_info, return_info = True)
        # building and fitting the autoencoder with the best hyperparameters
        ae, encoder, decoder = build_model(
            input_shape = (ae_trainX.shape[1], ),
            n_numerical_features = n_numerical_features,
            category_sizes = category_sizes,
            **ae_hyperparams
        )
        ae.fit(ae_trainX, ae_trainY,
            batch_size = batch_size,
            epochs = int(configs.ae.fitting.epochs),
            shuffle = configs.ae.fitting.shuffle,
            verbose = 1
            )
        # saving the model
        save_dir = os.path.join(configs.folders.models, 'autoencoders', ds_name)
        os.makedirs(save_dir, exist_ok = True)
        ae.save(os.path.join(save_dir, 'ae_model.keras'))

    return ae, encoder, decoder, ae_hyperparams
        
def _generate_ess_dataset(configs,
                            trainX_scaled,
                            ds_info,
                            scaler,
                            encoder = None,
                            decoder = None,
                            n_samples: Union[int, float, None] = None,
                            n_background_samples: Union[int, float] = 0.05,
                            background_method: str = 'random',
                            seed: int = 42):

    # define number of samples for the synthetic dataset
    if n_samples is not None:
        n_samples = int(n_samples)
    else:
        if trainX_scaled.shape[1] <= 5:
            n_dims = trainX_scaled.shape[1]
        else:
            n_dims = ae_hyperparams['latent_dim']
        n_samples = int(configs.latent_space_synth_ds_sizes[n_dims]) 
    # define the number of background samples for the ESS sampling process
    if isinstance(n_background_samples, float):
        n_background_samples = min(int(n_background_samples * n_samples), len(trainX_scaled))
    elif isinstance(n_background_samples, int):
        n_background_samples = min(n_background_samples, len(trainX_scaled))

    # 1. background samples for ESS sampling
    back_indices = select_ess_background_samples(samples = trainX_scaled,
                                                n_background = n_background_samples,
                                                background_method = background_method,
                                                seed = seed)

    # in case we have a small dataset, without need for an encoding process
    if trainX_scaled.shape[1] <= 5:  

        # 2.1. ESS sampling
        scaled_ess_ds = ess_sampling(X = trainX_scaled,
                            back_samples = trainX_scaled[back_indices],
                            n_samples = n_samples,
                            seed = seed)

        # 2.2. Handling numerical and categorical variables
        if 'C' in ds_info.feature_types:
            num_feature_idx = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'N']
            cat_feature_idx = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
            # cat_samples
            for i, ft in enumerate(cat_feature_idx):
                # feat_data = scaled_ess_ds[:, ft]
                # n_categories = ds_info.n_cat_values[ft]
                # bins = np.linspace(0, 1, n_categories + 1)[1:-1]
                # cat_values = np.digitize(feat_data, bins)
                # scaled_ess_ds[:, ft] = cat_values
                n_categories = ds_info.n_cat_values[ft]
                scaled_ess_ds[:, ft] = np.clip(
                    np.rint(scaled_ess_ds[:, ft]),
                    0,
                    n_categories - 1,
                ).astype(int)

        # 2.3. Inverse scaling the ESS samples
        ess_ds = inverse_scale_data(scaled_ess_ds, scaler, ds_info)


    # otherwise, in case we have to utilise the autoencoder
    else:

        # 3.1. Prepare the data for the autoencoder
        ae_X, _ = prepare_data(trainX_scaled, ds_info, return_info = False)
        # 3.2. Encode the data 
        encoded_ae_X = encoder.predict(ae_X, verbose = 0)
        # 3.3. ESS sampling in the latent space
        ess_latent_ds = ess_sampling(X = encoded_ae_X,
                                    back_samples = encoded_ae_X[back_indices],
                                    n_samples = n_samples,
                                    seed = seed)
        # 3.4. Decode the ESS samples
        decoded_ess_ds = decoder.predict(ess_latent_ds, verbose = 0)
        # 3.5. Transform the decoded samples back to their original format
        ess_ds = transform_preds(decoded_ess_ds, ds_info)
        # 3.6. Inverse scaling the ESS samples
        ess_ds = inverse_scale_data(ess_ds, scaler, ds_info)

    return ess_ds

    # np.save(os.path.join(data_path, 'ess_train_dataset.npy'), ess_ds)

def _generate_sobol_dataset(configs,
                            trainX_scaled,
                            ds_info,
                            n_samples: int,
                            encoder = None,
                            decoder = None,
                            seed: int = 42,
                            **sobol_params):

    # Random number generator
    rng = np.random.default_rng(seed)

    # in case we have a small dataset, without need for an encoding process
    if encoder is None:  

        # 1. Determine a feature bounds array
        feature_bounds = np.vstack((np.min(trainX_scaled, axis = 0), np.max(trainX_scaled, axis = 0))).T  

        # 2. Sobol sampling
        sobol_sampler = qmc.Sobol(d = trainX_scaled.shape[1], rng = rng, **sobol_params)
        sobol_samples = sobol_sampler.random(n = n_samples)

        # 3. scale the sobol samples to the feature bounds
        lower = feature_bounds[:, 0]
        upper = feature_bounds[:, 1]
        sobolX_scaled = lower + sobol_samples * (upper - lower)

        # 4. handle the categorical variables
        if 'C' in ds_info.feature_types:
            cat_feature_idx = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
            # cat_samples
            for ft in cat_feature_idx:
                # feat_data = sobolX_scaled[:, ft]
                # n_categories = ds_info.n_cat_values[ft]
                # bins = np.linspace(0, 1, n_categories + 1)[1:-1]
                # cat_values = np.digitize(feat_data, bins)
                # sobolX_scaled[:, ft] = cat_values
                n_categories = ds_info.n_cat_values[ft]
                sobolX_scaled[:, ft] = np.floor(
                    sobol_samples[:, ft] * n_categories
                ).astype(int)

        # 5. Inverse scaling the Sobol samples
        sobolX = inverse_scale_data(sobolX_scaled, scaler, ds_info)

    # otherwise, in case we have to utilise the autoencoder
    else:

        # 1. Prepare the data for the autoencoder
        ae_X, _ = prepare_data(trainX_scaled, ds_info, return_info = False)
        # 2. Encode the data 
        encoded_ae_X = encoder.predict(ae_X, verbose = 0)
        # 3. MinMax scaling the encoded data
        minmax_scaler = MinMaxScaler()
        minmax_scaler.fit(encoded_ae_X)

        # 4. Sobol sampling in the latent space
        sobol_sampler = qmc.Sobol(d = encoded_ae_X.shape[1], rng = rng, **sobol_params)
        sobol_samples = sobol_sampler.random(n = n_samples)

        # 5. inverse scaling the sobol samples to the latent space bounds
        sobolX_scaled = minmax_scaler.inverse_transform(sobol_samples)

        # 6. decode the Sobol samples
        decoded_sobolX = decoder.predict(sobolX_scaled, verbose = 0)

        # 7. Transform the decoded samples back to their original format
        sobolX = transform_preds(decoded_sobolX, ds_info)

        # 8. Inverse scaling the Sobol samples
        sobolX = inverse_scale_data(sobolX, scaler, ds_info)

    return sobolX



if __name__ == '__main__':

    # load the configs
    configs = load_configs()

    # handling args
    args = parse_args()
    if args.dataset == 'all':
        with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as f:
            ds_list = yaml.safe_load(f)
    else:
        ds_list = [args.dataset]

    for ds_name in tqdm.tqdm(ds_list, desc = 'Creating datasets for experiments'):
    # for ds_name in ['irish']:

        # Load all necessary information for the dataset
        data, labels, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)
        trainX_scaled = scale_data(trainX, scaler, ds_info)

        # store data path
        data_path = os.path.join(configs.folders.data, ds_name)
        os.makedirs(data_path, exist_ok = True)

        # Autoencoder, if required
        if trainX.shape[1] > 5:
            ae, encoder, decoder, ae_hyperparams = _load_autoencoder(configs, ds_name, ds_info, trainX_scaled)

        # Generating an ESS DECODE fitting dataset
        if trainX.shape[1] <= 5:
            ess_ds = _generate_ess_dataset(configs = configs,
                                           ds_info = ds_info,
                                           trainX_scaled = trainX_scaled,
                                           scaler = scaler,
                                           seed = configs.general.seed)
        else:
            ess_ds = _generate_ess_dataset(configs = configs,
                                           ds_info = ds_info,
                                           trainX_scaled = trainX_scaled,
                                           encoder = encoder,
                                           decoder = decoder,
                                           scaler = scaler,
                                           seed = configs.general.seed)
        np.save(os.path.join(data_path, 'ess_decode_dataset.npy'), ess_ds)

        # Generating a Sobol sampled, smaller dataset for DECODE hyperparameter optimisation
        if trainX.shape[1] <= 5:
            sobol_opt_ds = _generate_sobol_dataset(configs = configs,
                                               ds_info = ds_info,
                                               trainX_scaled = trainX_scaled,
                                               n_samples = 5000,
                                               seed = configs.general.seed,
                                               scramble = True,
                                               optimization = 'random-cd'
                                               )
        else:
            sobol_opt_ds = _generate_sobol_dataset(configs = configs,
                                               ds_info = ds_info,
                                               trainX_scaled = trainX_scaled,
                                               n_samples = 5000,
                                               encoder = encoder,
                                               decoder = decoder,
                                               seed = configs.general.seed,
                                               scramble = True,
                                               optimization = 'random-cd'
                                               )
        np.save(os.path.join(data_path, 'sobol_opt_dataset.npy'), sobol_opt_ds)
        

        # Generating a Sobol sampled dataset for DECODE testing purposes
        if trainX.shape[1] <= 5:
            sobol_test_ds = _generate_sobol_dataset(configs = configs,
                                               ds_info = ds_info,
                                               trainX_scaled = trainX_scaled,
                                               n_samples = 10000,
                                               seed = configs.general.seed,
                                               scramble = True,
                                               optimization = 'random-cd'
                                                )
        else:
            sobol_test_ds = _generate_sobol_dataset(configs = configs,
                                               ds_info = ds_info,
                                               trainX_scaled = trainX_scaled,
                                               n_samples = 10000,
                                               encoder = encoder,
                                               decoder = decoder,
                                               seed = configs.general.seed + 1,
                                               scramble = True,
                                               optimization = 'random-cd'
                                               )
        np.save(os.path.join(data_path, 'sobol_test_dataset.npy'), sobol_test_ds)
