"""
    A testing script for the functions I will be building, to see if everything is being done okay!!
"""

import numpy as np
import pandas as pd
import os 
from decode_comparison.utils import load_ae_hyperparams, load_configs, load_processed_data, load_ds_info, load_scaler, scale_data, inverse_scale_data
from decode_comparison.opt.ae_opt import OptAE
from decode_comparison.opt.ae_opt_mixed import OptAEMixed
from decode_comparison.ae import build_sparse_ae, fit_ae
from decode_comparison.ess import ESSSampler
import yaml
from munch import Munch
from keras import callbacks

CONFIGS = load_configs()
# load all necesasary data for a particular dataset
with open(os.path.join(CONFIGS.folders.data, 'filtered_datasets.yaml'), 'r') as file:
    DATASET_LIST = Munch.fromDict(yaml.safe_load(file))
DS_NAME = 'churn'

def test_data_loading():

    data, labels, trainX, trainY, testX, testY = load_processed_data(DS_NAME, CONFIGS.folders.data)
    scaler = load_scaler(DS_NAME, CONFIGS.folders.data)
    ds_info = load_ds_info(DS_NAME, CONFIGS.folders.data)

    # scale the data
    trainX_scaled = scale_data(trainX, scaler, ds_info)
    trainX_reversed = inverse_scale_data(trainX_scaled, scaler, ds_info)

    print('Successfully loaded the data and scaler for dataset: ', DS_NAME)

def test_ae_opt():

    opt_ae = OptAEMixed(ds_name = DS_NAME)

    opt_ae.run_optimisation(n_trials = 10)
    opt_ae.store_opt_results(opt_name = 'test_ae_opt')

def test_ae_fitting():
    fit_ae(CONFIGS, DS_NAME, epochs = 20)

def test_sampling():
    # load the dataset data + info
    data, labels, trainX, trainY, testX, testY = load_processed_data(DS_NAME, CONFIGS.folders.data)
    ds_info = load_ds_info(DS_NAME, CONFIGS.folders.data)
    scaler = load_scaler(DS_NAME, CONFIGS.folders.data)
    trainX_scaled = scale_data(trainX, scaler, ds_info)
    # build a "manual autoencoder"
    if trainX.shape[1] > 5:
        ae, _, _ = build_sparse_ae(
            input_shape = (trainX.shape[1], ),
            latent_dim = 4,
            hidden_layers = [16, 8],
            activation = 'leaky_relu',
            l1_reg = 0.0001,
            l2_reg = 0.0001,
            lr = 0.001
        )
        ae.fit(trainX_scaled, trainX_scaled,
            batch_size = 128,
            epochs = 500,
            shuffle = True,
            verbose = 1,
            validation_split = 0.2,
            callbacks = [callbacks.EarlyStopping(monitor = 'val_loss', 
                                                patience = 5, 
                                                restore_best_weights = True)]
            )
        # Create an instance of the ESS class
        ess = ESSSampler(ds_name = DS_NAME, ae_model = ae)
    else:
        ess = ESSSampler(ds_name = DS_NAME)

    # generate ESS samples
    ess_samples = ess.ess_sampling(X = trainX_scaled,
                                   n_samples = 1000)

    sobol_samples = ess.sobol_sampling(X = trainX_scaled,
                                       n_samples = 1000)


if __name__ == '__main__':

    # # test data loading and pre-processing functions
    # test_data_loading()

    # test the autoencoder building + optimisation functions
    test_ae_opt()

    # # test ae fitting
    # test_ae_fitting()

    # # test the ESS sampling function
    # test_sampling()