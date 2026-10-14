"""
    Script to evaluate the predictions, with the baseline models, between the original test data and the reconstructed test data through the autoencoder.
"""

import os
import pandas as pd
import numpy as np
import yaml
from munch import Munch
from decode_comparison.mixed_ae import build_model, prepare_data, transform_preds
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_bb_model, load_decode_hyperparams, load_ae_hyperparams
from decode_comparison.eval import multiple_zone_fidelity_test, neighbour_fidelity_test, performance_test, xai_test
from decode import ClassificationTree
import tqdm
import warnings
from keras.models import load_model
warnings.filterwarnings("ignore", module="sklearn")


if __name__ == '__main__':

    configs = load_configs()
    # set up logger
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info("Script started")    

    # load the dataset list + baseline models
    with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as file:
        ds_list = Munch.fromDict(yaml.safe_load(file))
    base_models_list = base_bb_models().keys()

    results_path = os.path.join(configs.folders.results, '00_ae_reconstruction_tests')
    os.makedirs(results_path, exist_ok = True)

    reconstructed_df, test_df = pd.DataFrame(), pd.DataFrame()

    for ds_name in ds_list:

        logger.info(f"Processing dataset: {ds_name}")

        # Load all necessary objects for the test
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)

        # Only proceeding if the dataset has more than 5 features. Otherwise, no autoencoder actually exists
        if len(ds_info.feature_types) <= 5:
            logger.info(f"Dataset {ds_name} has less than 5 features. Skipping autoencoder reconstruction tests.")
            continue
        
        _, _, _, _, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)
        testX_scaled = scale_data(testX, scaler, ds_info)
        ae = load_model(os.path.join(configs.folders.models, 'autoencoders', ds_name, 'ae_model.keras'))

        # Create a reconstructed set for the autoencoder
        ae_X, _ = prepare_data(testX_scaled, ds_info, return_info = False)
        ae_X_preds = ae.predict(ae_X)
        ae_X_reconstructed_scaled = transform_preds(ae_X_preds, ds_info)

        for model_name in base_models_list:
            logger.info(f"Processing model: {model_name}")

            # Load and predict with the black-box model
            bb_model = load_bb_model(ds_name = ds_name, model_name = model_name, model_path = configs.folders.models)
            test_bb_labels = bb_model.predict(testX_scaled)
            reconstructed_bb_labels = bb_model.predict(ae_X_reconstructed_scaled)

            # Evaluate the performance of the black-box model on the original and reconstructed data
            # test_perf_metrics = performance_test(testY, test_bb_labels)
            # reconstructed_perf_metrics = performance_test(testY, reconstructed_bb_labels)
            test_perf_metrics = {'fidelity': np.mean(test_bb_labels == testY)}
            reconstructed_perf_metrics = {'fidelity': np.mean(reconstructed_bb_labels == test_bb_labels)}

            # Aux dataframes
            aux_test_df = pd.DataFrame(test_perf_metrics, index = [0])
            aux_reconstructed_df = pd.DataFrame(reconstructed_perf_metrics, index = [0])
            aux_test_df.insert(0, 'dataset', ds_name)
            aux_test_df.insert(1, 'model', model_name)
            aux_reconstructed_df.insert(0, 'dataset', ds_name)
            aux_reconstructed_df.insert(1, 'model', model_name)

            test_df = pd.concat([test_df, aux_test_df], ignore_index = True)
            reconstructed_df = pd.concat([reconstructed_df, aux_reconstructed_df], ignore_index = True)

            test_df.to_csv(os.path.join(results_path, 'test_performance_metrics.csv'), index = False)
            reconstructed_df.to_csv(os.path.join(results_path, 'reconstructed_performance_metrics.csv'), index = False)

            logger.info(f"Finished processing model: {model_name} for dataset {ds_name}")


