
import os
import pandas as pd
import numpy as np
import yaml
from munch import Munch
from decode_comparison.mixed_ae import build_model, prepare_data, transform_preds
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_bb_model, load_decode_hyperparams, load_ae_hyperparams, set_global_seed, handle_args
from decode_comparison.eval import multiple_zone_fidelity_test, neighbour_fidelity_test, performance_test, xai_test
from decode import ClassificationTree
import tqdm
import warnings
from keras.models import load_model
warnings.filterwarnings("ignore", module="sklearn")
import argparse
import datetime

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("-o", "--overwrite", help = "Whether to overwrite existing results or not. If true, results are overwritten. If false, results are appended and any duplicates are removed", type = bool, default = False)
    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, "evaluate_framework")
    os.makedirs(log_dir, exist_ok = True)
    logger = get_logger(__file__, logs_dir = log_dir)

    # handle the arguments
    args = handle_args(args = args, configs = configs)   

    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = yaml.load(file, Loader = yaml.FullLoader)

    # checking if results already exist for the given seed and if overwrite is set to False, then append new results to the existing ones
    results_path = os.path.join(configs.folders.results, 'ae_reconstruction_tests', f"seed_{args.seed}")
    if not args.overwrite and os.path.exists(os.path.join(results_path, 'test_fidelity.csv')):
        logger.info(f"Results for seed {args.seed} already exist. Appending new reuslts and replacing duplicates with the latest.")
        results_df = pd.read_csv(os.path.join(results_path, 'test_fidelity.csv'))
    else:
        logger.info(f"Creating new results for seed {args.seed}.")
        os.makedirs(results_path, exist_ok = True)
        results_df = pd.DataFrame()

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        # Check if the dataset requires encoding
        require_encoding = ds_name in require_encoding_ds_list
        if not require_encoding:
            logger.info(f"Dataset {ds_name} has less than 5 features. Skipping autoencoder reconstruction tests.")
            continue

        # load all necessary information for the tests
        _, _, _, _, testX, testY = load_processed_data(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
        ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
        testX_scaled = scale_data(testX, scaler, ds_info)
        ae = load_model(os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}', 'autoencoder.keras'))

        # Create a reconstructed set for the autoencoder
        ae_X, _ = prepare_data(testX_scaled, ds_info, return_info = False)
        ae_X_preds = ae.predict(ae_X)
        ae_X_reconstructed_scaled = transform_preds(ae_X_preds, ds_info)

        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):
            logger.info(f"Processing model: {model_name}")

            # Load and predict with the black-box model
            bb_model = load_bb_model(ds_name = ds_name, model_name = model_name, seed = args.seed, model_path = configs.folders.models)
            test_bb_labels = bb_model.predict(testX_scaled)
            reconstructed_bb_labels = bb_model.predict(ae_X_reconstructed_scaled)

            # Evaluate the performance of the black-box model on the original and reconstructed data
            perf_metrics = dict(
                real_accuracy = np.mean(test_bb_labels == testY),
                reconstructed_accuracy = np.mean(reconstructed_bb_labels == testY),
                reconstructed_fidelity = np.mean(reconstructed_bb_labels == test_bb_labels)
            )
            # Aux dataframes
            aux_test_df = pd.DataFrame(perf_metrics, index = [0])
            aux_test_df.insert(0, 'dataset', ds_name)
            aux_test_df.insert(1, 'model', model_name)

            results_df = pd.concat([results_df, aux_test_df], ignore_index = True)
            results_df = results_df.drop_duplicates(subset = ["model", "dataset"], keep = "last").reset_index(drop = True)
            results_df.to_csv(os.path.join(results_path, 'test_fidelity.csv'), index = False)

            logger.info(f"Finished processing model: {model_name} for dataset {ds_name}")

        logger.info(f"Finished processing dataset: {ds_name}")

    logger.info(f"Finished all datasets and models. Results saved in {results_path}")