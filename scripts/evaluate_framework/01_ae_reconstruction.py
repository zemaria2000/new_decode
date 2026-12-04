
import os
import pandas as pd
import numpy as np
import yaml
from decode_comparison.mixed_ae import prepare_data, transform_preds
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_processed_data, load_scaler, scale_data, load_bb_model, set_global_seed, handle_args, batch_predict, get_or_predict
from decode_comparison.eval import reconstruction_error_metrics
import tqdm
import warnings
from keras.models import load_model
warnings.filterwarnings("ignore", module="sklearn")
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("-o", "--overwrite", action = "store_true", help = "Whether to overwrite existing results or not. If true, results are overwritten. If false, results are appended and any duplicates are removed")
    return parser.parse_args()

def handle_dataframes(df_path: str, overwrite_flag: bool, logger):
    """
        Will either load the existing dataframe or create a new one, depending on the overwrite flag and the existence of the file.
    """
    if not overwrite_flag and os.path.exists(df_path):
        logger.info(f"Results already exist at {df_path}. Appending new results and replacing duplicates with the latest.")
        df = pd.read_csv(df_path)
    else:
        logger.info(f"Creating new results at {df_path}.")
        os.makedirs(os.path.dirname(df_path), exist_ok = True)
        df = pd.DataFrame()
    return df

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
    ae_metrics_df = handle_dataframes(os.path.join(results_path, 'ae_metrics.csv'), args.overwrite, logger)
    clf_fidelity_metrics_df = handle_dataframes(os.path.join(results_path, 'clf_fidelity_metrics.csv'), args.overwrite, logger)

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
        ae_X_preds = ae.predict(ae_X, batch_size = 4096, verbose = 0)
        ae_X_reconstructed_scaled = transform_preds(ae_X_preds, ds_info)

        # Evaluate the reconstruction errors
        reconstruction_metrics = reconstruction_error_metrics(testX_scaled, ae_X_reconstructed_scaled)
        aux_ae_metrics_df = pd.DataFrame(reconstruction_metrics, index = [0])
        aux_ae_metrics_df.insert(0, 'dataset', ds_name)
        ae_metrics_df = pd.concat([ae_metrics_df, aux_ae_metrics_df], ignore_index = True)
        ae_metrics_df = ae_metrics_df.drop_duplicates(subset = ["dataset"], keep = "last").reset_index(drop = True)
        ae_metrics_df.to_csv(os.path.join(results_path, 'ae_metrics.csv'), index = False)

        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):
            logger.info(f"Processing model: {model_name}")

            # Load and predict with the black-box model (reuse cached test_preds when available)
            bb_model = load_bb_model(ds_name = ds_name, model_name = model_name, seed = args.seed, model_path = configs.folders.models)
            test_bb_labels = get_or_predict(
                model = bb_model,
                model_name = model_name,
                X = testX_scaled,
                npz_path = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", "test_preds.npz"),
                batch_size = 5000,
                proba = False,
                logger = logger,
            )
            reconstructed_bb_labels = batch_predict(model = bb_model, X = ae_X_reconstructed_scaled, batch_size = 5000)

            # Evaluate the performance of the black-box model on the original and reconstructed data
            # auxiliary variables for future analysis
            n_correct_preds = np.sum(reconstructed_bb_labels == testY)
            n_clf_aligned_preds = np.sum(reconstructed_bb_labels == test_bb_labels)
            np_preds = len(testY)
            
            perf_metrics = dict(
                real_accuracy = np.mean(test_bb_labels == testY),
                reconstructed_accuracy = np.mean(reconstructed_bb_labels == testY),
                reconstructed_fidelity = np.mean(reconstructed_bb_labels == test_bb_labels),
                n_correct_preds = n_correct_preds,
                n_clf_aligned_preds = n_clf_aligned_preds,
                np_preds = np_preds
            )
            # Aux dataframes
            aux_test_df = pd.DataFrame(perf_metrics, index = [0])
            aux_test_df.insert(0, 'dataset', ds_name)
            aux_test_df.insert(1, 'model', model_name)

            clf_fidelity_metrics_df = pd.concat([clf_fidelity_metrics_df, aux_test_df], ignore_index = True)
            clf_fidelity_metrics_df = clf_fidelity_metrics_df.drop_duplicates(subset = ["model", "dataset"], keep = "last").reset_index(drop = True)
            clf_fidelity_metrics_df.to_csv(os.path.join(results_path, 'clf_fidelity_metrics.csv'), index = False)

            logger.info(f"Finished processing model: {model_name} for dataset {ds_name}")

        logger.info(f"Finished processing dataset: {ds_name}")

    logger.info(f"Finished all datasets and models. Results saved in {results_path}")