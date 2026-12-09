
import os
import sys
import pandas as pd
import numpy as np
import yaml
from decode_comparison.mixed_ae import prepare_data, transform_preds
from decode_comparison.utils import (
    load_configs,
    get_logger,
    load_ds_info,
    load_processed_data,
    load_scaler,
    scale_data,
    load_bb_model,
    set_global_seed,
    handle_args,
    batch_predict,
    get_or_predict,
    reset_csv,
    upsert_csv_rows,
    csv_has_row,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.eval import reconstruction_error_metrics
import tqdm
import warnings
import keras
from keras.models import load_model
warnings.filterwarnings("ignore", module="sklearn")
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("-o", "--overwrite", action = "store_true", help = "Whether to overwrite existing results or not. If true, results are overwritten. If false, results are appended and any duplicates are removed")
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip datasets/models whose reconstruction metrics already exist")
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
        safe_makedirs(os.path.dirname(df_path))
        df = pd.DataFrame()
    return df

if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, "evaluate_framework")
    safe_makedirs(log_dir)
    logger = get_logger(__file__, logs_dir = log_dir)

    # handle the arguments
    args = handle_args(args = args, configs = configs)   

    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = yaml.load(file, Loader = yaml.FullLoader)

    # checking if results already exist for the given seed and if overwrite is set to False, then append new results to the existing ones
    results_path = os.path.join(configs.folders.results, 'ae_reconstruction_tests', f"seed_{args.seed}")
    safe_makedirs(results_path)
    ae_metrics_csv = os.path.join(results_path, 'ae_metrics.csv')
    clf_fidelity_csv = os.path.join(results_path, 'clf_fidelity_metrics.csv')
    if args.overwrite:
        reset_csv(ae_metrics_csv)
        reset_csv(clf_fidelity_csv)

    failed_datasets = []
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        # Check if the dataset requires encoding
        require_encoding = ds_name in require_encoding_ds_list
        if not require_encoding:
            logger.info(f"Dataset {ds_name} has less than 5 features. Skipping autoencoder reconstruction tests.")
            continue

        if args.skip_existing and not args.overwrite:
            ae_done = csv_has_row(ae_metrics_csv, {"dataset": ds_name})
            pending_models = [
                m for m in args.model
                if not csv_has_row(clf_fidelity_csv, {"dataset": ds_name, "model": m})
            ]
            if ae_done and not pending_models:
                logger.info(f"AE reconstruction results already exist for dataset {ds_name} (seed {args.seed}); skipping.")
                continue
        else:
            pending_models = list(args.model)

        ae = None
        try:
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
            upsert_csv_rows(ae_metrics_csv, aux_ae_metrics_df, subset = ["dataset"])
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error running AE reconstruction for dataset {ds_name}: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
            continue
        finally:
            if ae is not None:
                del ae
            keras.backend.clear_session()

        ds_success_count = len(args.model) - len(pending_models)
        for model_name in tqdm.tqdm(pending_models, desc = 'Model', leave = False):
            logger.info(f"Processing model: {model_name}")
            try:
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
                aux_test_df = pd.DataFrame(perf_metrics, index = [0])
                aux_test_df.insert(0, 'dataset', ds_name)
                aux_test_df.insert(1, 'model', model_name)
                upsert_csv_rows(clf_fidelity_csv, aux_test_df, subset = ["model", "dataset"])
                ds_success_count += 1

                logger.info(f"Finished processing model: {model_name} for dataset {ds_name}")
            except Exception as e:
                logger.exception(f"Error evaluating AE reconstruction fidelity for dataset={ds_name}, model={model_name}: {e}")
                record_pipeline_failure(
                    script_name = os.path.basename(__file__),
                    seed = args.seed,
                    dataset = ds_name,
                    model = model_name,
                    error = repr(e),
                )
                continue

        if ds_success_count == 0 and len(args.model) > 0:
            failed_datasets.append(ds_name)
        logger.info(f"Finished processing dataset: {ds_name} ({ds_success_count}/{len(args.model)} succeeded)")

    if failed_datasets:
        logger.warning(f"AE reconstruction testing finished with {len(failed_datasets)}/{len(args.dataset)} completely failed dataset(s): {failed_datasets}")
    logger.info(f"Finished all datasets and models. Results saved in {results_path}")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)