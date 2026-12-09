"""
    Script focused on optimising the baseline models for the datasets. It is to be assumed that datasets have already been pre-processed and stored in the corresponding folders.
"""

import pandas as pd
from copy import deepcopy
from decode_comparison.utils import (
    load_configs,
    load_processed_data,
    set_global_seed,
    get_logger,
    handle_args,
    load_baseline_hyperparams,
    base_bb_models,
    load_scaler,
    scale_data,
    load_ds_info,
    get_or_predict,
    invalidate_cached_predictions,
    reset_csv,
    upsert_csv_rows,
    csv_has_row,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.eval import calculate_performance_metrics
from decode_comparison.opt.baseline_opt import OptBaseline
import tqdm
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")
import os
import sys
import joblib

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("-o", "--overwrite", action = "store_true", help = "Whether to overwrite existing results or not. If true, results are overwritten. If false, results are appended and any duplicates are removed")
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip (dataset, model) pairs whose optimised model and metrics already exist")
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

    # results path for the metrics
    results_path = os.path.join(configs.folders.results, 'baseline_metrics', f"seed_{args.seed}")
    safe_makedirs(results_path)
    metrics_csv_path = os.path.join(results_path, 'baseline_metrics.csv')
    if args.overwrite:
        reset_csv(metrics_csv_path)

    logger.info(f"Starting the optimisation of baseline models for datasets: {args.dataset} and models: {args.model} with seed: {args.seed}")

    failed_datasets = []
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        try:
            # Load dataset once per dataset (also validates pre-processing succeeded before looping models)
            _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)
            testX_scaled = scale_data(testX, scaler = scaler, ds_info = ds_info)
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Failed loading pre-processed data for dataset {ds_name}: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
            continue

        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')
        safe_makedirs(model_path)
        data_dir = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}")

        ds_success_count = 0
        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):

            model_file = os.path.join(model_path, f"{model_name}.joblib")
            hyperparams_file = os.path.join(configs.folders.optimisations, 'baseline', ds_name, f"seed_{args.seed}", model_name, 'hyperparams.yaml')
            if (
                args.skip_existing
                and not args.overwrite
                and os.path.exists(model_file)
                and os.path.exists(hyperparams_file)
                and csv_has_row(metrics_csv_path, {"dataset": ds_name, "model": model_name})
            ):
                logger.info(f"Baseline model {model_name} already exists for dataset {ds_name} (seed {args.seed}); skipping.")
                ds_success_count += 1
                continue

            try:
                logger.info(f"Optimising model: {model_name} for dataset: {ds_name}")

                # Run the optimisation for the baseline model
                opt_baseline = OptBaseline(ds_name, model_name,
                                           seed = args.seed,
                                           logger = logger)
                opt_baseline.run_optimisation(n_trials = configs.baseline_models.opt.n_trials)
                opt_baseline.store_opt_results()
                logger.info(f"Finished optimisation of model: {model_name} for dataset: {ds_name}")

                # FIT THE BASELINE MODEL AND IMMEDIATELY STORE IT
                best_hyperparams = load_baseline_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed, model_name = model_name)
                model = deepcopy(base_bb_models(seed = args.seed)[model_name])
                model.set_params(**best_hyperparams)
                model.fit(trainX_scaled, trainY)
                joblib.dump(model, model_file)

                # Invalidate any previously cached predictions for this re-trained model
                invalidate_cached_predictions(data_dir = data_dir, model_name = model_name)

                ## EVALUATE THE BASELINE MODEL AND STORE THE RESULTS
                test_preds = get_or_predict(
                    model = model,
                    model_name = model_name,
                    X = testX_scaled,
                    npz_path = os.path.join(data_dir, 'test_preds.npz'),
                    batch_size = 5000,
                    proba = False,
                    overwrite = True,
                    logger = logger,
                )
                perf_metrics = calculate_performance_metrics(testY, test_preds)
                aux_metrics_df = pd.DataFrame(perf_metrics, index = [0])
                aux_metrics_df.insert(0, 'dataset', ds_name)
                aux_metrics_df.insert(1, 'model', model_name)
                upsert_csv_rows(metrics_csv_path, aux_metrics_df, subset = ["dataset", "model"])
                ds_success_count += 1
                logger.info(f"Finished evaluating and storing the baseline model: {model_name} for dataset: {ds_name} in path: {model_path}")
            except Exception as e:
                logger.exception(f"Error optimising/fitting baseline model {model_name} for dataset {ds_name}: {e}")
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
        logger.info(f"Finished processing all models for dataset: {ds_name} ({ds_success_count}/{len(args.model)} succeeded)")

    if failed_datasets:
        logger.warning(f"Baseline optimisation finished with {len(failed_datasets)}/{len(args.dataset)} completely failed dataset(s): {failed_datasets}")
    logger.info(f"Finished optimisation of baseline models for all datasets and models with seed: {args.seed}\n\n\n")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)


