"""
    Script to test the framework with the optimised hyperparameters.
"""


import os
import pandas as pd
import numpy as np
import yaml
from munch import Munch
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_processed_data, load_scaler, load_ds_info, scale_data, base_bb_models, load_bb_model, load_decode_hyperparams
from decode_comparison.eval import multiple_zone_fidelity_test, neighbour_fidelity_test, performance_test, xai_test
from decode import ClassificationTree
import tqdm
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", '--model', help = "Model to test", default = 'all')
    return parser.parse_args()

if __name__ == '__main__':

    # load configs
    configs = load_configs()
    # set up logger
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info("Script started")
    args = parse_args()

    # load the dataset list + baseline models
    with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as file:
        ds_list = Munch.fromDict(yaml.safe_load(file))
    base_models = base_bb_models(seed = configs.general.seed)

    # If we just want to run for a specific dataset
    if args.dataset != 'all':
        if args.dataset in ds_list:
            ds_list = [args.dataset]
        else:
            raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")
    if args.model != 'all':
        if args.model in base_models.keys():
            base_models = {args.model: base_models[args.model]}
        else:
            raise ValueError(f"Model {args.model} not found in the list of models to use. Please check the name and try again.")

    decode_real_perf_df = pd.DataFrame()
    decode_real_xai_df = pd.DataFrame()
    decode_sobol_xai_df = pd.DataFrame()
    decode_fidelity_region_df = pd.DataFrame()
    decode_neighbour_fidelity_df = pd.DataFrame()

    results_path = os.path.join(configs.folders.results, 'decode_optimised_tests')
    os.makedirs(results_path, exist_ok = True)

    timeout_counter, error_counter = dict(), dict()
    for model in  base_models.keys():
        timeout_counter[model] = dict()
        error_counter[model] = dict()
        for surr_model in ['decode optimised']:
            timeout_counter[model][surr_model] = 0
            error_counter[model][surr_model] = 0

    for ds_name in tqdm.tqdm(ds_list, desc = 'Testing the framework for the datasets'):

        # Load dataset info + the data we want + scaler
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
        # ess_decode_dataset to build, sobol_test_dataset to evaluate, real dataset to also evaluate
        ess_ds = np.load(os.path.join(configs.folders.data, ds_name, 'ess_decode_dataset.npy'), allow_pickle = True)
        sobol_ds = np.load(os.path.join(configs.folders.data, ds_name, 'sobol_test_dataset.npy'), allow_pickle = True)
        _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)

        # scaling the input data
        testX_scaled = scale_data(testX, scaler = scaler, ds_info = ds_info)
        ess_ds_scaled = scale_data(ess_ds, scaler = scaler, ds_info = ds_info)
        sobol_ds_scaled = scale_data(sobol_ds, scaler = scaler, ds_info = ds_info)
        
        for model_name in base_models.keys():
            
            # 1. Label the ESS dataset with the black-box model
            bb_model = load_bb_model(model_name = model_name, ds_name = ds_name, model_path = configs.folders.models)
            test_bb_labels = bb_model.predict(testX_scaled)
            ess_bb_labels = bb_model.predict(ess_ds_scaled)
            sobol_bb_labels = bb_model.predict(sobol_ds_scaled)

            # 2. Load the optimised hyperparameters for the DECODE model
            decode_hyperparams = load_decode_hyperparams(configs, ds_name = ds_name, model_name = model_name)
            # decode_hyperparams = dict(
            #     max_depth = 25,
            #     imp_threshold = 1e-7,
            #     n_steps = 'auto',
            #     adaptive = True,
            #     min_samples_split = 2,
            #     min_impurity_decrease = 0.0,
            #     criterium = 'soft_log_loss'
            # )

            # 3. Fit DECODE to our optimised hyperparameters + the ESS dataset
            try:
                decode_model = ClassificationTree(model = bb_model,
                                                  scalerX = scaler,
                                                  dataset = ess_ds,
                                                  targets = ess_bb_labels,
                                                  feature_types = ds_info.feature_types,
                                                  feature_names = ds_info.feature_names,
                                                  seed = configs.general.seed,
                                                  use_logging = False)
                decode_model.fit(**decode_hyperparams)
                logger.info(f"Successfully fitted DECODE for dataset {ds_name} and model {model_name}.")
            except Exception as e:
                logger.error(f"Error fitting DECODE for dataset {ds_name} and model {model_name}: {e}")
                continue

            # 4. Conduct the different sets of predictions
            test_decode_labels = decode_model.predict(testX)
            sobol_decode_labels = decode_model.predict(sobol_ds)

            # 5. Evaluate the DECODE model across multiple tests

            cat_feature_mask = np.array(ds_info.feature_types) == 'C'

            # 5.1. performance test - real dataset
            decode_real_perf_metrics = performance_test(testY, test_decode_labels)
            # 5.2. xai test - real dataset
            decode_real_xai_metrics = xai_test(y_true = testY,
                                               y_pred = test_bb_labels,
                                               surr_pred = test_decode_labels,
                                               n_classes = ds_info.n_classes)
            # 5.3. xai test - sobol dataset
            decode_sobol_xai_metrics = xai_test(y_true = sobol_bb_labels,
                                                y_pred = sobol_bb_labels,
                                                surr_pred = sobol_decode_labels,
                                                n_classes = ds_info.n_classes)
            # 5.4. fidelity test across regions - sobol dataset
            decode_fidelity_region_metrics = multiple_zone_fidelity_test(real_ds = trainX,
                                                                         synth_ds = sobol_ds,
                                                                         synth_bb_preds = sobol_bb_labels,
                                                                         synth_surrogate_preds = sobol_decode_labels,
                                                                         ds_info = ds_info,
                                                                         cat_feature_mask = cat_feature_mask,
                                                                         scaler = scaler)
            # 5.5. neighbour fidelity test - sobol dataset
            decode_neighbour_fidelity_metrics = neighbour_fidelity_test(synth_ds = sobol_ds,
                                                                        scaler = scaler,
                                                                        synth_bb_preds = sobol_bb_labels,
                                                                        synth_surrogate_preds = sobol_decode_labels,
                                                                        ds_info = ds_info,
                                                                        cat_feature_mask = cat_feature_mask,
                                                                        min_proportion = 0.2,
                                                                        n_neighbors = 10)

            # Store results in corresponding dataframes
            aux_decode_real_perf_df = pd.DataFrame([decode_real_perf_metrics], index = [0])
            aux_decode_real_xai_df = pd.DataFrame([decode_real_xai_metrics], index = [0])
            aux_decode_sobol_xai_df = pd.DataFrame([decode_sobol_xai_metrics], index = [0])
            aux_decode_fidelity_region_df = pd.DataFrame([decode_fidelity_region_metrics], index = [0])
            aux_decode_neighbour_fidelity_df = pd.DataFrame([decode_neighbour_fidelity_metrics], index = [0])
            for df in [aux_decode_real_perf_df, aux_decode_real_xai_df, aux_decode_sobol_xai_df, aux_decode_fidelity_region_df, aux_decode_neighbour_fidelity_df]:
                df.insert(0, 'dataset', ds_name)
                df.insert(1, 'model', model_name)
                df.insert(2, 'surrogate', 'decode optimised')

            # concatenating the results to the main dataframes
            decode_real_perf_df = pd.concat([decode_real_perf_df, aux_decode_real_perf_df], ignore_index = True)
            decode_real_xai_df = pd.concat([decode_real_xai_df, aux_decode_real_xai_df], ignore_index = True)
            decode_sobol_xai_df = pd.concat([decode_sobol_xai_df, aux_decode_sobol_xai_df], ignore_index = True)
            decode_fidelity_region_df = pd.concat([decode_fidelity_region_df, aux_decode_fidelity_region_df], ignore_index = True)
            decode_neighbour_fidelity_df = pd.concat([decode_neighbour_fidelity_df, aux_decode_neighbour_fidelity_df], ignore_index = True)

            # Save the results to CSV files
            decode_real_perf_df.to_csv(os.path.join(results_path, 'decode_real_perf_metrics.csv'), index = False)
            decode_real_xai_df.to_csv(os.path.join(results_path, 'decode_real_xai_metrics.csv'), index = False)
            decode_sobol_xai_df.to_csv(os.path.join(results_path, 'decode_sobol_xai_metrics.csv'), index = False)
            decode_neighbour_fidelity_df.to_csv(os.path.join(results_path, 'decode_neighbour_fidelity_metrics.csv'), index = False)
            decode_fidelity_region_df.to_csv(os.path.join(results_path, 'decode_fidelity_region_metrics.csv'), index = False)

            logger.info(f"Completed tests for dataset {ds_name} and model {model_name}. Results saved to {results_path}.")