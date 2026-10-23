"""
    Testing a pruned decode optimised tree!
"""


import numpy as np
import os
import pandas as pd
import argparse
import tqdm
from munch import Munch
import yaml 
import multiprocessing as mp
import traceback
import time
from decode_comparison.utils import load_configs, get_logger, load_ds_info, load_processed_data, load_scaler, scale_data, base_bb_models, load_bb_model, load_decode_hyperparams
from decode_comparison.tree_surrogates.fit_surrogates import fit_model, extract_complexity_info
from sklearn.metrics import cohen_kappa_score
from decode_comparison.eval import multiple_zone_fidelity_test, neighbour_fidelity_test, performance_test, xai_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", '--model', help = "Model to test", default = 'all')
    return parser.parse_args()


#######################################################################################
############################ FUNCTIONS TO PREVENT TIMEOUTS ############################
#######################################################################################

def _run_method(method, args, kwargs, connection):
    try:
        result = method(*args, **kwargs)
        connection.send(("success", result))
    except Exception:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()

def run_with_timeout(method, *args, timeout=300, **kwargs):
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_run_method,
        args=(method, args, kwargs, child),
    )

    start = time.perf_counter()
    process.start()
    child.close()

    try:
        if parent.poll(timeout):
            status, value = parent.recv()
            process.join()
            return status, value, time.perf_counter() - start

        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        return "timeout", None, f"Incomplete ({timeout} seconds)"
    finally:
        parent.close()

#######################################################################################

configs = load_configs()

# Set a timeout of 10 mins for surrogate model fitting
TIMEOUT = 600
    

if __name__ == '__main__':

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

    results_path = os.path.join(configs.folders.results, 'pruned_decode')
    os.makedirs(results_path, exist_ok = True)


    # Initialize different results instances
    real_perf_metrics_df = pd.DataFrame()
    real_perf_metrics_df = pd.DataFrame()
    real_xai_metrics_df = pd.DataFrame()
    sobol_xai_metrics_df = pd.DataFrame()
    neighbour_fid_metrics_df = pd.DataFrame()
    zone_fid_metrics_df = pd.DataFrame()
    complexity_metrics_df = pd.DataFrame()

    timeout_counter, error_counter = dict(), dict()
    for model in  base_models.keys():
        timeout_counter[model] = dict()
        error_counter[model] = dict()
        for max_depth in [5, 7]:
            surr_model_name = f'pruned_decode_{max_depth}'
            timeout_counter[model][surr_model_name] = 0
            error_counter[model][surr_model_name] = 0

    for ds_name in tqdm.tqdm(ds_list, desc = 'Testing the framework for the datasets'):

        # load the data + dataset info + scaler
        _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
        ess_ds = np.load(os.path.join(configs.folders.data, ds_name, 'ess_decode_dataset.npy'), allow_pickle = True)
        sobol_ds = np.load(os.path.join(configs.folders.data, ds_name, 'sobol_test_dataset.npy'), allow_pickle = True)
        ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
        scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)

        # scale the inputs
        trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)
        testX_scaled = scale_data(testX, scaler = scaler, ds_info = ds_info)
        ess_ds_scaled = scale_data(ess_ds, scaler = scaler, ds_info = ds_info)
        sobol_ds_scaled = scale_data(sobol_ds, scaler = scaler, ds_info = ds_info)

        # Categorical feature mask (for future use)
        cat_feature_mask = np.asarray(ds_info.feature_types) == "C"

        for model_name in tqdm.tqdm(base_models.keys(), desc = 'Testing the framework for the models', leave = False):           

            ##########################################################
            ####################### BLACK-BOX ########################
            ##########################################################

            bb_model = load_bb_model(model_name = model_name, ds_name = ds_name, model_path = configs.folders.models)
            bb_model_train_preds = bb_model.predict(trainX_scaled)
            bb_model_test_preds = bb_model.predict(testX_scaled)
            bb_model_ess_preds = bb_model.predict(ess_ds_scaled)
            bb_model_sobol_preds = bb_model.predict(sobol_ds_scaled)


            ####################################################################
            ################### DIFFERENT SURROGATE FITTING ####################
            ####################################################################

            # Choosing decode variations' datasets to be trained on
            trainX_aux = ess_ds
            trainY_aux = bb_model_ess_preds

            # Defining the hyperparameters for the surrogate model representations
            method_hyperparams = load_decode_hyperparams(configs, ds_name = ds_name, model_name = model_name)               

            surr_model_name_aux = 'decode_optimised'
            # fit the surrogate model, but with a timeout
            status, result, et = run_with_timeout(fit_model,
                                                    model_name = 'decode_optimised',
                                                    bb_model = bb_model,
                                                    trainX = trainX_aux,
                                                    trainY = trainY_aux,
                                                    scaler = scaler,
                                                    ds_info = ds_info,
                                                    seed = configs.general.seed,
                                                    method_hyperparams = method_hyperparams,
                                                    dt_hyperparams = None) 
            if status == 'timeout':
                timeout_counter[model_name][surr_model_name] += 1
                logger.warning(f"Timeout occurred while fitting {surr_model_name} for dataset {ds_name} and model {model_name}. Skipping this surrogate model.")
                continue
            elif status == 'error':
                error_counter[model_name][surr_model_name] += 1
                logger.error(f"Error occurred while fitting {surr_model_name} for dataset {ds_name} and model {model_name}. Error: {result}")
                continue
            else:
                try:
                    decode = result

                    ####################################################################
                    #################### DECODE OPTIMISED RESULTS ######################
                    ####################################################################

                    # make predictions
                    real_surr_preds = decode.predict(testX)
                    sobol_surr_preds = decode.predict(sobol_ds)

                    # running the different tests
                    real_perf_metrics = performance_test(y_true = testY, y_pred = real_surr_preds)
                    real_xai_metrics = xai_test(y_true = testY, y_pred = bb_model_test_preds, surr_pred = real_surr_preds, n_classes = ds_info.n_classes)
                    sobol_xai_metrics = xai_test(y_true = bb_model_sobol_preds, y_pred = bb_model_sobol_preds, surr_pred = sobol_surr_preds, n_classes = ds_info.n_classes)
                    neighbour_fid_metrics = neighbour_fidelity_test(synth_ds = sobol_ds, 
                                                                    scaler = scaler,
                                                                    synth_bb_preds = bb_model_sobol_preds,
                                                                    synth_surrogate_preds = sobol_surr_preds,
                                                                    ds_info = ds_info,
                                                                    cat_feature_mask = cat_feature_mask,
                                                                    min_proportion = 0.2,
                                                                    n_neighbors = 10)
                    zone_fid_metrics = multiple_zone_fidelity_test(real_ds = trainX,
                                                                    synth_ds = sobol_ds,
                                                                    synth_bb_preds = bb_model_sobol_preds,
                                                                    synth_surrogate_preds = sobol_surr_preds,
                                                                    ds_info = ds_info,
                                                                    cat_feature_mask = cat_feature_mask,
                                                                    scaler = scaler)                    
                    # extracting complexity information
                    complexity_info_dict = extract_complexity_info(surr_model_name = 'decode_optimised', surr_model = decode)

                    # Results to df
                    aux_real_perf_metrics_df = pd.DataFrame([real_perf_metrics], index = [0])
                    aux_real_perf_metrics_df['et'] = et
                    aux_real_xai_metrics_df = pd.DataFrame([real_xai_metrics], index = [0])
                    aux_sobol_xai_metrics_df = pd.DataFrame([sobol_xai_metrics], index = [0])
                    aux_neighbour_fid_metrics_df = pd.DataFrame([neighbour_fid_metrics], index = [0])
                    aux_zone_fid_metrics_df = pd.DataFrame([zone_fid_metrics], index = [0])
                    aux_complexity_metrics_df = pd.DataFrame([complexity_info_dict], index = [0])
                    for df in [aux_real_perf_metrics_df, aux_real_xai_metrics_df, aux_sobol_xai_metrics_df, aux_neighbour_fid_metrics_df, aux_zone_fid_metrics_df, aux_complexity_metrics_df]:
                        df.insert(0, 'dataset', ds_name)
                        df.insert(1, 'model', model_name)
                        df.insert(2, 'surrogate', 'decode_optimised')

                    # Concatenating the results to the main dataframes
                    real_perf_metrics_df = pd.concat([real_perf_metrics_df, aux_real_perf_metrics_df], ignore_index = True)
                    real_xai_metrics_df = pd.concat([real_xai_metrics_df, aux_real_xai_metrics_df], ignore_index = True)
                    sobol_xai_metrics_df = pd.concat([sobol_xai_metrics_df, aux_sobol_xai_metrics_df], ignore_index = True)
                    neighbour_fid_metrics_df = pd.concat([neighbour_fid_metrics_df, aux_neighbour_fid_metrics_df], ignore_index = True)
                    zone_fid_metrics_df = pd.concat([zone_fid_metrics_df, aux_zone_fid_metrics_df], ignore_index = True)
                    complexity_metrics_df = pd.concat([complexity_metrics_df, aux_complexity_metrics_df], ignore_index = True)
                    # Storing the dataframes
                    real_perf_metrics_df.to_csv(os.path.join(results_path, 'real_perf_metrics.csv'), index = False)
                    real_xai_metrics_df.to_csv(os.path.join(results_path, 'real_xai_metrics.csv'), index = False)
                    sobol_xai_metrics_df.to_csv(os.path.join(results_path, 'sobol_xai_metrics.csv'), index = False)
                    neighbour_fid_metrics_df.to_csv(os.path.join(results_path, 'neighbour_fid_metrics.csv'), index = False)
                    zone_fid_metrics_df.to_csv(os.path.join(results_path, 'zone_fid_metrics.csv'), index = False)
                    complexity_metrics_df.to_csv(os.path.join(results_path, 'complexity_metrics.csv'), index = False)

                    logger.info(f"Successfully fitted and evaluated surrogate model decode_optimised for dataset {ds_name} and model {model_name}.")

                    ####################################################################
                    ##################### DECODE PRUNED VERSIONS #######################
                    ####################################################################

                    for max_depth in [5, 7]:

                        surr_model_name_aux = f'pruned_decode_{max_depth}'
                        
                        ### PRUNING THE TREE
                        pruned_decode = decode.prune_tree(by = 'depth', threshold = max_depth)
                        # make predictions
                        real_surr_preds = pruned_decode.predict(testX)
                        sobol_surr_preds = pruned_decode.predict(sobol_ds)

                        # running the different tests
                        real_perf_metrics = performance_test(y_true = testY, y_pred = real_surr_preds)
                        real_xai_metrics = xai_test(y_true = testY, y_pred = bb_model_test_preds, surr_pred = real_surr_preds, n_classes = ds_info.n_classes)
                        sobol_xai_metrics = xai_test(y_true = bb_model_sobol_preds, y_pred = bb_model_sobol_preds, surr_pred = sobol_surr_preds, n_classes = ds_info.n_classes)
                        neighbour_fid_metrics = neighbour_fidelity_test(synth_ds = sobol_ds, 
                                                                        scaler = scaler,
                                                                        synth_bb_preds = bb_model_sobol_preds,
                                                                        synth_surrogate_preds = sobol_surr_preds,
                                                                        ds_info = ds_info,
                                                                        cat_feature_mask = cat_feature_mask,
                                                                        min_proportion = 0.2,
                                                                        n_neighbors = 10)
                        zone_fid_metrics = multiple_zone_fidelity_test(real_ds = trainX,
                                                                        synth_ds = sobol_ds,
                                                                        synth_bb_preds = bb_model_sobol_preds,
                                                                        synth_surrogate_preds = sobol_surr_preds,
                                                                        ds_info = ds_info,
                                                                        cat_feature_mask = cat_feature_mask,
                                                                        scaler = scaler)

                        # extracting complexity information
                        complexity_info_dict = extract_complexity_info(surr_model_name = 'decode_optimised', surr_model = pruned_decode)

                        # Results to df
                        aux_real_perf_metrics_df = pd.DataFrame([real_perf_metrics], index = [0])
                        aux_real_perf_metrics_df['et'] = et
                        aux_real_xai_metrics_df = pd.DataFrame([real_xai_metrics], index = [0])
                        aux_sobol_xai_metrics_df = pd.DataFrame([sobol_xai_metrics], index = [0])
                        aux_neighbour_fid_metrics_df = pd.DataFrame([neighbour_fid_metrics], index = [0])
                        aux_zone_fid_metrics_df = pd.DataFrame([zone_fid_metrics], index = [0])
                        aux_complexity_metrics_df = pd.DataFrame([complexity_info_dict], index = [0])
                        for df in [aux_real_perf_metrics_df, aux_real_xai_metrics_df, aux_sobol_xai_metrics_df, aux_neighbour_fid_metrics_df, aux_zone_fid_metrics_df, aux_complexity_metrics_df]:
                            df.insert(0, 'dataset', ds_name)
                            df.insert(1, 'model', model_name)
                            df.insert(2, 'surrogate', surr_model_name_aux)

                        # Concatenating the results to the main dataframes
                        real_perf_metrics_df = pd.concat([real_perf_metrics_df, aux_real_perf_metrics_df], ignore_index = True)
                        real_xai_metrics_df = pd.concat([real_xai_metrics_df, aux_real_xai_metrics_df], ignore_index = True)
                        sobol_xai_metrics_df = pd.concat([sobol_xai_metrics_df, aux_sobol_xai_metrics_df], ignore_index = True)
                        neighbour_fid_metrics_df = pd.concat([neighbour_fid_metrics_df, aux_neighbour_fid_metrics_df], ignore_index = True)
                        zone_fid_metrics_df = pd.concat([zone_fid_metrics_df, aux_zone_fid_metrics_df], ignore_index = True)
                        complexity_metrics_df = pd.concat([complexity_metrics_df, aux_complexity_metrics_df], ignore_index = True)
                        # Storing the dataframes
                        real_perf_metrics_df.to_csv(os.path.join(results_path, 'real_perf_metrics.csv'), index = False)
                        real_xai_metrics_df.to_csv(os.path.join(results_path, 'real_xai_metrics.csv'), index = False)
                        sobol_xai_metrics_df.to_csv(os.path.join(results_path, 'sobol_xai_metrics.csv'), index = False)
                        neighbour_fid_metrics_df.to_csv(os.path.join(results_path, 'neighbour_fid_metrics.csv'), index = False)
                        zone_fid_metrics_df.to_csv(os.path.join(results_path, 'zone_fid_metrics.csv'), index = False)
                        complexity_metrics_df.to_csv(os.path.join(results_path, 'complexity_metrics.csv'), index = False)

                        logger.info(f"Successfully fitted and evaluated surrogate model {surr_model_name_aux} for dataset {ds_name} and model {model_name}.")

                except Exception as e:
                    logger.error(f"Error occurred while retrieving the fitted surrogate model {surr_model_name_aux} for dataset {ds_name} and model {model_name}. Error: {e}")
                    continue

    # Store the timeout and error counts in json
    import json
    with open(os.path.join(results_path, 'timeout_counts.json'), 'w') as f:
        json.dump(timeout_counter, f, indent = 4)
    with open(os.path.join(results_path, 'error_counts.json'), 'w') as f:
        json.dump(error_counter, f, indent = 4)
                        