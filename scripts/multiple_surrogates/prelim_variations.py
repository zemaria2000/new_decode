"""
    Script that will focus on testing the framework for a set of different surrogate modelling approaches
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
    parser.add_argument("-s", "--surrogate", help = "Surrogate model to test", default = 'all')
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

# TypeError: cannot pickle 'softdtree._softdtree.BaseSoftDecisionTreeClassifier' object - due to the fact that the softdtree library uses a custom class not compatible with multiprocessing, we need to define a function that overall builds and fits the tree all at once...
def fit_soft_tree_and_predict(trainX, trainY, **softdtree_kwargs):
    from softdtree import SoftDecisionTreeClassifier
    model = SoftDecisionTreeClassifier(**softdtree_kwargs)
    model.fit(trainX, trainY)
    return model

#######################################################################################

configs = load_configs()

# Creating a set of COMPARABLE HYPERPARAMETERS per each individual method
DT_HYPERPARAMS = dict(
    max_depth = 7,
    # max_leaf_nodes = 32,
    criterion = 'log_loss', 
    # random_state = configs.general.seed
)
DECODE_HYPERPARAMS = dict(
    max_depth = 7,
    criterium = 'log_loss',
    # use_logging = False
)
SOFTDTREE_HYPERPARAMS = dict(
    max_depth = 7,
    max_features = 1.0,
    max_epoch = 50,
    batch_size = 16,
    # random_seed = configs.general.seed
)
TREPAN_HYPERPARAMS = dict( 
    max_internal_nodes = 127,   # Depth 7 (internal do not account for the leaves, so 2^7 - 1 = 127)
    delta = 0.05,
    min_sample = 1000,
    criterion = 'gain_ratio',
)
PRELIM_HYPERPARAMS = dict(
    gen_name = 'kde',
    proba = False
)
ALPA_HYPERPARAMS = dict(
    strategy = 'valley_valley',
    # random_state = configs.general.seed
)
BAT_HYPERPARAMS = dict(
    max_depth = 7,
    # max_leaves = 32,
    ns = 100,
    smear_probability = 0.25,
    selection = 'original',
    min_original_leaf = 20
)
overall_hyperparams = {'dt':        DT_HYPERPARAMS, 
                       'decode':    DECODE_HYPERPARAMS, 
                       'softdtree': SOFTDTREE_HYPERPARAMS,   # NOTE: it is taking to much time, so it has been removed from the current analysis 
                       'trepan':    TREPAN_HYPERPARAMS, 
                       'prelim':    PRELIM_HYPERPARAMS, 
                       'alpa':      ALPA_HYPERPARAMS, 
                       'bat':       BAT_HYPERPARAMS}

# Other important definitions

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
    base_surrogate_models = ['prelim_smote', 'prelim_unif', 'prelim_gmm', 'alpa']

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
    if args.surrogate != 'all':
        if args.surrogate in base_surrogate_models:
            base_surrogate_models = [args.surrogate]
        else:
            raise ValueError(f"Surrogate model {args.surrogate} not found in the list of surrogate models to use. Please check the name and try again.")


    results_path = os.path.join(configs.folders.results, 'prelim_tests')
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
        for surr_model in base_surrogate_models:
            timeout_counter[model][surr_model] = 0
            error_counter[model][surr_model] = 0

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

            for surr_model_name in tqdm.tqdm(base_surrogate_models, desc = 'Fitting surrogate models', leave = False):

                generator = None
                if 'prelim' in surr_model_name:
                    surr_model_name_aux = surr_model_name.split('_')[0]
                    generator = surr_model_name.split('_')[1]
                else:
                    surr_model_name_aux = surr_model_name
                
                # Choosing decode variations' datasets to be trained on
                if 'decode' in surr_model_name_aux:
                    trainX_aux = ess_ds
                    trainY_aux = bb_model_ess_preds
                else:
                    trainX_aux = trainX
                    trainY_aux = bb_model_train_preds

                # Defining the hyperparameters for the surrogate model representations
                if surr_model_name_aux in ['decode_optimised', 'decode_unlimited']:
                    method_hyperparams = load_decode_hyperparams(configs, ds_name = ds_name, model_name = model_name)               
                    if surr_model_name_aux == 'decode_unlimited':
                        # Let DECODE simply build until no further split is achievable!
                        method_hyperparams.max_depth = 25
                        method_hyperparams.imp_threshold = 1e-8
                        method_hyperparams.min_impurity_decrease = 1e-8
                        method_hyperparams.min_samples_split = 2
                else:
                    method_hyperparams = overall_hyperparams[surr_model_name_aux]
                    if surr_model_name_aux == 'prelim':
                        method_hyperparams['gen_name'] = generator

                # fit the surrogate model, but with a timeout
                status, result, et = run_with_timeout(fit_model,
                                                      model_name = surr_model_name_aux,
                                                      bb_model = bb_model,
                                                      trainX = trainX_aux,
                                                      trainY = trainY_aux,
                                                      scaler = scaler,
                                                      ds_info = ds_info,
                                                      seed = configs.general.seed,
                                                      method_hyperparams = method_hyperparams,
                                                      dt_hyperparams = overall_hyperparams['dt']) 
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
                        # make predictions
                        surr_model = result
                        if surr_model_name_aux in ['dt', 'decode', 'decode_unlimited', 'decode_optimised']:
                            real_surr_preds = surr_model.predict(testX)
                            sobol_surr_preds = surr_model.predict(sobol_ds)
                        else:
                            real_surr_preds = surr_model.predict(testX_scaled)
                            sobol_surr_preds = surr_model.predict(sobol_ds_scaled)
                        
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
                        complexity_info_dict = extract_complexity_info(surr_model_name = surr_model_name_aux, surr_model = surr_model)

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
                            df.insert(2, 'surrogate', surr_model_name)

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

                        logger.info(f"Successfully fitted and evaluated surrogate model {surr_model_name} for dataset {ds_name} and model {model_name}.")

                    except Exception as e:
                        logger.error(f"Error occurred while retrieving the fitted surrogate model {surr_model_name} for dataset {ds_name} and model {model_name}. Error: {e}")
                        continue

    # Store the timeout and error counts in json
    import json
    with open(os.path.join(results_path, 'timeout_counts.json'), 'w') as f:
        json.dump(timeout_counter, f, indent = 4)
    with open(os.path.join(results_path, 'error_counts.json'), 'w') as f:
        json.dump(error_counter, f, indent = 4)
                        