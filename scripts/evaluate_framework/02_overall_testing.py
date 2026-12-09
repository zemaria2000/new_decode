"""
    Final testing which accounts for every surrogate model to be tested!!!
"""


import numpy as np
import os
import sys
import pandas as pd
import argparse
import tqdm
from munch import Munch
import yaml
import multiprocessing as mp
import traceback
import time
import joblib
import json
from decode_comparison.utils import (
    load_configs,
    get_logger,
    load_ds_info,
    load_processed_data,
    scale_data,
    load_bb_model,
    load_decode_hyperparams,
    handle_args,
    set_global_seed,
    transform_synth_datasets,
    batch_predict,
    get_or_predict,
    load_scaler,
    file_lock,
    reset_csv,
    upsert_csv_rows,
    csv_has_row,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.tree_surrogates.fit_surrogates import fit_model, extract_complexity_info
from decode_comparison.eval import compute_boundary_indices, compute_zone_groups, multiple_zone_fidelity_test, neighbour_fidelity_test, performance_test, xai_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("-su", "--surrogate", nargs = "+", help = "Whether to use a specific surrogate model or all", default = ['all'], type = str)
    parser.add_argument("-o", "--overwrite", action = "store_true", help = "Whether to overwrite existing results or not. If true, results are overwritten. If false, results are appended and any duplicates are removed")
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip (dataset, model, surrogate) combinations that already exist in real_perf_metrics.csv")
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
        df = pd.DataFrame()
    return df

def save_counters(counters: dict, json_path: str):
    """Atomically persist counters to disk (caller should hold file_lock when concurrent)."""
    safe_makedirs(os.path.dirname(os.path.abspath(json_path)))
    tmp_path = f"{json_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(counters, f, indent = 4)
    os.replace(tmp_path, json_path)


def _ensure_counter_schema(counters: dict, models: list, surrogates: list) -> dict:
    all_surrogates = list(surrogates) + [f"decode_opt_pruned_{depth}" for depth in [3, 5, 7]]
    counters.setdefault("details", {})
    for counter_type in ["timeout", "error"]:
        counters.setdefault(counter_type, {})
        counters["details"].setdefault(counter_type, {})
        for model in models:
            counters[counter_type].setdefault(model, {})
            counters["details"][counter_type].setdefault(model, {})
            for surrogate in all_surrogates:
                counters[counter_type][model].setdefault(surrogate, 0)
                tracked = counters["details"][counter_type][model].setdefault(surrogate, [])
                counters["details"][counter_type][model][surrogate] = sorted(set(tracked))
    return counters


def handle_counters(json_path: str, overwrite_flag: bool, models: list, surrogates: list, logger):
    """
    Load existing counters or create new ones under a process-safe file lock.
    """
    with file_lock(f"{json_path}.lock"):
        if not overwrite_flag and os.path.exists(json_path):
            logger.info(f"Loading existing counters from {json_path}.")
            with open(json_path, "r") as f:
                counters = json.load(f)
            if "details" not in counters:
                logger.warning(f"Loaded legacy counters from {json_path} without per-dataset details; preserving existing counts and tracking datasets from this run onward.")
        else:
            logger.info(f"Creating new counters at {json_path}.")
            counters = {
                "timeout": {},
                "error": {},
                "details": {
                    "timeout": {},
                    "error": {}
                }
            }
        counters = _ensure_counter_schema(counters, models = models, surrogates = surrogates)
        save_counters(counters, json_path)
    return counters


def update_counters(counters: dict, json_path: str, dataset: str, model: str, surrogates: list, status: str):
    """
    Concurrency-safe update of timeout/error counters for a given (dataset, model, surrogate).
    Reloads the latest counters.json under a file lock before applying changes so parallel
    workers never clobber one another.
    """
    if status not in ("success", "timeout", "error"):
        raise ValueError(f"Unsupported counter status: {status}")

    with file_lock(f"{json_path}.lock"):
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                disk_counters = json.load(f)
        else:
            disk_counters = counters

        disk_counters.setdefault("details", {})
        for counter_type in ("timeout", "error"):
            disk_counters.setdefault(counter_type, {}).setdefault(model, {})
            disk_counters["details"].setdefault(counter_type, {}).setdefault(model, {})

        for surr in surrogates:
            for counter_type in ("timeout", "error"):
                disk_counters[counter_type][model].setdefault(surr, 0)
                tracked = disk_counters["details"][counter_type][model].setdefault(surr, [])
                was_present = dataset in tracked
                should_be_present = (status == counter_type)

                if should_be_present and not was_present:
                    tracked.append(dataset)
                    tracked.sort()
                    disk_counters[counter_type][model][surr] += 1
                elif was_present and not should_be_present:
                    tracked.remove(dataset)
                    disk_counters[counter_type][model][surr] = max(0, disk_counters[counter_type][model][surr] - 1)

        save_counters(disk_counters, json_path)
        counters.clear()
        counters.update(disk_counters)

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
            try:
                status, value = parent.recv()
            except EOFError:
                process.join(timeout = 1)
                status = 'error'
                value = f"Worker closed the pipe before sending a result (exitcode={process.exitcode})"
                return status, value, time.perf_counter() - start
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

# Creating a set of COMPARABLE HYPERPARAMETERS per each individual method
DT_HYPERPARAMS = dict(
    max_depth = 7,
    # max_leaf_nodes = 32,
    criterion = 'log_loss', 
    # random_state = args.seed
)
DECODE_HYPERPARAMS = dict(
    max_depth = 7,
    criterium = ('log_loss', 'brier'),
    adaptive = True,
    # use_logging = False
)
TREPAN_HYPERPARAMS = dict( 
    max_depth = 7,
    max_internal_nodes = 127,   # Depth 7 (internal do not account for the leaves, so 2^7 - 1 = 127)
    delta = 0.05,
    min_sample = 1000,
    criterion = 'gain_ratio',
    max_thresholds_per_feature = 64,
)
PRELIM_HYPERPARAMS = dict(
    proba = False
)
ALPA_HYPERPARAMS = dict(
    strategy = 'valley_valley',
    # random_state = args.seed
)
BAT_HYPERPARAMS = dict(
    max_depth = 7,
    # max_leaves = 32,
    ns = 100,
    smear_probability = 0.25,
    selection = 'teacher_original',
    on_sampling_failure = 'leaf',
    min_original_leaf = 1
)
overall_hyperparams = {'dt':        DT_HYPERPARAMS, 
                       'decode':    DECODE_HYPERPARAMS, 
                       'trepan':    TREPAN_HYPERPARAMS, 
                       'prelim':    PRELIM_HYPERPARAMS, 
                       'alpa':      ALPA_HYPERPARAMS, 
                       'bat':       BAT_HYPERPARAMS}

def build_balanced_hyperparams(surr_model_name: str, base_hyperparams: dict, n_ess: int, n_train: int) -> dict:
    """
    Return a copy of the surrogate's hyperparameters calibrated to match DECODE's
    ESS sample budget (`n_ess`: 1k / 5k / 25k / 250k for 2D / 3D / 4D / 5D+ under
    configs.yaml) in terms of generated synthetic samples. Leaves `dt` and `decode*`
    untouched.
    """
    params = dict(base_hyperparams)

    if 'prelim' in surr_model_name:
        # Global pool: generate exactly n_ess synthetic samples on top of trainX
        params['new_size'] = int(n_train + n_ess)

    elif surr_model_name == 'trepan':
        # Per-node sampling across up to (2 * max_internal_nodes + 1) nodes (255 at depth 7).
        # Floor at 60 (> required_sample_size(eps=0.05, delta=0.05) = 52) so purity stopping works.
        max_nodes = 2 * int(params.get('max_internal_nodes', 127)) + 1
        min_sample = max(60, int(round(n_ess / max_nodes)))
        params['min_sample'] = min_sample
        params['max_queries_per_node'] = min_sample

    elif surr_model_name == 'bat':
        # Per-node smeared sampling across up to min(2^(max_depth+1) - 1, 2*n_train - 1) nodes.
        max_depth = int(params.get('max_depth', 7))
        max_nodes = min((1 << (max_depth + 1)) - 1, max(1, 2 * n_train - 1))
        ns = int(round(n_ess / max_nodes))
        params['ns'] = max(20, min(2000, ns))

    elif surr_model_name == 'alpa':
        # Geometric 6-point grid [0, 1/16, 1/8, 1/4, 1/2, 1] * rho_max:
        # sum(fractions) = 31/16 = 1.9375 -> total synthetic samples across the search
        # grid matches n_ess (with the largest candidate reaching ~51.6% of n_ess).
        n_tr_oracle = max(1, (2 * n_train) // 3)
        fractions = (0.0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
        rho_max = n_ess / (sum(fractions) * n_tr_oracle)
        params['rho_values'] = tuple(f * rho_max for f in fractions)

    return params

# Other important definitions

# Set a timeout of 10 mins for surrogate model fitting
TIMEOUT = 600
    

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

    results_path = os.path.join(configs.folders.results, 'comparative_testing', f"seed_{args.seed}")
    safe_makedirs(results_path)

    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = Munch.fromDict(yaml.safe_load(file))

    # CSV paths (updated atomically under file lock so parallel workers never clobber rows)
    real_perf_csv = os.path.join(results_path, 'real_perf_metrics.csv')
    real_xai_csv = os.path.join(results_path, 'real_xai_metrics.csv')
    sobol_xai_csv = os.path.join(results_path, 'sobol_xai_metrics.csv')
    neighbour_fid_csv = os.path.join(results_path, 'neighbour_fid_metrics.csv')
    zone_fid_csv = os.path.join(results_path, 'zone_fid_metrics.csv')
    complexity_csv = os.path.join(results_path, 'complexity_metrics.csv')

    if args.overwrite:
        for csv_path in (real_perf_csv, real_xai_csv, sobol_xai_csv, neighbour_fid_csv, zone_fid_csv, complexity_csv):
            reset_csv(csv_path)

    counters_path = os.path.join(results_path, 'counters.json')
    counters = handle_counters(json_path = counters_path,
                               overwrite_flag = args.overwrite,
                               models = args.model,
                               surrogates = args.surrogate,
                               logger = logger)

    def _surrogate_is_done(ds_name: str, model_name: str, surr_model_name: str) -> bool:
        required = [surr_model_name]
        if surr_model_name == 'decode_opt':
            required += [f"decode_opt_pruned_{depth}" for depth in [3, 5]]
        return all(
            csv_has_row(real_perf_csv, {"dataset": ds_name, "model": model_name, "surrogate": s})
            for s in required
        )

    failed_datasets = []
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Testing the framework for the datasets'):

        if args.skip_existing and not args.overwrite:
            all_done = all(
                _surrogate_is_done(ds_name, m, s)
                for m in args.model
                for s in args.surrogate
            )
            if all_done:
                logger.info(f"All comparative testing results already exist for dataset {ds_name} (seed {args.seed}); skipping.")
                continue

        ######################################################################
        ########################## LOAD DATA + INFO ##########################
        ######################################################################

        ae = None
        decoder = None
        require_encoding = ds_name in require_encoding_ds_list
        try:
            # 1. real data
            _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            # 2. ess fit dataset
            ess_fit_dataset_aux = np.load(os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", 'ess_fit_dataset.npy'), allow_pickle = True)
            # 3. Sobol dataset
            sobol_dataset_aux = np.load(os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", 'sobol_dataset.npy'), allow_pickle = True)

            # scaler + ds_info
            scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)

            # Transforming the expanded sets
            if require_encoding:
                from keras.models import load_model
                ae = load_model(os.path.join(configs.folders.models, ds_name, f"seed_{args.seed}", 'autoencoder.keras'))
                decoder = ae.get_layer('decoder')
            ess_fit_dataset = transform_synth_datasets(synth_set = ess_fit_dataset_aux,
                                                       ds_info = ds_info,
                                                       scaler = scaler,
                                                       decoder = decoder,
                                                       require_encoding = require_encoding)
            sobol_dataset = transform_synth_datasets(synth_set = sobol_dataset_aux,
                                                     ds_info = ds_info,
                                                     scaler = scaler,
                                                     decoder = decoder,
                                                     require_encoding = require_encoding)

            # Scaling the datasets (ess_fit_dataset_scaled is used for black-box predictions; DECODE itself fits on unscaled ess_fit_dataset)
            trainX_scaled, testX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info), scale_data(testX, scaler = scaler, ds_info = ds_info)
            sobol_dataset_scaled = scale_data(sobol_dataset, scaler = scaler, ds_info = ds_info)
            ess_fit_dataset_scaled = scale_data(ess_fit_dataset, scaler = scaler, ds_info = ds_info)

            # Categorical feature mask (for future use)
            cat_feature_mask = np.asarray(ds_info.feature_types) == "C"

            # Precompute distance-based Sobol zone groups once per dataset
            zone_groups = compute_zone_groups(
                real_ds = trainX,
                synth_ds = sobol_dataset,
                ds_info = ds_info,
                scaler = scaler,
                cat_feature_mask = cat_feature_mask,
            )
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error loading/preparing dataset {ds_name} for comparative testing: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
            continue
        finally:
            if ae is not None:
                del ae
            if decoder is not None:
                del decoder
            if require_encoding:
                import keras
                keras.backend.clear_session()

        ds_model_success = 0
        for model_name in tqdm.tqdm(args.model, desc = 'Testing the framework for the models', leave = False):

            if args.skip_existing and not args.overwrite:
                pending_surrogates = [s for s in args.surrogate if not _surrogate_is_done(ds_name, model_name, s)]
                if not pending_surrogates:
                    logger.info(f"All surrogates already evaluated for dataset={ds_name}, model={model_name}; skipping.")
                    ds_model_success += 1
                    continue
            else:
                pending_surrogates = list(args.surrogate)

            ######################################################################
            ######################### LOAD MODEL + PREDS #########################
            ######################################################################

            try:
                bb_model = load_bb_model(ds_name = ds_name, model_name = model_name, seed = args.seed, model_path = configs.folders.models)
                data_dir = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}")
                bb_model_train_preds = get_or_predict(model = bb_model,
                                                      model_name = model_name,
                                                      X = trainX_scaled,
                                                      npz_path = os.path.join(data_dir, "train_preds.npz"),
                                                      proba = False,
                                                      batch_size = 5000,
                                                      logger = logger)
                bb_model_test_preds = get_or_predict(model = bb_model,
                                                     model_name = model_name,
                                                     X = testX_scaled,
                                                     npz_path = os.path.join(data_dir, "test_preds.npz"),
                                                     proba = False,
                                                     batch_size = 5000,
                                                     logger = logger)
                # NOTE: Sobol and ESS preds reuse cached probabilities when available, which DECODE also consumes directly
                bb_model_sobol_probs = get_or_predict(model = bb_model,
                                                      model_name = model_name,
                                                      X = sobol_dataset_scaled,
                                                      npz_path = os.path.join(data_dir, "sobol_probs.npz"),
                                                      proba = True,
                                                      batch_size = 5000,
                                                      logger = logger)
                bb_model_ess_probs = get_or_predict(model = bb_model,
                                                     model_name = model_name,
                                                     X = ess_fit_dataset_scaled,
                                                     npz_path = os.path.join(data_dir, "ess_fit_probs.npz"),
                                                     proba = True,
                                                     batch_size = 5000,
                                                     logger = logger)
                bb_model_sobol_preds = np.argmax(bb_model_sobol_probs, axis = 1)
                bb_model_ess_preds = np.argmax(bb_model_ess_probs, axis = 1)

                # Precompute boundary sample indices once per (dataset, black-box model)
                boundary_idx = compute_boundary_indices(
                    synth_ds = sobol_dataset,
                    scaler = scaler,
                    synth_bb_preds = bb_model_sobol_preds,
                    ds_info = ds_info,
                    cat_feature_mask = cat_feature_mask,
                    min_proportion = 0.2,
                    n_neighbors = 10,
                )
            except Exception as e:
                logger.exception(f"Error loading/preparing black-box model {model_name} for dataset {ds_name}: {e}")
                record_pipeline_failure(
                    script_name = os.path.basename(__file__),
                    seed = args.seed,
                    dataset = ds_name,
                    model = model_name,
                    error = repr(e),
                )
                continue

            ds_model_success += 1

            ####################################################################
            ################### DIFFERENT SURROGATE FITTING ####################
            ####################################################################

            for surr_model_name in tqdm.tqdm(pending_surrogates, desc = 'Fitting surrogate models', leave = False):

                # Choosing decode variations' datasets to be trained on
                if 'decode' in surr_model_name:
                    trainX_aux = ess_fit_dataset
                    trainY_aux = bb_model_ess_preds
                    bb_preds_aux = bb_model_ess_preds
                    bb_probs_aux = bb_model_ess_probs
                else:
                    trainX_aux = trainX
                    trainY_aux = trainY
                    bb_preds_aux = bb_model_train_preds
                    bb_probs_aux = None  # Not needed for non-DECODE models

                # Defining the hyperparameters for the surrogate model representations
                n_ess = ess_fit_dataset.shape[0]
                n_train = trainX.shape[0]
                if surr_model_name in ['decode_opt', 'decode_unl']:
                    method_hyperparams = load_decode_hyperparams(configs, ds_name = ds_name, seed = args.seed, model_name = model_name)               
                    if surr_model_name == 'decode_unl':
                        # Let DECODE simply build until no further split is achievable!
                        method_hyperparams.max_depth = 25
                        method_hyperparams.imp_threshold = 1e-8
                        method_hyperparams.min_impurity_decrease = 1e-8
                        method_hyperparams.min_samples_split = 2
                elif 'prelim' in surr_model_name:
                    surr_model_name_aux, sampler = surr_model_name.split('_')
                    method_hyperparams = build_balanced_hyperparams(surr_model_name, overall_hyperparams[surr_model_name_aux], n_ess = n_ess, n_train = n_train)
                    method_hyperparams['gen_name'] = sampler
                elif surr_model_name in ['trepan', 'bat', 'alpa']:
                    method_hyperparams = build_balanced_hyperparams(surr_model_name, overall_hyperparams[surr_model_name], n_ess = n_ess, n_train = n_train)
                else:
                    method_hyperparams = overall_hyperparams[surr_model_name]

                # fit the surrogate model, but with a timeout
                status, result, _ = run_with_timeout(fit_model,
                                                      model_name = surr_model_name,
                                                      bb_model = bb_model,
                                                      trainX = trainX_aux,
                                                      trainY = trainY_aux,
                                                      bb_model_preds = bb_preds_aux,
                                                      bb_model_probs = bb_probs_aux,
                                                      scaler = scaler,
                                                      ds_info = ds_info,
                                                      seed = args.seed,
                                                      method_hyperparams = method_hyperparams,
                                                      dt_hyperparams = overall_hyperparams['dt'],
                                                      timeout = TIMEOUT) 
                affected_surrogates = [surr_model_name] + (
                    [f"decode_opt_pruned_{depth}" for depth in [3, 5, 7]] if surr_model_name == 'decode_opt' else []
                )
                if status == 'timeout':
                    update_counters(counters, counters_path, ds_name, model_name, affected_surrogates, 'timeout')
                    logger.warning(f"Timeout occurred while fitting {surr_model_name} for dataset {ds_name} and model {model_name}. Skipping this surrogate model.")
                    continue
                elif status == 'error':
                    update_counters(counters, counters_path, ds_name, model_name, affected_surrogates, 'error')
                    logger.error(f"Error occurred while fitting {surr_model_name} for dataset {ds_name} and model {model_name}. Error: {result}")
                    continue
                else:
                    try:
                        # make predictions
                        surr_model, fit_time = result
                        if surr_model_name in ['dt', 'decode', 'decode_unl', 'decode_opt']:
                            real_surr_preds = batch_predict(model = surr_model, X = testX, batch_size = 5000)
                            sobol_surr_preds = batch_predict(model = surr_model, X = sobol_dataset, batch_size = 5000)
                        else:
                            real_surr_preds = batch_predict(model = surr_model, X = testX_scaled, batch_size = 5000)
                            sobol_surr_preds = batch_predict(model = surr_model, X = sobol_dataset_scaled, batch_size = 5000)
                        
                        # running the different tests
                        real_perf_metrics = performance_test(y_true = testY, y_pred = real_surr_preds)
                        real_xai_metrics = xai_test(y_true = testY, y_pred = bb_model_test_preds, surr_pred = real_surr_preds, n_classes = ds_info.n_classes)
                        sobol_xai_metrics = xai_test(y_true = bb_model_sobol_preds, y_pred = bb_model_sobol_preds, surr_pred = sobol_surr_preds, n_classes = ds_info.n_classes)
                        neighbour_fid_metrics = neighbour_fidelity_test(synth_ds = sobol_dataset, 
                                                                       scaler = scaler,
                                                                       synth_bb_preds = bb_model_sobol_preds,
                                                                       synth_surrogate_preds = sobol_surr_preds,
                                                                       ds_info = ds_info,
                                                                       cat_feature_mask = cat_feature_mask,
                                                                       min_proportion = 0.2,
                                                                       precomputed_boundary_idx = boundary_idx,
                                                                       n_neighbors = 10)
                        zone_fid_metrics = multiple_zone_fidelity_test(real_ds = trainX,
                                                                       synth_ds = sobol_dataset,
                                                                       synth_bb_preds = bb_model_sobol_preds,
                                                                       synth_surrogate_preds = sobol_surr_preds,
                                                                       ds_info = ds_info,
                                                                       cat_feature_mask = cat_feature_mask,
                                                                       scaler = scaler,
                                                                       precomputed_zones = zone_groups)

                        # extracting complexity information
                        complexity_info_dict = extract_complexity_info(surr_model_name = surr_model_name, surr_model = surr_model)

                        # Results to df
                        aux_real_perf_metrics_df = pd.DataFrame([real_perf_metrics], index = [0])
                        aux_real_perf_metrics_df['fit_time'] = fit_time
                        aux_real_xai_metrics_df = pd.DataFrame([real_xai_metrics], index = [0])
                        aux_sobol_xai_metrics_df = pd.DataFrame([sobol_xai_metrics], index = [0])
                        aux_neighbour_fid_metrics_df = pd.DataFrame([neighbour_fid_metrics], index = [0])
                        aux_zone_fid_metrics_df = pd.DataFrame([zone_fid_metrics], index = [0])
                        aux_complexity_metrics_df = pd.DataFrame([complexity_info_dict], index = [0])
                        for df in [aux_real_perf_metrics_df, aux_real_xai_metrics_df, aux_sobol_xai_metrics_df, aux_neighbour_fid_metrics_df, aux_zone_fid_metrics_df, aux_complexity_metrics_df]:
                            df.insert(0, 'dataset', ds_name)
                            df.insert(1, 'model', model_name)
                            df.insert(2, 'surrogate', surr_model_name)

                        # Atomically upserting the results into the shared CSVs
                        upsert_csv_rows(real_perf_csv, aux_real_perf_metrics_df, subset = ["dataset", "model", "surrogate"])
                        upsert_csv_rows(real_xai_csv, aux_real_xai_metrics_df, subset = ["dataset", "model", "surrogate"])
                        upsert_csv_rows(sobol_xai_csv, aux_sobol_xai_metrics_df, subset = ["dataset", "model", "surrogate"])
                        upsert_csv_rows(neighbour_fid_csv, aux_neighbour_fid_metrics_df, subset = ["dataset", "model", "surrogate"])
                        upsert_csv_rows(zone_fid_csv, aux_zone_fid_metrics_df, subset = ["dataset", "model", "surrogate"])
                        upsert_csv_rows(complexity_csv, aux_complexity_metrics_df, subset = ["dataset", "model", "surrogate"])

                            
                        update_counters(counters, counters_path, ds_name, model_name, [surr_model_name], 'success')
                        logger.info(f"Successfully fitted and evaluated surrogate model {surr_model_name} for dataset {ds_name} and model {model_name}.")

                        ####################################################################
                        ####################### SPECIAL DECODE CASES #######################
                        ####################################################################
                        # NOTE: For decode, we will also explore decode tree pruning for depths 3, 5, and 7

                        if surr_model_name == 'decode_opt':

                            for tree_depth in [3, 5]:

                                surr_model_name_aux = f"decode_opt_pruned_{tree_depth}"
                                try:
                                    # Pruning the tree to the desired depth
                                    pruned_decode = surr_model.prune_tree(by = 'depth', threshold = tree_depth)
                                    # make predictions
                                    real_surr_preds = batch_predict(model = pruned_decode, X = testX, batch_size = 5000)
                                    sobol_surr_preds = batch_predict(model = pruned_decode, X = sobol_dataset, batch_size = 5000)

                                    # running the different tests
                                    real_perf_metrics = performance_test(y_true = testY, y_pred = real_surr_preds)
                                    real_xai_metrics = xai_test(y_true = testY, y_pred = bb_model_test_preds, surr_pred = real_surr_preds, n_classes = ds_info.n_classes)
                                    sobol_xai_metrics = xai_test(y_true = bb_model_sobol_preds, y_pred = bb_model_sobol_preds, surr_pred = sobol_surr_preds, n_classes = ds_info.n_classes)
                                    neighbour_fid_metrics = neighbour_fidelity_test(synth_ds = sobol_dataset, 
                                                                                    scaler = scaler,
                                                                                    synth_bb_preds = bb_model_sobol_preds,
                                                                                    synth_surrogate_preds = sobol_surr_preds,
                                                                                    ds_info = ds_info,
                                                                                    cat_feature_mask = cat_feature_mask,
                                                                                    min_proportion = 0.2,
                                                                                    precomputed_boundary_idx = boundary_idx,
                                                                                    n_neighbors = 10)
                                    zone_fid_metrics = multiple_zone_fidelity_test(real_ds = trainX,
                                                                                    synth_ds = sobol_dataset,
                                                                                    synth_bb_preds = bb_model_sobol_preds,
                                                                                    synth_surrogate_preds = sobol_surr_preds,
                                                                                    ds_info = ds_info,
                                                                                    cat_feature_mask = cat_feature_mask,
                                                                                    scaler = scaler,
                                                                                    precomputed_zones = zone_groups)
                                    # extracting complexity information
                                    complexity_info_dict = extract_complexity_info(surr_model_name = surr_model_name_aux, surr_model = pruned_decode)

                                    # Results to df
                                    aux_real_perf_metrics_df = pd.DataFrame([real_perf_metrics], index = [0])
                                    aux_real_perf_metrics_df['fit_time'] = fit_time
                                    aux_real_xai_metrics_df = pd.DataFrame([real_xai_metrics], index = [0])
                                    aux_sobol_xai_metrics_df = pd.DataFrame([sobol_xai_metrics], index = [0])
                                    aux_neighbour_fid_metrics_df = pd.DataFrame([neighbour_fid_metrics], index = [0])
                                    aux_zone_fid_metrics_df = pd.DataFrame([zone_fid_metrics], index = [0])
                                    aux_complexity_metrics_df = pd.DataFrame([complexity_info_dict], index = [0])
                                    for df in [aux_real_perf_metrics_df, aux_real_xai_metrics_df, aux_sobol_xai_metrics_df, aux_neighbour_fid_metrics_df, aux_zone_fid_metrics_df, aux_complexity_metrics_df]:
                                        df.insert(0, 'dataset', ds_name)
                                        df.insert(1, 'model', model_name)
                                        df.insert(2, 'surrogate', surr_model_name_aux)

                                    # Atomically upserting the results into the shared CSVs
                                    upsert_csv_rows(real_perf_csv, aux_real_perf_metrics_df, subset = ["dataset", "model", "surrogate"])
                                    upsert_csv_rows(real_xai_csv, aux_real_xai_metrics_df, subset = ["dataset", "model", "surrogate"])
                                    upsert_csv_rows(sobol_xai_csv, aux_sobol_xai_metrics_df, subset = ["dataset", "model", "surrogate"])
                                    upsert_csv_rows(neighbour_fid_csv, aux_neighbour_fid_metrics_df, subset = ["dataset", "model", "surrogate"])
                                    upsert_csv_rows(zone_fid_csv, aux_zone_fid_metrics_df, subset = ["dataset", "model", "surrogate"])
                                    upsert_csv_rows(complexity_csv, aux_complexity_metrics_df, subset = ["dataset", "model", "surrogate"])

                                    update_counters(counters, counters_path, ds_name, model_name, [surr_model_name_aux], 'success')
                                    logger.info(f"Successfully fitted and evaluated surrogate model {surr_model_name_aux} for dataset {ds_name} and model {model_name}.")
                                except Exception as e:
                                    update_counters(counters, counters_path, ds_name, model_name, [surr_model_name_aux], 'error')
                                    logger.error(f"Error occurred while evaluating pruned surrogate model {surr_model_name_aux} for dataset {ds_name} and model {model_name}. Error: {e}")
                                    continue

                    except Exception as e:
                        update_counters(counters, counters_path, ds_name, model_name, affected_surrogates, 'error')
                        logger.error(f"Error occurred while retrieving the fitted surrogate model {surr_model_name} for dataset {ds_name} and model {model_name}. Error: {e}")
                        continue

        if ds_model_success == 0 and len(args.model) > 0:
            failed_datasets.append(ds_name)

    if failed_datasets:
        logger.warning(f"Comparative testing finished with {len(failed_datasets)}/{len(args.dataset)} completely failed dataset(s): {failed_datasets}")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)
                        