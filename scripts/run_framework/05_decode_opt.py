"""
    Optimising now the DECODE method with the DECODE opt ESS dataset
"""


import numpy as np
import os
import sys
import yaml
from munch import Munch
from decode_comparison.utils import (
    load_configs,
    get_logger,
    load_ds_info,
    load_scaler,
    scale_data,
    load_bb_model,
    set_global_seed,
    handle_args,
    transform_synth_datasets,
    get_or_predict,
    record_pipeline_failure,
    safe_makedirs,
)
from decode_comparison.opt.decode_opt import OptDECODE
import tqdm
import argparse
import warnings
import keras
from keras.models import load_model
warnings.filterwarnings("ignore", module="sklearn")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)
    parser.add_argument("--skip-existing", action = "store_true", help = "Skip (dataset, model) pairs whose DECODE hyperparameters already exist")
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

    # Load additional info
    with open(os.path.join(configs.folders.data, 'require_encoding.yaml'), 'r') as file:
        require_encoding_ds_list = Munch.fromDict(yaml.safe_load(file))

    failed_datasets = []
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Optimising models for datasets'):

        if args.skip_existing:
            pending_models = [
                m for m in args.model
                if not os.path.exists(os.path.join(configs.folders.optimisations, 'decode', ds_name, f"seed_{args.seed}", m, 'hyperparams.yaml'))
            ]
            if not pending_models:
                logger.info(f"DECODE optimisations already exist for all requested models on dataset {ds_name} (seed {args.seed}); skipping.")
                continue
        else:
            pending_models = list(args.model)

        ae = None
        decoder = None
        require_encoding = ds_name in require_encoding_ds_list
        try:
            # load necessary information - dataset info, scaler, ae, bb_model, etc
            ess_opt_set_aux = np.load(os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", 'ess_opt_dataset.npy'), allow_pickle = True)
            ds_info = load_ds_info(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            if require_encoding:
                ae = load_model(os.path.join(configs.folders.models, ds_name, f"seed_{args.seed}", 'autoencoder.keras'))
                decoder = ae.get_layer('decoder')
            scaler = load_scaler(ds_name = ds_name, seed = args.seed, data_path = configs.folders.data)
            # important transformation - we need to further process the dataset if the dataset requires encoding
            ess_opt_set = transform_synth_datasets(synth_set = ess_opt_set_aux,
                                                   ds_info = ds_info,
                                                   scaler = scaler,
                                                   decoder = decoder,
                                                   require_encoding = require_encoding)
            ess_opt_set_scaled = scale_data(ess_opt_set, scaler = scaler, ds_info = ds_info)
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error preparing dataset {ds_name} for DECODE optimisation: {e}")
            record_pipeline_failure(script_name = os.path.basename(__file__), seed = args.seed, dataset = ds_name, error = repr(e))
            continue
        finally:
            if ae is not None:
                del ae
            if decoder is not None:
                del decoder
            if require_encoding:
                keras.backend.clear_session()

        ds_success_count = len(args.model) - len(pending_models)
        for model_name in tqdm.tqdm(pending_models, desc = 'Model', leave = False):

            try:
                # load the trained bb model
                bb_model = load_bb_model(ds_name = ds_name, model_name = model_name, seed = args.seed, model_path = configs.folders.models)

                # label the dataset according to the bb model knowledge
                y_prob = get_or_predict(model = bb_model,
                                        model_name = model_name,
                                        X = ess_opt_set_scaled,
                                        npz_path = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}", "ess_opt_probs.npz"),
                                        batch_size = 5000,
                                        proba = True,
                                        logger = logger)
                y_pred = np.argmax(y_prob, axis = 1)

                # if we only have 1 predicted class...
                if len(np.unique(y_pred)) == 1:
                    logger.info(f"Dataset {ds_name} has only one predicted class for model {model_name}. Skipping optimisation.")
                    ds_success_count += 1
                    continue

                # 4. Conducting the optimisation process
                opt = OptDECODE(ds_name = ds_name,
                                model_name = model_name,
                                X = ess_opt_set,
                                y = y_pred,
                                y_prob = y_prob,
                                scaler = scaler,
                                bb_model = bb_model,
                                seed = args.seed,
                                feature_types = list(ds_info.feature_types),
                                logger = logger)
                opt.run_optimisation(n_trials = int(configs.decode.opt.n_trials))
                opt.store_opt_results()
                ds_success_count += 1

                logger.info(f"Finished optimisation for dataset: {ds_name}, model: {model_name}. Best score: {opt.study.best_value} with hyperparams: {opt.study.best_trial.params}")
            except Exception as e:
                logger.exception(f"Error during DECODE optimisation for dataset={ds_name}, model={model_name}: {e}")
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
        logger.info(f"Finished optimisation for dataset: {ds_name} ({ds_success_count}/{len(args.model)} succeeded).")

    if failed_datasets:
        logger.warning(f"DECODE optimisation finished with {len(failed_datasets)}/{len(args.dataset)} completely failed dataset(s): {failed_datasets}")
    logger.info(f"Finished optimisation for all datasets and models. Seed: {args.seed}.")
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)


