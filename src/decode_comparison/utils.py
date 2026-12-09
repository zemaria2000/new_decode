from pathlib import Path
from contextlib import contextmanager
import errno
import fcntl
import yaml
from munch import Munch
import logging
import os
import pandas as pd
import numpy as np
import joblib
from copy import deepcopy
import argparse
import tqdm
from sklearn.model_selection import train_test_split

def load_configs():
    """
        Loading the configurations from the configs.yaml file and returning them as a Munch object for easy access.
    """

    project_root = Path(__file__).resolve().parent.parent.parent
    config_path = project_root / 'configs.yaml'
    with open(config_path, 'r') as file:
        configs = Munch.fromDict(yaml.safe_load(file))
    
    # Automatically creating the folders if they do not exist
    for folder in configs.folders.values():
        folder_path = project_root / folder
        if not folder_path.exists():
            safe_makedirs(folder_path)
    
    return configs

def handle_args(args: argparse.Namespace, 
                configs,
                ds_list: list = None,
                model_list: list = None):
    """
        Function to handle the command line arguments and set the global seed for reproducibility.
    """

    args = deepcopy(args)

    model_list = model_list if model_list is not None else list(base_bb_models(seed = 1).keys())
    ds_list = ds_list if ds_list is not None else yaml.safe_load(open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'r'))
    surr_list = ['dt', 'decode', 'decode_opt', 'decode_unl', 'trepan', 'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm', 'alpa', 'bat']

    # handling model arguments
    if hasattr(args, 'model'):
        if args.model != ['all']:
            for model in args.model:
                if model not in model_list:
                    raise ValueError(f"Model {model} not found in the list of models to use. Please check the name and try again.")
            args.model = args.model
        else:
            args.model = model_list

    # handling dataset arguments (exactly the same principle, just a different list)
    if hasattr(args, 'dataset'):
        if args.dataset != ['all']:
            for dataset in args.dataset:
                if dataset not in ds_list:
                    raise ValueError(f"Dataset {dataset} not found in the list of datasets to use. Please check the name and try again.")
            args.dataset = args.dataset
        else:
            args.dataset = ds_list

    # handling dataset arguments (exactly the same principle, just a different list)
    if hasattr(args, 'surrogate'):
        if args.surrogate != ['all']:
            for surrogate in args.surrogate:
                if surrogate not in ['dt', 'trepan', 'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm', 'alpa', 'bat', 'decode', 'decode_opt', 'decode_unl']:
                    raise ValueError(f"Surrogate {surrogate} not found in the list of surrogates to use. Please check the name and try again.")
            args.surrogate = args.surrogate
        else:
            args.surrogate = ['dt', 'trepan', 'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm', 'alpa', 'bat', 'decode', 'decode_opt', 'decode_unl']

    return args

def set_global_seed(seed: int, include_keras: bool = False):
    import random
    import sys

    random.seed(seed)
    np.random.seed(seed)
    if include_keras or "keras" in sys.modules:
        import keras
        keras.utils.set_random_seed(seed)

def get_logger(
    script_file: str,
    logs_dir: str | Path | None = None,
) -> logging.Logger:
    """
    Create a logger that writes to a separate file for each script.

    Example:
        logger = get_logger(__file__)
    """

    script_path = Path(script_file).resolve()
    script_name = script_path.stem

    # By default, create logs/ beside utils.py
    if logs_dir is None:
        logs_path = Path(__file__).resolve().parent / "logs"
    else:
        logs_path = Path(logs_dir)

    safe_makedirs(logs_path)

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Prevent duplicate handlers if get_logger() is called more than once
    if not logger.handlers:
        log_file = logs_path / f"{script_name}.log"

        file_handler = logging.FileHandler(
            log_file,
            encoding="utf-8",
        )

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

def set_logging_config(level = logging.INFO,
                       file_name = None):
    """
        Setting the logging configuration for the project. This can be extended to include more complex logging setups.
        Args:
            level: The logging level to be set (default is logging.INFO).
    """

    # Creating a new logging session for each run, with a unique file name if specified
    if file_name is None:
        file_name = f"run_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
    else:
        file_name = f"{file_name}.log"

    logging.basicConfig(level = level, 
                        format = '%(asctime)s - %(levelname)s - %(message)s',
                        filename = os.path.join(load_configs().folders.logs, file_name),
                        filemode = 'w')  # 'w' to overwrite the log file for each run


#######################################################################
####################### LOAD PRE-PROCESSED DATA #######################
#######################################################################

def load_processed_data(ds_name: str, seed: int, data_path: str):
    """
        Function to load the pre-processed data from the path and return the data and labels as the dataframe
        Args:
            - ds_name (str): name of the dataset to be loaded
            - processed_data_path (str): path to the folder where the pre-processed datasets are stored
    """

    path = os.path.join(data_path, ds_name, f"seed_{seed}")
    try:
        data = np.load(os.path.join(path, 'data.npz'), allow_pickle = True)
    except Exception as e:
        raise FileNotFoundError(f"Processed data for dataset {ds_name} not found in path {data_path}. Error: {e}")
    
    original_data, labels = data['data'], data['labels']
    trainX, trainY = data['trainX'], data['trainY']
    testX, testY = data['testX'], data['testY']
    return original_data, labels, trainX, trainY, testX, testY

def load_ds_info(ds_name: str, seed: int, data_path: str):
    """
        Function to load the dataset information from the info.yaml file and return it as a Munch object
    """
    info_path = os.path.join(data_path, ds_name, f"seed_{seed}")
    if not os.path.exists(os.path.join(info_path, 'info.yaml')):
        raise FileNotFoundError(f"Info file for dataset {ds_name} not found in path {data_path}.")
    with open(os.path.join(info_path, 'info.yaml'), 'r') as file:
        ds_info = Munch.fromDict(yaml.safe_load(file))
    return ds_info

def load_scaler(ds_name: str, seed: int, data_path: str):
    """
        Small function to load the scaler used for the normalisation of the dataset
    """
    scaler_path = os.path.join(data_path, ds_name, f"seed_{seed}")
    # NOTE: if scaler is not found, return None
    if not os.path.exists(os.path.join(scaler_path, 'scaler.pkl')):
        return None
    else:
        scaler = joblib.load(os.path.join(scaler_path, 'scaler.pkl'))
        return scaler

#######################################################################
############################ SCALING DATA #############################
#######################################################################

def scale_data(input_data, scaler, ds_info: Munch):
    """
        Function that will scale the input data using the scaler that was fitted on the training data
    """
    if scaler is None:
        return input_data
    else:
        feature_types = ds_info.feature_types
        num_feature_indices = [i for i, ft in enumerate(feature_types) if ft == 'N']
        # scale the data
        input_data_scaled = input_data.copy()
        input_data_scaled[:, num_feature_indices] = scaler.transform(input_data[:, num_feature_indices])
        return input_data_scaled

def inverse_scale_data(scaled_data, scaler, ds_info: Munch):
    """
        Function that will inverse scale the scaled data using the scaler that was fitted on the training data
    """
    if scaler is None:
        return scaled_data

    feature_types = ds_info.feature_types
    num_feature_indices = [i for i, ft in enumerate(feature_types) if ft == 'N']
    if not num_feature_indices:
        return scaled_data
    # inverse scale the data
    scaled_data_inv = scaled_data.copy()
    scaled_data_inv[:, num_feature_indices] = scaler.inverse_transform(scaled_data[:, num_feature_indices])
    return scaled_data_inv


#######################################################################
####################### AUTOENCODER FUNCTIONS #########################
#######################################################################

def encode_data(encoder, X):
    """
        Function to encode the data using the encoder part of the autoencoder model
    """
    return encoder.predict(X)

def decode_data(decoder, encoded_X):
    """
        Function to decode the data using the decoder part of the autoencoder model
    """
    return decoder.predict(encoded_X)

def load_ae_hyperparams(configs, ds_name: str, seed: int, path = None):
    """
        Function that simply loads the hyperparameters for the optimised autoencoder (it has a small detail regarding separating the batch size from the rest of the hyperparameters)
    """
    candidate_paths = []
    if path is not None:
        candidate_paths.append(path)
    else:
        exact_path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, f"seed_{seed}", 'hyperparams.yaml')
        lower_path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name.lower(), f"seed_{seed}", 'hyperparams.yaml')
        candidate_paths.append(exact_path)
        if lower_path != exact_path:
            candidate_paths.append(lower_path)

    for candidate in candidate_paths:
        if os.path.exists(candidate):
            try:
                with open(candidate, 'r') as f:
                    hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
                    batch_size = hyperparams.pop('batch_size', int(configs.ae.fitting.batch_size))
                return hyperparams, batch_size
            except Exception:
                continue

    # Otherwise, reset to default
    hyperparams = deepcopy(configs.ae.hyperparams)
    batch_size = configs.ae.fitting.batch_size
    return hyperparams, batch_size

def load_ae_model(ds_name: str, seed: int, model_path: str):
    """
        Function to load the autoencoder model for a given dataset
    """
    from keras.models import load_model
    model_path = os.path.join(model_path, ds_name, f"seed_{seed}")
    if not os.path.exists(os.path.join(model_path, 'ae.keras')):
        raise FileNotFoundError(f"Autoencoder model for dataset {ds_name} not found in path {model_path}.")
    else:
        ae_model = load_model(os.path.join(model_path, 'ae.keras'))
        return ae_model

def transform_synth_datasets(synth_set: np.ndarray,
                             ds_info,
                             scaler,
                             require_encoding: bool,
                             decoder = None):
    """
        Given that the datasets are either stored in their final un-scaled format (if no encoder is needed) or in their encoded format (if an encoder is needed), this function will transform the datasets to their final un-scaled format, ready to be used for the optimisation process.
    """
    if require_encoding:
        from .mixed_ae import transform_preds
        # decode the dataset
        decoded_synth_set = decoder.predict(synth_set, batch_size = 4096, verbose = 0)
        # transform the preds back to the original format (espcieally for categorical dataset)
        scaled_synth_set = transform_preds(decoded_synth_set, ds_info)
        # Put the set in the original space (inverse scaling)
        final_synth_set = inverse_scale_data(scaled_synth_set, scaler = scaler, ds_info = ds_info)
        return final_synth_set

    return synth_set

#######################################################################
########################## BASELINE MODELS ############################
#######################################################################

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import cohen_kappa_score

def base_bb_models(seed: int = 42):
    """
        Function to return a list of base black-box models to be used in the experiments
    """

    # Black-box model list - configs
    bb_models = {
            'logreg': LogisticRegression(max_iter = 500,
                                                    class_weight = 'balanced',
                                                    random_state = seed
                                                    ),
            'gaussian': GaussianNB(),
            # 'dt': DecisionTreeClassifier(criterion = 'gini',
                                                # splitter = 'best',
                                                # max_depth = 3),
            'rf': RandomForestClassifier(n_estimators = 100,
                                                criterion = 'gini',
                                                max_depth = 5,
                                                random_state = seed
            ),
            'svm': SVC(class_weight = 'balanced',
                       probability = True,
                       random_state = seed),
            'knn': KNeighborsClassifier(algorithm = 'auto'),
            'mlp': MLPClassifier(max_iter = 500,
                                 n_iter_no_change = 10,
                                 random_state = seed
            ),
            # 'dummy': DummyClassifier(strategy = 'uniform', random_state = seed)
    }

    return bb_models


def load_baseline_hyperparams(configs, ds_name: str, model_name: str, seed: int, path = None):
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'baseline', ds_name, f"seed_{seed}", model_name,'hyperparams.yaml')
    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
    except:
        hyperparams = Munch()

    return hyperparams

def load_bb_model(ds_name: str, model_name: str, seed: int, model_path: str):
    """
        Function to load the black-box model for a given dataset
    """
    model_path = os.path.join(model_path, ds_name, f"seed_{seed}")
    if not os.path.exists(os.path.join(model_path, f'{model_name}.joblib')):
        raise FileNotFoundError(f"Black-box model for dataset {ds_name} not found in path {model_path}.")
    else:
        bb_model = joblib.load(os.path.join(model_path, f'{model_name}.joblib'))
        return bb_model

def fit_bb_model(ds_name: str,
                 model_name: str,
                 X: np.ndarray,
                 y: np.ndarray,
                 configs,
                 return_model: bool = True):
    # 1. load the base model + hyperparams
    base_model = deepcopy(base_bb_models(seed = configs.general.seed)[model_name])
    hyperparams = load_baseline_hyperparams(configs = configs, ds_name = ds_name, model_name = model_name)
    # 2. Fit the model
    base_model = base_model.set_params(**hyperparams)
    base_model.fit(X, y)
    # 3. Save the model
    model_path = os.path.join(configs.folders.models, 'baseline', ds_name)
    safe_makedirs(model_path)
    joblib.dump(base_model, os.path.join(model_path, f'{model_name}.joblib'))

    if return_model:
        return base_model


def batch_predict(model, X, batch_size: int = 5000, proba: bool = False, show_progress: bool = False):
    """
        Function to predict the labels (or class probabilities) of the data in batches to avoid memory issues.
    """
    dtype = np.float32 if proba else np.int16
    n_samples = X.shape[0]
    if n_samples == 0:
        return np.empty((0,), dtype=dtype)

    y = None
    starts = range(0, n_samples, batch_size)
    if show_progress and n_samples > batch_size:
        starts = tqdm.tqdm(starts, desc = "Batch Predicting", unit = "batch")

    for start in starts:
        end = min(start + batch_size, n_samples)
        X_batch = X[start:end]
        # Predict current batch
        if proba:
            batch_y = np.asarray(model.predict_proba(X_batch), dtype=np.float32)
        else:
            batch_y = np.asarray(model.predict(X_batch), dtype=np.int16)
        # Allocate output based on the first batch
        if y is None:
            y = np.empty((n_samples, *batch_y.shape[1:]), dtype=dtype)
        # Store predictions
        y[start:end] = batch_y

    return y


def invalidate_cached_predictions(data_dir: str | Path,
                                  model_name: str | None = None,
                                  filenames: list[str] | None = None) -> None:
    """
    Invalidate cached prediction .npz files in `data_dir`.

    - If `model_name` is None, removes the target .npz files entirely (e.g., when
      synthetic datasets are regenerated).
    - If `model_name` is provided, removes only that model's key from each existing
      .npz archive (e.g., when a single black-box model is re-trained).
    """
    data_dir = str(data_dir)
    if filenames is None:
        filenames = [
            "train_preds.npz",
            "test_preds.npz",
            "ess_opt_probs.npz",
            "ess_fit_probs.npz",
            "sobol_probs.npz",
        ]

    for fname in filenames:
        npz_path = os.path.join(data_dir, fname)
        if not os.path.exists(npz_path):
            continue
        with file_lock(f"{npz_path}.lock"):
            if not os.path.exists(npz_path):
                continue
            if model_name is None:
                os.remove(npz_path)
                continue
            with np.load(npz_path) as data:
                if model_name not in data.files:
                    continue
                remaining = {k: data[k] for k in data.files if k != model_name}
            if remaining:
                tmp_path = f"{npz_path[:-4]}.{os.getpid()}.tmp.npz"
                np.savez_compressed(tmp_path, **remaining)
                os.replace(tmp_path, npz_path)
            else:
                os.remove(npz_path)


def get_or_predict(model,
                   model_name: str,
                   X: np.ndarray,
                   npz_path: str | Path,
                   batch_size: int = 5000,
                   dtype: np.dtype | None = None,
                   proba: bool = False,
                   overwrite: bool = False,
                   logger: logging.Logger | None = None,
                   show_progress: bool = False) -> np.ndarray:
    """
    Retrieves predictions (or probabilities when `proba=True`) for `model_name`
    from a compressed .npz archive if available and compatible in shape and
    dimensionality with `X` and `proba`.
    Otherwise, computes predictions via `batch_predict`, atomically updates the
    .npz archive, and returns the predicted array.
    """
    npz_path = str(npz_path)
    if not npz_path.endswith(".npz"):
        npz_path += ".npz"

    all_preds = {}
    if os.path.exists(npz_path):
        try:
            with np.load(npz_path) as data:
                all_preds = {k: data[k] for k in data.files}
        except Exception as e:
            if logger:
                logger.warning(f"Failed to read cached predictions at {npz_path} ({e}); recomputing.")
            all_preds = {}

        if not overwrite and model_name in all_preds:
            cached = all_preds[model_name]
            expected_ndim_ok = (cached.ndim >= 2) if proba else (cached.ndim == 1)
            if cached.shape[0] == X.shape[0] and expected_ndim_ok:
                if logger:
                    logger.debug(f"Loaded cached predictions for '{model_name}' from {npz_path}")
                return cached
            if logger:
                logger.warning(
                    f"Cached predictions for '{model_name}' at {npz_path} have shape {cached.shape} "
                    f"(expected rows={X.shape[0]}, proba={proba}); recomputing."
                )

    if logger:
        logger.info(f"Computing predictions for '{model_name}' on {X.shape[0]} samples (batch_size={batch_size})")

    if dtype is None:
        dtype = np.float32 if proba else np.int16

    preds = batch_predict(
        model = model,
        X = X,
        batch_size = batch_size,
        proba = proba,
        show_progress = show_progress,
    ).astype(dtype)
    all_preds[model_name] = preds

    safe_makedirs(os.path.dirname(os.path.abspath(npz_path)))
    with file_lock(f"{npz_path}.lock"):
        # Re-read inside lock so concurrent writers do not drop keys
        merged_preds = {}
        if os.path.exists(npz_path):
            try:
                with np.load(npz_path) as data:
                    merged_preds = {k: data[k] for k in data.files}
            except Exception:
                merged_preds = {}
        merged_preds[model_name] = preds
        tmp_path = f"{npz_path[:-4]}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_path, **merged_preds)
        os.replace(tmp_path, npz_path)
    if logger:
        logger.debug(f"Saved predictions for '{model_name}' to {npz_path}")

    return preds



#######################################################################
######################### DECODE FUNCTIONS ############################
#######################################################################

def load_decode_hyperparams(configs, ds_name: str, seed: int, model_name: str, path = None):
    """
        Function that simply loads the hyperparameters for the optimised DECODE model (it has a small detail regarding separating the batch size from the rest of the hyperparameters)
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'decode', ds_name, f"seed_{seed}", model_name, 'hyperparams.yaml')

    # If the path exists, load the hyperparams. Otherwise, we'll just use the default ones
    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            # In case we had a combined criteirum value
            if type(hyperparams.criterium) == list:
                hyperparams.criterium = tuple(hyperparams.criterium)
    except:
        hyperparams = deepcopy(configs.decode.base_hyperparams)

    return hyperparams


# Auxiliary function to store numpy objects in a json
def make_serializable(obj):
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_serializable(v) for v in obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


#######################################################################
######################## TIMEOUT FUNCTIONS ############################
#######################################################################

"""
    Functions to run a specific method with a timeout. This way, if a method takes too long to run, it will be terminated and the program will continue running without crashing.
"""

import multiprocessing as mp
import traceback
import time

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

    process.start()
    child.close()

    start = time.perf_counter()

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


#######################################################################
######################### OTHER FUNCTIONS #############################
#######################################################################

def subsample_data(X: np.ndarray, y = None, max_samples: int = 5000, seed: int = 42):
    """
        Function to reduce number of samples for optimisation purposes
    """

    if max_samples is None or len(X) <= max_samples:
        return (X, y) if y is not None else X

    if y is not None:
        try:
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size = max_samples, random_state = seed, stratify = y)
            return X_sub, y_sub
        except ValueError:
            # If stratified sampling fails (e.g., not enough samples in some classes)
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size = max_samples, random_state = seed)
            return X_sub, y_sub

    # In case y is None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size = max_samples, replace = False)
    return X[idx]


#######################################################################
################### CONCURRENCY-SAFE I/O & TRACKING ###################
#######################################################################

def safe_makedirs(path: str | Path, retries: int = 8, base_delay: float = 0.1) -> None:
    """
    NFS / shared-filesystem safe directory creation.
    Defeats cross-node metadata/negative-dentry races where `os.makedirs(..., exist_ok=True)`
    raises transient ENOENT / ESTALE / EEXIST on clustered filesystems like /slurm_shared.
    """
    target = os.fspath(path)
    if not target or os.path.isdir(target):
        return

    transient_errnos = {
        errno.ENOENT,
        errno.EEXIST,
        errno.EAGAIN,
        getattr(errno, "ESTALE", -1),
    }

    last_exc = None
    for attempt in range(retries):
        try:
            os.makedirs(target, exist_ok = True)
            if os.path.isdir(target):
                return
        except OSError as e:
            last_exc = e
            if e.errno not in transient_errnos or attempt == retries - 1:
                raise
            # Trigger parent directory lookup/revalidation to clear stale NFS negative dentries
            parent = os.path.dirname(os.path.abspath(target))
            while parent and parent != os.path.dirname(parent):
                if os.path.isdir(parent):
                    try:
                        os.listdir(parent)
                    except OSError:
                        pass
                    break
                parent = os.path.dirname(parent)
            time.sleep(base_delay * (1.5 ** attempt))

    if not os.path.isdir(target) and last_exc is not None:
        raise last_exc


@contextmanager
def file_lock(lock_path: str | Path):
    """Process-safe advisory file lock using fcntl.flock."""
    lock_path = str(lock_path)
    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent:
        safe_makedirs(parent)
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def reset_csv(csv_path: str | Path) -> None:
    """Safely remove an existing CSV file (used when --overwrite is set)."""
    csv_path = str(csv_path)
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        safe_makedirs(parent)
    with file_lock(f"{csv_path}.lock"):
        if os.path.exists(csv_path):
            os.remove(csv_path)


def upsert_csv_rows(csv_path: str | Path,
                    new_df: pd.DataFrame,
                    subset: list[str]) -> pd.DataFrame:
    """
    Concurrency-safe read-modify-write for shared results CSVs.
    Acquires a file lock, reloads the latest CSV from disk, appends `new_df`,
    deduplicates on `subset` (keeping the latest row), and atomically replaces
    the target file.
    """
    csv_path = str(csv_path)
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        safe_makedirs(parent)

    with file_lock(f"{csv_path}.lock"):
        existing_df = pd.DataFrame()
        if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
            try:
                existing_df = pd.read_csv(csv_path)
            except pd.errors.EmptyDataError:
                existing_df = pd.DataFrame()

        merged_df = pd.concat([existing_df, new_df], ignore_index = True)
        if subset and all(col in merged_df.columns for col in subset):
            merged_df = merged_df.drop_duplicates(subset = subset, keep = "last").reset_index(drop = True)

        tmp_path = f"{csv_path}.{os.getpid()}.tmp"
        merged_df.to_csv(tmp_path, index = False)
        os.replace(tmp_path, csv_path)
        return merged_df


def csv_has_row(csv_path: str | Path, filters: dict) -> bool:
    """Check whether `csv_path` already contains a row matching all `filters`."""
    csv_path = str(csv_path)
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return False
    try:
        with file_lock(f"{csv_path}.lock"):
            if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                return False
            df = pd.read_csv(csv_path)
    except Exception:
        return False

    if df.empty or not all(col in df.columns for col in filters):
        return False

    mask = np.ones(len(df), dtype = bool)
    for col, val in filters.items():
        mask &= (df[col].astype(str) == str(val))
    return bool(mask.any())


def record_pipeline_failure(script_name: str,
                            seed: int,
                            dataset: str,
                            error: str,
                            model: str = "-",
                            log_path: str | Path | None = None) -> None:
    """
    Append a structured TSV line describing a dataset/model failure.
    Uses PIPELINE_FAILURE_LOG env var when `log_path` is not passed explicitly.
    """
    target_path = log_path or os.environ.get("PIPELINE_FAILURE_LOG")
    if not target_path:
        return

    target_path = str(target_path)
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent:
        safe_makedirs(parent)

    ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_error = str(error).replace("\t", " ").replace("\r", " ").replace("\n", " | ").strip()
    if len(clean_error) > 500:
        clean_error = clean_error[:497] + "..."

    line = f"{ts}\tseed_{seed}\t{script_name}\t{dataset}\t{model}\t{clean_error}\n"
    with file_lock(f"{target_path}.lock"):
        with open(target_path, "a", encoding = "utf-8") as f:
            f.write(line)


def resolve_optuna_timeout(env_var: str,
                           config_default = None,
                           override = None) -> float | None:
    """
    Resolve an Optuna study timeout (seconds). Values <= 0, None, or 'none'
    disable the timeout (return None).
    """
    raw = override
    if raw is None:
        env_val = os.environ.get(env_var)
        if env_val is not None and env_val.strip() != "":
            raw = env_val
        else:
            raw = config_default

    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ("", "none", "null", "off", "0"):
        return None
    val = float(raw)
    return val if val > 0 else None
