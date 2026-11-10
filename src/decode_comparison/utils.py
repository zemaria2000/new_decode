from pathlib import Path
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
            folder_path.mkdir(parents = True, exist_ok = True)
    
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

def set_global_seed(seed: int):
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

    logs_path.mkdir(parents=True, exist_ok=True)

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
        raise ValueError("Scaler is None. Cannot inverse scale the data.")

    feature_types = ds_info.feature_types
    num_feature_indices = [i for i, ft in enumerate(feature_types) if ft == 'N']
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
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, f"seed_{seed}", 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            batch_size = hyperparams.pop('batch_size', int(configs.ae.fitting.batch_size))
    # Otherwise, reset to default
    except:
        hyperparams = configs.ae.hyperparams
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
        decoded_synth_set = decoder.predict(synth_set)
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
    os.makedirs(model_path, exist_ok = True)
    joblib.dump(base_model, os.path.join(model_path, f'{model_name}.joblib'))

    if return_model:
        return base_model


def batch_predict(model, X, batch_size: int = 5000, proba = False):
    """
        Function to predict the labels of the data in batches to avoid memory issues
    """
    y = None

    for start in tqdm.tqdm(range(0, X.shape[0], batch_size), desc = "Batch Predicting", unit = "batch"
    ):
        end = min(start + batch_size, X.shape[0])
        X_batch = X[start:end]
        # Predict current batch
        if proba:
            batch_y = model.predict_proba(X_batch).astype(np.float32)
            dtype = np.float32
        else:
            batch_y = model.predict(X_batch).astype(np.int16)
            dtype = np.int16
        # Allocate output based on the first batch
        if y is None:
            y = np.empty((X.shape[0], *batch_y.shape[1:]), dtype=dtype)
        # Store predictions
        y[start:end] = batch_y

    return y


def get_or_predict(model, 
                   model_name: str, 
                   X: np.ndarray, 
                   npz_path: str | Path, 
                   batch_size: int = 5000, 
                   dtype: np.dtype = None,
                   proba: bool = False, 
                   logger: logging.Logger | None = None) -> np.ndarray:
    """
    Retrieves predictions for `model_name` from a compressed .npz archive if available.
    Otherwise, computes predictions via `batch_predict`, adds/updates them in the .npz archive, and returns the predicted labels.

    Args:
        model: Fitted black-box model implementing a `.predict()` method.
        model_name: Name of the model (key in the .npz archive).
        X: Input samples array of shape (N, ...).
        npz_path: File path to the .npz archive.
        batch_size: Batch size for `batch_predict` (default: 5000).
        proba: Whether to return prediction probabilities (default: False).
        dtype: Data type for storing predicted labels (default: np.int64).
        logger: Optional logger for info/debug messages.

    Returns:
        np.ndarray: Predicted labels for X.
    """
    npz_path = str(npz_path)
    if not npz_path.endswith(".npz"):
        npz_path += ".npz"

    all_preds = {}
    if os.path.exists(npz_path):
        with np.load(npz_path) as data:
            if model_name in data.files:
                if logger:
                    logger.debug(f"Loaded cached predictions for '{model_name}' from {npz_path}")
                return data[model_name]
            # Load existing predictions to preserve them when updating the archive
            all_preds = {k: data[k] for k in data.files}

    if logger:
        logger.info(f"Computing predictions for '{model_name}' on {X.shape[0]} samples (batch_size={batch_size})")

    if dtype is None and not proba:
        dtype = np.int16
    elif dtype is None and proba:
        dtype = np.float32

    preds = batch_predict(model = model, X = X, batch_size = batch_size, proba = proba).astype(dtype)
    all_preds[model_name] = preds

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez_compressed(npz_path, **all_preds)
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
        hyperparams = configs.decode.base_hyperparams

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
####################### PERFORMANCE METRICS ###########################
#######################################################################

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef

def calculate_performance_metrics(true_labels, predictions):
    """
        Function to calculate various performance metrics given true labels and model predictions.
        Args:
            - true_labels (array-like): true labels of the test set
            - predictions (array-like): model predictions on the test set
        Returns:
            - metrics (dict): dictionary containing various performance metrics
    """
    metrics = {
        'accuracy': np.round(accuracy_score(true_labels, predictions), 3),
        'f1_score': np.round(f1_score(true_labels, predictions, average = 'weighted'), 3),
        'precision': np.round(precision_score(true_labels, predictions, average = 'weighted'), 3),
        'recall': np.round(recall_score(true_labels, predictions, average = 'weighted'), 3),
        'mcc': np.round(matthews_corrcoef(true_labels, predictions), 3),
    }
    return metrics


def fidelity_score(bb_preds: np.ndarray, surr_preds: np.ndarray):
    """
        Function to calculate the fidelity score between the black-box model predictions and the surrogate model predictions. The fidelity score is defined as the accuracy between the two sets of predictions.
        Args:
            - bb_preds (np.ndarray): predictions of the black-box model
            - surrogate_preds (np.ndarray): predictions of the surrogate model
        Returns:
            - fidelity (float): fidelity score between the two sets of predictions
    """
    fidelity = np.sum(surr_preds == bb_preds)/len(bb_preds)

    return np.round(fidelity, 3)


def correctness_score(y_true: np.ndarray, surr_preds: np.ndarray):
    """
        Function that computes the correctness score of a surrogate model, which is defined as the accuracy of the surrogate model predictions with respect to the true labels.
    """
    correctness = np.sum(surr_preds == y_true)/len(y_true)

    return np.round(correctness, 3)


def jaccard_similarity(bb_preds, surr_preds, n_classes: int, return_global: bool = True):
    """
        Function to calculate the global Jaccard similarity index between the predictions of the black-box model and the surrogate model on a given dataset. The global Jaccard similarity index is defined as the size of the intersection of the two sets of predictions divided by the size of the union of the two sets of predictions.
        Args:
            - bb_preds (np.ndarray): predictions of the black-box model
            - surr_preds (np.ndarray): predictions of the surrogate model
            - n_classes (int): number of classes in the classification task
            - return_global (bool): whether to return the global Jaccard similarity index or the per-class Jaccard similarity indices
    """ 

    overall_jaccard = np.zeros(n_classes, dtype = float)
    for c in range(n_classes):
        A = (bb_preds == c)
        B = (surr_preds == c)
        union = np.logical_or(A, B).sum()
        if union == 0:
            overall_jaccard[c] = 1.0
        else:
            inter = np.logical_and(A, B).sum()
            overall_jaccard[c] = inter/union
    if return_global:
        return np.round(np.mean(overall_jaccard), 3)
    else:
        return np.round(overall_jaccard, 3)


def xai_metrics(y_true, bb_preds, surr_preds, n_classes: int):
    """
        Function to calculate the XAI metrics (fidelity, correctness, jaccard similarity) given the true labels, black-box model predictions and surrogate model predictions.
        Args:
            - y_true (np.ndarray): true labels of the test set
            - bb_pred (np.ndarray): predictions of the black-box model
            - surr_pred (np.ndarray): predictions of the surrogate model
            - n_classes (int): number of classes in the classification task
    """

    return {
        'fidelity': fidelity_score(bb_preds = bb_preds, surr_preds = surr_preds),
        'correctness': correctness_score(y_true = y_true, surr_preds = surr_preds),
        'jaccard_similarity': jaccard_similarity(bb_preds = bb_preds, surr_preds = surr_preds, n_classes = n_classes, return_global = True)
    }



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