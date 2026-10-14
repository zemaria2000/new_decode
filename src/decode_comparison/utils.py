from pathlib import Path
import yaml
from munch import Munch
import logging
import os
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model
from copy import deepcopy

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
    logger.setLevel(logging.INFO)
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

def load_processed_data(ds_name: str, data_path: str):
    """
        Function to load the pre-processed data from the path and return the data and labels as the dataframe
        Args:
            - ds_name (str): name of the dataset to be loaded
            - processed_data_path (str): path to the folder where the pre-processed datasets are stored
    """

    path = os.path.join(data_path, ds_name)
    try:
        data = np.load(os.path.join(path, 'data.npz'), allow_pickle = True)
    except Exception as e:
        raise FileNotFoundError(f"Processed data for dataset {ds_name} not found in path {data_path}. Error: {e}")
    
    original_data, labels = data['data'], data['labels']
    trainX, trainY = data['trainX'], data['trainY']
    testX, testY = data['testX'], data['testY']
    return original_data, labels, trainX, trainY, testX, testY

def load_ds_info(ds_name: str, data_path: str):
    """
        Function to load the dataset information from the info.yaml file and return it as a Munch object
    """
    info_path = os.path.join(data_path, ds_name)
    if not os.path.exists(os.path.join(info_path, 'info.yaml')):
        raise FileNotFoundError(f"Info file for dataset {ds_name} not found in path {data_path}.")
    with open(os.path.join(info_path, 'info.yaml'), 'r') as file:
        ds_info = Munch.fromDict(yaml.safe_load(file))
    return ds_info

def load_scaler(ds_name: str, data_path: str):
    """
        Small function to load the scaler used for the normalisation of the dataset
    """
    scaler_path = os.path.join(data_path, ds_name)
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

def load_ae_hyperparams(configs, ds_name: str, path = None):
    """
        Function that simply loads the hyperparameters for the optimised autoencoder (it has a small detail regarding separating the batch size from the rest of the hyperparameters)
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            batch_size = hyperparams.pop('batch_size', int(configs.ae.fitting.batch_size))
    # Otherwise, reset to default
    except:
        hyperparams = configs.ae.hyperparams
        batch_size = configs.ae.fitting.batch_size

    return hyperparams, batch_size

def load_ae_model(ds_name: str, model_path: str):
    """
        Function to load the autoencoder model for a given dataset
    """
    model_path = os.path.join(model_path, 'autoencoders', ds_name)
    if not os.path.exists(os.path.join(model_path, 'ae_model.keras')):
        raise FileNotFoundError(f"Autoencoder model for dataset {ds_name} not found in path {model_path}.")
    else:
        ae_model = load_model(os.path.join(model_path, 'ae_model.keras'))
        return ae_model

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
                                                    ),
            'gaussian': GaussianNB(),
            # 'dt': DecisionTreeClassifier(criterion = 'gini',
                                                # splitter = 'best',
                                                # max_depth = 3),
            'rf': RandomForestClassifier(n_estimators = 100,
                                                criterion = 'gini',
                                                max_depth = 3,
            ),
            'svm': SVC(class_weight = 'balanced',
                       probability = True),
            'knn': KNeighborsClassifier(algorithm = 'auto'),
            'mlp': MLPClassifier(max_iter = 500,
                                 n_iter_no_change = 10
            ),
            # 'dummy': DummyClassifier(strategy = 'uniform', random_state = seed)
    }

    return bb_models


def load_baseline_hyperparams(configs, ds_name: str, model_name: str, path = None):
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'baseline', ds_name, model_name, 'hyperparams.yaml')
    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
    except:
        hyperparams = Munch()

    return hyperparams

def load_bb_model(ds_name: str, model_name: str, model_path: str):
    """
        Function to load the black-box model for a given dataset
    """
    model_path = os.path.join(model_path, 'baseline', ds_name)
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


#######################################################################
######################### DECODE FUNCTIONS ############################
#######################################################################

def load_decode_hyperparams(configs, ds_name: str, model_name: str, path = None):
    """
        Function that simply loads the hyperparameters for the optimised DECODE model (it has a small detail regarding separating the batch size from the rest of the hyperparameters)
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'decode', ds_name, model_name, 'hyperparams.yaml')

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