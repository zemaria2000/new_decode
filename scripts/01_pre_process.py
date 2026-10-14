"""
    Script dedicated to pre-processing, in a UNIFIED way, the datasets that will be used in the experiments. 
"""

from turtle import st

import numpy as np
import pandas as pd
import os
from decode_comparison.utils import load_configs, get_logger
import yaml
from pmlb import fetch_data
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import tqdm

def _check_if_all_integers(arr: np.ndarray) -> bool:
    """
        Function to check if all values in a numpy array are integers (see https://github.com/EpistasisLab/pmlb/blob/master/pmlb/support_funcs.py)
        Args:
            - arr (np.ndarray): Input array.
        Returns:
            - bool: True if all values are integers, False otherwise.
    """
    return all(float(i).is_integer() for i in np.unique(arr))

def _get_feature_types(X: np.ndarray) -> list:
    """
        Function to get the feature types of a dataset given its features matrix X. This is according to the same principle as stated in the repository - https://github.com/EpistasisLab/pmlb/blob/master/pmlb/support_funcs.py
        Args:
            - X (np.ndarray): Features matrix of shape (n_samples, n_features).
        Returns:
            - feature_types (list): List of feature types ('C' or 'N') for each feature.
    """
    # Cleaning potential rows with nan values
    X = X[~np.isnan(X).any(axis = 1)]
    n_features = X.shape[1]

    feature_types = []
    n_cat_values = []
    for i in range(n_features):
        if not _check_if_all_integers(X[:, i]):
            feature_types.append('N')
            n_cat_values.append(0)
        else:
            unique_values = np.unique(X[:, i])
            if len(unique_values) <= 10:
                feature_types.append('C')
                n_cat_values.append(len(unique_values))
            else:
                feature_types.append('N')
                n_cat_values.append(0)
    
    return feature_types, n_cat_values

def pre_process_dataset(ds_name: str, store_info: bool = True, **kwargs):
    """
        pre-processing function that will be applied to all the datasets in the same way
    """

    configs = load_configs()

    # 1. loading the dataset
    data = fetch_data(dataset_name = ds_name)
    features, labels = data.drop(columns = 'target'), data['target']
    feature_names = features.columns.tolist()
    X, y = features.to_numpy(), labels.to_numpy()

    # 2. Filtering - removing the samples with missing values
    nan_mask = np.isnan(X).any(axis = 1) | np.isnan(y)
    X, y = X[~nan_mask], y[~nan_mask]

    # 3. Feature types - very important for normalisation!!
    feature_types, n_cat_values = _get_feature_types(X)

    # 4. Label encoding - if the labels are not integers, they will be encoded as such. This will also be applied to the features
    le = LabelEncoder()
    y = le.fit_transform(y)
    # features
    for i, ft in enumerate(feature_types):
        if ft == 'C':
            le_feat = LabelEncoder()
            X[:, i] = le_feat.fit_transform(X[:, i])

    # 5. Train-test split 
    trainX, testX, trainY, testY = train_test_split(X, y, test_size = kwargs.get('test_size', 0.2), random_state = kwargs.get('random_state', 42), stratify = y)

    # 6. Normalisation - only applied to con tinuous features!!
    # NOTE: z-normalisation for the dataset
    if 'N' in feature_types:
        scaler = StandardScaler()
        # NOTE: Fitting the scaler only for the numerical features
        num_features_indices = [i for i, ft in enumerate(feature_types) if ft == 'N']
        scaler.fit(trainX[:, num_features_indices])
    else:
        scaler = None        
        num_features_indices = None

    # 7. Storing the pre-processed dataeset
    if store_info:
        save_dir = os.path.join(configs.folders.data, ds_name)
        os.makedirs(save_dir, exist_ok = True)
        # saving the data
        np.savez_compressed(os.path.join(save_dir, 'data.npz'),
                            data = X,
                            labels = y,
                            trainX = trainX,
                            trainY = trainY,
                            testX = testX,
                            testY = testY
                            )
        # saving the scaler
        if scaler is not None:
            joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))
        # storing also the overall info
        info_dict = {
                'feature_names': feature_names,
                'feature_types': feature_types,
                'n_classes': len(np.unique(y)),
                'n_samples': X.shape[0],
                'n_cat_values': n_cat_values,
                'scaler': True if scaler is not None else False
            }
        with open(os.path.join(save_dir, 'info.yaml'), 'w') as file:
            yaml.dump(info_dict, file)
    


if __name__ == '__main__':

    configs = load_configs()
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info("Script started")


    # loading the list of datasets that passed the filters and were successfully downloaded
    with open(os.path.join(configs.folders.data, 'filtered_datasets.yaml'), 'r') as file:
        ds_names = yaml.safe_load(file)

    # pre-processing all the datasets
    for ds in tqdm.tqdm(ds_names, desc = 'Pre-processing datasets'):
        try:
            pre_process_dataset(ds_name = ds, store_info = True)
            logger.info(f"Dataset {ds} pre-processed successfully.")
        except Exception as e:
            logger.error(f"Error pre-processing dataset {ds}: {e}")