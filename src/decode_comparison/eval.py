"""
    Contains multiple elements that allow to evaluate the performance of DECODE/other surrogates, including just simple metrics functions to overall tests used throguhout the project
"""

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef
from .utils import scale_data
from sklearn.metrics import pairwise_distances, mean_absolute_error, mean_squared_error, r2_score
import gower
from sklearn.neighbors import KNeighborsClassifier as KNN

#######################################################################
####################### PERFORMANCE METRICS ###########################
#######################################################################

# Reconstruction error metrics for the autoencoder
def reconstruction_error_metrics(y_true, y_pred):
    """
    Computes the reconstruction error metrics for the autoencoder.
    Args:
        y_true: The true values.
        y_pred: The predicted values.
    Returns:
        A dictionary containing the reconstruction error metrics.
    """

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2
    }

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


#######################################################################
#################### CONDUCTED EVALUATION TESTS #######################
#######################################################################

def performance_test(y_true, y_pred):
    """
        Calculating the performance metrics for the given predictions and true labels.
        Args:
            - y_true (np.ndarray): true labels of the test set
            - y_pred (np.ndarray): model predictions on the test set
        Returns:
            - metrics (dict): dictionary containing various performance metrics
    """
    return calculate_performance_metrics(y_true, y_pred)

def xai_test(y_true, y_pred, surr_pred, n_classes):
    """
        Calculating the XAI metrics for the given predictions and true labels.
        Args:
            - y_true (np.ndarray): true labels of the test set
            - y_pred (np.ndarray): black-box model predictions on the test set
            - surr_pred (np.ndarray): surrogate model predictions on the test set
            - n_classes (int): number of classes in the classification task
        Returns:
            - metrics (dict): dictionary containing various XAI metrics
    """
    fid = fidelity_score(bb_preds = y_pred, surr_preds = surr_pred)
    correct = correctness_score(y_true = y_true, surr_preds = surr_pred)
    kappa = cohen_kappa_score(y1 = y_pred, y2 = surr_pred)
    jaccard_per_class = jaccard_similarity(bb_preds = y_pred, surr_preds = surr_pred, n_classes = n_classes, return_global = False)
    jaccard = np.round(np.mean(jaccard_per_class), 3)

    return {
        'fidelity': fid,
        'correctness': correct,
        'kappa': np.round(kappa, 3),
        'jaccard': jaccard,
        'jaccard_per_class': jaccard_per_class
    }

def multiple_zone_fidelity_test(real_ds, synth_ds, synth_bb_preds, synth_surrogate_preds, ds_info, scaler, cat_feature_mask = None):
    """
        Evaluating the fidelity of the surrogate model across different zones of the input space, based on the distance between the samples in the Sobol test set and those in the training set.
        Args:
            - real_ds: the real training dataset
            - synth_ds: the synthetic target test set
            - synth_bb_preds: the black-box predictions for the synthetic test set
            - synth_surrogate_preds: the surrogate model predictions for the synthetic test set
            - scaler: the scaler used to normalise the data (used for DECODE)
            - cat_feature_mask: a boolean mask indicating which features are categorical
        Returns:
            - per_group_fidelity (np.array): a list containing the fidelity scores for each group of samples in the synthetic test set, based on their distance to the training set
    """

    if cat_feature_mask is None:
        cat_feature_mask = np.zeros(real_ds.shape[1], dtype=bool)

    # 5.1. Calculate distances
    if np.sum(cat_feature_mask) > 0:
        # If we have a mixed-type dataset, we will use the Gower distance - https://github.com/wwwjk366/gower/tree/master
        distances = gower.gower_matrix(synth_ds, real_ds, cat_features = cat_feature_mask)
    else:
        if scaler is not None:
            real_ds_scaled = scale_data(real_ds, scaler = scaler, ds_info = ds_info)
            synth_ds_scaled = scale_data(synth_ds, scaler = scaler, ds_info = ds_info)
            distances = pairwise_distances(synth_ds_scaled, real_ds_scaled, metric = 'euclidean')
        else:
            distances = pairwise_distances(synth_ds, real_ds, metric = 'euclidean')
    # distances = np.min(distances, axis = 1)  # distance to the nearest training sample
    nearest_distances = np.partition(distances, kth = 4, axis = 1)[:, 4]  #  distance to the 5th nearest training sample (to avoid outliers)
    
    # 5.2. Dividing the Sobol test set into 5 quantile based groups
    quantiles = np.quantile(nearest_distances, q = [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    sobol_ds_groups = dict()
    for i in range(len(quantiles) - 1):
        mask = (nearest_distances >= quantiles[i]) & (nearest_distances < quantiles[i + 1]) if i != len(quantiles) - 2 else (nearest_distances >= quantiles[i]) & (nearest_distances <= quantiles[i + 1])
        group_indices = np.where(mask)[0]
        sobol_ds_groups[f"zone_{i}"] = group_indices

    # 5.3. Evaluate fidelity within each group
    per_group_fidelity = dict()
    for key, group in sobol_ds_groups.items():
        # Fidelity measurements
        per_group_fidelity[key] = fidelity_score(bb_preds = synth_bb_preds[group], surr_preds = synth_surrogate_preds[group]).round(3)

    return per_group_fidelity


def neighbour_fidelity_test(synth_ds, scaler, synth_bb_preds, synth_surrogate_preds, ds_info, cat_feature_mask, min_proportion: float = 0.2, **knn_kwargs):
    """
        Test focused on evaluating the fidelity of the surrogate model but when focusing on samples closer to the decision boundary.
        Args:
            - synth_ds: the synthetic test set
            - scaler: the scaler used to normalise the data (used for DECODE)
            - synth_bb_preds: the black-box predictions for the synthetic test set
            - synth_surrogate_preds: the surrogate model predictions for the synthetic test set
            - ds_info: the dataset info object created for the current repository
            - cat_feature_mask: a boolean mask indicating which features are categorical
            - min_proportion: the minimum proportion of neighbours that must belong to a different class for a sample to be considered close to the decision boundary
            - knn_kwargs: additional keyword arguments for the KNN classifier used to find the nearest neighbours
        Returns:
            - metrics (dict): a dictionary containing various fidelity metrics for the samples close to the decision boundary, including fidelity, Jaccard similarity, and Cohen's kappa score
    """    

    # Fit a KNN model to the test set
    if np.sum(cat_feature_mask) > 0:
        D = gower.gower_matrix(synth_ds, cat_features = cat_feature_mask)
        knn = KNN(metric = 'precomputed', 
                  **knn_kwargs)
        knn.fit(D, synth_bb_preds)
    else:
        synth_ds_scaled = scale_data(synth_ds, scaler = scaler, ds_info = ds_info)
        knn = KNN(metric = 'euclidean',
                  **knn_kwargs)
        knn.fit(synth_ds_scaled, synth_bb_preds)

    # obtain prediction probabilities
    probs = knn.predict_proba(synth_ds_scaled if np.sum(cat_feature_mask) == 0 else D)

    # Obtain the number of samples (neighbour-wise) where at least min_proportion of the neighbours belong to a different class
    n_supported_classes = np.sum(probs >= min_proportion, axis = 1)
    boundary_mask = n_supported_classes >= 2
    boundary_samples_idx = np.where(boundary_mask)[0]

    # Obtain different metrics
    ## fidelity
    fid = fidelity_score(bb_preds = synth_bb_preds[boundary_samples_idx], surr_preds = synth_surrogate_preds[boundary_samples_idx])
    ## jaccard
    jaccard = jaccard_similarity(bb_preds = synth_bb_preds[boundary_samples_idx], surr_preds = synth_surrogate_preds[boundary_samples_idx], n_classes = ds_info.n_classes, return_global = False)
    jaccard_global = np.round(np.mean(jaccard), 3)
    # Cohen's kappa
    kappa = cohen_kappa_score(y1 = synth_bb_preds[boundary_samples_idx], y2 = synth_surrogate_preds[boundary_samples_idx])

    return {
        'fidelity': fid,
        'jaccard_global': jaccard_global,
        'jaccard_per_class': jaccard,
        'kappa': np.round(kappa, 3)
    }