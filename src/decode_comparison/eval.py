"""
    Contains multiple elements that allow to evaluate the performance of DECODE/other surrogates, including just simple metrics functions to overall tests used throguhout the project
"""

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef
from .utils import scale_data
from sklearn.metrics import pairwise_distances, mean_absolute_error, mean_squared_error, r2_score
import gower
from sklearn.neighbors import KNeighborsClassifier as KNN, NearestNeighbors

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
    if len(bb_preds) == 0:
        return np.nan
    fidelity = np.sum(surr_preds == bb_preds)/len(bb_preds)

    return np.round(fidelity, 3)


def correctness_score(y_true: np.ndarray, surr_preds: np.ndarray):
    """
        Function that computes the correctness score of a surrogate model, which is defined as the accuracy of the surrogate model predictions with respect to the true labels.
    """
    if len(y_true) == 0:
        return np.nan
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

def _gower_l1_embed(X, Y=None, cat_feature_mask=None):
    """
        Embed mixed numerical/categorical data so that Manhattan (L1) distance divided
        by n_features equals exact Gower distance without allocating an O(N^2) matrix.
        Numerical columns are scaled by their combined range; each categorical column is
        one-hot encoded with value 0.5 so any mismatch contributes 0.5 + 0.5 = 1.0 in L1.
    """
    X_arr = np.asarray(X, dtype=float)
    Y_arr = None if Y is None else np.asarray(Y, dtype=float)
    n_features = X_arr.shape[1]

    if cat_feature_mask is None:
        cat_mask = np.zeros(n_features, dtype=bool)
    else:
        cat_mask = np.asarray(cat_feature_mask, dtype=bool)

    combined = X_arr if Y_arr is None else np.vstack((X_arr, Y_arr))
    n_x = X_arr.shape[0]
    parts = []

    num_idx = np.flatnonzero(~cat_mask)
    if len(num_idx) > 0:
        Z_num = combined[:, num_idx].astype(np.float32, copy=True)
        mins = np.nanmin(Z_num, axis=0)
        maxs = np.nanmax(Z_num, axis=0)
        ranges = maxs - mins
        nonzero = ranges > 0
        Z_num[:, nonzero] = (Z_num[:, nonzero] - mins[nonzero]) / ranges[nonzero]
        Z_num[:, ~nonzero] = 0.0
        parts.append(Z_num)

    cat_idx = np.flatnonzero(cat_mask)
    for j in cat_idx:
        col = combined[:, j]
        uniques, inv = np.unique(col, return_inverse=True)
        if len(uniques) <= 1:
            continue
        oh = np.zeros((combined.shape[0], len(uniques)), dtype=np.float32)
        oh[np.arange(combined.shape[0]), inv] = 0.5
        parts.append(oh)

    if not parts:
        Z_emb = np.zeros((combined.shape[0], 1), dtype=np.float32)
    else:
        Z_emb = np.hstack(parts)

    if Y_arr is None:
        return Z_emb, n_features
    return Z_emb[:n_x], Z_emb[n_x:], n_features


def compute_zone_groups(real_ds, synth_ds, ds_info, scaler, cat_feature_mask=None, kth_neighbor: int = 5):
    """
        Precompute the 5 quantile-based distance zone index groups for synth_ds relative
        to real_ds. Depends only on the dataset (independent of BB model and surrogate).
    """
    if cat_feature_mask is None:
        cat_feature_mask = np.zeros(real_ds.shape[1], dtype=bool)
    else:
        cat_feature_mask = np.asarray(cat_feature_mask, dtype=bool)

    k = min(kth_neighbor, len(real_ds))
    if np.sum(cat_feature_mask) > 0:
        synth_emb, real_emb, n_features = _gower_l1_embed(synth_ds, real_ds, cat_feature_mask=cat_feature_mask)
        nn = NearestNeighbors(n_neighbors=k, metric='manhattan')
        nn.fit(real_emb)
        dists, _ = nn.kneighbors(synth_emb)
        nearest_distances = dists[:, -1] / n_features
    else:
        if scaler is not None:
            real_ds_scaled = scale_data(real_ds, scaler=scaler, ds_info=ds_info)
            synth_ds_scaled = scale_data(synth_ds, scaler=scaler, ds_info=ds_info)
        else:
            real_ds_scaled = real_ds
            synth_ds_scaled = synth_ds
        nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
        nn.fit(real_ds_scaled)
        dists, _ = nn.kneighbors(synth_ds_scaled)
        nearest_distances = dists[:, -1]

    quantiles = np.quantile(nearest_distances, q=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    sobol_ds_groups = dict()
    for i in range(len(quantiles) - 1):
        mask = (
            (nearest_distances >= quantiles[i]) & (nearest_distances < quantiles[i + 1])
            if i != len(quantiles) - 2
            else (nearest_distances >= quantiles[i]) & (nearest_distances <= quantiles[i + 1])
        )
        sobol_ds_groups[f"zone_{i}"] = np.where(mask)[0]

    return sobol_ds_groups


def multiple_zone_fidelity_test(real_ds, synth_ds, synth_bb_preds, synth_surrogate_preds, ds_info, scaler, cat_feature_mask = None, precomputed_zones = None):
    """
        Evaluating the fidelity of the surrogate model across different zones of the input space, based on the distance between the samples in the Sobol test set and those in the training set.
        Args:
            - real_ds: the real training dataset
            - synth_ds: the synthetic target test set
            - synth_bb_preds: the black-box predictions for the synthetic test set
            - synth_surrogate_preds: the surrogate model predictions for the synthetic test set
            - scaler: the scaler used to normalise the data (used for DECODE)
            - cat_feature_mask: a boolean mask indicating which features are categorical
            - precomputed_zones: optional dict from compute_zone_groups() to avoid recomputing distances
        Returns:
            - per_group_fidelity (dict): fidelity scores for each distance quantile zone
    """
    if precomputed_zones is not None:
        sobol_ds_groups = precomputed_zones
    else:
        sobol_ds_groups = compute_zone_groups(
            real_ds=real_ds,
            synth_ds=synth_ds,
            ds_info=ds_info,
            scaler=scaler,
            cat_feature_mask=cat_feature_mask,
        )

    per_group_fidelity = dict()
    for key, group in sobol_ds_groups.items():
        per_group_fidelity[key] = np.round(
            fidelity_score(bb_preds=synth_bb_preds[group], surr_preds=synth_surrogate_preds[group]),
            3,
        )

    return per_group_fidelity


def compute_boundary_indices(synth_ds, scaler, synth_bb_preds, ds_info, cat_feature_mask, min_proportion: float = 0.2, **knn_kwargs):
    """
        Precompute indices of synthetic samples near the black-box decision boundary.
        Depends only on (dataset, bb_model), independent of the surrogate model.
        Uses exact Gower-equivalent Manhattan L1 embedding for mixed features to avoid O(N^2) RAM.
    """
    cat_mask = np.zeros(synth_ds.shape[1], dtype=bool) if cat_feature_mask is None else np.asarray(cat_feature_mask, dtype=bool)
    if np.sum(cat_mask) > 0:
        synth_rep, _ = _gower_l1_embed(synth_ds, None, cat_feature_mask=cat_mask)
        knn = KNN(metric='manhattan', **knn_kwargs)
    else:
        synth_rep = scale_data(synth_ds, scaler=scaler, ds_info=ds_info)
        knn = KNN(metric='euclidean', **knn_kwargs)

    knn.fit(synth_rep, synth_bb_preds)
    probs = knn.predict_proba(synth_rep)

    n_supported_classes = np.sum(probs >= min_proportion, axis=1)
    boundary_mask = n_supported_classes >= 2
    return np.where(boundary_mask)[0]


def neighbour_fidelity_test(synth_ds, scaler, synth_bb_preds, synth_surrogate_preds, ds_info, cat_feature_mask, min_proportion: float = 0.2, precomputed_boundary_idx = None, **knn_kwargs):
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
            - precomputed_boundary_idx: optional array from compute_boundary_indices() to avoid recomputing k-NN
            - knn_kwargs: additional keyword arguments for the KNN classifier used to find the nearest neighbours
        Returns:
            - metrics (dict): a dictionary containing various fidelity metrics for the samples close to the decision boundary, including fidelity, Jaccard similarity, and Cohen's kappa score
    """
    if precomputed_boundary_idx is not None:
        boundary_samples_idx = precomputed_boundary_idx
    else:
        boundary_samples_idx = compute_boundary_indices(
            synth_ds=synth_ds,
            scaler=scaler,
            synth_bb_preds=synth_bb_preds,
            ds_info=ds_info,
            cat_feature_mask=cat_feature_mask,
            min_proportion=min_proportion,
            **knn_kwargs,
        )

    if len(boundary_samples_idx) == 0:
        return {
            'fidelity': np.nan,
            'jaccard_global': np.nan,
            'jaccard_per_class': np.full(ds_info.n_classes, np.nan),
            'kappa': np.nan
        }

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