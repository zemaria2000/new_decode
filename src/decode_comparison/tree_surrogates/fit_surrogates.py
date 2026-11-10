"""
    Defining a set of methods to fit different surrogate model variations
"""

from decode_comparison.utils import scale_data
import numpy as np
import time

def _fit_dt_surrogate(trainX, bb_model_preds, hyperparams, seed):
    """
        Fit a Decision Tree surrogate model
    """
    from sklearn.tree import DecisionTreeClassifier
    t0 = time.perf_counter()
    dt_model = DecisionTreeClassifier(random_state = seed, **hyperparams)
    dt_model.fit(trainX, bb_model_preds)
    t1 = time.perf_counter()
    return dt_model, t1-t0

def _fit_decode_surrogate(bb_model, trainX, bb_model_preds, bb_model_probs, scaler, ds_info, seed, hyperparams):
    """
        Fit a DECODE surrogate model
    """
    from decode import ClassificationTreeNumba
    t0 = time.perf_counter()
    decode_model = ClassificationTreeNumba(model = bb_model,
                                      scalerX = scaler,
                                      dataset = trainX,
                                      targets = bb_model_preds,
                                      target_probs = bb_model_probs,
                                      feature_types = ds_info.feature_types,
                                      feature_names = ds_info.feature_names,
                                      seed = seed,
                                      use_logging = False)
    decode_model.fit(**hyperparams)
    t1 = time.perf_counter()
    return decode_model, t1-t0

def _fit_trepan(bb_model, trainX, trainY, seed, cat_feature_idxs, hyperparams):
    """
        Fit a TREPAN surrogate model
    """
    from trepan import Trepan, Oracle
    t0 = time.perf_counter()
    oracle = Oracle(model = bb_model)
    trepan_model = Trepan(oracle = oracle,
                          categorical_features = cat_feature_idxs,
                          random_state = seed,
                          **hyperparams)
    trepan_model.fit(X = trainX, y = trainY)
    t1 = time.perf_counter()
    return trepan_model, t1-t0

def _fit_prelim(bb_model, trainX, trainY, seed, dt_hyperparams, prelim_hyperparams):
    """
        Fit a PRELIM surrogate model
    """
    from prelim.prelim import prelim
    from sklearn.tree import DecisionTreeClassifier
    t0 = time.perf_counter()
    aux_tree = DecisionTreeClassifier(random_state = seed, **dt_hyperparams)
    prelim_model = prelim(X = trainX,
                          y = trainY, 
                          bb_model = bb_model,
                          wb_model = aux_tree,
                          new_size = max(1000, int(1.5*trainX.shape[0])),    # Manual parameter for now...
                          seed = seed,
                          **prelim_hyperparams)
    t1 = time.perf_counter()
    return prelim_model, t1-t0

def _fit_bat(bb_model, trainX, trainY, seed, categorical_features_idxs, bat_hyperparams):
    """
        Fit a Born Again Tree surrogate model
    """
    from .bat import BornAgainTree
    t0 = time.perf_counter()
    bat_model = BornAgainTree(categorical_features = categorical_features_idxs,
                              random_state = seed,
                              **bat_hyperparams)
    bat_model.fit(X_original = trainX, 
                  y_original = trainY,
                  teacher = bb_model)
    t1 = time.perf_counter()
    return bat_model, t1-t0

def _fit_alpa(bb_model, trainX, seed, categorical_features_idxs, dt_hyperparams, alpa_hyperparams):
    """
        Fit an ALPA surrogate model
    """
    from .alpa import ALPA
    from sklearn.tree import DecisionTreeClassifier
    t0 = time.perf_counter()
    alpa_model = ALPA(blackbox = bb_model,
                      whitebox = DecisionTreeClassifier(random_state = seed, **dt_hyperparams),
                      random_state = seed,
                      categorical_indices = categorical_features_idxs,
                      **alpa_hyperparams)
    alpa_model.fit(X = trainX)
    t1 = time.perf_counter()
    return alpa_model, t1-t0


def fit_model(model_name: str, 
              bb_model,
              trainX: np.ndarray,
              trainY: np.ndarray,
              bb_model_preds: np.ndarray,
              bb_model_probs: np.ndarray,
              scaler,
              ds_info,
              seed,
              method_hyperparams,
              dt_hyperparams = None):
    """
        Overall function that will allow us to more easily fit a surrogate model given the model name and the necessary data
        Args:
            - model_name (str): the name of the surrogate model to fit
            - bb_model: the black-box model to be explained (already fitted)
            - trainX (np.ndarray): the training data to fit the surrogate model (not normalised)
            - trainY (np.ndarray): the training labels from the dataset (could be the original labels if using the real dataset, or none if using a synthetic dataset)
            - scaler: the scaler used to normalise the data (used for DECODE)
            - ds_info: the dataset info object created for the current repository
            - seed: the random seed used for reproducibility
            - method_hyperparams: the hyperparameters for the surrogate model to fit
            - dt_hyperparams: the hyperparameters for the Decision Tree model (used for PRELIM and ALPA, otherwise it can be None)
    """

    if model_name.lower() not in ['dt', 'decode', 'trepan', 'prelim_kde', 'prelim_unif', 'prelim_gmm', 'prelim_smote', 'alpa', 'bat', 'decode_unl', 'decode_opt']:
        raise ValueError(f"Model name {model_name} is not supported. Please choose from ['dt', 'decode', 'trepan', 'prelim', 'alpa', 'bat'].")
    
    # Create auxiliary variables if required
    if model_name.lower() in ['trepan', 'bat', 'alpa']:
        # extract categorical feature indexes from the ds_info object
        cat_feature_idxs = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
    # Scaling the data
    trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)

    # DT - should be trained on the labels from the black-box model
    if model_name.lower() == 'dt':
        return _fit_dt_surrogate(trainX, bb_model_preds, method_hyperparams, seed)
    # DECODE - should be trained on the black-box labels + probs
    if 'decode' in model_name.lower():
        return _fit_decode_surrogate(bb_model, trainX, bb_model_preds, bb_model_probs, scaler, ds_info, seed, method_hyperparams)
    # TREPAN - it does not actually require a y val, as it will continuously query the black-box model. We provide it anyway
    if model_name.lower() == 'trepan':
        return _fit_trepan(bb_model, trainX_scaled, trainY, seed, cat_feature_idxs, method_hyperparams)
    # PRELIM uses the real labels from the dataset, and it then generates new sets of points which will be labelled by the black-box model
    if 'prelim' in model_name.lower():
        return _fit_prelim(bb_model, trainX_scaled, trainY, seed, dt_hyperparams, method_hyperparams)
    # ALPA does not require labels from the dataset
    if model_name.lower() == 'alpa':
        return _fit_alpa(bb_model, trainX_scaled, seed, cat_feature_idxs, dt_hyperparams, method_hyperparams)
    # Similar to TREPAN, BAT will continuously query the black-box model. Nonetheless, for validation purposes, and if using 'original' mode, it will also require the original dataset labels
    if model_name.lower() == 'bat':
        return _fit_bat(bb_model, trainX_scaled, trainY, seed, cat_feature_idxs, method_hyperparams)



##################################################################

def extract_complexity_info(surr_model_name: str, 
                            surr_model):
    """
        Function that will extract all relevant complexity-related information from a fitted surrogate model
    """

    if surr_model_name.lower() in ['dt', 'alpa'] or surr_model_name.lower() in ['prelim_kde', 'prelim_unif', 'prelim_gmm', 'prelim_smote']:
        if surr_model_name.lower() == 'alpa':
            tree = surr_model.rule_model_.tree_
        else:
            tree = surr_model.tree_
        # 1. Direct size and depth info
        total_nodes = tree.node_count
        max_depth = tree.max_depth
        n_leaves = tree.n_leaves
        n_internal = total_nodes - n_leaves
        # 2. Rule length
        def _get_rule_lenghts(node_id = 0, depth = 0):
            if tree.children_left[node_id] == -1:
                return [depth]
            lengths = []
            left_child = tree.children_left[node_id]
            right_child = tree.children_right[node_id]
            if left_child != -1:
                lengths.extend(_get_rule_lenghts(left_child, depth + 1))
            if right_child != -1:
                lengths.extend(_get_rule_lenghts(right_child, depth + 1))
            return lengths
        rule_lengths = _get_rule_lenghts()
        avg_rule_length = np.mean(rule_lengths)
        # 3. total number of processed samples
        total_samples = tree.n_node_samples[0]

    elif surr_model_name.lower() == 'trepan':

        # 1. Direct size and depth info
        n_internal = surr_model.n_internal_nodes_
        n_leaves = surr_model.n_leaves_
        total_nodes = n_internal + n_leaves
        max_depth = surr_model.depth_

        # Rule length
        nodes_list = surr_model.nodes_

        def _get_rule_lengths(node, current_depth = 0):

            if node.is_leaf:
                return [current_depth]

            lengths = []
            for child in node.children:
                if child is not None:
                    lengths.extend(_get_rule_lengths(child, current_depth + 1))
            return lengths

        rule_lengths = _get_rule_lengths(nodes_list[0])
        avg_rule_length = np.mean(rule_lengths)

        # 2. total number of processed samples
        total_samples = surr_model.n_generated_instances_   # NOTE: These are just the synthetic instances...

    elif surr_model_name.lower() == 'bat':
        
        root = surr_model.root_

        n_internal = 0
        n_leaves = 0
        max_depth = 0
        lengths = []
        stack = [(root, 0)]

        while stack:
            node, depth = stack.pop()
            max_depth = max(max_depth, depth)

            if node.is_leaf:
                n_leaves += 1
                lengths.append(depth)
            else:
                if node.left is None or node.right is None:
                    raise ValueError("An internal BAT node must have two children.")
                n_internal += 1
                stack.append((node.right, depth + 1))
                stack.append((node.left, depth + 1))
        total_nodes = n_internal + n_leaves
        avg_rule_length = np.mean(lengths)

        # 2. total number of processed samples
        total_samples = total_nodes * surr_model.ns_ + surr_model.X_original_.shape[0]  # NOTE: For each node, BAT creates ns_ synthetic samples. We also have the original sapmles that were used to fit the model!

    elif 'decode' in surr_model_name.lower():

        n_leaves = np.sum(np.array(surr_model.LEAF) == 1)
        total_nodes = len(surr_model.LEAF)
        n_internal = total_nodes - n_leaves
        max_depth = max(surr_model.DEPTH)

        # extracting all tree paths
        paths = surr_model.extract_base_paths()
        rule_lengths = [len(path) for path in paths]
        avg_rule_length = np.mean(rule_lengths)

        # Total training length
        total_samples = surr_model.dataset.shape[0]

    return {
        'n_internal_nodes': n_internal,
        'n_leaves': n_leaves,
        'total_nodes': total_nodes,
        'max_depth': max_depth,
        'avg_rule_length': avg_rule_length,
        'total_length': total_samples
    }