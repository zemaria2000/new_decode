"""
    Defining a set of methods to fit different surrogate model variations
"""

# Moved imports to here to avoid issues with multiprocessing...
from xml.parsers.expat import model

from decode_comparison.utils import scale_data
import numpy as np

def _fit_dt_surrogate(trainX, trainY, hyperparams, seed):
    """
        Fit a Decision Tree surrogate model
    """
    from sklearn.tree import DecisionTreeClassifier
    dt_model = DecisionTreeClassifier(random_state = seed, **hyperparams)
    dt_model.fit(trainX, trainY)
    return dt_model

def _fit_decode_surrogate(bb_model, trainX, trainY, scaler, ds_info, seed, hyperparams):
    """
        Fit a DECODE surrogate model
    """
    from decode import ClassificationTree
    decode_model = ClassificationTree(model = bb_model,
                                      scalerX = scaler,
                                      dataset = trainX,
                                      targets = trainY,
                                      feature_types = ds_info.feature_types,
                                      feature_names = ds_info.feature_names,
                                      seed = seed,
                                      use_logging = False)
    decode_model.fit(**hyperparams)
    return decode_model

def _fit_trepan(bb_model, trainX, trainY, seed, cat_feature_idxs, hyperparams):
    """
        Fit a TREPAN surrogate model
    """
    from trepan import Trepan, Oracle
    oracle = Oracle(model = bb_model)
    trepan_model = Trepan(oracle = oracle,
                          categorical_features = cat_feature_idxs,
                          random_state = seed,
                          **hyperparams)
    trepan_model.fit(X = trainX, y = trainY)
    return trepan_model

def _fit_prelim(bb_model, trainX, trainY, seed, dt_hyperparams, prelim_hyperparams):
    """
        Fit a PRELIM surrogate model
    """
    from prelim.prelim import prelim
    from sklearn.tree import DecisionTreeClassifier
    aux_tree = DecisionTreeClassifier(random_state = seed, **dt_hyperparams)
    prelim_model = prelim(X = trainX,
                          y = trainY, 
                          bb_model = bb_model,
                          wb_model = aux_tree,
                          new_size = max(1000, int(1.5*trainX.shape[0])),    # Manual parameter for now...
                          seed = seed,
                          **prelim_hyperparams)
    return prelim_model

def _fit_bat(bb_model, trainX, trainY, seed, categorical_features_idxs, bat_hyperparams):
    """
        Fit a Born Again Tree surrogate model
    """
    from .bat import BornAgainTree
    bat_model = BornAgainTree(categorical_features = categorical_features_idxs,
                              random_state = seed,
                              **bat_hyperparams)
    bat_model.fit(X_original = trainX, 
                  y_original = trainY,
                  teacher = bb_model)
    return bat_model

def _fit_alpa(bb_model, trainX, seed, categorical_features_idxs, dt_hyperparams, alpa_hyperparams):
    """
        Fit an ALPA surrogate model
    """
    from .alpa import ALPA
    from sklearn.tree import DecisionTreeClassifier
    alpa_model = ALPA(blackbox = bb_model,
                      whitebox = DecisionTreeClassifier(random_state = seed, **dt_hyperparams),
                      random_state = seed,
                      categorical_indices = categorical_features_idxs,
                      **alpa_hyperparams)
    alpa_model.fit(X = trainX)
    return alpa_model


def fit_model(model_name: str, 
              bb_model,
              trainX: np.ndarray,
              trainY: np.ndarray,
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
            - trainY (np.ndarray): the training labels to fit the surrogate model (should be the black-box model preds)
            - scaler: the scaler used to normalise the data (used for DECODE)
            - ds_info: the dataset info object created for the current repository
            - seed: the random seed used for reproducibility
            - method_hyperparams: the hyperparameters for the surrogate model to fit
            - dt_hyperparams: the hyperparameters for the Decision Tree model (used for PRELIM and ALPA, otherwise it can be None)
    """

    if model_name.lower() not in ['dt', 'decode', 'trepan', 'prelim', 'alpa', 'bat', 'decode_unlimited', 'decode_optimised']:
        raise ValueError(f"Model name {model_name} is not supported. Please choose from ['dt', 'decode', 'trepan', 'prelim', 'alpa', 'bat'].")
    
    # Create auxiliary variables if required
    if model_name.lower() in ['trepan', 'bat', 'alpa']:
        # extract categorical feature indexes from the ds_info object
        cat_feature_idxs = [i for i, ft in enumerate(ds_info.feature_types) if ft == 'C']
    # Scaling the data
    trainX_scaled = scale_data(trainX, scaler = scaler, ds_info = ds_info)

    if model_name.lower() == 'dt':
        return _fit_dt_surrogate(trainX, trainY, method_hyperparams, seed)
    if model_name.lower() in ['decode', 'decode_unlimited', 'decode_optimised']:
        return _fit_decode_surrogate(bb_model, trainX, trainY, scaler, ds_info, seed, method_hyperparams)
    if model_name.lower() == 'trepan':
        return _fit_trepan(bb_model, trainX_scaled, trainY, seed, cat_feature_idxs, method_hyperparams)
    if model_name.lower() == 'prelim':
        return _fit_prelim(bb_model, trainX_scaled, trainY, seed, dt_hyperparams, method_hyperparams)
    if model_name.lower() == 'alpa':
        return _fit_alpa(bb_model, trainX_scaled, seed, cat_feature_idxs, dt_hyperparams, method_hyperparams)
    if model_name.lower() == 'bat':
        return _fit_bat(bb_model, trainX_scaled, trainY, seed, cat_feature_idxs, method_hyperparams)



##################################################################

def extract_complexity_info(surr_model_name: str, 
                            surr_model):
    """
        Function that will extract all relevant complexity-related information from a fitted surrogate model
    """

    if surr_model_name.lower() in ['dt', 'prelim', 'alpa']:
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

    elif surr_model_name.lower() in ['decode', 'decode_unlimited', 'decode_optimised']:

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