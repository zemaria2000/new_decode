"""
    Defining a set of methods to fit different surrogate model variations
"""

from decode_comparison.utils import scale_data
import numpy as np
import time

try:
    from trepan import Trepan as _BaseTrepan
except ImportError:
    _BaseTrepan = object


class SafeTrepan(_BaseTrepan):
    """
        Trepan subclass enforcing an optional max_depth cap and guarding against
        empty child instance pools during _refresh_estimates.
    """

    def __init__(self, *args, max_depth: int | None = None, **kwargs):
        self.max_depth = max_depth
        super().__init__(*args, **kwargs)

    def _validate_parameters(self) -> None:
        super()._validate_parameters()
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth must be >= 0 or None")

    def _decide_leaf(self, node) -> bool:
        if self.max_depth is not None and node.depth >= self.max_depth:
            return True
        return super()._decide_leaf(node)

    def _refresh_estimates(self, node) -> None:
        _, y_pool = node.pool()
        if len(y_pool) == 0:
            node.class_counts = {}
            node.label = node.parent.label if node.parent is not None else None
            node.fidelity = 1.0
            return
        super()._refresh_estimates(node)


def _snap_categorical_columns(X_synth: np.ndarray, trainX: np.ndarray, cat_feature_idxs: list, gen_name: str) -> np.ndarray:
    """
        Project continuous synthetic values in categorical columns back onto valid
        discrete category codes observed in trainX.
    """
    if not cat_feature_idxs or len(X_synth) == 0:
        return X_synth
    X_out = X_synth.copy()
    for j in cat_feature_idxs:
        observed = np.sort(np.unique(trainX[:, j]))
        if len(observed) == 1:
            X_out[:, j] = observed[0]
        elif gen_name == 'unif':
            span = observed[-1] - observed[0]
            if span > 0:
                scaled = (X_out[:, j] - observed[0]) / span
                idx = np.clip(np.floor(scaled * len(observed)).astype(int), 0, len(observed) - 1)
                X_out[:, j] = observed[idx]
            else:
                X_out[:, j] = observed[0]
        else:
            idx = np.argmin(np.abs(X_out[:, j:j + 1] - observed[None, :]), axis = 1)
            X_out[:, j] = observed[idx]
    return X_out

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
    from trepan import Oracle
    t0 = time.perf_counter()
    oracle = Oracle(model = bb_model)
    trepan_model = SafeTrepan(oracle = oracle,
                              categorical_features = cat_feature_idxs,
                              random_state = seed,
                              **hyperparams)
    trepan_model.fit(X = trainX, y = trainY)
    t1 = time.perf_counter()
    return trepan_model, t1-t0

def _fit_prelim(bb_model, trainX, bb_model_preds, seed, cat_feature_idxs, dt_hyperparams, prelim_hyperparams):
    """
        Fit a PRELIM surrogate model using black-box predictions on both real and
        synthetic points, snapping categorical features and avoiding Gen_smote
        training-row duplication when new_size < 2 * len(trainX).
    """
    from prelim.generators import build_generator
    from sklearn.tree import DecisionTreeClassifier

    t0 = time.perf_counter()
    params = dict(prelim_hyperparams)
    gen_name = params['gen_name']
    proba = params.get('proba', False)
    new_size = params.get('new_size', max(1000, int(1.5 * trainX.shape[0])))
    n_train = trainX.shape[0]
    if new_size < n_train:
        raise ValueError(f"new_size ({new_size}) must be at least len(trainX) ({n_train})")

    n_synth = new_size - n_train
    aux_tree = DecisionTreeClassifier(random_state = seed, **dt_hyperparams)

    if n_synth > 0:
        gen = build_generator(gen_name, seed = seed)
        gen.fit(trainX, bb_model_preds, metamodel = bb_model)
        if gen_name == 'smote':
            # Gen_smote returns trainX followed by synthetic SMOTE rows only when
            # requested size > n_train; request n_train + n_synth and drop duplicates.
            X_synth = gen.sample(n_train + n_synth)[n_train:n_train + n_synth]
        else:
            X_synth = gen.sample(n_synth)
        X_synth = _snap_categorical_columns(X_synth, trainX, cat_feature_idxs, gen_name)
        X_combined = np.concatenate([X_synth, trainX], axis = 0)
        batch_size = 5000
        if proba:
            class_one_idx = int(np.where(bb_model.classes_ == 1)[0][0])
            y_combined = np.concatenate([
                bb_model.predict_proba(X_combined[i:i + batch_size])[:, class_one_idx]
                for i in range(0, len(X_combined), batch_size)
            ], axis = 0)
        else:
            y_synth = np.concatenate([
                bb_model.predict(X_synth[i:i + batch_size])
                for i in range(0, len(X_synth), batch_size)
            ], axis = 0)
            y_combined = np.concatenate([y_synth, bb_model_preds], axis = 0)
    else:
        X_combined = trainX
        if proba:
            class_one_idx = int(np.where(bb_model.classes_ == 1)[0][0])
            y_combined = bb_model.predict_proba(trainX)[:, class_one_idx]
        else:
            y_combined = bb_model_preds

    aux_tree.fit(X_combined, y_combined)
    t1 = time.perf_counter()
    return aux_tree, t1-t0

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
    if model_name.lower() in ['trepan', 'bat', 'alpa'] or 'prelim' in model_name.lower():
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
    # PRELIM - train consistently on black-box predictions for both real and synthetic samples
    if 'prelim' in model_name.lower():
        return _fit_prelim(bb_model, trainX_scaled, bb_model_preds, seed, cat_feature_idxs, dt_hyperparams, method_hyperparams)
    # ALPA does not require labels from the dataset
    if model_name.lower() == 'alpa':
        return _fit_alpa(bb_model, trainX_scaled, seed, cat_feature_idxs, dt_hyperparams, method_hyperparams)
    # BAT - only pass y_original when pruning selection explicitly uses original true labels
    if model_name.lower() == 'bat':
        y_bat = trainY if method_hyperparams.get('selection', 'original') == 'original' else None
        return _fit_bat(bb_model, trainX_scaled, y_bat, seed, cat_feature_idxs, method_hyperparams)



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
        # 3. total number of processed samples & oracle queries
        total_samples = int(tree.n_node_samples[0])
        if surr_model_name.lower() == 'alpa':
            n_real = len(surr_model.train_indices_) + len(surr_model.validation_indices_)
            n_art_total = sum(int(r['n_artificial']) for r in getattr(surr_model, 'search_results_', []))
            total_oracle_queries = int(n_real + n_art_total)
        else:
            total_oracle_queries = total_samples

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
        avg_rule_length = float(np.mean(rule_lengths))

        # 2. total number of processed samples & oracle queries (real + synthetic)
        total_oracle_queries = int(surr_model.n_oracle_queries_)
        total_samples = total_oracle_queries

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
        avg_rule_length = float(np.mean(lengths))

        # 2. exact pre-pruning oracle queries and total processed samples from growth_stats_
        growth_stats = getattr(surr_model, 'growth_stats_', None)
        if growth_stats is not None and 'teacher_rows' in growth_stats:
            total_oracle_queries = int(growth_stats['teacher_rows'])
            if getattr(surr_model, 'selection', 'original') == 'original':
                total_samples = int(total_oracle_queries + surr_model.X_original_.shape[0])
            else:
                total_samples = total_oracle_queries
        else:
            total_samples = int(total_nodes * surr_model.ns_ + surr_model.X_original_.shape[0])
            total_oracle_queries = total_samples

    elif 'decode' in surr_model_name.lower():

        leaf_mask = np.array(surr_model.LEAF) == 1
        depths = np.array(surr_model.DEPTH)
        n_leaves = int(np.sum(leaf_mask))
        total_nodes = len(surr_model.LEAF)
        n_internal = total_nodes - n_leaves
        max_depth = int(np.max(depths))

        # Rule length = number of decision splits (depth) to each leaf, matching all other surrogates
        rule_lengths = depths[leaf_mask]
        avg_rule_length = float(np.mean(rule_lengths))

        # Total training length & oracle queries
        total_samples = int(surr_model.dataset.shape[0])
        total_oracle_queries = total_samples

    return {
        'n_internal_nodes': int(n_internal),
        'n_leaves': int(n_leaves),
        'total_nodes': int(total_nodes),
        'max_depth': int(max_depth),
        'avg_rule_length': float(avg_rule_length),
        'total_length': int(total_samples),
        'total_oracle_queries': int(total_oracle_queries),
    }