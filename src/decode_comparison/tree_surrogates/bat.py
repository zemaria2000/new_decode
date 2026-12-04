"""Born-again trees following Breiman and Shang (1996), Sections 2 and 4.

NumPy is the only required dependency. Python >= 3.10 is required.

Example
-------
    from bat import BornAgainTree
    model = BornAgainTree(random_state=42)
    model.fit(X_train, y_train, fitted_teacher)
    predictions = model.predict(X_test)
    print(model.complexity_metrics())

Growth labels fresh, node-conditioned smeared examples using teacher.predict.
The default pruning selection uses original TRUE targets, as in the paper.
Use selection='teacher_original' or 'smeared' for fidelity-oriented selection.
No test-set observations or labels should be supplied to fit.

Implementation choices beyond the paper are explicit: zero-gain splits are
allowed by default; negative weakest-link alphas are preserved; growth is
uncapped unless limits are supplied; rejection sampling has a finite guard.
Binary categorical classification and categorical regression use exact ordered
searches. Multiclass categorical search is exhaustive up to a declared limit;
use categorical_split='ordered' to explicitly enable an approximation instead.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Any, Callable

import numpy as np

__all__ = ['BornAgainTree', 'Node', 'SamplingLimitError']


class SamplingLimitError(RuntimeError):
    """Not enough accepted examples before the rejection-sampling budget."""


@dataclass
class Node:
    depth: int
    probability: float = 0.0
    cost: float = 0.0
    value: Any = None
    feature: int | None = None
    threshold: float | None = None
    categories: frozenset | None = None
    left: Node | None = None
    right: Node | None = None
    n_original: int = 0
    n_synthetic: int = 0
    stop_reason: str | None = None
    sample_source: str = 'fresh'

    @property
    def is_leaf(self):
        return self.feature is None


class BornAgainTree:
    """Fit a CART-like representer of an already fitted scalar-output teacher.

    Parameters
    ----------
    task : {'classification', 'regression'}
    ns : int or None
        Accepted synthetic cases PER NODE. None uses len(X_original), which
        follows the paper but may be expensive. The effective value must be >=2.
    smear_probability : float in [0, 1]
        Independently replace coordinates using empirical marginal draws.
    max_depth, max_leaves : int or None
        Optional growth limits, measured with root depth 0. Defaults are uncapped.
        A leaf budget is consumed in depth-first, left-before-right order.
    min_original_leaf : int, default 1
        Original-data occupancy required in EACH child of a proposed split.
    min_original_split : int, default 2
        Stop nodes with fewer original cases; corresponds to the optional
        node-occupancy threshold discussed in Section 4.2.
    min_node_cost : nonnegative float, default 0
        Stop when probability-weighted node cost is <= this threshold.
    min_impurity_decrease : nonnegative float, default 0
        Optional local split-gain threshold, not probability weighted.
    allow_zero_gain : bool, default True
        Permit interaction-enabling splits whose local gain is zero.
    max_generated_per_node : int or None, default 1_000_000
        Rejection-sampling budget per node; None removes this safeguard.
    on_sampling_failure : {'raise', 'leaf'}, default 'raise'
        'leaf' retains a child as a leaf estimated from its parent's samples.
        This changes the paper's procedure and emits a warning. A root sampling
        failure always raises because no parent estimate is available.
    categorical_features : sequence of integer indices or None
        Numeric-coded categorical features must be explicitly supplied.
        Other columns are inferred categorical if they cannot convert to float.
    categorical_split : {'exact', 'ordered'}, default 'exact'
        Binary classification and regression always use exact ordered searches.
        For multiclass targets, 'exact' enumerates every binary category subset;
        'ordered' tests orderings by each class proportion (an approximation).
    max_categories_exact : int or None, default 16
        Raise rather than silently approximate an oversized multiclass feature.
        None permits exhaustive search at any cardinality (exponential cost).
    selection : {'original', 'teacher_original', 'smeared'}
        Minimum error against true original y, teacher(original X), or teacher
        predictions on independent smeared inputs. Default is 'original'.
        Tied scores select the smallest subtree. Classification uses error rate;
        regression uses MSE. y_original may be None for teacher-based selection.
    selection_size : positive int or None
        Independent smeared selection sample size; None uses len(X_original).
    negative_alpha : {'preserve', 'clip'}, default 'preserve'
        Raw signed weakest-link steps retain intermediate candidate subtrees.
        'clip' collapses all negative steps to zero for legacy behaviour.
        Independent node-cost estimates can produce negative alphas.
    teacher_input_transform : callable or None
        Optional adapter applied to reconstructed teacher inputs. DataFrame
        column names/dtypes and ndarray dtypes are preserved by default.
    random_state : nonnegative int or None

    Attributes
    ----------
    root_ : Node
        Selected, pruned tree; compatible with the original implementation.
    n_leaves_, leaf_count_ : int
        Both refer to the SELECTED tree, not the pre-pruning tree.
    n_leaves_before_pruning_, max_depth_, n_internal_nodes_, total_nodes_ : int
    pruning_path_ : list of (leaf_count, selection_loss)
    pruning_details_ : list of dict
        Adds signed alpha leading to the next subtree.
    growth_stats_ : dict
        Sampling counts, teacher calls, stopping reasons, approximation usage.
    """

    def __init__(self, *, task='classification', ns=None, smear_probability=.5,
                 max_depth=None, max_leaves=None, min_original_leaf=1,
                 min_original_split=2, min_node_cost=0., min_impurity_decrease=0.,
                 allow_zero_gain=True, max_generated_per_node=1_000_000,
                 on_sampling_failure='raise', categorical_features=None,
                 categorical_split='exact', max_categories_exact=16,
                 selection='original', selection_size=None,
                 negative_alpha='preserve', teacher_input_transform: Callable | None = None,
                 random_state=None):
        self.task = task
        self.ns = ns
        self.smear_probability = smear_probability
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.min_original_leaf = min_original_leaf
        self.min_original_split = min_original_split
        self.min_node_cost = min_node_cost
        self.min_impurity_decrease = min_impurity_decrease
        self.allow_zero_gain = allow_zero_gain
        self.max_generated_per_node = max_generated_per_node
        self.on_sampling_failure = on_sampling_failure
        self.categorical_features = categorical_features
        self.categorical_split = categorical_split
        self.max_categories_exact = max_categories_exact
        self.selection = selection
        self.selection_size = selection_size
        self.negative_alpha = negative_alpha
        self.teacher_input_transform = teacher_input_transform
        self.random_state = random_state
        self._validate_parameters()

    def _validate_parameters(self):
        choices = {'task': ('classification', 'regression'),
                   'selection': ('original', 'teacher_original', 'smeared'),
                   'categorical_split': ('exact', 'ordered'),
                   'negative_alpha': ('preserve', 'clip'),
                   'on_sampling_failure': ('raise', 'leaf')}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f'{name} must be one of {allowed}')
        for name, minimum, optional in [
            ('ns', 2, True), ('max_depth', 0, True), ('max_leaves', 1, True),
            ('min_original_leaf', 1, False), ('min_original_split', 2, False),
            ('max_generated_per_node', 1, True), ('selection_size', 1, True),
            ('max_categories_exact', 2, True), ('random_state', 0, True)]:
            value = getattr(self, name)
            if optional and value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}' + (' or None' if optional else ''))
        for name in ('min_node_cost', 'min_impurity_decrease', 'smear_probability'):
            value = getattr(self, name)
            if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.smear_probability > 1:
            raise ValueError('smear_probability must lie in [0, 1]')
        if not isinstance(self.allow_zero_gain, (bool, np.bool_)):
            raise ValueError('allow_zero_gain must be Boolean')
        if self.teacher_input_transform is not None and not callable(self.teacher_input_transform):
            raise TypeError('teacher_input_transform must be callable or None')

    @staticmethod
    def _matrix(X, n_features=None):
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or min(X.shape) == 0:
            raise ValueError('X must be a nonempty 2-D matrix')
        if n_features is not None and X.shape[1] != n_features:
            raise ValueError('wrong number of features')
        for value in X.flat:
            if value is None or (isinstance(value, Real) and not np.isfinite(value)):
                raise ValueError('missing and non-finite feature values are unsupported')
            try:
                if bool(value != value):
                    raise ValueError('missing feature value')
                hash(value)
            except (TypeError, ValueError) as exc:
                raise ValueError('features must contain nonmissing, hashable scalar values') from exc
        return X

    def _target(self, y, n):
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != n:
            raise ValueError('targets must contain one scalar per input row')
        if self.task == 'regression':
            y = y.astype(float)
            if not np.all(np.isfinite(y)):
                raise ValueError('regression targets/predictions must be finite')
        else:
            for value in y:
                if value is None:
                    raise ValueError('classification labels must be nonmissing scalars')
                try:
                    hash(value)
                    if bool(value != value) or (isinstance(value, Real) and not np.isfinite(value)):
                        raise ValueError('non-finite class label')
                except (ValueError, TypeError) as exc:
                    raise ValueError('classification labels must be nonmissing, hashable scalars') from exc
        return y

    @staticmethod
    def _factorize(values):
        # Stable factorization does not require heterogeneous labels to be sortable.
        lookup, unique, codes = {}, [], np.empty(len(values), dtype=int)
        for i, value in enumerate(values):
            if value not in lookup:
                lookup[value] = len(unique)
                unique.append(value)
            codes[i] = lookup[value]
        return unique, codes

    def _teacher_predict(self, X):
        if self._frame_template_ is not None:
            # Reconstruct using original columns independently (mixed dtypes).
            frame = self._frame_template_.iloc[np.zeros(len(X), dtype=int)].copy()
            frame.index = range(len(X))
            for j in range(self.n_features_in_):
                name = frame.columns[j]
                frame[name] = X[:, j]
                frame[name] = frame[name].astype(self._frame_template_.dtypes.iloc[j])
            teacher_X = frame
        else:
            teacher_X = np.asarray(X, dtype=self._input_dtype_)
        if self.teacher_input_transform is not None:
            teacher_X = self.teacher_input_transform(teacher_X)
        self.growth_stats_['teacher_calls'] += 1
        self.growth_stats_['teacher_rows'] += len(X)
        batch_size = 5000
        if len(X) > batch_size:
            if hasattr(teacher_X, 'iloc'):
                parts = [np.asarray(self.teacher_.predict(teacher_X.iloc[i:i + batch_size])) for i in range(0, len(X), batch_size)]
            else:
                parts = [np.asarray(self.teacher_.predict(teacher_X[i:i + batch_size])) for i in range(0, len(X), batch_size)]
            raw_preds = np.concatenate(parts, axis=0)
        else:
            raw_preds = self.teacher_.predict(teacher_X)
        return self._target(raw_preds, len(X))

    def _smear(self, n):
        X = self.X_original_
        out = X[self.rng_.integers(len(X), size=n)].copy()
        for j in range(X.shape[1]):
            replace = self.rng_.random(n) < self.smear_probability
            out[replace, j] = X[self.rng_.integers(len(X), size=int(replace.sum())), j]
        return out

    @staticmethod
    def _route(X, node):
        if node.categories is not None:
            return np.fromiter((v in node.categories for v in X[:, node.feature]), bool, len(X))
        return np.asarray(X[:, node.feature], dtype=float) <= node.threshold

    def _node_sample(self, path):
        accepted, count, draws = [], 0, 0
        while count < self.ns_:
            remaining = (self.max_generated_per_node - draws
                         if self.max_generated_per_node is not None else 16384)
            if remaining <= 0:
                raise SamplingLimitError(f'Accepted {count}/{self.ns_} cases after {draws} draws '
                                         f'at depth {len(path)}. Increase max_generated_per_node '
                                         'or restrict growth.')
            batch = min(max(256, 2 * (self.ns_ - count)), 16384, remaining)
            X = self._smear(batch)
            self.growth_stats_['manufactured_rows'] += batch
            mask = np.ones(batch, dtype=bool)
            for ancestor, left in path:
                route = self._route(X, ancestor)
                mask &= route if left else ~route
            hits = np.flatnonzero(mask)
            take = min(self.ns_ - count, len(hits))
            if take:
                accepted.append(X[hits[:take]])
                count += take
            used = int(hits[take - 1]) + 1 if count == self.ns_ else batch
            draws += used
            self.growth_stats_['sampling_draws_used'] += used
        return np.concatenate(accepted), count / draws

    def _leaf(self, y, probability, depth, n_original, source='fresh'):
        if self.task == 'regression':
            value = float(np.mean(y))
            cost = probability * float(np.var(y, ddof=1))
        else:
            labels, codes = self._factorize(y)
            counts = np.bincount(codes)
            # Deterministic tie-breaking by first appearance in the node sample.
            value = labels[int(np.argmax(counts))]
            cost = probability * (1 - counts.max() / len(y))
        return Node(depth, float(probability), float(cost), value,
                    n_original=n_original, n_synthetic=len(y), sample_source=source)

    def _best_split(self, X, y):
        n, d = X.shape
        if self.task == 'classification':
            labels, codes = self._factorize(y)
            if len(labels) == 1:
                return None
            stats = np.eye(len(labels), dtype=float)[codes]
            total = stats.sum(axis=0)
            parent = 1 - np.sum((total / n) ** 2)
        else:
            if np.all(y == y[0]):
                return None
            # Centering reduces cancellation in cumulative sums.
            stats = (y - np.mean(y))[:, None]
            total = stats.sum(axis=0)
            parent = None
        best_gain, best = -np.inf, None

        def gains(counts, sums):
            counts = np.asarray(counts, float)
            right_n = n - counts
            if self.task == 'classification':
                return parent - (counts - np.sum(sums * sums, axis=1) / counts +
                                 right_n - np.sum((total - sums) ** 2, axis=1) / right_n) / n
            delta = sums[:, 0] / counts - (total[0] - sums[:, 0]) / right_n
            return counts * right_n / n**2 * delta**2

        def consider(gain, feature, threshold=None, categories=None):
            nonlocal best_gain, best
            if gain > best_gain:
                best_gain, best = float(gain), (feature, threshold, categories)

        for j in range(d):
            col = X[:, j]
            if j not in self.categorical_features_:
                values = np.asarray(col, float)
                order = np.argsort(values, kind='stable')
                sorted_values = values[order]
                positions = np.flatnonzero(sorted_values[:-1] < sorted_values[1:])
                if not len(positions):
                    continue
                cumulative = np.cumsum(stats[order], axis=0)
                scores = gains(positions + 1, cumulative[positions])
                i = int(np.argmax(scores))
                pos = positions[i]
                a, b = sorted_values[pos:pos + 2]
                threshold = a / 2 + b / 2
                if not a <= threshold < b:
                    threshold = a
                consider(scores[i], j, float(threshold))
                continue
            categories, cat_codes = self._factorize(col)
            k = len(categories)
            if k < 2:
                continue
            counts = np.bincount(cat_codes, minlength=k)
            sums = np.zeros((k, stats.shape[1]))
            np.add.at(sums, cat_codes, stats)
            exact_multiclass = self.task == 'classification' and stats.shape[1] > 2 and self.categorical_split == 'exact'
            if exact_multiclass:
                if self.max_categories_exact is not None and k > self.max_categories_exact:
                    raise ValueError(f'Feature {j} has {k} categories in a multiclass node. '
                                     'Increase max_categories_exact or explicitly choose '
                                     "categorical_split='ordered' (approximate).")
                # Fix the final category on the right to avoid complementary duplicates.
                for size in range(1, k):
                    for subset in combinations(range(k - 1), size):
                        ids = list(subset)
                        score = gains([counts[ids].sum()], sums[ids].sum(axis=0)[None, :])[0]
                        consider(score, j, categories=frozenset(categories[i] for i in ids))
            else:
                if self.task == 'classification' and stats.shape[1] > 2:
                    self.growth_stats_['approximate_categorical_searches'] += 1
                rates = sums / counts[:, None]
                # Binary: one class ordering suffices. Multiclass approximation:
                # examine each class ordering rather than only singleton splits.
                columns = range(rates.shape[1]) if rates.shape[1] > 2 else [0]
                for c in columns:
                    order = np.argsort(rates[:, c], kind='stable')
                    cum_n = np.cumsum(counts[order])[:-1]
                    cum_s = np.cumsum(sums[order], axis=0)[:-1]
                    scores = gains(cum_n, cum_s)
                    i = int(np.argmax(scores))
                    consider(scores[i], j, categories=frozenset(categories[t] for t in order[:i + 1]))
        if best is None:
            return None
        tolerance = 1e-12 * max(1., abs(best_gain))
        if best_gain < self.min_impurity_decrease - tolerance:
            return None
        if not self.allow_zero_gain and best_gain <= tolerance:
            return None
        return best

    def _stop(self, node, reason):
        node.stop_reason = reason
        stops = self.growth_stats_['stop_reasons']
        stops[reason] = stops.get(reason, 0) + 1
        return node

    def _grow(self, original, path, depth, fallback=None):
        try:
            synthetic, probability = self._node_sample(path)
        except SamplingLimitError:
            self.growth_stats_['sampling_failures'] += 1
            if self.on_sampling_failure == 'raise' or fallback is None:
                raise
            warnings.warn('Sampling budget exhausted; retaining a leaf estimated '
                          'from parent samples.', RuntimeWarning, stacklevel=2)
            return self._stop(fallback, 'sampling_limit')
        y = self._teacher_predict(synthetic)
        node = self._leaf(y, probability, depth, len(original))
        if self.max_depth is not None and depth >= self.max_depth:
            return self._stop(node, 'max_depth')
        if self.max_leaves is not None and self._growth_leaves >= self.max_leaves:
            return self._stop(node, 'max_leaves')
        if len(original) < max(self.min_original_split, 2 * self.min_original_leaf):
            return self._stop(node, 'original_count')
        if node.cost <= self.min_node_cost:
            return self._stop(node, 'node_cost')
        split = self._best_split(synthetic, y)
        if split is None:
            return self._stop(node, 'no_eligible_split')
        node.feature, node.threshold, node.categories = split
        left = self._route(original, node)
        if min(int(left.sum()), int((~left).sum())) < self.min_original_leaf:
            node.feature = node.threshold = node.categories = None
            return self._stop(node, 'child_occupancy')
        self._growth_leaves += 1
        sampled_left = self._route(synthetic, node)
        children = []
        for go_left, orig_mask, sample_mask in ((True, left, sampled_left), (False, ~left, ~sampled_left)):
            # Candidate splits guarantee nonempty synthetic children. Their cost
            # estimate is only used if fresh sampling fails. A singleton fallback
            # has zero empirical variance, rather than undefined sample variance.
            fallback_y = y[sample_mask]
            if len(fallback_y) == 1 and self.task == 'regression':
                fallback_node = Node(depth + 1, probability * sample_mask.mean(), 0., float(fallback_y[0]),
                                     n_original=int(orig_mask.sum()), n_synthetic=1, sample_source='parent')
            else:
                fallback_node = self._leaf(fallback_y, probability * sample_mask.mean(), depth + 1,
                                           int(orig_mask.sum()), 'parent')
            children.append(self._grow(original[orig_mask], path + [(node, go_left)], depth + 1, fallback_node))
        node.left, node.right = children
        return node

    @staticmethod
    def _leaves(node):
        if node.is_leaf:
            return 1, node.cost
        n1, c1 = BornAgainTree._leaves(node.left)
        n2, c2 = BornAgainTree._leaves(node.right)
        return n1 + n2, c1 + c2

    def _weakest(self, root):
        candidates = []
        def visit(node):
            if node.is_leaf:
                return 1, node.cost
            n1, c1 = visit(node.left)
            n2, c2 = visit(node.right)
            n, cost = n1 + n2, c1 + c2
            alpha = (node.cost - cost) / (n - 1)
            if self.negative_alpha == 'clip':
                alpha = max(alpha, 0.)
            candidates.append((float(alpha), node))
            return n, cost
        visit(root)
        return candidates

    @staticmethod
    def _predict_tree(X, root):
        result = [None] * len(X)
        stack = [(root, np.arange(len(X)))]
        while stack:
            node, indices = stack.pop()
            if node.is_leaf:
                for i in indices:
                    result[i] = node.value
            elif len(indices):
                left = BornAgainTree._route(X[indices], node)
                stack.extend([(node.left, indices[left]), (node.right, indices[~left])])
        # Object avoids silently coercing heterogeneous class labels to strings.
        return np.asarray(result, dtype=object)

    def _loss(self, y, pred):
        if self.task == 'classification':
            return float(np.mean(pred != y))
        return float(np.mean((pred.astype(float) - y) ** 2))

    def _prune_select(self, X, y):
        best_root, best_score = None, np.inf
        self.pruning_path_, self.pruning_details_ = [], []
        while True:
            leaves, cost = self._leaves(self.root_)
            score = self._loss(y, self._predict_tree(X, self.root_))
            if not np.isfinite(score):
                raise ValueError('Non-finite selection loss; check target magnitudes')
            self.pruning_path_.append((leaves, score))
            if score < best_score or (score == best_score):
                best_root, best_score = copy.deepcopy(self.root_), score
            candidates = self._weakest(self.root_)
            smallest = min((alpha for alpha, _ in candidates), default=None)
            self.pruning_details_.append({'n_leaves': leaves, 'selection_loss': score,
                                          'leaf_cost': cost, 'next_alpha': smallest})
            if not candidates:
                break
            tolerance = 1e-12 * max(1., abs(smallest))
            prune_ids = {id(node) for alpha, node in candidates if alpha <= smallest + tolerance}
            # Use values computed before mutation and skip descendants of pruned nodes.
            stack = [self.root_]
            while stack:
                node = stack.pop()
                if id(node) in prune_ids:
                    node.feature = node.threshold = node.categories = None
                    node.left = node.right = None
                    node.stop_reason = 'pruned'
                elif not node.is_leaf:
                    stack.extend((node.left, node.right))
        self.root_, self.selection_loss_ = best_root, best_score

    def fit(self, X_original, y_original=None, teacher=None):
        """Fit using training inputs/targets and an already fitted teacher."""
        self._validate_parameters()
        # A failed refit must not leave a previously fitted tree usable.
        self._fitted = False
        if not callable(getattr(teacher, 'predict', None)):
            raise TypeError('teacher must expose predict(X)')
        X = self._matrix(X_original)
        self.ns_ = len(X) if self.ns is None else int(self.ns)
        if self.ns_ < 2:
            raise ValueError('effective ns must be >=2; set ns explicitly for a one-row input')
        if self.max_generated_per_node is not None and self.ns_ > self.max_generated_per_node:
            raise ValueError('max_generated_per_node must be >= effective ns')
        y = None if y_original is None else self._target(y_original, len(X))
        if self.selection == 'original' and y is None:
            raise ValueError("y_original is required for selection='original'")
        self.X_original_, self.teacher_ = X.copy(), teacher
        self.n_features_in_ = X.shape[1]
        self._frame_template_ = (X_original.iloc[:1].copy()
                                 if hasattr(X_original, 'iloc') and hasattr(X_original, 'columns') else None)
        if self._frame_template_ is not None:
            if not X_original.columns.is_unique:
                raise ValueError('DataFrame column names must be unique')
            self.feature_names_in_ = np.asarray(X_original.columns, dtype=object)
        else:
            self.feature_names_in_ = np.asarray([f'x{i}' for i in range(X.shape[1])])
        self._input_dtype_ = np.asarray(X_original).dtype
        self.rng_ = np.random.default_rng(self.random_state)
        categorical = set() if self.categorical_features is None else set(self.categorical_features)
        if any(isinstance(j, (bool, np.bool_)) or not isinstance(j, Integral) or not 0 <= j < X.shape[1]
               for j in categorical):
            raise ValueError('categorical feature indices must be valid integers')
        for j in range(X.shape[1]):
            if j in categorical:
                continue
            try:
                values = np.asarray(X[:, j], float)
            except (ValueError, TypeError):
                categorical.add(j)
                continue
            if not np.all(np.isfinite(values)):
                raise ValueError(f'feature {j} has non-finite numerical values')
        self.categorical_features_ = categorical
        self.growth_stats_ = dict(manufactured_rows=0, sampling_draws_used=0, teacher_calls=0,
                                  teacher_rows=0, sampling_failures=0, stop_reasons={},
                                  approximate_categorical_searches=0)
        self._growth_leaves = 1
        try:
            self.root_ = self._grow(X, [], 0)
            self.n_leaves_before_pruning_ = self._leaves(self.root_)[0]
            if self.selection == 'smeared':
                validation_X = self._smear(len(X) if self.selection_size is None else self.selection_size)
                validation_y = self._teacher_predict(validation_X)
            elif self.selection == 'teacher_original':
                validation_X, validation_y = X, self._teacher_predict(X)
            else:
                validation_X, validation_y = X, y
            self._prune_select(validation_X, validation_y)
        except RecursionError as exc:
            raise RuntimeError('Tree exceeds Python recursion capacity; set max_depth to a lower value') from exc
        self._fitted = True
        metrics = self.complexity_metrics()
        self.n_leaves_ = self.leaf_count_ = metrics['n_leaves']
        self.n_internal_nodes_ = metrics['n_internal_nodes']
        self.total_nodes_, self.max_depth_ = metrics['total_nodes'], metrics['max_depth']
        self.avg_rule_length_ = metrics['avg_rule_length']
        return self

    def _check_fitted(self):
        if not getattr(self, '_fitted', False):
            raise RuntimeError('fit must complete successfully before using this method')

    def predict(self, X):
        self._check_fitted()
        if hasattr(X, 'columns') and self._frame_template_ is not None:
            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError('DataFrame columns/order differ from training')
        pred = self._predict_tree(self._matrix(X, self.n_features_in_), self.root_)
        if self.task == 'regression':
            return pred.astype(float)
        # Infer a conventional dtype when it preserves all label types.
        values = pred.tolist()
        return np.asarray(values) if len({type(v) for v in values}) == 1 else pred

    def complexity_metrics(self):
        """Return selected-tree counts and one rule length per root-to-leaf path.

        Each binary split counts as one condition, including category membership.
        avg_rule_length is the UNWEIGHTED mean over leaf paths; a stump has 0.
        """
        self._check_fitted()
        internal, lengths = 0, []
        stack = [self.root_]
        while stack:
            node = stack.pop()
            if node.is_leaf:
                lengths.append(node.depth)
            else:
                internal += 1
                stack.extend((node.right, node.left))
        return dict(n_internal_nodes=internal, n_leaves=len(lengths),
                    total_nodes=internal + len(lengths), max_depth=max(lengths),
                    avg_rule_length=float(np.mean(lengths)), rule_lengths=lengths)

    def export_text(self, feature_names=None):
        self._check_fitted()
        names = list(self.feature_names_in_) if feature_names is None else list(feature_names)
        if len(names) != self.n_features_in_:
            raise ValueError('feature_names has incorrect length')
        lines = []
        def walk(node, prefix=''):
            if node.is_leaf:
                lines.append(f'{prefix}predict {node.value!r} (original n={node.n_original})')
                return
            group = sorted(node.categories, key=repr) if node.categories is not None else None
            condition = (f'{names[node.feature]} in {group!r}' if group is not None else
                         f'{names[node.feature]} <= {node.threshold:.12g}')
            lines.append(f'{prefix}if {condition}:')
            walk(node.left, prefix + '  ')
            lines.append(f'{prefix}else:')
            walk(node.right, prefix + '  ')
        walk(self.root_)
        return '\n'.join(lines)
