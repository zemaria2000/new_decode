"""Breiman and Shang (1996) born-again trees (approximate representer trees)."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np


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

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class BornAgainTree:
    """Single CART-like tree representing an already fitted teacher.

    Parameters
    ----------
    task : {'classification', 'regression'}
        Classification fits *hard* teacher predictions; regression fits numbers.
    ns : int, optional
        Number of newly manufactured examples *accepted in each node*. Defaults
        to the number of rows in X_original, as in the paper.
    smear_probability : float
        Independently replace each coordinate of a randomly chosen original row
        by a uniformly sampled value from that coordinate's empirical marginal.
    max_depth, max_leaves : int
        Practical limits on growth (the paper primarily relies on the original
        sample child occupancy rule, followed by pruning).
    min_original_leaf : int
        Optional extra stopping rule; default 1 reproduces the paper's rule.
    min_node_cost : float
        Optional stopping threshold on probability-weighted node error/variance.
    max_generated_per_node : int
        Guard against very unlikely nodes. Raise if sampling cannot fill a node.
    categorical_features : sequence[int], optional
        Feature indices treated as categorical. By default, non-numeric columns
        are categorical. Numeric-coded categories must be supplied explicitly.
    selection : {'original', 'smeared'}
        Pick a subtree by minimum loss against original true y, or against
        teacher predictions on an independently smeared sample, respectively.
    selection_size : int, optional
        Number of independent smeared examples for 'smeared' selection.
    """

    def __init__(self, *, task: str = 'classification', ns: int | None = None,
                 smear_probability: float = .5, max_depth: int = 20,
                 max_leaves: int = 1024, min_original_leaf: int = 1,
                 min_node_cost: float = 0., max_generated_per_node: int = 1_000_000,
                 categorical_features=None, selection: str = 'original',
                 selection_size: int | None = None, random_state: int | None = None):
        if task not in ('classification', 'regression'):
            raise ValueError('task must be classification or regression')
        if not (0 <= smear_probability <= 1):
            raise ValueError('smear_probability must lie in [0, 1]')
        if selection not in ('original', 'smeared'):
            raise ValueError('selection must be original or smeared')
        if ns is not None and ns < 2:
            raise ValueError('ns must be at least 2')
        if max_depth < 0 or max_leaves < 1 or min_original_leaf < 1 or max_generated_per_node < 1:
            raise ValueError('invalid growth or sampling limit')
        self.task, self.ns, self.smear_probability = task, ns, smear_probability
        self.max_depth, self.max_leaves = max_depth, max_leaves
        self.min_original_leaf, self.min_node_cost = min_original_leaf, min_node_cost
        self.max_generated_per_node = max_generated_per_node
        self.categorical_features = categorical_features
        self.selection, self.selection_size = selection, selection_size
        self.random_state = random_state

    @staticmethod
    def _matrix(X, n_features=None):
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError('X must be a nonempty 2-D array')
        if n_features is not None and X.shape[1] != n_features:
            raise ValueError('wrong number of features')
        for v in X.flat:
            if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                raise ValueError('missing or non-finite feature values are unsupported')
        return X

    def _smear(self, n):
        X = self.X_original_
        out = X[self.rng_.integers(len(X), size=n)].copy()
        for j in range(X.shape[1]):
            replace = self.rng_.random(n) < self.smear_probability
            out[replace, j] = X[self.rng_.integers(len(X), size=int(replace.sum())), j]
        return out

    def _teacher_predict(self, X):
        y = np.asarray(self.teacher_.predict(X))
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError('teacher.predict(X) must return one scalar per row')
        if self.task == 'regression':
            y = y.astype(float)
            if not np.all(np.isfinite(y)):
                raise ValueError('teacher returned non-finite predictions')
        return y

    @staticmethod
    def _route(X, node):
        if node.categories is not None:
            return np.array([v in node.categories for v in X[:, node.feature]], dtype=bool)
        return np.asarray(X[:, node.feature], dtype=float) <= node.threshold

    def _in_node(self, X, path):
        mask = np.ones(len(X), dtype=bool)
        for ancestor, go_left in path:
            goes_left = self._route(X, ancestor)
            mask &= goes_left if go_left else ~goes_left
        return mask

    def _node_sample(self, path):
        accepted, total, count = [], 0, 0
        while count < self.ns_:
            batch = min(max(256, 2 * (self.ns_ - count)), 16384,
                        self.max_generated_per_node - total)
            if batch <= 0:
                raise RuntimeError('Could not sample enough cases in a node; increase '
                                   'max_generated_per_node or limit growth')
            X = self._smear(batch)
            hit_indices = np.flatnonzero(self._in_node(X, path))
            take = min(self.ns_ - count, len(hit_indices))
            if take:
                accepted.append(X[hit_indices[:take]])
                count += take
            # Count only draws up to and including the NS-th accepted row.
            total += int(hit_indices[take-1]) + 1 if count == self.ns_ else batch
        return np.concatenate(accepted), count / total

    def _impurity(self, y):
        if self.task == 'classification':
            _, counts = np.unique(y, return_counts=True)
            p = counts / len(y)
            return float(1 - np.sum(p * p))  # CART Gini for splitting
        return float(np.mean((y - np.mean(y)) ** 2))

    def _leaf_value(self, y):
        if self.task == 'regression':
            return float(np.mean(y))
        classes, counts = np.unique(y, return_counts=True)
        return classes[np.argmax(counts)]

    def _node_cost(self, y, probability):
        if self.task == 'classification':
            _, counts = np.unique(y, return_counts=True)
            return probability * (1 - counts.max() / len(y))
        # Paper specifies sample variance for regression (ddof=1).
        return probability * float(np.var(y, ddof=1))

    def _best_split(self, X, y):
        n, d = X.shape
        parent = self._impurity(y)
        best_gain, best = 1e-12, None
        for j in range(d):
            col = X[:, j]
            if j in self.categorical_features_:
                categories = list(dict.fromkeys(col.tolist()))
                if len(categories) < 2:
                    continue
                # Exhaustive CART subsets for a modest number of categories;
                # above that, use single-category-vs-rest candidates.
                if len(categories) <= 10:
                    subsets = (frozenset(s) for k in range(1, len(categories)//2 + 1)
                               for s in combinations(categories, k)
                               if not (len(categories) % 2 == 0 and k == len(categories)//2
                                       and categories[0] not in s))
                else:
                    subsets = (frozenset((c,)) for c in categories)
                for group in subsets:
                    left = np.array([v in group for v in col], dtype=bool)
                    nl = int(left.sum())
                    if not 0 < nl < n:
                        continue
                    gain = parent - (nl * self._impurity(y[left]) +
                                     (n-nl) * self._impurity(y[~left])) / n
                    if gain > best_gain:
                        best_gain, best = gain, (j, None, group, left)
            else:
                values = np.asarray(col, dtype=float)
                unique = np.unique(values)
                for a, b in zip(unique[:-1], unique[1:]):
                    threshold = float(a / 2 + b / 2)
                    left = values <= threshold
                    nl = int(left.sum())
                    gain = parent - (nl * self._impurity(y[left]) +
                                     (n-nl) * self._impurity(y[~left])) / n
                    if gain > best_gain:
                        best_gain, best = gain, (j, threshold, None, left)
        return best

    def _grow(self, X_original, path, depth):
        synthetic, probability = self._node_sample(path)
        y = self._teacher_predict(synthetic)
        node = Node(depth=depth, probability=probability,
                    cost=self._node_cost(y, probability), value=self._leaf_value(y),
                    n_original=len(X_original))
        if (depth >= self.max_depth or self.leaf_count_ >= self.max_leaves or
                len(X_original) < 2 * self.min_original_leaf or
                node.cost <= self.min_node_cost or self._impurity(y) <= 1e-12):
            return node
        split = self._best_split(synthetic, y)
        if split is None:
            return node
        j, threshold, categories, _ = split
        node.feature, node.threshold, node.categories = j, threshold, categories
        original_left = self._route(X_original, node)
        if (original_left.sum() < self.min_original_leaf or
                (~original_left).sum() < self.min_original_leaf):
            node.feature, node.threshold, node.categories = None, None, None
            return node
        self.leaf_count_ += 1  # splitting one leaf creates two
        node.left = self._grow(X_original[original_left], path + [(node, True)], depth+1)
        node.right = self._grow(X_original[~original_left], path + [(node, False)], depth+1)
        return node

    @staticmethod
    def _leaves(node):
        if node.is_leaf:
            return 1, node.cost
        n1, c1 = BornAgainTree._leaves(node.left)
        n2, c2 = BornAgainTree._leaves(node.right)
        return n1+n2, c1+c2

    def _weakest(self, node):
        if node.is_leaf:
            return []
        n, cost = self._leaves(node)
        alpha = (node.cost - cost) / (n - 1)
        return [(max(alpha, 0.), node)] + self._weakest(node.left) + self._weakest(node.right)

    @staticmethod
    def _predict_tree(X, root):
        result = []
        for row in X:
            node = root
            while not node.is_leaf:
                node = node.left if BornAgainTree._route(row.reshape(1, -1), node)[0] else node.right
            result.append(node.value)
        return np.asarray(result)

    def _loss(self, y, pred):
        if self.task == 'classification':
            return float(np.mean(pred != y))
        return float(np.mean((pred.astype(float) - y.astype(float)) ** 2))

    def _prune_select(self, X, y):
        # Score the full tree and each weakest-link subtree. Ties favor fewer leaves.
        best_root = None
        best_score = float('inf')
        history = []
        while True:
            leaves, _ = self._leaves(self.root_)
            score = self._loss(y, self._predict_tree(X, self.root_))
            history.append((leaves, score))
            if score <= best_score + 1e-12:
                import copy
                best_root = copy.deepcopy(self.root_)
                best_score = score
            candidates = self._weakest(self.root_)
            if not candidates:
                break
            smallest_alpha = min(alpha for alpha, _ in candidates)
            # Prune all weakest links at this alpha, skipping descendants when
            # their ancestor is already pruned.
            def prune(node):
                if node.is_leaf:
                    return
                n, c = self._leaves(node)
                alpha = max((node.cost - c) / (n-1), 0.)
                if alpha <= smallest_alpha + 1e-12:
                    node.feature = node.threshold = node.categories = None
                    node.left = node.right = None
                else:
                    prune(node.left)
                    prune(node.right)
            prune(self.root_)
        self.root_ = best_root
        self.pruning_path_ = history
        self.selection_loss_ = best_score

    def fit(self, X_original, y_original, teacher):
        """Construct and select a born-again tree from a fitted teacher.

        teacher needs predict(X). y_original is used ONLY to choose a pruned
        subtree for selection='original'; the teacher labels all growth samples.
        """
        X = self._matrix(X_original)
        y = np.asarray(y_original)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError('y_original must have one value per row of X_original')
        if self.selection == 'original' and self.task == 'regression':
            y = y.astype(float)
        if not callable(getattr(teacher, 'predict', None)):
            raise TypeError('teacher must expose predict(X)')
        self.X_original_, self.teacher_ = X.copy(), teacher
        self.n_features_in_ = X.shape[1]
        self.ns_ = len(X) if self.ns is None else self.ns
        self.rng_ = np.random.default_rng(self.random_state)
        categorical = set(self.categorical_features or [])
        if any(not isinstance(j, (int, np.integer)) or j < 0 or j >= X.shape[1]
               for j in categorical):
            raise ValueError('categorical feature indices out of range')
        for j in range(X.shape[1]):
            if j not in categorical:
                try:
                    values = np.asarray(X[:, j], dtype=float)
                    if not np.all(np.isfinite(values)):
                        raise ValueError('non-finite feature')
                except (ValueError, TypeError):
                    categorical.add(j)
        self.categorical_features_ = categorical
        self.leaf_count_ = 1
        self.root_ = self._grow(X, [], 0)
        if self.selection == 'smeared':
            size = self.selection_size or len(X)
            if size < 1:
                raise ValueError('selection_size must be positive')
            validation_X = self._smear(size)
            validation_y = self._teacher_predict(validation_X)
        else:
            validation_X, validation_y = X, y
        self._prune_select(validation_X, validation_y)
        self.n_leaves_ = self._leaves(self.root_)[0]
        return self

    def predict(self, X):
        if not hasattr(self, 'root_'):
            raise RuntimeError('fit must be called before predict')
        return self._predict_tree(self._matrix(X, self.n_features_in_), self.root_)

    def export_text(self, feature_names=None):
        """Readable representation of the selected tree."""
        if not hasattr(self, 'root_'):
            raise RuntimeError('fit must be called before export_text')
        names = feature_names or [f'x{i}' for i in range(self.n_features_in_)]
        if len(names) != self.n_features_in_:
            raise ValueError('feature_names has incorrect length')
        lines = []
        def walk(node, prefix=''):
            if node.is_leaf:
                lines.append(f'{prefix}predict {node.value!r} (original n={node.n_original})')
                return
            condition = (f'{names[node.feature]} in {set(node.categories)!r}'
                         if node.categories is not None else
                         f'{names[node.feature]} <= {node.threshold:.6g}')
            lines.append(f'{prefix}if {condition}:')
            walk(node.left, prefix + '  ')
            lines.append(f'{prefix}else:')
            walk(node.right, prefix + '  ')
        walk(self.root_)
        return '\n'.join(lines)
