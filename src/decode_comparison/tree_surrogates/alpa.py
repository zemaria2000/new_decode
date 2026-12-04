"""ALPA: Active Learning-Based Pedagogical Rule Extraction.

Implements Algorithms 1–3 in E. De Fortuny and D. Martens, IEEE TNNLS 26(11),
2015, pp. 2664–2677. Requires numpy, scipy, and scikit-learn.

The black box must ALREADY be fitted. The white box is an UNFITTED sklearn-like
classifier supporting fit(X, y) and predict(X). Its hyperparameters, including
pruning, are the caller's choice: ALPA is independent of the rule inducer.
Continuous numerical features only; the paper's geometric sampling needs a
meaningful coordinatewise interval between observations.

Algorithm 3 prints a same-class nearest-neighbor condition, contradicting its
preceding derivation (points on opposite sides of the boundary), its caption,
and the ensuing discussion. The implementation uses different-class neighbors
as required for boundary crossing. Algorithm 2 is read as using the matching
valley/boundary pair, consistent with Equation (4) and the prose. The paper
does not specify a rho grid resolution or categorical encoding; the former is
configurable and categorical inputs are deliberately unsupported.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Callable, Literal

import numpy as np
from scipy.optimize import minimize
from sklearn.base import clone


class ALPA:
    """Extract a rule model from an already-fitted black-box classifier.

    Parameters
    ----------
    blackbox : fitted classifier
        Implements predict(X) and (if confidence_fn is omitted) predict_proba(X).
    whitebox : unfitted sklearn-like classifier
        Examples: an unpruned/pruned decision tree, C4.5 wrapper, RIPPER wrapper.
        Must implement fit and predict. Fitted anew for EACH value of rho.
    strategy : {'valley_valley', 'valley_boundary'}
        Algorithms 3 or 2, respectively. Boundary strategy requires a smooth
        confidence function whose LOCAL MINIMUM is at the class boundary and
        uses a separate BFGS minimization initialized at each valley point.
    confidence_fn : callable(X) -> 1-D floats, optional
        A scalar predicted-class certainty for EACH row (lower near boundary).
        If omitted, uses max(blackbox.predict_proba(X), axis=1). For SVMs,
        random forests, or other models, supply the appropriate measure from
        paper Section IV. RF vote margins are discrete, so use valley_valley.
    valley_fraction : float
        Fraction of *oracle training* rows selected as least confident (default
        0.20, recommended approximately by the paper). Set n_valleys for an
        explicit integer count.
    rho_values : iterable of floats
        Linear search grid in [0, 2.5]. The paper does NOT fix a grid step;
        the default uses 11 uniformly spaced values (0, .25, ..., 2.5).
    random_state : int, optional
        Controls shuffled 2/3--1/3 oracle train/validation split and sampling.
    """

    def __init__(self, blackbox, whitebox, *,
                 strategy: Literal['valley_valley', 'valley_boundary'] = 'valley_valley',
                 categorical_indices = None,
                 confidence_fn: Callable[[np.ndarray], np.ndarray] | None = None,
                 valley_fraction: float = .2, n_valleys: int | None = None,
                 rho_values=None, random_state: int | None = None,
                 bfgs_options: dict | None = None):
        self.blackbox = blackbox
        self.whitebox = whitebox
        self.strategy = strategy
        self.categorical_indices = categorical_indices
        self.confidence_fn = confidence_fn
        self.valley_fraction = valley_fraction
        self.n_valleys = n_valleys
        self.rho_values = (tuple(np.linspace(0., 2.5, 11)) if rho_values is None
                           else tuple(rho_values))
        self.random_state = random_state
        self.bfgs_options = bfgs_options

    @staticmethod
    def _array(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError('X must be a nonempty finite numerical 2-D array')
        return X

    def _predict(self, X, batch_size: int = 5000):
        if len(X) > batch_size:
            parts = [np.asarray(self.blackbox.predict(X[i:i + batch_size])) for i in range(0, len(X), batch_size)]
            y = np.concatenate(parts, axis=0)
        else:
            y = np.asarray(self.blackbox.predict(X))
        if y.ndim != 1 or y.shape[0] != len(X):
            raise ValueError('blackbox.predict must yield one class per row')
        return y

    def _confidence(self, X, batch_size: int = 5000):
        if self.confidence_fn is not None:
            confidence = np.asarray(self.confidence_fn(X), dtype=float)
        elif hasattr(self.blackbox, 'predict_proba'):
            if len(X) > batch_size:
                parts = [np.asarray(self.blackbox.predict_proba(X[i:i + batch_size]), dtype=float) for i in range(0, len(X), batch_size)]
                probabilities = np.concatenate(parts, axis=0)
            else:
                probabilities = np.asarray(self.blackbox.predict_proba(X), dtype=float)
            if probabilities.ndim != 2 or probabilities.shape[0] != len(X):
                raise ValueError('predict_proba must return (n_samples, n_classes)')
            confidence = probabilities.max(axis=1)
        else:
            raise ValueError('Supply confidence_fn or a blackbox with predict_proba')
        if confidence.shape != (len(X),) or not np.isfinite(confidence).all():
            raise ValueError('confidence_fn must return one finite scalar per row')
        return confidence

    def _prepare_regions(self, valleys, valley_labels):
        if self.strategy == 'valley_valley':
            if len(np.unique(valley_labels)) < 2:
                raise ValueError('The selected valley points contain only one '
                                 'predicted class; increase n_valleys')
            # For each valley, choose its nearest valley of a DIFFERENT class
            # using squared Euclidean distance on continuous features plus
            # Hamming mismatch count on categorical features.
            if len(self.continuous_indices_) > 0:
                v_cont = valleys[:, self.continuous_indices_]
                squared = ((v_cont[:, None, :] - v_cont[None, :, :]) ** 2).sum(axis=2)
            else:
                squared = np.zeros((len(valleys), len(valleys)), dtype=float)
            if len(self.categorical_indices_) > 0:
                v_cat = valleys[:, self.categorical_indices_]
                squared = squared + (v_cat[:, None, :] != v_cat[None, :, :]).sum(axis=2)
            squared[valley_labels[:, None] == valley_labels[None, :]] = np.inf
            nearest = np.argmin(squared, axis=1)
            if not np.isfinite(squared[np.arange(len(valleys)), nearest]).all():
                raise ValueError('No opposite-class neighbor found')
            self.neighbor_indices_ = nearest
            self.boundary_points_ = None
        else:
            self.neighbor_indices_ = None
            points = []
            for valley in valleys:
                result = minimize(
                    lambda x: float(self._confidence(np.asarray(x).reshape(1, -1))[0]),
                    x0=valley.copy(), method='BFGS', options=self.bfgs_options)
                if not result.success or not np.isfinite(result.x).all():
                    raise RuntimeError('BFGS failed to locate a boundary point; '
                                       'check that confidence_fn is smooth and '
                                       f'locally convex near the valley: {result.message}')
                points.append(result.x)
            self.boundary_points_ = np.asarray(points)

    def _artificial(self, n):
        if n == 0:
            return np.empty((0, self.n_features_in_), dtype=float)
        choice = self._rng.integers(len(self.valley_points_), size=n)
        theta = self._rng.random((n, self.n_features_in_))
        valleys = self.valley_points_[choice]
        if self.strategy == 'valley_valley':
            neighbors = self.valley_points_[self.neighbor_indices_[choice]]
            continuous = self.continuous_indices_
            # Keep categorical values from the selected valley point.
            artificial = valleys.copy()
            # Alter only continuous features.
            artificial[:, continuous] = (
                theta[:, continuous] * valleys[:, continuous]
                + (1.0 - theta[:, continuous]) * neighbors[:, continuous]
            )
            return artificial
        boundaries = self.boundary_points_[choice]
        half_width = np.abs(valleys - boundaries)
        # Eq. (4), Algorithm 2: box centered on b with radii |v-b|.
        return boundaries + (2. * theta - 1.) * half_width

    @staticmethod
    def _new_whitebox(template):
        try:
            return clone(template)
        except (TypeError, AttributeError):
            # Permits third-party rule inducers that are not sklearn estimators.
            return deepcopy(template)

    def fit(self, X, y=None):
        """Build the oracle set and select the rule model by validation fidelity.

        Original true labels y are intentionally unused: Algorithm 1 relabels
        every original and synthetic input using the black box. It is accepted
        only for a conventional fit(X, y) call and checked for matching length.
        """
        X = self._array(X)
        if y is not None and len(y) != len(X):
            raise ValueError('y has a different number of rows than X')
        if self.strategy not in ('valley_valley', 'valley_boundary'):
            raise ValueError('invalid strategy')
        if not (0 < self.valley_fraction <= 1):
            raise ValueError('valley_fraction must be in (0, 1]')
        if len(X) < 3:
            raise ValueError('at least three rows are required for train/validation')
        if not self.rho_values or any(not np.isfinite(r) or r < 0
                                      for r in self.rho_values):
            raise ValueError('rho_values must be a nonempty grid of finite values >= 0')
        self._rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        categorical = np.asarray([] if self.categorical_indices is None else self.categorical_indices, dtype=int)
        self.categorical_indices_ = categorical
        self.continuous_indices_ = np.setdiff1d(
            np.arange(self.n_features_in_),
            categorical,
        )
        oracle_y = self._predict(X)
        # Algorithm 1: reserve 1/3 of original oracle rows for validation.
        order = self._rng.permutation(len(X))
        n_train = (2 * len(X)) // 3
        train_indices, validation_indices = order[:n_train], order[n_train:]
        self.train_indices_, self.validation_indices_ = train_indices, validation_indices
        X_train, y_train = X[train_indices], oracle_y[train_indices]
        X_val, y_val = X[validation_indices], oracle_y[validation_indices]
        n_valleys = (max(1, round(self.valley_fraction * n_train)) if self.n_valleys is None
                     else self.n_valleys)
        if not isinstance(n_valleys, (int, np.integer)) or not 1 <= n_valleys <= n_train:
            raise ValueError('n_valleys must be an integer between 1 and n_train')
        # Rank only oracle TRAINING data; never inspect held-out validation rows
        # when finding problem regions.
        confidence = self._confidence(X_train)
        valley_indices_local = np.argsort(confidence, kind='stable')[:n_valleys]
        self.valley_indices_ = train_indices[valley_indices_local]
        self.valley_points_ = X_train[valley_indices_local].copy()
        valley_labels = y_train[valley_indices_local]
        if self.strategy == 'valley_valley' and n_valleys < 2:
            raise ValueError('valley_valley requires at least two valley points')
        self._prepare_regions(self.valley_points_, valley_labels)

        self.search_results_ = []
        best_fidelity = -np.inf
        self.rule_model_ = None
        # This is Algorithm 1's linear search. Region geometry is cached, but
        # new points are generated afresh for each candidate rho.
        for rho in self.rho_values:
            n_artificial = int(round(float(rho) * n_train))
            X_artificial = self._artificial(n_artificial)
            y_artificial = self._predict(X_artificial) if n_artificial else np.empty(0, dtype=y_train.dtype)
            X_augmented = np.concatenate((X_train, X_artificial))
            y_augmented = np.concatenate((y_train, y_artificial))
            model = self._new_whitebox(self.whitebox)
            model.fit(X_augmented, y_augmented)
            fidelity = float(np.mean(np.asarray(model.predict(X_val)) == y_val))
            self.search_results_.append({'rho': float(rho), 'n_artificial': n_artificial,
                                         'validation_fidelity': fidelity})
            # Algorithm 1 selects maximum fidelity. In a tie, retain the first
            # candidate provided by rho_values (ascending grid by default).
            if fidelity > best_fidelity:
                best_fidelity, self.rule_model_, self.best_rho_ = fidelity, model, float(rho)
                self.artificial_X_, self.artificial_y_ = X_artificial.copy(), y_artificial.copy()
        self.validation_fidelity_ = best_fidelity
        return self

    def predict(self, X):
        """Predict using the selected white-box rule model."""
        if not hasattr(self, 'rule_model_') or self.rule_model_ is None:
            raise RuntimeError('Call fit before predict')
        X = self._array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('incorrect number of features')
        return self.rule_model_.predict(X)
