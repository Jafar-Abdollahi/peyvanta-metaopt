"""Base class for scikit-learn compatible metaheuristic feature selectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import cross_val_score
from sklearn.utils.validation import check_is_fitted, check_X_y


class BaseMetaheuristicSelector(SelectorMixin, BaseEstimator, ABC):
    """Abstract base class for population-based metaheuristic feature selectors.

    Optimizes a multi-objective fitness function:
        fitness = cv_score - alpha * (n_selected_features / n_total_features)

    Parameters
    ----------
    estimator : estimator object or None, default=None
        A supervised scikit-learn estimator used to evaluate candidate feature
        subsets via cross-validation. If None, defaults to
        ``RandomForestClassifier(n_estimators=50, random_state=random_state)``.
    alpha : float, default=0.01
        Parsimony weight penalizing larger feature subsets. Set to 0.0 to
        optimize purely for cross-validation score.
    min_features : int, default=1
        Minimum number of features that must remain active in every candidate.
    cv : int or cross-validation generator, default=5
        Cross-validation splitting strategy passed to ``cross_val_score``.
    scoring : str or callable or None, default=None
        Scoring metric passed to ``cross_val_score``.
    n_jobs : int or None, default=None
        Number of parallel jobs for ``cross_val_score``.
    random_state : int or None, default=None
        Seed for deterministic reproducibility.
    verbose : bool, default=False
        If True, prints per-iteration optimization progress.
    """

    def __init__(
        self,
        estimator: Any = None,
        alpha: float = 0.01,
        min_features: int = 1,
        cv: Any = 5,
        scoring: Any = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.estimator = estimator
        self.alpha = alpha
        self.min_features = min_features
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def _resolve_estimator(self) -> Any:
        if self.estimator is not None:
            return self.estimator
        return RandomForestClassifier(n_estimators=50, random_state=self.random_state)

    def _repair_mask(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Ensure at least ``min_features`` features are selected."""
        mask = np.asarray(mask, dtype=bool).copy()
        n_active = int(mask.sum())
        if n_active < self.min_features:
            inactive_idx = np.flatnonzero(~mask)
            needed = self.min_features - n_active
            chosen = rng.choice(inactive_idx, size=needed, replace=False)
            mask[chosen] = True
        return mask

    def _evaluate_mask(
        self,
        mask: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any,
        cache: dict[bytes, tuple[float, float]],
        rng: np.random.Generator,
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate a binary feature mask using cached cross-validation."""
        repaired = self._repair_mask(mask, rng)
        key = repaired.tobytes()
        if key in cache:
            fitness, cv_score = cache[key]
            return fitness, cv_score, repaired

        X_sub = X[:, repaired]
        scores = cross_val_score(
            clone(estimator),
            X_sub,
            y,
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
        )
        cv_score = float(np.mean(scores))
        feature_ratio = float(repaired.sum()) / float(X.shape[1])
        fitness = cv_score - self.alpha * feature_ratio
        cache[key] = (fitness, cv_score)
        return fitness, cv_score, repaired

    def fit(self, X: Any, y: Any) -> BaseMetaheuristicSelector:
        """Run metaheuristic search to select the optimal feature subset."""
        feature_names = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else None
        X_arr, y_arr = check_X_y(X, y, ensure_min_features=1)

        n_features = X_arr.shape[1]
        if self.min_features < 1 or self.min_features > n_features:
            raise ValueError(
                f"min_features must be between 1 and n_features ({n_features}), "
                f"got {self.min_features}."
            )
        if self.alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}.")

        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        rng = np.random.default_rng(self.random_state)
        estimator = self._resolve_estimator()
        cache: dict[bytes, tuple[float, float]] = {}

        best_mask, best_fitness, best_score, history = self._optimize(
            X_arr, y_arr, estimator, cache, rng
        )

        self.support_ = np.asarray(best_mask, dtype=bool)
        self.best_fitness_ = float(best_fitness)
        self.best_score_ = float(best_score)
        self.n_features_selected_ = int(self.support_.sum())
        self.n_evaluations_ = len(cache)
        self.history_ = history
        return self

    @abstractmethod
    def _optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any,
        cache: dict[bytes, tuple[float, float]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float, list[dict[str, float]]]:
        """Algorithm-specific optimization loop implemented by subclasses."""

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, attributes=["support_"])
        return self.support_

    def plot_convergence(self, ax: Any = None) -> Any:
        """Plot best fitness and CV score across optimization iterations."""
        check_is_fitted(self, attributes=["history_"])
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for plotting. Install with "
                "`pip install peyvanta-metaopt[plot]`."
            ) from exc

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))

        iters = [entry["iteration"] for entry in self.history_]
        best_fit = [entry["best_fitness"] for entry in self.history_]
        best_cv = [entry["best_score"] for entry in self.history_]

        ax.plot(iters, best_fit, label="Best Fitness", linewidth=2.2, color="#00A8E8")
        ax.plot(iters, best_cv, label="Best CV Score", linestyle="--", linewidth=1.8, color="#10B981")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Objective Value")
        ax.set_title(f"{self.__class__.__name__} Convergence")
        ax.legend()
        ax.grid(alpha=0.3)
        return ax
