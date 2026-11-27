"""Binary Whale Optimization Algorithm (BWOA) feature selector."""

from __future__ import annotations

from typing import Any

import numpy as np

from peyvanta_metaopt.base import BaseMetaheuristicSelector


class WOAFeatureSelector(BaseMetaheuristicSelector):
    """Feature selection using the Binary Whale Optimization Algorithm (BWOA).

    Models humpback whale encircling, spiral bubble-net attacking, and random
    exploration, mapped to binary feature masks via a sigmoid transfer function.

    Parameters
    ----------
    estimator : estimator object or None, default=None
        Supervised scikit-learn estimator for evaluating subsets.
    n_whales : int, default=20
        Population size (number of search agents).
    n_iterations : int, default=30
        Maximum number of optimization iterations.
    b : float, default=1.0
        Logarithmic spiral shape constant.
    alpha : float, default=0.01
        Feature-count penalty coefficient.
    min_features : int, default=1
        Minimum number of active features in any candidate.
    cv : int or cross-validation generator, default=5
        Cross-validation strategy.
    scoring : str or callable or None, default=None
        Scoring metric for cross-validation.
    n_jobs : int or None, default=None
        Number of parallel jobs for cross-validation.
    random_state : int or None, default=None
        Random seed for reproducibility.
    verbose : bool, default=False
        Whether to log iteration summaries.
    """

    def __init__(
        self,
        estimator: Any = None,
        n_whales: int = 20,
        n_iterations: int = 30,
        b: float = 1.0,
        alpha: float = 0.01,
        min_features: int = 1,
        cv: Any = 5,
        scoring: Any = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            estimator=estimator,
            alpha=alpha,
            min_features=min_features,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
        self.n_whales = n_whales
        self.n_iterations = n_iterations
        self.b = b

    def _optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any,
        cache: dict[bytes, tuple[float, float]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float, list[dict[str, float]]]:
        n_features = X.shape[1]
        n_whales = max(2, self.n_whales)

        continuous = rng.uniform(-2.0, 2.0, size=(n_whales, n_features))
        masks = continuous >= 0.0

        best_pos_cont = continuous[0].copy()
        best_mask = np.ones(n_features, dtype=bool)
        best_fit = -np.inf
        best_score = -np.inf
        history: list[dict[str, float]] = []

        for it in range(1, self.n_iterations + 1):
            iter_fits = np.empty(n_whales, dtype=float)

            for i in range(n_whales):
                fit_val, cv_val, repaired = self._evaluate_mask(
                    masks[i], X, y, estimator, cache, rng
                )
                masks[i] = repaired
                iter_fits[i] = fit_val

                if fit_val > best_fit:
                    best_fit = fit_val
                    best_score = cv_val
                    best_mask = repaired.copy()
                    best_pos_cont = continuous[i].copy()

            history.append(
                {
                    "iteration": float(it),
                    "best_fitness": float(best_fit),
                    "mean_fitness": float(np.mean(iter_fits)),
                    "best_score": float(best_score),
                    "n_features": float(best_mask.sum()),
                }
            )

            if self.verbose:
                print(
                    f"[WOA] Iter {it:03d}/{self.n_iterations} | "
                    f"Best Fitness: {best_fit:.4f} | "
                    f"Best CV: {best_score:.4f} | "
                    f"Features: {int(best_mask.sum())}/{n_features}"
                )

            if it == self.n_iterations:
                break

            a = 2.0 * (1.0 - it / self.n_iterations)
            new_continuous = np.empty_like(continuous)

            for i in range(n_whales):
                r1 = rng.random(n_features)
                r2 = rng.random(n_features)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                p = rng.random()
                l_val = rng.uniform(-1.0, 1.0, size=n_features)

                if p < 0.5:
                    if np.linalg.norm(A) / np.sqrt(n_features) < 1.0:
                        d_leader = np.abs(C * best_pos_cont - continuous[i])
                        new_continuous[i] = best_pos_cont - A * d_leader
                    else:
                        rand_idx = int(rng.integers(0, n_whales))
                        x_rand = continuous[rand_idx]
                        d_rand = np.abs(C * x_rand - continuous[i])
                        new_continuous[i] = x_rand - A * d_rand
                else:
                    d_prime = np.abs(best_pos_cont - continuous[i])
                    new_continuous[i] = (
                        d_prime * np.exp(self.b * l_val) * np.cos(2.0 * np.pi * l_val)
                        + best_pos_cont
                    )

            continuous = np.clip(new_continuous, -6.0, 6.0)
            probs = 1.0 / (1.0 + np.exp(-continuous))
            masks = rng.random((n_whales, n_features)) < probs

        return best_mask, best_fit, best_score, history
