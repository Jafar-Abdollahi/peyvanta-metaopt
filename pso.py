"""Binary Particle Swarm Optimization (BPSO) feature selector."""

from __future__ import annotations

from typing import Any

import numpy as np

from peyvanta_metaopt.base import BaseMetaheuristicSelector


class PSOFeatureSelector(BaseMetaheuristicSelector):
    """Feature selection using Binary Particle Swarm Optimization (BPSO).

    Supports both S-shaped (sigmoid) and V-shaped (tanh) transfer functions
    with linearly decaying inertia weight for balanced exploration and
    exploitation.

    Parameters
    ----------
    estimator : estimator object or None, default=None
        Supervised scikit-learn estimator for evaluating subsets.
    n_particles : int, default=20
        Number of particles in the swarm.
    n_iterations : int, default=30
        Number of swarm update iterations.
    w_max : float, default=0.9
        Initial inertia weight.
    w_min : float, default=0.4
        Final inertia weight.
    c1 : float, default=2.0
        Cognitive (personal best) acceleration coefficient.
    c2 : float, default=2.0
        Social (global best) acceleration coefficient.
    v_max : float, default=4.0
        Velocity clamping magnitude ``[-v_max, v_max]``.
    transfer : {"sigmoid", "v_shaped"}, default="sigmoid"
        Transfer function mapping continuous velocity to binary positions.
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
        n_particles: int = 20,
        n_iterations: int = 30,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        v_max: float = 4.0,
        transfer: str = "sigmoid",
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
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
        self.transfer = transfer

    def _optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any,
        cache: dict[bytes, tuple[float, float]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float, list[dict[str, float]]]:
        if self.transfer not in ("sigmoid", "v_shaped"):
            raise ValueError(
                f"transfer must be 'sigmoid' or 'v_shaped', got {self.transfer!r}."
            )

        n_features = X.shape[1]
        n_particles = max(2, self.n_particles)

        positions = rng.random((n_particles, n_features)) < 0.5
        velocities = rng.uniform(-1.0, 1.0, size=(n_particles, n_features))

        pbest_pos = positions.copy()
        pbest_fit = np.full(n_particles, -np.inf, dtype=float)

        gbest_pos = np.ones(n_features, dtype=bool)
        gbest_fit = -np.inf
        gbest_score = -np.inf
        history: list[dict[str, float]] = []

        for it in range(1, self.n_iterations + 1):
            iter_fits = np.empty(n_particles, dtype=float)

            for i in range(n_particles):
                fit_val, cv_val, repaired = self._evaluate_mask(
                    positions[i], X, y, estimator, cache, rng
                )
                positions[i] = repaired
                iter_fits[i] = fit_val

                if fit_val > pbest_fit[i]:
                    pbest_fit[i] = fit_val
                    pbest_pos[i] = repaired.copy()

                if fit_val > gbest_fit:
                    gbest_fit = fit_val
                    gbest_score = cv_val
                    gbest_pos = repaired.copy()

            history.append(
                {
                    "iteration": float(it),
                    "best_fitness": float(gbest_fit),
                    "mean_fitness": float(np.mean(iter_fits)),
                    "best_score": float(gbest_score),
                    "n_features": float(gbest_pos.sum()),
                }
            )

            if self.verbose:
                print(
                    f"[PSO] Iter {it:03d}/{self.n_iterations} | "
                    f"Best Fitness: {gbest_fit:.4f} | "
                    f"Best CV: {gbest_score:.4f} | "
                    f"Features: {int(gbest_pos.sum())}/{n_features}"
                )

            if it == self.n_iterations:
                break

            w = self.w_max - (self.w_max - self.w_min) * (it / self.n_iterations)
            r1 = rng.random((n_particles, n_features))
            r2 = rng.random((n_particles, n_features))

            pos_f = positions.astype(float)
            pbest_f = pbest_pos.astype(float)
            gbest_f = gbest_pos.astype(float)

            velocities = (
                w * velocities
                + self.c1 * r1 * (pbest_f - pos_f)
                + self.c2 * r2 * (gbest_f - pos_f)
            )
            velocities = np.clip(velocities, -self.v_max, self.v_max)

            rand_mat = rng.random((n_particles, n_features))
            if self.transfer == "sigmoid":
                probs = 1.0 / (1.0 + np.exp(-velocities))
                positions = rand_mat < probs
            else:
                flip_probs = np.abs(np.tanh(velocities))
                flip_mask = rand_mat < flip_probs
                positions = np.where(flip_mask, ~positions, positions)

        return gbest_pos, gbest_fit, gbest_score, history
