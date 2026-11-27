"""Genetic Algorithm (GA) feature selector."""

from __future__ import annotations

from typing import Any

import numpy as np

from peyvanta_metaopt.base import BaseMetaheuristicSelector


class GeneticFeatureSelector(BaseMetaheuristicSelector):
    """Feature selection using an elitist Genetic Algorithm (GA).

    Uses tournament selection, uniform/single-point crossover, bit-flip
    mutation, and elitism to discover high-performing compact feature subsets.

    Parameters
    ----------
    estimator : estimator object or None, default=None
        Supervised scikit-learn estimator for evaluating subsets.
    population_size : int, default=20
        Number of chromosomes (candidate subsets) per generation.
    n_generations : int, default=30
        Number of evolutionary generations.
    crossover_rate : float, default=0.8
        Probability of applying crossover between parent pairs.
    mutation_rate : float, default=0.05
        Per-gene bit-flip mutation probability.
    tournament_size : int, default=3
        Number of individuals competing in each tournament selection.
    elitism : int, default=2
        Number of top individuals preserved unchanged into the next generation.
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
        Whether to log generation summaries.
    """

    def __init__(
        self,
        estimator: Any = None,
        population_size: int = 20,
        n_generations: int = 30,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.05,
        tournament_size: int = 3,
        elitism: int = 2,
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
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism = elitism

    def _tournament_select(
        self,
        population: np.ndarray,
        fitnesses: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        k = min(max(1, self.tournament_size), len(population))
        contenders = rng.choice(len(population), size=k, replace=False)
        winner = contenders[int(np.argmax(fitnesses[contenders]))]
        return population[winner].copy()

    def _optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any,
        cache: dict[bytes, tuple[float, float]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float, list[dict[str, float]]]:
        n_features = X.shape[1]
        pop_size = max(2, self.population_size)
        n_elite = min(max(0, self.elitism), pop_size - 1)

        population = rng.random((pop_size, n_features)) < 0.5
        best_mask = np.ones(n_features, dtype=bool)
        best_fitness = -np.inf
        best_score = -np.inf
        history: list[dict[str, float]] = []

        for gen in range(1, self.n_generations + 1):
            fitnesses = np.empty(pop_size, dtype=float)
            scores = np.empty(pop_size, dtype=float)

            for i in range(pop_size):
                fit_val, cv_val, repaired = self._evaluate_mask(
                    population[i], X, y, estimator, cache, rng
                )
                population[i] = repaired
                fitnesses[i] = fit_val
                scores[i] = cv_val

                if fit_val > best_fitness:
                    best_fitness = fit_val
                    best_score = cv_val
                    best_mask = repaired.copy()

            history.append(
                {
                    "iteration": float(gen),
                    "best_fitness": float(best_fitness),
                    "mean_fitness": float(np.mean(fitnesses)),
                    "best_score": float(best_score),
                    "n_features": float(best_mask.sum()),
                }
            )

            if self.verbose:
                print(
                    f"[GA] Gen {gen:03d}/{self.n_generations} | "
                    f"Best Fitness: {best_fitness:.4f} | "
                    f"Best CV: {best_score:.4f} | "
                    f"Features: {int(best_mask.sum())}/{n_features}"
                )

            if gen == self.n_generations:
                break

            elite_indices = np.argsort(fitnesses)[::-1][:n_elite]
            next_pop: list[np.ndarray] = [population[idx].copy() for idx in elite_indices]

            while len(next_pop) < pop_size:
                p1 = self._tournament_select(population, fitnesses, rng)
                p2 = self._tournament_select(population, fitnesses, rng)

                if n_features > 1 and rng.random() < self.crossover_rate:
                    cut = int(rng.integers(1, n_features))
                    c1 = np.concatenate([p1[:cut], p2[cut:]])
                    c2 = np.concatenate([p2[:cut], p1[cut:]])
                else:
                    c1, c2 = p1, p2

                for child in (c1, c2):
                    if len(next_pop) >= pop_size:
                        break
                    mut_mask = rng.random(n_features) < self.mutation_rate
                    child[mut_mask] = ~child[mut_mask]
                    next_pop.append(child)

            population = np.asarray(next_pop, dtype=bool)

        return best_mask, best_fitness, best_score, history
