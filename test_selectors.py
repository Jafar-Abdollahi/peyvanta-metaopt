"""Unit tests for peyvanta_metaopt feature selectors."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from peyvanta_metaopt import (
    GeneticFeatureSelector,
    PSOFeatureSelector,
    WOAFeatureSelector,
)


@pytest.fixture(scope="module")
def synthetic_data():
    return make_classification(
        n_samples=120,
        n_features=12,
        n_informative=4,
        n_redundant=2,
        random_state=42,
    )


@pytest.mark.parametrize(
    "selector_cls,kwargs",
    [
        (GeneticFeatureSelector, {"population_size": 8, "n_generations": 5}),
        (PSOFeatureSelector, {"n_particles": 8, "n_iterations": 5, "transfer": "sigmoid"}),
        (PSOFeatureSelector, {"n_particles": 8, "n_iterations": 5, "transfer": "v_shaped"}),
        (WOAFeatureSelector, {"n_whales": 8, "n_iterations": 5}),
    ],
)
def test_selector_fit_transform_and_history(synthetic_data, selector_cls, kwargs):
    X, y = synthetic_data
    estimator = LogisticRegression(max_iter=500)
    selector = selector_cls(
        estimator=estimator,
        cv=3,
        alpha=0.02,
        min_features=2,
        random_state=42,
        **kwargs,
    )

    X_selected = selector.fit_transform(X, y)
    mask = selector.get_support()

    assert mask.shape == (X.shape[1],)
    assert mask.dtype == bool
    assert mask.sum() >= 2
    assert X_selected.shape == (X.shape[0], int(mask.sum()))
    assert selector.n_features_selected_ == int(mask.sum())
    assert len(selector.history_) == 5
    assert selector.best_score_ > 0.5


def test_reproducibility(synthetic_data):
    X, y = synthetic_data
    est = LogisticRegression(max_iter=500)
    s1 = GeneticFeatureSelector(est, population_size=6, n_generations=4, cv=3, random_state=7)
    s2 = GeneticFeatureSelector(est, population_size=6, n_generations=4, cv=3, random_state=7)

    s1.fit(X, y)
    s2.fit(X, y)

    assert np.array_equal(s1.support_, s2.support_)
    assert s1.best_fitness_ == pytest.approx(s2.best_fitness_)


def test_sklearn_pipeline_compatibility():
    data = load_breast_cancer()
    X, y = data.data[:150], data.target[:150]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "select",
                PSOFeatureSelector(
                    estimator=LogisticRegression(max_iter=500),
                    n_particles=6,
                    n_iterations=4,
                    cv=3,
                    random_state=0,
                ),
            ),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == y.shape
    assert (preds == y).mean() > 0.85


def test_invalid_min_features_raises(synthetic_data):
    X, y = synthetic_data
    selector = GeneticFeatureSelector(min_features=999, population_size=4, n_generations=2, cv=3)
    with pytest.raises(ValueError, match="min_features"):
        selector.fit(X, y)
