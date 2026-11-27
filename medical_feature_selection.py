"""Benchmark GA, PSO, and WOA feature selection on Breast Cancer clinical data."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from peyvanta_metaopt import (
    GeneticFeatureSelector,
    PSOFeatureSelector,
    WOAFeatureSelector,
)


def main() -> None:
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target, random_state=42
    )

    base_clf = RandomForestClassifier(n_estimators=50, random_state=42)

    selectors = {
        "GA (Genetic Algorithm)": GeneticFeatureSelector(
            estimator=base_clf, population_size=16, n_generations=20, alpha=0.02, random_state=42
        ),
        "BPSO (Binary PSO)": PSOFeatureSelector(
            estimator=base_clf, n_particles=16, n_iterations=20, alpha=0.02, random_state=42
        ),
        "BWOA (Binary Whale)": WOAFeatureSelector(
            estimator=base_clf, n_whales=16, n_iterations=20, alpha=0.02, random_state=42
        ),
    }

    print(f"Total original features: {X_train.shape[1]}\n")
    for name, selector in selectors.items():
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("selector", selector),
                ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
            ]
        )
        pipe.fit(X_train, y_train)
        acc = accuracy_score(y_test, pipe.predict(X_test))
        selected_names = data.feature_names[selector.get_support()]
        print(
            f"{name:24s} | Test Acc: {acc:.4f} | "
            f"Selected: {selector.n_features_selected_:2d}/{X_train.shape[1]} | "
            f"CV Score: {selector.best_score_:.4f}"
        )
        print(f"   Top selected features: {', '.join(selected_names[:5])}...\n")


if __name__ == "__main__":
    main()
