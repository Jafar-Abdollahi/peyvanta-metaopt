<div align="center">
  <h1>peyvanta-metaopt</h1>
  <p><b>Scikit-learn Compatible Metaheuristic Feature Selection Library for Medical AI &amp; Tabular Machine Learning</b></p>

  <p>
    <a href="https://github.com/Jafar-Abdollahi/peyvanta-metaopt/actions/workflows/ci.yml"><img src="https://github.com/Jafar-Abdollahi/peyvanta-metaopt/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
    <img src="https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/scikit--learn-compatible-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
    <img src="https://img.shields.io/badge/license-MIT-10B981?style=flat-square" alt="License" />
  </p>
</div>

---

## Overview

**`peyvanta-metaopt`** is an open-source Python library developed by **Peyvanta AI Lab** providing clean, fast, and reproducible **metaheuristic feature selection** algorithms built directly on top of scikit-learn's `BaseEstimator` and `SelectorMixin` APIs.

### Supported Algorithms
| Class | Algorithm | Highlights |
| :--- | :--- | :--- |
| `GeneticFeatureSelector` | **Genetic Algorithm (GA)** | Elitism, tournament selection, single-point crossover, bit-flip mutation |
| `PSOFeatureSelector` | **Binary Particle Swarm (BPSO)** | Linear inertia decay, supports both `sigmoid` and `v_shaped` transfer functions |
| `WOAFeatureSelector` | **Binary Whale Optimization (BWOA)** | Encircling, spiral bubble-net update & exploration via sigmoid mapping |

### Key Engineering Features
- **Drop-in `scikit-learn` Integration:** Works seamlessly inside `Pipeline`, `GridSearchCV`, and standard `.fit()` / `.transform()` workflows.
- **Multi-Objective Fitness:** Simultaneously maximizes cross-validation performance while penalizing redundant features (`cv_score - alpha * feature_ratio`).
- **Evaluation Caching:** Automatically memoizes evaluated masks so duplicate subsets are never re-scored.
- **Deterministic Reproducibility:** Controlled via `random_state` across NumPy's modern `Generator` API.

---

## Installation

```bash
# Install directly from GitHub
pip install git+[https://github.com/Jafar-Abdollahi/peyvanta-metaopt.git](https://github.com/Jafar-Abdollahi/peyvanta-metaopt.git)

# Or clone for development
git clone [https://github.com/Jafar-Abdollahi/peyvanta-metaopt.git](https://github.com/Jafar-Abdollahi/peyvanta-metaopt.git)
cd peyvanta-metaopt
pip install -e ".[dev,plot]"
