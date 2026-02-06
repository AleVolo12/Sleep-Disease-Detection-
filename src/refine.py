from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from .config import N_JOBS


def refine_model(
    best_name: str, base_pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict]:
    """
    Light refinement via GridSearchCV on the selected model.
    If the best model is not in the grid list, we just fit as-is.
    """
    grids = {
        "logreg": {
            "model__C": [0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
        },
        "svm_rbf": {
            "model__C": [0.5, 1.0, 5.0, 10.0],
            "model__gamma": ["scale", "auto"],
        },
        "knn": {
            "model__n_neighbors": [3, 5, 7, 11, 15],
            "model__weights": ["uniform", "distance"],
        },
        "rf": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 8, 12],
            "model__min_samples_split": [2, 5],
        },
        "gb": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
    }

    if best_name not in grids:
        base_pipe.fit(X_train, y_train)
        return base_pipe, {}

    search = GridSearchCV(
        estimator=base_pipe,
        param_grid=grids[best_name],
        scoring="f1_macro",
        cv=5,
        n_jobs=N_JOBS,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_
