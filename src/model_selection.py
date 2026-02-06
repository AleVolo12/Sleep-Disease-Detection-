from __future__ import annotations

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from .config import RANDOM_STATE, N_JOBS


def get_candidate_models() -> dict:
    """
    A solid "model selection" set for tabular classification.
    (All support multiclass.)
    """
    return {
        "logreg": LogisticRegression(max_iter=3000, n_jobs=N_JOBS),
        "svm_rbf": SVC(kernel="rbf", probability=True),
        "knn": KNeighborsClassifier(),
        "rf": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS),
        "gb": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def select_best_model(
    preprocessor, X: pd.DataFrame, y: pd.Series, cv_splits: int = 5
) -> tuple[str, Pipeline, pd.DataFrame]:
    """
    Returns (best_name, best_pipeline, results_df)
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    best_name = None
    best_score = float("-inf")
    best_pipe = None

    for name, model in get_candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro", n_jobs=N_JOBS)
        row = {
            "model": name,
            "f1_macro_mean": float(scores.mean()),
            "f1_macro_std": float(scores.std()),
        }
        rows.append(row)

        if row["f1_macro_mean"] > best_score:
            best_score = row["f1_macro_mean"]
            best_name = name
            best_pipe = pipe

    results_df = (
        pd.DataFrame(rows)
        .sort_values("f1_macro_mean", ascending=False)
        .reset_index(drop=True)
    )
    assert best_name is not None and best_pipe is not None
    return best_name, best_pipe, results_df
