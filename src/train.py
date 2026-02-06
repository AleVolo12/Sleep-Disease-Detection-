from __future__ import annotations

import argparse
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from .config import (
    TARGET_COL,
    TEST_SIZE,
    RANDOM_STATE,
    DEFAULT_MODEL_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_SELECTION_CSV,
)
from .data_prep import preprocess_dataframe
from .pipeline import build_preprocessor
from .model_selection import select_best_model
from .refine import refine_model
from .utils import ensure_parent_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to dataset CSV in data/")
    ap.add_argument(
        "--out_model",
        default=DEFAULT_MODEL_PATH,
        help="Where to save best model (.joblib)",
    )
    ap.add_argument(
        "--out_meta",
        default=DEFAULT_METADATA_PATH,
        help="Where to save metadata (.json)",
    )
    ap.add_argument(
        "--out_selection",
        default=DEFAULT_SELECTION_CSV,
        help="Where to save model selection table (.csv)",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df = preprocess_dataframe(df)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pre = build_preprocessor(X_train)

    best_name, best_pipe, selection_df = select_best_model(
        pre, X_train, y_train, cv_splits=5
    )

    # Save model selection results
    ensure_parent_dir(args.out_selection)
    selection_df.to_csv(args.out_selection, index=False)

    # Refinement (GridSearch on the winning model)
    refined_pipe, best_params = refine_model(best_name, best_pipe, X_train, y_train)

    # Fit final model on full train split (already fit if GridSearchCV; but safe to refit)
    refined_pipe.fit(X_train, y_train)

    # Save model + metadata
    ensure_parent_dir(args.out_model)
    joblib.dump(refined_pipe, args.out_model)

    meta = {
        "best_model_name": best_name,
        "best_params": best_params,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features_count": int(X_train.shape[1]),
    }
    save_json(meta, args.out_meta)

    print(f"Best model: {best_name}")
    print(f"Saved model: {args.out_model}")
    print(f"Saved metadata: {args.out_meta}")
    print(f"Saved selection table: {args.out_selection}")


if __name__ == "__main__":
    main()
