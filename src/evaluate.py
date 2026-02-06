from __future__ import annotations

import argparse
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from .config import (
    TARGET_COL,
    TEST_SIZE,
    RANDOM_STATE,
    DEFAULT_EVAL_JSON,
    DEFAULT_CM_PNG,
)
from .data_prep import preprocess_dataframe
from .utils import ensure_parent_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to dataset CSV in data/")
    ap.add_argument("--model", required=True, help="Path to trained model.joblib")
    ap.add_argument("--eval_json", default=DEFAULT_EVAL_JSON)
    ap.add_argument("--cm_png", default=DEFAULT_CM_PNG)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df = preprocess_dataframe(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(args.model)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    # Save metrics JSON
    save_json(
        {"classification_report": report, "confusion_matrix": cm.tolist()},
        args.eval_json,
    )

    # Save confusion matrix PNG
    ensure_parent_dir(args.cm_png)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.tight_layout()
    plt.savefig(args.cm_png, dpi=200)
    plt.close()

    print("Saved:", args.eval_json)
    print("Saved:", args.cm_png)


if __name__ == "__main__":
    main()
