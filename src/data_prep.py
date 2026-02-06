from __future__ import annotations

import pandas as pd

from .config import ID_COL, TARGET_COL, BP_COL, LABEL_MAP


def _split_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Blood Pressure is like: "120/80"
    Create two numeric columns: Systolic, Diastolic; drop original.
    """
    df = df.copy()
    bp = df[BP_COL].astype(str).str.split("/", expand=True)

    df["Systolic"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce")

    df = df.drop(columns=[BP_COL])
    return df


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Notebook-consistent preprocessing:
    - Missing Sleep Disorder => 'None'
    - Drop Person ID
    - Map target labels to {0,1,2}
    - Split blood pressure
    """
    df = df.copy()

    # Missing values in Sleep Disorder mean no disease
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].fillna("None")

    # Drop ID column (progressive index)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Blood pressure feature engineering
    if BP_COL in df.columns:
        df = _split_blood_pressure(df)

    # Map labels to ints (0,1,2)
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].map(LABEL_MAP)
        if df[TARGET_COL].isna().any():
            unknown = df[df[TARGET_COL].isna()]
            raise ValueError(
                "Found unknown labels in Sleep Disorder column. "
                f"Examples: {unknown.head(5)}"
            )

    return df
