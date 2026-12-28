"""
Preprocessing for Spam Mail Detector.

- Cleans missing/duplicate rows
- Normalizes labels
- Splits train/test (stratified)
- Saves processed splits

Text vectorization (TF-IDF) training pipeline me hoti hai to avoid leakage.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DATA_DIR, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE, TEXT_COLUMN


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    clean_df = df.copy()

    # Keep only required columns
    required = {TARGET_COLUMN, TEXT_COLUMN}
    missing_cols = required - set(clean_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    clean_df = clean_df[[TARGET_COLUMN, TEXT_COLUMN]].copy()

    # Normalize
    clean_df[TARGET_COLUMN] = clean_df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    clean_df[TEXT_COLUMN] = clean_df[TEXT_COLUMN].astype(str).str.strip()

    # Drop missing/empty
    clean_df = clean_df.dropna(subset=[TARGET_COLUMN, TEXT_COLUMN])
    clean_df = clean_df[clean_df[TEXT_COLUMN] != ""]
    clean_df = clean_df[clean_df[TARGET_COLUMN].isin(["ham", "spam"])]

    # Remove duplicates
    before = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    removed = before - len(clean_df)
    if removed > 0:
        print(f"Removed {removed} duplicate rows.")

    return clean_df


def split_data(df: pd.DataFrame):
    X = df[TEXT_COLUMN]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def save_processed_splits(X_train, X_test, y_train, y_test) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"message": X_train, "label": y_train}).to_csv(
        PROCESSED_DATA_DIR / "train.csv", index=False
    )
    pd.DataFrame({"message": X_test, "label": y_test}).to_csv(
        PROCESSED_DATA_DIR / "test.csv", index=False
    )


def preprocess(df: pd.DataFrame):
    cleaned = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(cleaned)
    save_processed_splits(X_train, X_test, y_train, y_test)
    print("Preprocessing complete.")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print("Train label distribution:")
    print(y_train.value_counts().to_string())
    return X_train, X_test, y_train, y_test
