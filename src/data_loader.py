"""
Data loading for SMS Spam Collection.

Dataset:
- UCI SMS Spam Collection
- Reference: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- This project downloads a public raw copy (TSV) for reproducibility.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import pandas as pd

from src.config import DATASET_REFERENCE, DATASET_SOURCE, DATASET_URL, RAW_DATA_DIR, RAW_DATA_FILE


def download_dataset(force: bool = False) -> Path:
    """Download dataset if missing."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_FILE.exists() and not force:
        return RAW_DATA_FILE

    print(f"Downloading dataset from: {DATASET_URL}")
    print(f"Dataset source: {DATASET_SOURCE}")
    print(f"Reference: {DATASET_REFERENCE}")

    # Download TSV then save as CSV for consistency.
    with urllib.request.urlopen(DATASET_URL, timeout=30) as response:
        content = response.read().decode("utf-8")

    # TSV has no header: label<TAB>message
    lines = [line for line in content.splitlines() if line.strip()]
    rows = []
    for line in lines:
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        label, message = parts
        rows.append({"label": label.strip().lower(), "message": message.strip()})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Downloaded dataset is empty or format unexpected.")

    df.to_csv(RAW_DATA_FILE, index=False)
    return RAW_DATA_FILE


def load_data() -> pd.DataFrame:
    """Load dataset (download if needed)."""
    if not RAW_DATA_FILE.exists():
        download_dataset()
    df = pd.read_csv(RAW_DATA_FILE)
    return df


def get_dataset_info(df: pd.DataFrame) -> dict:
    info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "label_counts": df["label"].value_counts().to_dict() if "label" in df.columns else {},
    }
    return info


if __name__ == "__main__":
    download_dataset(force=False)
    df = load_data()
    print(get_dataset_info(df))
