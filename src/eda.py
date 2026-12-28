"""
EDA for Spam Mail Detector.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COLUMN, TEXT_COLUMN
from src.data_loader import get_dataset_info


def run_eda(df: pd.DataFrame) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    info = get_dataset_info(df)

    # Label distribution
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, palette="Set2", legend=False)
    ax.set_title("Spam vs Ham Count")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "label_distribution.png", dpi=150)
    plt.close()

    # Message length
    df_plot = df.copy()
    df_plot["message_length"] = df_plot[TEXT_COLUMN].astype(str).str.len()
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df_plot, x="message_length", hue=TARGET_COLUMN, bins=40, kde=True)
    plt.title("Message Length Distribution")
    plt.xlabel("Message length (characters)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "message_length_distribution.png", dpi=150)
    plt.close()

    # Average length by label
    plt.figure(figsize=(5, 4))
    sns.boxplot(data=df_plot, x=TARGET_COLUMN, y="message_length", hue=TARGET_COLUMN, palette="Set2", legend=False)
    plt.title("Message Length by Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "message_length_boxplot.png", dpi=150)
    plt.close()

    print("\n=== EDA SUMMARY ===")
    print("Rows:", info["rows"])
    print("Columns:", info["columns"])
    print("Missing values:", info["missing_values"])
    print("Duplicate rows:", info["duplicates"])
    print("Label counts:", info["label_counts"])
    print(f"Figures saved in: {FIGURES_DIR}")
    return info
