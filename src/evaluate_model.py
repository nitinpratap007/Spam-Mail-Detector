"""
Evaluation for saved spam model.
"""

from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

from src.config import COMPARISON_FILE, FIGURES_DIR, METRICS_FILE, MODEL_FILE


def load_saved_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}. Run: python main.py")
    return joblib.load(MODEL_FILE)


def evaluate_saved_model(X_test, y_test):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model = load_saved_model()
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report_text = classification_report(y_test, preds, zero_division=0)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    print("\n=== SAVED MODEL EVALUATION ===")
    print(f"Accuracy: {acc:.4f}")
    print(report_text)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix - Spam Detector")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    if COMPARISON_FILE.exists():
        comp = pd.read_csv(COMPARISON_FILE)
        plt.figure(figsize=(7, 4))
        sns.barplot(data=comp, x="cv_f1_macro_mean", y="model", hue="model", palette="magma", legend=False)
        plt.xlim(0, 1.0)
        plt.xlabel("Mean CV F1-macro (5-fold)")
        plt.title("Model Comparison")
        for i, row in comp.iterrows():
            plt.text(row["cv_f1_macro_mean"] + 0.005, i, f"{row['cv_f1_macro_mean']:.3f}", va="center")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
        plt.close()

    eval_file = METRICS_FILE.parent / "evaluation_summary.json"
    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump({"accuracy": float(acc), "classification_report": report}, f, indent=2)

    print(f"Evaluation figures saved in: {FIGURES_DIR}")
    return {"accuracy": float(acc), "classification_report": report}
