"""
Train and compare spam detection models.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import COMPARISON_FILE, METRICS_DIR, METRICS_FILE, MODEL_FILE, MODELS_DIR, RANDOM_STATE


def get_candidates():
    return {
        "MultinomialNB": {
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("model", MultinomialNB()),
            ]),
            "params": {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2],
                "model__alpha": [0.5, 1.0],
            },
        },
        "LogisticRegression": {
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "model__C": [1.0, 5.0],
            },
        },
        "LinearSVC": {
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("model", LinearSVC(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "model__C": [0.5, 1.0],
            },
        },
    }


def train_and_select_best(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidates()
    rows = []
    tuned = {}

    print("\n=== MODEL COMPARISON (5-fold CV) ===")
    for name, spec in candidates.items():
        grid = GridSearchCV(spec["pipeline"], spec["params"], cv=cv, scoring="f1_macro", n_jobs=None)
        grid.fit(X_train, y_train)
        best = grid.best_estimator_
        cv_f1 = float(grid.best_score_)
        cv_acc = cross_val_score(best, X_train, y_train, cv=cv, scoring="accuracy")
        tuned[name] = {
            "estimator": best,
            "best_params": grid.best_params_,
            "cv_f1_macro_mean": cv_f1,
            "cv_f1_macro_std": float(grid.cv_results_["std_test_score"][grid.best_index_]),
            "cv_accuracy_mean": float(cv_acc.mean()),
            "cv_accuracy_std": float(cv_acc.std()),
        }
        rows.append({
            "model": name,
            "cv_f1_macro_mean": round(cv_f1, 4),
            "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
            "best_params": json.dumps(grid.best_params_),
        })
        print(f"{name:20s} | CV F1-macro: {cv_f1:.4f} | CV Accuracy: {cv_acc.mean():.4f}")

    comparison_df = pd.DataFrame(rows).sort_values(by=["cv_f1_macro_mean", "cv_accuracy_mean"], ascending=False).reset_index(drop=True)
    best_name = comparison_df.iloc[0]["model"]
    print(f"\nBest model selected: {best_name}")
    return best_name, tuned[best_name], comparison_df


def evaluate_on_test(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, zero_division=0)
    return {"test_accuracy": acc, "test_f1_macro": f1, "classification_report": report, "classification_report_text": report_text, "predictions": preds}


def save_artifacts(best_name, best_info, test_metrics, comparison_df, X_train, y_train, X_test, y_test):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_info["estimator"], MODEL_FILE)
    comparison_df.to_csv(COMPARISON_FILE, index=False)

    metrics = {
        "project": "Spam Mail Detector",
        "selected_model": best_name,
        "best_params": best_info["best_params"],
        "cross_validation": {
            "folds": 5,
            "cv_f1_macro_mean": best_info["cv_f1_macro_mean"],
            "cv_f1_macro_std": best_info["cv_f1_macro_std"],
            "cv_accuracy_mean": best_info["cv_accuracy_mean"],
            "cv_accuracy_std": best_info["cv_accuracy_std"],
        },
        "test_metrics": {
            "test_accuracy": test_metrics["test_accuracy"],
            "test_f1_macro": test_metrics["test_f1_macro"],
            "classification_report": test_metrics["classification_report"],
        },
        "data_split": {"train_size": int(len(X_train)), "test_size": int(len(X_test)), "random_state": RANDOM_STATE},
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model: {MODEL_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")
    print(f"Saved comparison: {COMPARISON_FILE}")


def train(X_train, X_test, y_train, y_test):
    best_name, best_info, comparison_df = train_and_select_best(X_train, y_train)
    test_metrics = evaluate_on_test(best_info["estimator"], X_test, y_test)
    print("\n=== TEST SET EVALUATION ===")
    print(f"Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"F1-macro: {test_metrics['test_f1_macro']:.4f}")
    print("\nClassification report:")
    print(test_metrics["classification_report_text"])
    save_artifacts(best_name, best_info, test_metrics, comparison_df, X_train, y_train, X_test, y_test)
    return {"best_model_name": best_name, "best_model": best_info["estimator"], "comparison": comparison_df, "test_metrics": test_metrics}
