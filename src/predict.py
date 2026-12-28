"""
Predict whether a message is spam or ham.

Usage:
  python -m src.predict --text "Congratulations! You won a free prize..."
  python -m src.predict
"""

from __future__ import annotations

import argparse
import joblib

from src.config import MODEL_FILE


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}. Run: python main.py")
    return joblib.load(MODEL_FILE)


def predict_message(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Message text empty nahi ho sakta. Please provide a valid message.")
    if len(text.strip()) < 3:
        raise ValueError("Message too short. Please provide a meaningful message.")

    model = load_model()
    pred = model.predict([text])[0]
    result = {"prediction": str(pred), "input": text}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        classes = list(model.classes_)
        result["probabilities"] = {str(c): float(round(p, 4)) for c, p in zip(classes, probs)}
        result["confidence"] = float(round(max(probs), 4))
    elif hasattr(model, "decision_function"):
        # LinearSVC gives decision score, not probability.
        score = float(model.decision_function([text])[0])
        result["decision_score"] = round(score, 4)
        result["confidence_note"] = "Decision score shown (higher magnitude = more confident)."

    return result


def main():
    parser = argparse.ArgumentParser(description="Spam/Ham prediction")
    parser.add_argument("--text", type=str, help="Message text to classify")
    args = parser.parse_args()

    text = args.text
    if not text:
        print("Enter a message to classify (example: 'Win a FREE prize now!'):")
        text = input("> ").strip()

    try:
        result = predict_message(text)
    except Exception as e:
        print("Prediction failed:", e)
        return

    print("\n=== PREDICTION RESULT ===")
    print("Message:", result["input"])
    print("Predicted label:", result["prediction"].upper())
    if "probabilities" in result:
        for k, v in result["probabilities"].items():
            print(f"  - {k}: {v:.4f}")
        print("Confidence:", result["confidence"])
    elif "decision_score" in result:
        print("Decision score:", result["decision_score"])


if __name__ == "__main__":
    main()
