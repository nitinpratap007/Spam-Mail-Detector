"""
Main pipeline for Spam Mail Detector.

Run:
    python main.py
"""

from src.data_loader import download_dataset, get_dataset_info, load_data
from src.eda import run_eda
from src.evaluate_model import evaluate_saved_model
from src.predict import predict_message
from src.preprocess import preprocess
from src.train_model import train


def main():
    print("=" * 60)
    print("SPAM MAIL DETECTOR - FULL PIPELINE")
    print("=" * 60)

    print("\n[1/6] Loading dataset...")
    download_dataset()
    df = load_data()
    info = get_dataset_info(df)
    print(f"Rows={info['rows']}, Duplicates={info['duplicates']}, Labels={info['label_counts']}")

    print("\n[2/6] Running EDA...")
    run_eda(df)

    print("\n[3/6] Preprocessing...")
    X_train, X_test, y_train, y_test = preprocess(df)

    print("\n[4/6] Training and comparing models...")
    train(X_train, X_test, y_train, y_test)

    print("\n[5/6] Evaluating saved model...")
    evaluate_saved_model(X_test, y_test)

    print("\n[6/6] Sample predictions...")
    samples = [
        "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/12345 to claim now!",
        "Hey, are we still meeting for lunch tomorrow at 1 pm?",
    ]
    for msg in samples:
        res = predict_message(msg)
        print(f"\nMessage: {msg}")
        print("Predicted:", res["prediction"].upper())
        if "confidence" in res:
            print("Confidence:", res["confidence"])

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
