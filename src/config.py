"""
Configuration for Spam Mail Detector project.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_FILE = RAW_DATA_DIR / "sms_spam.csv"
MODEL_FILE = MODELS_DIR / "spam_best_model.joblib"
VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_FILE = METRICS_DIR / "metrics.json"
COMPARISON_FILE = METRICS_DIR / "model_comparison.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "label"
TEXT_COLUMN = "message"

# Official dataset source (UCI SMS Spam Collection)
DATASET_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DATASET_SOURCE = "UCI SMS Spam Collection (via public mirror of the original dataset)"
DATASET_REFERENCE = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
