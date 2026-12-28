# Project 2 — Spam Mail Detector

## Overview
This project builds a machine learning text classifier that detects whether an SMS/email-style message is **spam** or **ham** (not spam).

Built as part of the **QSkill AI & ML Internship** (Task option: Spam Mail Detector).

## Problem Statement
Given a text message, classify it as:
- `spam` — unwanted/promotional/fraudulent message
- `ham` — normal legitimate message

## Dataset
- **Name:** SMS Spam Collection
- **Source:** UCI Machine Learning Repository
- **Reference:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Downloaded from (public raw copy used by script):** https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv
- **Raw rows downloaded:** 5572
- **After cleaning/dedup:** 5160 (ham: 4518, spam: 642) *(from actual run)*

The loader saves a local CSV to `data/raw/sms_spam.csv`.

## Project Structure
```text
Project-2-Spam-Mail-Detector/
├── data/
│   ├── raw/                # sms_spam.csv
│   └── processed/          # train.csv, test.csv
├── models/
│   └── spam_best_model.joblib
├── outputs/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── main.py
├── requirements.txt
├── REPORT.md
└── .gitignore
```

## Setup (Windows 11 / VS Code)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to Run
Full pipeline:
```powershell
python main.py
```

Predict a custom message:
```powershell
python -m src.predict --text "Congratulations! You won a free prize. Call now!"
```

Interactive mode:
```powershell
python -m src.predict
```

## ML Approach
- **Preprocessing:** lowercase/strip, remove missing/empty/invalid labels, remove duplicates, stratified 80/20 split.
- **Feature extraction:** TF-IDF (`stop_words='english'`, n-grams tuned).
- **Models compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM.
- **Selection:** 5-fold stratified CV (macro F1) + GridSearchCV.
- **Leakage prevention:** TF-IDF is inside sklearn Pipeline (fit on training folds/data only).

## Actual Results (from local run)
- **Selected model:** LinearSVC
- **Best params:** `C=1.0`, `tfidf__ngram_range=(1,2)`
- **CV macro F1 (5-fold):** 0.9566
- **CV accuracy (5-fold):** 0.9818
- **Test accuracy:** 0.9855
- **Test macro F1:** 0.9657

Test classification report:
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| ham | 0.988 | 0.996 | 0.992 | 904 |
| spam | 0.967 | 0.914 | 0.940 | 128 |

Sample predictions (actual run):
- `"Congratulations! You've won a $1000 Walmart gift card..."` -> **SPAM**
- `"Hey, are we still meeting for lunch tomorrow at 1 pm?"` -> **HAM**

## Outputs
- `outputs/figures/label_distribution.png`
- `outputs/figures/message_length_distribution.png`
- `outputs/figures/message_length_boxplot.png`
- `outputs/figures/confusion_matrix.png`
- `outputs/figures/model_comparison.png`
- `outputs/metrics/metrics.json`
- `outputs/metrics/model_comparison.csv`

## Screenshot Checklist
- Terminal showing `python main.py` final results.
- `outputs/figures/label_distribution.png`
- `outputs/figures/confusion_matrix.png`
- `outputs/figures/model_comparison.png`
- Terminal showing custom `python -m src.predict --text "..."` output.

## Limitations
- Trained on SMS-style messages; real email spam may look different.
- Dataset is imbalanced (more ham than spam).
- No deep learning / transformer model (kept simple and reliable).

## Future Scope
- Add email-specific dataset and preprocessing (headers, HTML).
- Try calibrated probabilities for LinearSVC.
- Add Streamlit web UI.
- Add monitoring/drift checks for new spam patterns.

## References
- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- scikit-learn TF-IDF & text classification docs: https://scikit-learn.org/
- pandas/numpy/matplotlib/seaborn docs
