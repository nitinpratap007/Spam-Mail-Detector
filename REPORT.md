# Project Report — Spam Mail Detector

## 1. Project Title
**Spam Mail Detector using Machine Learning (NLP/Text Classification)**

## 2. Internship Context
- **Internship:** QSkill Artificial Intelligence & Machine Learning Internship
- **Domain:** Artificial Intelligence & Machine Learning
- **Selected Task:** Spam Mail Detector (2nd selected project)

## 3. Objective
To classify a text message as **spam** or **ham** using machine learning and natural language processing (TF-IDF features).

## 4. Dataset Details
- **Dataset:** SMS Spam Collection (UCI)
- **Reference:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Downloaded copy used by script:** https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv
- **Raw rows:** 5572
- **After cleaning/deduplication:** 5160
- **Label distribution (cleaned):** ham = 4518, spam = 642
- **Observed duplicates removed:** 412 (actual run)

## 5. Tools & Technologies
- Python 3.14
- pandas, numpy
- scikit-learn (TF-IDF, classifiers, GridSearchCV)
- matplotlib, seaborn
- joblib

## 6. Workflow
```mermaid
flowchart TD
    A[Download/Load SMS Spam Dataset] --> B[EDA & Plots]
    B --> C[Clean Text/Labels + Remove Duplicates]
    C --> D[Stratified Train/Test Split 80/20]
    D --> E[TF-IDF + Model Pipelines]
    E --> F[5-fold CV + GridSearchCV]
    F --> G[Select Best Model]
    G --> H[Test Evaluation + Confusion Matrix]
    H --> I[Save Model & Metrics]
    I --> J[Predict New Messages]
```

## 7. Methodology
### 7.1 Data Loading
Dataset downloaded automatically (if missing) and saved to `data/raw/sms_spam.csv`.

### 7.2 EDA
- Label distribution plot
- Message length distribution
- Message length by label boxplot

### 7.3 Preprocessing
- Normalized labels (`ham`/`spam`)
- Removed missing/empty messages
- Removed duplicate rows (412 removed in actual run)
- Stratified split: **Train 4128 / Test 1032** (`random_state=42`)

### 7.4 Feature Engineering / Modeling
Used TF-IDF vectorization inside sklearn Pipelines (prevents leakage). Models compared:
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM

## 8. Actual Results
**Selected model:** LinearSVC  
**Best parameters:** `{'model__C': 1.0, 'tfidf__ngram_range': (1, 2)}`

### Cross-validation (5-fold, training set)
- CV Macro F1: **0.9566** (std 0.0123)
- CV Accuracy: **0.9818** (std 0.0050)

### Test-set results (1032 samples)
- Test Accuracy: **0.9855**
- Test Macro F1: **0.9657**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| ham | 0.988 | 0.996 | 0.992 | 904 |
| spam | 0.967 | 0.914 | 0.940 | 128 |
| **Overall accuracy** |  |  | **0.986** | 1032 |

### Sample Predictions (actual run)
| Message | Prediction |
|---|---|
| "Congratulations! You've won a $1000 Walmart gift card..." | SPAM |
| "Hey, are we still meeting for lunch tomorrow at 1 pm?" | HAM |

## 9. Result Analysis
- The model performs very well overall (98.55% test accuracy).
- Spam recall is 0.914, meaning some spam messages may still be missed; this is important in real systems.
- Ham precision/recall is high, so normal messages are rarely misclassified as spam.
- LinearSVC with bigram TF-IDF gave the best macro F1 among tested models.

## 10. How to Run
```powershell
python -m pip install -r requirements.txt
python main.py
python -m src.predict --text "Win a FREE prize now"
```

## 11. Limitations
- SMS dataset may not fully represent modern email spam.
- Class imbalance exists (spam minority class).
- LinearSVC does not provide probability scores by default.

## 12. Future Scope
- Add probability calibration or use probabilistic model for confidence scores.
- Add more robust text normalization and URL/number features.
- Test on larger email datasets.
- Deploy as a simple web app/API.

## 13. References
1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering.
2. UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
3. scikit-learn documentation: https://scikit-learn.org/stable/
4. pandas documentation: https://pandas.pydata.org/docs/
