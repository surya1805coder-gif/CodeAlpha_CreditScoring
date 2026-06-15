# Project: CreditLens — Credit Scoring Model

## Objective
Build a binary classification model to predict creditworthiness (Good Risk = 1 vs Bad Risk = 0) using the German Credit Dataset. Goal: minimize financial loss from false positives (approving bad loans) while preserving opportunities from false negatives (rejecting good customers).

## Dataset
- **Source:** UCI Machine Learning Repository — German Credit Data
- **URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
- **Samples:** 1,000 applicants
- **Features:** 21 original + 2 engineered (Credit_per_Month, Is_Young_Borrower)
- **Target:** `Class` (remapped: 1=Good Risk, 0=Bad Risk)
- **Class Distribution:** 70% Good, 30% Bad (imbalanced)
- **Saved locally:** `./data/german_credit.csv`

## Project Highlights
- **End-to-End Pipeline:** From raw data acquisition to model deployment (pickled pipeline).
- **Leakage Prevention:** Careful ordering of SMOTE and scaling to avoid information leakage from the test set.
- **Business Alignment:** Threshold optimization using Youden's J statistic to balance the cost of false positives vs. false negatives.

## Pipeline
1. Feature engineering (Credit_per_Month, Is_Young_Borrower)
2. Target remapping (2 to 0 for Bad Risk)
3. One-Hot Encoding of all categorical features
4. Train/test split (80/20, stratified)
5. StandardScaler on numerical features (fit on train only)
6. SMOTE on training data only (prevents data leakage)
7. Model training (Dummy on original data, others on SMOTE data)
8. Evaluation on held-out test set
9. Optimal threshold tuning via Youden's J Statistic

## Models & Results

### Performance Metrics (Evaluated on Held-Out Test Set - 200 samples)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Lift over Dummy |
|-------|----------|-----------|--------|----|---------|-----------------|
| Dummy (baseline) | 0.700 | — | — | — | 0.500 | — |
| LogisticRegression | 0.680 | 0.775 | 0.764 | 0.770 | 0.755 | -0.020 |
| **RandomForest** | **0.715** | **0.786** | **0.814** | **0.800** | **0.775** | **+0.015** |
| XGBoost | 0.710 | 0.789 | 0.800 | 0.794 | 0.728 | +0.010 |

**Best Model: RandomForest** (highest ROC-AUC: 0.775, F1-Score: 0.800)

> Note: The Dummy baseline is trained on original (non-SMOTE) data with `strategy='most_frequent'`, correctly predicting the majority class (Good Risk = 1) 70% of the time. Random Forest beats this baseline by +1.5% accuracy and significantly outperforms on ROC-AUC (+0.275).

### Optimal Threshold Tuning (Youden's J Statistic)
- **Default Threshold:** 0.50
- **Optimal Threshold:** 0.59
- **Why Higher?** Reduces false positives (risky loans approved) at the cost of slightly more false negatives (good customers rejected)

### Performance at Optimal Threshold (0.59)
- **Accuracy:** 0.730
- **Precision:** 0.853
- **Recall:** 0.743
- **F1-Score:** 0.794

### Confusion Matrix Analysis (Best Model at Optimal Threshold)
| | Predicted: Bad (0) | Predicted: Good (1) |
|---|---|---|
| **Actual: Bad (0)** | TN = 42 | FP = 18 |
| **Actual: Good (1)** | FN = 36 | TP = 104 |

**Business Impact:**
- **False Positive Rate:** 30.0% (18 bad loans approved -> Bank loses money)
- **False Negative Rate:** 25.7% (36 good customers rejected -> Lost opportunity)

### Top 10 Most Important Features
1. `Status_of_existing_checking_account_A11` (0.0735)
2. `Credit_per_Month` (0.0675) -- engineered feature
3. `Credit_amount` (0.0661)
4. `Duration_in_month` (0.0657)
5. `Age_in_years` (0.0573)
6. `Status_of_existing_checking_account_A14` (0.0540)
7. `Savings_account_bonds_A61` (0.0376)
8. `Status_of_existing_checking_account_A12` (0.0355)
9. `Purpose_A40` (0.0339)
10. `Present_residence_since` (0.0331)

**Key Insight:** Checking account status and monthly credit burden are the strongest predictors of credit risk.

## How to Run

### Prerequisites
- Python 3.8+
- Google Colab (recommended) or Jupyter Notebook

### Installation
```bash
pip install -r requirements.txt
```

### Run
Open `Credit_Scoring_Project.ipynb` in Jupyter/Colab and run all cells.

## Key Design Decisions
- **SMOTE after train-test split** -- prevents data leakage from synthetic samples
- **Dummy trained on original data** -- ensures a valid baseline comparison
- **Target remapped to {0, 1}** -- proper binary classification format
- **Feature engineering before encoding** -- captures domain knowledge
- **StandardScaler fit on train only** -- prevents information leakage from test set

## Project Structure
```
CodeAlpha_CreditScoring/
+-- Credit_Scoring_Project.ipynb   # Main notebook
+-- requirements.txt               # Python dependencies
+-- data/
|   +-- german_credit.csv          # Dataset
+-- models/
|   +-- best_model.pkl             # Saved pipeline (model + scaler + metadata)
+-- assets/
|   +-- class_balance.png
|   +-- correlation_heatmap.png
|   +-- roc_curve.png
|   +-- confusion_matrix.png
|   +-- feature_importance.png
+-- Readme.md
```

## Author
Jaya Surya -- ML Intern
