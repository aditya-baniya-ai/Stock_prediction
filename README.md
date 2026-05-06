# Stock Market Signal — Predict Next-Day Returns
## Kaggle Competition | ML Course Project

**Authors:** Aaditya Baniya, Prakriti Gautam  
**Course:** Machine Learning — Texas State University

---

## Project Overview

Binary classification task: predict whether a stock will close **higher (1)** or **lower (0)** on the next trading day, using engineered technical indicators for 100 anonymized U.S. stocks.

**Evaluation Metric:** AUC-ROC

---

## Folder Structure

```
stock_prediction/
│
├── data/                          ← Place Kaggle CSV files here
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── step1_eda.py                   ← Exploratory Data Analysis
├── step2_preprocessing.py         ← Preprocessing & Feature Engineering
├── step3_baseline_models.py       ← Logistic Regression, Decision Tree
├── step4_advanced_models.py       ← Random Forest, XGBoost, LightGBM
├── step5_hyperparameter_tuning.py ← Optuna Bayesian Optimization
├── step6_ensemble_submission.py   ← Ensemble + Kaggle Submission File
├── step7_report_figures.py        ← Final publication-quality figures
│
├── run_all.py                     ← Master script (runs all steps)
├── requirements.txt               ← Python dependencies
│
└── outputs/                       ← Auto-created; all results saved here
    ├── eda/
    ├── preprocessing/
    ├── processed_data/
    ├── baseline/
    ├── advanced/
    ├── tuning/
    ├── ensemble/
    ├── submission/
    └── report_figures/
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download from [Kaggle](https://kaggle.com/competitions/stock-market-signal-predict-next-day-returns) and place in `data/`:
```
data/train.csv
data/test.csv
data/sample_submission.csv
```

### 3. Run Full Pipeline
```bash
python run_all.py
```

Or run individual steps:
```bash
python step1_eda.py
python step2_preprocessing.py
python step3_baseline_models.py
python step4_advanced_models.py
python step5_hyperparameter_tuning.py
python step6_ensemble_submission.py
python step7_report_figures.py
```

---

## Pipeline Description

| Step | Script | Description |
|------|--------|-------------|
| 1 | `step1_eda.py` | Load data, check missing values, plot distributions, target balance, correlation heatmap |
| 2 | `step2_preprocessing.py` | Median imputation, variance threshold, remove correlated features (>0.95), RobustScaler |
| 3 | `step3_baseline_models.py` | Logistic Regression (L2), Decision Tree — 5-fold CV AUC |
| 4 | `step4_advanced_models.py` | Random Forest, XGBoost, LightGBM — 5-fold CV AUC + sensitivity analysis |
| 5 | `step5_hyperparameter_tuning.py` | Optuna Bayesian optimization (50 trials) for LightGBM and XGBoost |
| 6 | `step6_ensemble_submission.py` | Soft Voting + Stacking ensemble, OOF predictions, submission CSV |
| 7 | `step7_report_figures.py` | Combined ROC curves, learning curves, calibration curves, feature importance |

---

## Key Results (expected ranges)

| Model | AUC-ROC |
|-------|---------|
| Logistic Regression | ~0.51–0.52 |
| Decision Tree | ~0.50–0.51 |
| Random Forest | ~0.52–0.53 |
| XGBoost (tuned) | ~0.52–0.54 |
| LightGBM (tuned) | ~0.52–0.54 |
| Ensemble | ~0.53–0.54 |

---

## Submission
Final predictions saved to: `outputs/submission/submission.csv`  
Upload directly to the Kaggle competition page.
