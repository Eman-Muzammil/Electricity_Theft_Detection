# Electricity Theft Detection
**Machine Learning pipeline to detect electricity theft in smart meter data**

---

## Overview

Electricity theft causes billions of dollars in losses to utility companies every year.
This project builds a complete machine learning pipeline to automatically detect
electricity theft consumers from daily smart meter readings.

The project uses the **SGCC (State Grid Corporation of China)** dataset —
a real-world benchmark dataset widely used in electricity theft detection research.

---

## Dataset

| Property | Value |
|---|---|
| Source | SGCC (State Grid Corporation of China) |
| Original consumers | 25,863 |
| After preprocessing | 22,144 |
| Daily readings per consumer | 26 days (January 2014) |
| Normal consumers (FLAG=0) | 91.5% |
| Theft consumers (FLAG=1) | 8.5% |

> **Note:** The dataset is not included in this repository due to size.
> Download it from [Kaggle — SGCC Electricity Theft Detection](https://www.kaggle.com/datasets/syedarbazhaider/sgcc-electricity-theft-detection)
> and place it inside the `data/` folder as `datasetsmall.csv`

---

## Project Structure

```
electricity-theft-detection/
│
├── README.md                          ← this file
├── requirements.txt                   ← libraries to install
├── .gitignore                         ← files to exclude from git
│
├── data/
│   └── datasetsmall.csv               ← place your dataset here
│
└── src/
    ├── complete_pipeline.py           ← full preprocessing pipeline (Steps 1–8)
    ├── lr_vs_rf_final.py              ← model training, evaluation & comparison
    ├── phase3_step7_fix_imbalance.py  ← SMOTE class imbalance fix (Step 7)
    └── phase4_step8_split_and_validate.py ← cross validation (Step 8)
```

---

## Pipeline Overview

```
Raw CSV (25,863 rows)
      │
      ▼
Step 1 — Fix column date names (inconsistent format)
      │
      ▼
Step 2 — Drop all-zero rows (3,719 inactive meters removed)
      │
      ▼
Step 3 — Impute missing values (per-row median)
      │
      ▼
Step 4 — Log-transform readings (log1p to reduce skew)
      │
      ▼
Step 5 — Engineer 12 features per consumer
         (mean, std, min, max, IQR, skewness, kurtosis,
          zero days, spike days, trend slope,
          sudden drop days, sudden rise days)
      │
      ▼
Step 6 — Stratified 80/20 train/test split + StandardScaler
      │
      ▼
Step 7 — SMOTE oversampling on training data only
         (balances 91.5/8.5 → 50/50)
      │
      ▼
Step 8 — Stratified 5-Fold Cross Validation
      │
      ▼
Model Training & Evaluation
```

---

## Models

| Model | Training Data | Scaling |
|---|---|---|
| Logistic Regression | SMOTE-balanced, scaled | StandardScaler |
| Random Forest | SMOTE-balanced, unscaled | None (not needed) |

---

## Results

### Logistic Regression vs Random Forest

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.5952 | 0.8453 |
| Error Rate | 0.4048 | 0.1547 |
| Precision | 0.1251 | 0.1972 |
| **Recall** | **0.6243** | **0.2646** |
| **F1-Score** | **0.2084** | **0.2260** |
| MAE | 0.4048 | 0.1547 |
| RMSE | 0.6363 | 0.3933 |
| R2 | -4.1860 | -0.9813 |
| **AUC** | **0.6583** | **0.6489** |
| TP (thieves caught) | 236 | 100 |
| FN (thieves missed) | 142 | 278 |
| FP (false alarms) | 1651 | 407 |

### Key Finding

**Logistic Regression** is the better model for this task.
Despite lower F1-Score, LR catches **236 of 378 real thieves (62.4% Recall)**
compared to RF which catches only **100 (26.5% Recall)**.

In electricity theft detection, missing a thief means continued financial loss.
LR catches **136 more thieves** than RF on the same test set.

> **Note:** Accuracy is misleading here due to class imbalance.
> A model predicting everyone as normal scores 91.5% accuracy but catches zero thieves.
> F1-Score and Recall are the correct metrics to judge performance.

### Cross-Validation (5-Fold)

| Model | CV F1 | CV AUC | CV Recall | F1 Std |
|---|---|---|---|---|
| Logistic Regression | 0.2058 | 0.6545 | 0.6050 | ±0.0036 |
| Random Forest | 0.2231 | 0.6378 | 0.2776 | ±0.0132 |

LR is also more **consistent** — F1 Std of ±0.0036 vs RF's ±0.0132.

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/your-username/electricity-theft-detection.git
cd electricity-theft-detection
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add the dataset**

Download `datasetsmall.csv` and place it in the `data/` folder.

**4. Run the full pipeline**
```bash
python src/complete_pipeline.py
```

**5. Train and evaluate models**
```bash
python src/lr_vs_rf_final.py
```

---

## Key Concepts Used

- **SMOTE** — Synthetic Minority Over-sampling Technique for class imbalance
- **StandardScaler** — Feature scaling for Logistic Regression
- **Stratified Split** — Preserves theft ratio in both train and test sets
- **5-Fold Cross Validation** — Reliable performance estimate across multiple splits
- **Feature Engineering** — 12 hand-crafted features from raw daily readings
- **Log1p Transform** — Reduces extreme right skew in consumption values
- **ImbPipeline** — Prevents data leakage during cross-validation

---

## Technologies

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange)
![Pandas](https://img.shields.io/badge/Pandas-1.3+-green)
![NumPy](https://img.shields.io/badge/NumPy-1.21+-lightblue)
![Imbalanced-learn](https://img.shields.io/badge/Imbalanced--learn-0.9+-red)

---

## Author

**Eman** — BS Data Science Student

---

## References

- SGCC Dataset — State Grid Corporation of China
- Zheng, Z. et al. (2018). *Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids*. IEEE Transactions on Industrial Informatics.
