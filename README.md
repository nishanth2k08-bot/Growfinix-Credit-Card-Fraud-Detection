# Task 2: Finance — Credit Card Fraud Detection (Imbalanced Data)

**Tech Stack:** Python, Scikit-Learn (`IsolationForest`, `LogisticRegression`, `RandomForestClassifier`, `RobustScaler`), Imbalanced-learn (`SMOTE`, `imblearn.pipeline.Pipeline`)

## Objective
Identify rare fraudulent credit card transactions across **50,000** transactions where fraud accounts for only **200** cases (**0.4%**).

## Implementation Process
1. **Class Imbalance Analysis:** Evaluated Precision, Recall, F1-Score, PR-AUC, and ROC-AUC rather than misleading accuracy.
2. **Zero-Leakage SMOTE:** Applied `SMOTE(sampling_strategy=0.25)` strictly inside `imblearn.pipeline.Pipeline` on training folds (`150` -> `9337` fraud samples), leaving the 25% test set untouched.
3. **Anomaly Detection vs. Supervised Learning:** Benchmarked unsupervised `IsolationForest` against un-resampled and SMOTE-oversampled classifiers.

## Results
| Model | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.5 | 0.58 | 0.537 | 0.5426 | 0.9805 |
| Logistic Reg (No SMOTE) | 0.9643 | 0.54 | 0.6923 | 0.7459 | 0.9892 |
| Logistic Reg + SMOTE | 0.1604 | 0.86 | 0.2704 | 0.7132 | 0.9878 |
| Random Forest + SMOTE | 0.5789 | 0.44 | 0.5 | 0.5178 | 0.9936 |

## Screenshots
![Class Imbalance EDA](./screenshots/01_imbalance_eda.png)
![SMOTE and PR Curves](./screenshots/02_smote_and_pr_curves.png)
![Confusion Matrices](./screenshots/03_confusion_matrices.png)
