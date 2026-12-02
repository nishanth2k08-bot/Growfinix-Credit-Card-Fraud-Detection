"""
Task 2: Finance - Credit Card Fraud Detection (Imbalanced Data)
Growfinix Machine Learning Internship (2026)

Tech Stack: Python, Scikit-Learn (Isolation Forest, Logistic Regression, Random Forest),
            Imbalanced-learn (SMOTE)
Focus: Handling extreme class imbalance without data leakage using imblearn Pipeline,
       comparing Isolation Forest anomaly detection vs. SMOTE-oversampled classifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_create_dataset(csv_path: Path) -> pd.DataFrame:
    """Load or create a realistic 50,000-transaction imbalanced credit card dataset."""
    if csv_path.exists():
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(42)
    n_total = 50000
    n_fraud = 200  # 0.40% fraud rate (realistic severe class imbalance)
    n_legit = n_total - n_fraud

    # PCA-like anonymized features V1..V14 + Time + Amount with realistic overlap
    legit_v = rng.normal(0.0, 1.0, size=(n_legit, 14))
    fraud_shift = np.array([-1.05, 0.85, -1.20, 0.95, -0.55, -0.45, -1.10, 0.25, -0.75, -1.25, 0.90, -1.35, 0.15, -1.45])
    fraud_v = rng.normal(fraud_shift, 1.45, size=(n_fraud, 14))
    # Inject non-linear fraud cluster (card-testing bursts with small amounts)
    n_hard = n_fraud // 3
    fraud_v[:n_hard, :4] += rng.normal(0.9, 0.6, size=(n_hard, 4))

    X_v = np.vstack([legit_v, fraud_v])
    time_legit = np.sort(rng.uniform(0, 172800, size=n_legit))
    time_fraud = rng.uniform(0, 172800, size=n_fraud)
    time_col = np.concatenate([time_legit, time_fraud])

    amount_legit = np.clip(rng.lognormal(mean=3.4, sigma=1.15, size=n_legit), 0.5, 5000.0)
    amount_fraud = np.clip(rng.lognormal(mean=4.2, sigma=1.35, size=n_fraud), 1.0, 8000.0)
    amount_col = np.concatenate([amount_legit, amount_fraud]).round(2)

    labels = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    cols = {f"V{i}": X_v[:, i - 1].round(4) for i in range(1, 15)}
    df = pd.DataFrame({"Time": time_col.round(0), **cols, "Amount": amount_col, "Class": labels})
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Generated realistic credit card fraud dataset ({len(df):,} rows, {n_fraud} fraud).")
    return df


def evaluate_binary(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute imbalance-aware classification metrics (Precision, Recall, F1, PR-AUC, ROC-AUC)."""
    return {
        "model": name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "y_pred": y_pred,
        "y_score": y_score,
    }


def main() -> None:
    print("=" * 68)
    print("TASK 2: CREDIT CARD FRAUD DETECTION (ISOLATION FOREST & SMOTE)")
    print("=" * 68)

    df = load_or_create_dataset(DATA_DIR / "creditcard_transactions.csv")
    missing_total = int(df.isna().sum().sum())
    fraud_count = int(df["Class"].sum())
    legit_count = int((df["Class"] == 0).sum())
    fraud_pct = fraud_count / len(df) * 100

    print(f"Total Transactions: {len(df):,} | Legitimate: {legit_count:,} | Fraud: {fraud_count:,} ({fraud_pct:.2f}%)")
    print(f"Missing Values: {missing_total}")

    # EDA Plot: Class Imbalance & Amount Distribution
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        x=["Legitimate (0)", "Fraud (1)"],
        y=[legit_count, fraud_count],
        hue=["Legitimate (0)", "Fraud (1)"],
        legend=False,
        palette=["#2E86AB", "#D62828"],
        ax=axes[0],
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Severe Class Imbalance (Log Scale)", fontweight="bold")
    axes[0].set_ylabel("Transaction Count (log)")
    axes[0].text(0, legit_count * 1.1, f"{legit_count:,}", ha="center", fontweight="bold")
    axes[0].text(1, fraud_count * 1.2, f"{fraud_count:,} ({fraud_pct:.2f}%)", ha="center", fontweight="bold")

    sns.boxplot(
        data=df, x="Class", y="Amount", hue="Class", legend=False,
        palette={0: "#2E86AB", 1: "#D62828"}, showfliers=False, ax=axes[1]
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1].set_title("Transaction Amount Distribution (Outliers Hidden)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "01_imbalance_eda.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Strict stratified split BEFORE any scaling or SMOTE oversampling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    contamination_rate = float(y_train.mean())

    # 1. Isolation Forest (Unsupervised Anomaly Detection trained on X_train)
    iso_pipe = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            ("iso", IsolationForest(n_estimators=200, contamination=contamination_rate, random_state=42, n_jobs=-1)),
        ]
    )
    iso_pipe.fit(X_train)
    iso_raw = iso_pipe.predict(X_test)
    iso_pred = np.where(iso_raw == -1, 1, 0)
    iso_score = -iso_pipe.named_steps["iso"].decision_function(
        iso_pipe.named_steps["scaler"].transform(X_test)
    )

    # 2. Baseline Logistic Regression (No SMOTE)
    lr_no_smote = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_no_smote.fit(X_train, y_train)

    # 3. Logistic Regression + SMOTE (inside ImbPipeline -> zero leakage)
    lr_smote = ImbPipeline(
        steps=[
            ("scaler", RobustScaler()),
            ("smote", SMOTE(sampling_strategy=0.25, random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_smote.fit(X_train, y_train)

    # 4. Random Forest + SMOTE
    rf_smote = ImbPipeline(
        steps=[
            ("scaler", RobustScaler()),
            ("smote", SMOTE(sampling_strategy=0.25, random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)),
        ]
    )
    rf_smote.fit(X_train, y_train)

    results = [
        evaluate_binary("Isolation Forest", y_test.values, iso_pred, iso_score),
        evaluate_binary(
            "Logistic Reg (No SMOTE)",
            y_test.values,
            lr_no_smote.predict(X_test),
            lr_no_smote.predict_proba(X_test)[:, 1],
        ),
        evaluate_binary(
            "Logistic Reg + SMOTE",
            y_test.values,
            lr_smote.predict(X_test),
            lr_smote.predict_proba(X_test)[:, 1],
        ),
        evaluate_binary(
            "Random Forest + SMOTE",
            y_test.values,
            rf_smote.predict(X_test),
            rf_smote.predict_proba(X_test)[:, 1],
        ),
    ]

    metrics_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("y_pred", "y_score")} for r in results]
    )
    print("\nTest Set Evaluation (Imbalanced Metrics):")
    print(metrics_df.to_string(index=False))

    # Plot SMOTE Class Balance Effect & Precision-Recall Curves
    smote_demo = SMOTE(sampling_strategy=0.25, random_state=42)
    _, y_res = smote_demo.fit_resample(X_train, y_train)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    before_counts = y_train.value_counts().sort_index()
    after_counts = pd.Series(y_res).value_counts().sort_index()
    comp_df = pd.DataFrame(
        {
            "Stage": ["Before SMOTE", "Before SMOTE", "After SMOTE (0.25 ratio)", "After SMOTE (0.25 ratio)"],
            "Class": ["Legitimate", "Fraud", "Legitimate", "Fraud"],
            "Count": [before_counts[0], before_counts[1], after_counts[0], after_counts[1]],
        }
    )
    sns.barplot(data=comp_df, x="Stage", y="Count", hue="Class", palette=["#2E86AB", "#D62828"], ax=axes[0])
    axes[0].set_title("Training Set Class Counts: Before vs. After SMOTE", fontweight="bold")
    axes[0].set_ylabel("Sample Count")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d")

    for res in results:
        PrecisionRecallDisplay.from_predictions(
            y_test, res["y_score"], name=f"{res['model']} (PR-AUC={res['pr_auc']:.3f})", ax=axes[1]
        )
    axes[1].set_title("Precision-Recall Curve Comparison", fontweight="bold")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "02_smote_and_pr_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Confusion Matrices for Isolation Forest vs Random Forest + SMOTE
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, res in zip(axes, [results[0], results[2], results[3]]):
        cm = confusion_matrix(y_test, res["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"]).plot(
            ax=ax, cmap="Reds", colorbar=False
        )
        ax.set_title(
            f"{res['model']}\nRecall={res['recall']:.3f} | F1={res['f1_score']:.3f}",
            fontweight="bold",
        )
    plt.suptitle("Task 2: Fraud Detection Confusion Matrices", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "03_confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_model = max(results, key=lambda r: r["f1_score"])
    summary = {
        "task": "Task 2: Finance - Credit Card Fraud Detection",
        "total_rows": int(len(df)),
        "fraud_count": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "train_before_smote": {"legit": int(before_counts[0]), "fraud": int(before_counts[1])},
        "train_after_smote": {"legit": int(after_counts[0]), "fraud": int(after_counts[1])},
        "metrics": [{k: v for k, v in r.items() if k not in ("y_pred", "y_score")} for r in results],
        "recommended_model": best_model["model"],
    }
    (BASE_DIR / "outputs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SUCCESS] Task 2 complete. Screenshots and summary saved.")


if __name__ == "__main__":
    main()
