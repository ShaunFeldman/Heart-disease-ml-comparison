#!/usr/bin/env python3
"""
Heart Disease Model Comparison (Framingham)
-------------------------------------------
Train/test multiple ML models and print a metric leaderboard (sorted by ROC AUC).

Models:
- Logistic Regression
- Linear SVM
- K-Nearest Neighbors (k=15)
- Gaussian Naive Bayes
- Decision Tree
- Random Forest (n_estimators=200)
- Gradient Boosting (n_estimators=200)

Usage:
    python heart_ml_compare.py --data framingham.csv
    # Optional flags:
    #   --seed 42 --test-size 0.30 --save-csv results.csv

Dependencies:
    pip install pandas numpy scikit-learn
"""

import argparse
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

import warnings
warnings.filterwarnings("ignore")


def build_pipelines(num_cols, seed=42):
    """Create preprocessing blocks + model pipelines."""
    preprocess_scaled = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess_unscaled = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
    ])

    ct_scaled = ColumnTransformer(
        [("num", preprocess_scaled, num_cols)],
        remainder="drop"
    )
    ct_unscaled = ColumnTransformer(
        [("num", preprocess_unscaled, num_cols)],
        remainder="drop"
    )

    models = {
        "LogisticRegression": Pipeline([
            ("prep", ct_scaled),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=seed
            )),
        ]),
        "Linear SVM": Pipeline([
            ("prep", ct_scaled),
            # probability=False for speed; use decision_function for AUC
            ("clf", SVC(
                kernel="linear", probability=False,
                class_weight="balanced", random_state=seed
            )),
        ]),
        "KNN (k=15)": Pipeline([
            ("prep", ct_scaled),
            ("clf", KNeighborsClassifier(n_neighbors=15)),
        ]),
        "GaussianNB": Pipeline([
            ("prep", ct_unscaled),
            ("clf", GaussianNB()),
        ]),
        "DecisionTree": Pipeline([
            ("prep", ct_unscaled),
            ("clf", DecisionTreeClassifier(
                class_weight="balanced", random_state=seed
            )),
        ]),
        "RandomForest (200)": Pipeline([
            ("prep", ct_unscaled),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=seed, n_jobs=-1
            )),
        ]),
        "GradientBoosting (200)": Pipeline([
            ("prep", ct_unscaled),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, random_state=seed
            )),
        ]),
    }
    return models


def evaluate(pipe, X_train, y_train, X_test, y_test):
    """Fit pipeline and compute metrics on the held-out test set."""
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    clf = pipe.named_steps["clf"]

    # Continuous score for AUC
    if hasattr(clf, "predict_proba"):
        y_score = pipe.predict_proba(X_test)[:, 1]
    elif hasattr(clf, "decision_function"):
        y_score = pipe.decision_function(X_test)
    else:
        # Fallback; not ideal for AUC but prevents crashes
        y_score = y_pred

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_score),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare ML models for heart disease prediction (Framingham).")
    parser.add_argument("--data", type=str, default="framingham.csv", help="Path to framingham CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--test-size", type=float, default=0.30, help="Test set size fraction")
    parser.add_argument("--save-csv", type=str, default="", help="Optional path to save the results CSV")
    args = parser.parse_args()

    # 1) Load data
    df = pd.read_csv(args.data)
    if "education" in df.columns:
        df = df.drop(columns=["education"])

    target_col = "TenYearCHD"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {args.data}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 2) Split (stratified to preserve class ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # 3) Build pipelines
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    models = build_pipelines(num_cols=num_cols, seed=args.seed)

    # 4) Evaluate all
    rows = []
    for name, pipe in models.items():
        metrics = evaluate(pipe, X_train, y_train, X_test, y_test)
        row = {"Model": name}
        row.update(metrics)
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False)

    # 5) Print nicely
    print("\nHeart Disease: Model Comparison (sorted by ROC AUC)\n")
    print(results.to_string(index=False))

    # 6) Optional save
    if args.save_csv:
        results.to_csv(args.save_csv, index=False)
        print(f"\nSaved results to: {args.save_csv}")


if __name__ == "__main__":
    main()
