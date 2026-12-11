"""Task 2 - train, compare and check the churn models."""
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"
OUT_DIR = "out"


def split_data(df, features=FEATURES):
    return train_test_split(
        df[features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42
    )


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessing + model in one Pipeline, so fit() only ever sees training rows."""
    numbers = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    prep_step = ColumnTransformer(
        [
            ("num", numbers, list(numeric)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
        ]
    )
    return Pipeline([("prep", prep_step), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    """One row per group: size, actual and predicted churn %, and recall."""
    data = pd.DataFrame(
        {"y_true": list(y_true), "y_pred": list(y_pred), "group": list(groups)}
    )
    rows = {}
    for name, g in data.groupby("group"):
        churners = g[g["y_true"] == 1]
        recall = (churners["y_pred"] == 1).mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(g),
            "actual_churn_pct": round(g["y_true"].mean() * 100, 1),
            "predicted_churn_pct": round(g["y_pred"].mean() * 100, 1),
            "recall": round(float(recall), 3),
        }
    report = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    report["customers"] = report["customers"].astype(int)
    return report


def make_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


def format_line(name, m):
    return (
        f"{name:<18} accuracy={m['accuracy']:.3f} precision={m['precision']:.3f} "
        f"recall={m['recall']:.3f} f1={m['f1']:.3f} confusion={m['confusion']}"
    )


def main(argv=None):
    df = prep.clean_customers(prep.load_raw(prep.DEFAULT_PATH))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  "
          f"Test churners: {int(y_test.sum())}")

    results = {}
    pipes = {}
    for name, model in make_models().items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pipes[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print(format_line(name, results[name]))

    # 5-fold cross-validation on the training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(make_models()["logistic_balanced"]),
        X_train, y_train, cv=cv, scoring="f1",
    )
    print(f"5-fold CV F1 (logistic_balanced, training rows): "
          f"{scores.mean():.3f} ± {scores.std():.3f}")

    # Leakage experiment: final_bill_raised is only known after the customer leaves
    leak_cat = CATEGORICAL + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, NUMERIC + leak_cat)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000), categorical=leak_cat
    ).fit(Xl_train, yl_train)
    results["leakage_run"] = evaluate(leak_pipe, Xl_test, yl_test)
    print(format_line("leakage_run", results["leakage_run"]) +
          "  <- uses final_bill_raised (LEAKAGE, not for real use)")

    # Fairness check by area_type (not a feature, used only to check the results)
    groups = df.loc[X_test.index, "area_type"]
    pred = pipes["logistic_balanced"].predict(X_test)
    print("\nGroup report (logistic_balanced, test set, by area_type):")
    print(group_report(y_test, pred, groups).to_string())

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())