# src/train.py
"""
Heart Disease Prediction — Training Script
Integrates: Git + DVC + MLflow
"""

import os
import sys
import json
import subprocess
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works on servers
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
import mlflow
import mlflow.sklearn


# ─────────────────────────────────────────────────
# Git helpers
# ─────────────────────────────────────────────────

def get_git_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"]
        ).decode().strip()
    except Exception:
        commit, branch = "unknown", "unknown"
    return commit, branch


# ─────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────

def load_data(path):
    df = pd.read_csv(path)

    # standardize target column name
    # some versions use 'target', others use 'condition'
    if "condition" in df.columns:
        df = df.rename(columns={"condition": "target"})

    # binarize target if it has multiple classes (UCI has 0-4)
    # 0 = no disease, 1-4 = disease present
    df["target"] = (df["target"] > 0).astype(int)

    X = df.drop("target", axis=1)
    y = df["target"]

    print(f"\nDataset loaded: {df.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution:\n{y.value_counts().to_string()}")
    print(f"Class balance: {y.mean():.1%} positive (heart disease)")

    return X, y


# ─────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────

def get_model(model_type, params):
    """
    Each model is wrapped in a Pipeline with StandardScaler.
    This is the correct way — scaler is part of the model,
    not a separate preprocessing step.
    """
    if model_type == "logistic":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 1000),
            random_state=42
        )

    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 5),
            min_samples_split=params.get("min_samples_split", 2),
            class_weight="balanced",   # handles class imbalance
            random_state=42
        )

    elif model_type == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.1),
            random_state=42
        )

    elif model_type == "svm":
        from sklearn.svm import SVC
        clf = SVC(
            C=params.get("C", 1.0),
            kernel=params.get("kernel", "rbf"),
            probability=True,   # needed for ROC-AUC
            random_state=42
        )

    else:
        raise ValueError(f"Unknown model: {model_type}")

    # wrap in pipeline — scaler + classifier together
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf)
    ])
    return pipeline


# ─────────────────────────────────────────────────
# Artifact generation
# ─────────────────────────────────────────────────

def save_confusion_matrix(model, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["No Disease", "Heart Disease"],
        colorbar=False, ax=ax
    )
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Confusion matrix saved → {path}")


def save_roc_curve(model, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(
        model, X_test, y_test, ax=ax
    )
    ax.set_title("ROC Curve")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"ROC curve saved → {path}")


# ─────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────

def train(model_type="logistic", params=None):
    if params is None:
        params = {}

    DATA_PATH = "data/raw/heart.csv"

    # --- load data ---
    X, y = load_data(DATA_PATH)

    # --- split ---
    # stratify=y ensures both splits have same class ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y        # critical for imbalanced medical data
    )

    # --- cross validation ---
    # gives more reliable estimate than single train/test split
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- git state ---
    git_commit, git_branch = get_git_info()

    # --- MLflow ---
    mlflow.set_experiment("heart-disease-prediction")

    with mlflow.start_run(run_name=f"{model_type}_run"):

        # ── Tags ──────────────────────────────────
        mlflow.set_tag("developer", "naeem")
        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("git_commit", git_commit)
        mlflow.set_tag("git_branch", git_branch)
        mlflow.set_tag("dataset", "cleveland_heart_disease")
        mlflow.set_tag("dataset_path", DATA_PATH)
        mlflow.set_tag("dataset_size", len(X))
        mlflow.set_tag("n_features", X.shape[1])

        # ── Parameters ────────────────────────────
        all_params = {"model_type": model_type, **params}
        mlflow.log_params(all_params)

        # ── Train ─────────────────────────────────
        model = get_model(model_type, params)
        model.fit(X_train, y_train)

        # ── Evaluate on test set ───────────────────
        preds      = model.predict(X_test)
        preds_prob = model.predict_proba(X_test)[:, 1]

        accuracy  = accuracy_score(y_test, preds)
        f1        = f1_score(y_test, preds)
        precision = precision_score(y_test, preds)
        recall    = recall_score(y_test, preds)
        roc_auc   = roc_auc_score(y_test, preds_prob)

        # ── Cross-validation ──────────────────────
        cv_scores = cross_val_score(
            model, X, y, cv=cv,
            scoring="roc_auc"
        )
        cv_mean = cv_scores.mean()
        cv_std  = cv_scores.std()

        # ── Log metrics ───────────────────────────
        mlflow.log_metrics({
            "accuracy":     round(accuracy, 4),
            "f1_score":     round(f1, 4),
            "precision":    round(precision, 4),
            "recall":       round(recall, 4),
            "roc_auc":      round(roc_auc, 4),
            "cv_roc_auc_mean": round(cv_mean, 4),
            "cv_roc_auc_std":  round(cv_std, 4),
            "train_size":   len(X_train),
            "test_size":    len(X_test)
        })

        # ── Print report ──────────────────────────
        print("\n" + "=" * 55)
        print(f"  Experiment : heart-disease-prediction")
        print(f"  Model      : {model_type}")
        print(f"  Params     : {params}")
        print("-" * 55)
        print(f"  Accuracy   : {accuracy:.4f}")
        print(f"  Recall     : {recall:.4f}  ← most important (catch all cases)")
        print(f"  Precision  : {precision:.4f}")
        print(f"  F1 Score   : {f1:.4f}")
        print(f"  ROC-AUC    : {roc_auc:.4f}")
        print(f"  CV ROC-AUC : {cv_mean:.4f} ± {cv_std:.4f}")
        print("=" * 55)
        print(classification_report(
            y_test, preds,
            target_names=["No Disease", "Heart Disease"]
        ))

        # ── Save artifacts ────────────────────────
        os.makedirs("outputs", exist_ok=True)

        cm_path  = f"outputs/confusion_matrix_{model_type}.png"
        roc_path = f"outputs/roc_curve_{model_type}.png"

        save_confusion_matrix(model, X_test, y_test, cm_path)
        save_roc_curve(model, X_test, y_test, roc_path)

        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(roc_path)

        # ── Save metrics JSON ──────────────────────
        metrics_data = {
            "model_type":       model_type,
            "params":           params,
            "accuracy":         round(accuracy, 4),
            "f1_score":         round(f1, 4),
            "precision":        round(precision, 4),
            "recall":           round(recall, 4),
            "roc_auc":          round(roc_auc, 4),
            "cv_roc_auc_mean":  round(cv_mean, 4),
            "cv_roc_auc_std":   round(cv_std, 4)
        }
        os.makedirs("metrics", exist_ok=True)
        with open("metrics/scores.json", "w") as f:
            json.dump(metrics_data, f, indent=2)
        mlflow.log_artifact("metrics/scores.json")

        # ── Log model ──────────────────────────────
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=f"heart-disease-{model_type}"
        )

        # ── Track model with DVC ───────────────────
        import pickle
        os.makedirs("models", exist_ok=True)
        with open("models/model.pkl", "wb") as f:
            pickle.dump(model, f)

        print(f"\nMLflow run logged ✓")
        print(f"Git commit  : {git_commit[:8]}")
        print(f"Git branch  : {git_branch}")

    return metrics_data


# ─────────────────────────────────────────────────
if __name__ == "__main__":
    model_type = sys.argv[1] if len(sys.argv) > 1 else "logistic"

    params = {}
    for arg in sys.argv[2:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            params[k] = v

    train(model_type, params)